"""Nav2 とのつなぎ。**cmd_vel は出さない**(ゴールの送信・取消・状態の読み取りだけ)。到達判定・障害物回避・再計画・タイムアウトは Nav2 の仕事。

- NavClient: プロトコル(send_goal / cancel / status / set_speed_limit)。
- Nav2Client: ROS 2 の NavigateToPose アクションクライアント(rclpy は遅延 import。ROS 環境のある機械でだけ動く)。
- SimNavigator: 評価用の運動学模擬(A* の経路を最大速度で追う。人が前 0.6 m 以内にいれば止まる = Nav2 の障害物停止の代わり。Nav2 そのものではない)。
"""
from __future__ import annotations

import math
from typing import Callable, List, Optional, Tuple

import numpy as np

from .geometry import Grid, wrap

STATUS = ("idle", "active", "succeeded", "failed", "canceled")


class NavClient:
    """プロトコル(継承せず、同じメソッドを持てばよい)。"""

    def send_goal(self, x: float, y: float, yaw: float, frame: str = "map") -> int: ...
    def cancel(self) -> None: ...
    def status(self) -> str: ...
    def set_speed_limit(self, v: float) -> None: ...


class Nav2Client:
    """ROS 2 NavigateToPose。`rclpy` と `nav2_msgs` が必要。ノード(spin 済み)を渡す。"""

    def __init__(self, node, action_name: str = "navigate_to_pose", frame: str = "map", speed_topic: Optional[str] = "speed_limit"):
        from rclpy.action import ActionClient
        from nav2_msgs.action import NavigateToPose
        self._NavigateToPose = NavigateToPose
        self.node, self.frame = node, frame
        self.ac = ActionClient(node, NavigateToPose, action_name)
        self._gh = None
        self._status = "idle"
        self._gid = 0
        self._speed_pub = None
        if speed_topic:
            try:
                from nav2_msgs.msg import SpeedLimit
                self._speed_pub = node.create_publisher(SpeedLimit, speed_topic, 1)
                self._SpeedLimit = SpeedLimit
            except Exception:   # nav2_msgs の SpeedLimit が無い版
                self._speed_pub = None

    def wait_for_server(self, timeout: float = 5.0) -> bool:
        return self.ac.wait_for_server(timeout_sec=timeout)

    def send_goal(self, x: float, y: float, yaw: float, frame: str = "map") -> int:
        from geometry_msgs.msg import PoseStamped
        g = self._NavigateToPose.Goal()
        p = PoseStamped()
        p.header.frame_id = frame or self.frame
        p.header.stamp = self.node.get_clock().now().to_msg()
        p.pose.position.x, p.pose.position.y = float(x), float(y)
        p.pose.orientation.z, p.pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
        g.pose = p
        self._gid += 1
        gid = self._gid
        self._status = "active"
        fut = self.ac.send_goal_async(g)

        def _accepted(f, gid=gid):
            gh = f.result()
            if gid != self._gid:
                if gh is not None and gh.accepted:
                    gh.cancel_goal_async()
                return
            if gh is None or not gh.accepted:
                self._status = "failed"
                return
            self._gh = gh
            gh.get_result_async().add_done_callback(lambda rf, gid=gid: self._done(rf, gid))
        fut.add_done_callback(_accepted)
        return gid

    def _done(self, rf, gid):
        if gid != self._gid:
            return
        st = rf.result().status      # GoalStatus: 4 = SUCCEEDED, 5 = CANCELED, 6 = ABORTED
        self._status = {4: "succeeded", 5: "canceled"}.get(st, "failed")

    def cancel(self) -> None:
        self._gid += 1
        if self._gh is not None:
            self._gh.cancel_goal_async()
        self._status = "canceled"

    def status(self) -> str:
        return self._status

    def set_speed_limit(self, v: float) -> None:
        if self._speed_pub is not None:
            m = self._SpeedLimit()
            m.percentage = False
            m.speed_limit = float(v)
            self._speed_pub.publish(m)


class SimNavigator:
    """評価用の模擬。pose を持ち、ゴールへの A* 経路を最大速度で進む。advance(dt, people_xy) で時間を進める。"""

    def __init__(self, grid: Grid, pose: Tuple[float, float, float], max_speed: float = 0.6, radius: float = 0.3, goal_tol: float = 0.25,
                 obstacle_stop_m: float = 0.6, keepout: Optional[np.ndarray] = None, turn_rate: float = 1.5):
        self.grid, self.pose = grid, tuple(pose)
        self.max_speed, self.limit = max_speed, max_speed
        self.radius, self.goal_tol, self.obstacle_stop_m, self.keepout, self.turn_rate = radius, goal_tol, obstacle_stop_m, keepout, turn_rate
        self._status = "idle"
        self._goal = None
        self._path: List[Tuple[float, float]] = []
        self._k = 0
        self.path_len_total = 0.0
        self.blocked_by_person_s = 0.0
        self.n_goals = 0

    def send_goal(self, x, y, yaw, frame="map") -> int:
        self.n_goals += 1
        self._goal = (x, y, yaw)
        path = self.grid.astar((self.pose[0], self.pose[1]), (x, y), radius=self.radius, blocked_extra=self.keepout)
        if path is None:
            self._status, self._path = "failed", []
            return self.n_goals
        self._path, self._k, self._status = path, 0, "active"
        return self.n_goals

    def cancel(self) -> None:
        self._status = "canceled" if self._status == "active" else self._status
        self._path = []

    def status(self) -> str:
        return self._status

    def set_speed_limit(self, v: float) -> None:
        self.limit = min(self.max_speed, max(0.05, float(v)))

    def advance(self, dt: float, people_xy: Optional[List[Tuple[float, float]]] = None) -> None:
        if self._status != "active" or not self._path:
            return
        x, y, yaw = self.pose
        remain = self.limit * dt
        while remain > 1e-6 and self._k < len(self._path):
            tx, ty = self._path[self._k]
            d = math.hypot(tx - x, ty - y)
            if d < 1e-6:
                self._k += 1
                continue
            hx, hy = (tx - x) / d, (ty - y) / d
            # 人が進行方向 obstacle_stop_m 以内にいれば止まる
            if people_xy:
                for px, py in people_xy:
                    rx, ry = px - x, py - y
                    ahead = rx * hx + ry * hy
                    lat = abs(-rx * hy + ry * hx)
                    if 0 < ahead < self.obstacle_stop_m and lat < 0.45:
                        self.blocked_by_person_s += dt
                        self.pose = (x, y, wrap(math.atan2(hy, hx)))
                        return
            step = min(remain, d)
            x, y = x + hx * step, y + hy * step
            yaw = math.atan2(hy, hx)
            remain -= step
            self.path_len_total += step
            if step >= d - 1e-9:
                self._k += 1
        gx, gy, gyaw = self._goal
        if math.hypot(gx - x, gy - y) <= self.goal_tol or self._k >= len(self._path):
            if math.hypot(gx - x, gy - y) <= max(self.goal_tol, 0.4):
                yaw = gyaw
                self._status = "succeeded"
            else:
                self._status = "failed"
        self.pose = (x, y, wrap(yaw))
