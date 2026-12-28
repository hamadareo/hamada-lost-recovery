"""ROS 2 の薄いラッパ(ノード 1 つ)。指示を受け、Nav2 の NavigateToPose にゴールを出す。**cmd_vel は出さない**(駆動・回避・到達判定・再計画は Nav2)。

  購読: /scan (LaserScan)、image_topic (sensor_msgs/Image, rgb8/bgr8)、/amcl_pose (PoseWithCovarianceStamped)、/hamada_goto/command (std_msgs/String = 指示の文)
  発行: /hamada_goto/status (std_msgs/String = 状態と結果の JSON)。ほかに、Nav2Client が NavigateToPose のゴールと(任意で)speed_limit(nav2_msgs/SpeedLimit)を出す。
  遠隔指示: command_http_port > 0 なら、ロボット側の HTTP(127.0.0.1 既定。token 必須で他のアドレスにも出せる)で POST /command {"text": ...}、GET /status。
  動作: 指示は 1 つずつ作業スレッドで実行。「止まれ」「追従をやめて」は実行中でも即時に効く(ローカル処理でサーバー不要)。
  サーバー不達: 新規の指示は断り、実行中のゴールは Nav2 が続ける。追従は安全に停止する。
パラメータ: server_url, token_file, map_yaml, image_topic, scan_topic, pose_topic, hfov_deg, cam_pos, cam_pitch_deg, follow_distance, min_distance, max_speed,
            command_http_port, command_http_host, command_token_file, allow_insecure_http(false)
実機・ROS 環境が無いと動かない。実機での動作は未確認(sim と模擬サーバーでのつなぎだけ確認)。人が見ている状態でだけ使うこと。
"""
import json
import queue
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import rclpy
from geometry_msgs.msg import PoseWithCovarianceStamped
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image, LaserScan
from std_msgs.msg import String


def _yaw(q):
    import math
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


class RosEnv:
    """RobotAgent の env。now() は実時間、advance(dt) は dt 秒待つ(コールバックは別スレッドで動く)。"""

    def __init__(self, node, nav):
        self.node, self.nav = node, nav
        self._scan = None
        self._pose = None
        self._img = None
        self._lock = threading.Lock()

    def now(self) -> float:
        return time.time()

    def advance(self, dt: float) -> None:
        time.sleep(dt)

    def pose(self):
        with self._lock:
            return self._pose or (0.0, 0.0, 0.0)

    def scan(self) -> dict:
        with self._lock:
            return self._scan or {"ranges": np.array([]), "angle_min": 0.0, "angle_increment": 1.0, "range_max": 12.0}

    def image(self):
        with self._lock:
            return None if self._img is None else self._img.copy()


class GotoNode(Node):
    def __init__(self):
        super().__init__("hamada_goto")
        from hamada_lost_recovery.goto.follow import FollowConfig
        from hamada_lost_recovery.goto.geometry import CameraModel, Grid
        from hamada_lost_recovery.goto.nav import Nav2Client
        from hamada_lost_recovery.goto.robot_agent import AgentConfig, RobotAgent
        from hamada_lost_recovery.goto.transport import HttpTransport
        P = self.declare_parameter
        server_url = P("server_url", "").value
        token = open(P("token_file", "").value).read().strip() if P("token_file", "").value else None
        map_yaml = P("map_yaml", "").value
        cam = CameraModel(hfov_deg=float(P("hfov_deg", 90.0).value), pos=tuple(float(v) for v in str(P("cam_pos", "0.15,0.0,0.9").value).split(",")),
                          pitch_deg=float(P("cam_pitch_deg", 10.0).value))
        self.status_pub = self.create_publisher(String, "/hamada_goto/status", 10)
        nav = Nav2Client(self)
        self.env = RosEnv(self, nav)
        tr = HttpTransport(server_url, token, allow_insecure=bool(P("allow_insecure_http", False).value))
        fc = FollowConfig(follow_distance=float(P("follow_distance", 1.5).value), min_distance=float(P("min_distance", 1.0).value),
                          max_speed=float(P("max_speed", 0.6).value))
        self.agent = RobotAgent(self.env, tr, Grid.from_yaml(map_yaml), cam, AgentConfig(), fc)
        self.create_subscription(LaserScan, P("scan_topic", "/scan").value, self._on_scan, qos_profile_sensor_data)
        self.create_subscription(Image, P("image_topic", "/camera/image_raw").value, self._on_image, qos_profile_sensor_data)
        self.create_subscription(PoseWithCovarianceStamped, P("pose_topic", "/amcl_pose").value, self._on_pose, 10)
        self.create_subscription(String, "/hamada_goto/command", self._on_command, 10)
        self.q = queue.Queue()
        self.busy = False
        self.last = {"state": "idle"}
        threading.Thread(target=self._worker, daemon=True).start()
        port = int(P("command_http_port", 0).value)
        if port > 0:
            self._start_http(P("command_http_host", "127.0.0.1").value, port, P("command_token_file", "").value)
        self._publish({"state": "idle"})

    # ---- 購読
    def _on_scan(self, m):
        with self.env._lock:
            self.env._scan = {"ranges": np.asarray(m.ranges, float), "angle_min": m.angle_min, "angle_increment": m.angle_increment, "range_max": m.range_max}

    def _on_image(self, m):
        a = np.frombuffer(bytes(m.data), np.uint8)
        try:
            a = a.reshape(m.height, m.width, -1)[:, :, :3]
        except ValueError:
            return
        if m.encoding.startswith("bgr"):
            a = a[:, :, ::-1]
        with self.env._lock:
            self.env._img = np.ascontiguousarray(a)

    def _on_pose(self, m):
        p = m.pose.pose
        with self.env._lock:
            self.env._pose = (p.position.x, p.position.y, _yaw(p.orientation))

    def _on_command(self, m):
        self.submit(m.data)

    # ---- 指示
    def submit(self, text: str) -> dict:
        from hamada_lost_recovery.goto.instruction import parse_rules
        if parse_rules(text).intent == "stop":          # 停止はキューを通さず即時
            self.agent.request_stop()
            self.env.nav.cancel()
            self._publish({"state": "stopping", "text": text})
            return {"accepted": True, "state": "stopping"}
        if self.busy:
            return {"accepted": False, "reason": "busy(実行中の指示があります。止めるには『止まれ』)"}
        self.q.put(text)
        return {"accepted": True}

    def _worker(self):
        while True:
            text = self.q.get()
            self.busy = True
            self._publish({"state": "running", "text": text})
            try:
                r = self.agent.execute(text)
                self._publish({"state": "done", "text": text, "result": r.to_dict()})
            except Exception as e:
                self._publish({"state": "error", "text": text, "error": type(e).__name__})
            self.busy = False

    def _publish(self, d: dict):
        self.last = d
        m = String()
        m.data = json.dumps(d, ensure_ascii=False, default=str)
        self.status_pub.publish(m)

    # ---- 遠隔指示(HTTP)
    def _start_http(self, host, port, token_file):
        token = open(token_file).read().strip() if token_file else None
        if host not in ("127.0.0.1", "localhost") and not token:
            raise ValueError("command_http_host が 127.0.0.1 以外のときは command_token_file が必須")
        node = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _ok(self):
                import hmac
                return token is None or hmac.compare_digest(self.headers.get("X-Token", "").encode(), token.encode())

            def _send(self, c, o):
                b = json.dumps(o, ensure_ascii=False, default=str).encode()
                self.send_response(c); self.send_header("Content-Type", "application/json; charset=utf-8"); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)

            def do_GET(self):
                if not self._ok():
                    return self._send(403, {"error": "forbidden"})
                if self.path == "/status":
                    return self._send(200, node.last)
                self._send(404, {"error": "not found"})

            def do_POST(self):
                if not self._ok():
                    return self._send(403, {"error": "forbidden"})
                if self.path != "/command":
                    return self._send(404, {"error": "not found"})
                n = int(self.headers.get("Content-Length", "0"))
                try:
                    d = json.loads(self.rfile.read(min(n, 4096)))
                    self._send(200, node.submit(str(d["text"])))
                except (ValueError, KeyError):
                    self._send(400, {"error": "bad request"})
        srv = ThreadingHTTPServer((host, port), H)
        threading.Thread(target=srv.serve_forever, daemon=True).start()


def main(args=None):
    rclpy.init(args=args)
    node = GotoNode()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
