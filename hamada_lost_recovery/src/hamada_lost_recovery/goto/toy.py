"""GPU・Isaac なしの小さな模擬世界(試験・デモ・AGENTS の通し確認用)。部屋の格子地図 + 物体・標識 + 動く人 + 「正解を知っている VLM」(OracleVLM)。
OracleVLM は画像を見ず、環境の正解から視野内の物体の JSON を作る(接地・意味地図・計画・追従の「配線」を確かめるためのもの。VLM の精度の評価ではない)。"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

from .geometry import CameraModel, Grid, wrap
from .nav import SimNavigator

COLOR_RGB = {"red": (200, 30, 30), "blue": (30, 60, 200), "green": (30, 160, 60), "yellow": (230, 210, 40), "white": (240, 240, 240), "black": (20, 20, 20),
             "orange": (240, 130, 20), "purple": (130, 40, 160), "gray": (130, 130, 130), "brown": (110, 70, 30), "pink": (240, 130, 190)}


def make_room_grid(w: float = 14.0, h: float = 8.0, res: float = 0.1, partition: bool = True) -> Grid:
    ny, nx = int(h / res), int(w / res)
    occ = np.zeros((ny, nx), bool)
    occ[:2, :] = occ[-2:, :] = True
    occ[:, :2] = occ[:, -2:] = True
    if partition:
        x0 = int(w / 2 / res)
        occ[:, x0:x0 + 2] = True
        occ[int(h / 2 / res) - 8:int(h / 2 / res) + 8, x0:x0 + 2] = False     # 戸口
    return Grid(occ, res, (0.0, 0.0))


@dataclass
class ToyObject:
    label: str
    kind: str
    x: float
    y: float
    color: Optional[str] = None
    text: Optional[str] = None
    size: float = 0.6
    height: float = 0.9
    z: float = 0.0          # 標識の高さ(kind == sign のとき壁の位置)


@dataclass
class ToyPerson:
    pid: int
    color: str
    path: List[Tuple[float, float, float]]     # (t, x, y) の折れ線
    bag: Optional[str] = None

    def at(self, t: float) -> Tuple[float, float]:
        p = self.path
        if t <= p[0][0]:
            return p[0][1], p[0][2]
        for k in range(len(p) - 1):
            if p[k][0] <= t <= p[k + 1][0]:
                a = (t - p[k][0]) / max(p[k + 1][0] - p[k][0], 1e-9)
                return p[k][1] + a * (p[k + 1][1] - p[k][1]), p[k][2] + a * (p[k + 1][2] - p[k][2])
        return p[-1][1], p[-1][2]


class ToyEnv:
    """RobotEnv(now / advance / pose / scan / image / nav)の模擬実装。"""

    def __init__(self, grid: Grid, objects: List[ToyObject], people: List[ToyPerson], pose=(2.0, 4.0, 0.0), cam: Optional[CameraModel] = None,
                 n_beams: int = 360, max_speed: float = 0.6):
        self.grid, self.objects, self.people = grid, objects, people
        self.cam = cam or CameraModel()
        self.nav = SimNavigator(grid, pose, max_speed=max_speed)
        self.t = 0.0
        self.n_beams = n_beams
        self.min_person_dist = 1e9
        self.min_dist_violations = 0
        self.violation_threshold = 1.0
        self.oracle: Optional["OracleVLM"] = None
        self._scan = None

    def now(self) -> float:
        return self.t

    def pose(self):
        return self.nav.pose

    def people_xy(self, t=None):
        return [p.at(self.t if t is None else t) for p in self.people]

    def advance(self, dt: float) -> None:
        self.nav.advance(dt, self.people_xy())
        self.t += dt
        self._scan = None
        px, py, _ = self.nav.pose
        for q in self.people_xy():
            d = math.hypot(q[0] - px, q[1] - py)
            self.min_person_dist = min(self.min_person_dist, d)
            if d < self.violation_threshold:
                self.min_dist_violations += 1

    def scan(self) -> dict:
        if self._scan is not None:
            return self._scan
        x, y, yaw = self.nav.pose
        ang = -math.pi + 2 * math.pi * np.arange(self.n_beams) / self.n_beams
        d0 = self.grid.raycast_many(x, y, yaw + ang, 12.0)
        r = np.where(d0 < 12.0 - 1e-6, d0, np.inf)
        ppl = self.people_xy()
        for k, a in enumerate(ang):
            c, s = math.cos(yaw + a), math.sin(yaw + a)
            for (qx, qy) in ppl:                         # 人は半径 0.2 m の円柱(脚の高さ)
                dx, dy = qx - x, qy - y
                t0 = dx * c + dy * s
                if t0 > 0:
                    perp = abs(-dx * s + dy * c)
                    if perp < 0.2:
                        hit = t0 - math.sqrt(0.2 ** 2 - perp ** 2)
                        if hit < r[k]:
                            r[k] = hit
            for o in self.objects:                       # 高さ 0.6 m を越える物体は LiDAR に写る(半径 size/2 の円柱)
                if o.kind == "sign" or o.height < 0.65:
                    continue
                dx, dy = o.x - x, o.y - y
                t0 = dx * c + dy * s
                if t0 > 0:
                    perp = abs(-dx * s + dy * c)
                    rr = o.size / 2
                    if perp < rr:
                        hit = t0 - math.sqrt(rr ** 2 - perp ** 2)
                        if hit < r[k]:
                            r[k] = hit
        self._scan = {"ranges": r, "angle_min": -math.pi, "angle_increment": 2 * math.pi / self.n_beams, "range_max": 12.0}
        return self._scan

    def image(self):
        """合成画像: 灰色の背景に、人の胴を服の色の矩形で描く(追従の色判定の試験用)。物体は OracleVLM が正解から答えるので描かない。"""
        W, H = self.cam.width, self.cam.height
        im = np.full((H, W, 3), 110, np.uint8)
        x, y, yaw = self.nav.pose
        for p in self.people:
            qx, qy = p.at(self.t)
            dx, dy = qx - x, qy - y
            c, s = math.cos(yaw), math.sin(yaw)
            rel = (c * dx + s * dy, -s * dx + c * dy)
            if not self.grid.line_free((x, y), (qx, qy)):
                continue
            u = self.cam.project(rel[0], rel[1], 1.15)
            d = math.hypot(rel[0] - self.cam.pos[0], rel[1] - self.cam.pos[1])
            if u is None or d < 0.4:
                continue
            pw, ph = self.cam.f * 0.22 / d, self.cam.f * 0.45 / d
            x0, x1, y0, y1 = int(u[0] - pw), int(u[0] + pw), int(u[1] - ph), int(u[1] + ph)
            im[max(y0, 0):max(min(y1, H), 0), max(x0, 0):max(min(x1, W), 0)] = COLOR_RGB[p.color]
        if self.oracle is not None:
            self.oracle.snapshot(self)
        return im


class OracleVLM:
    """.chat(messages, image) -> JSON 文字列。環境の正解から、視野内(距離 ≤ 7 m・視線が通る)の物体・標識・人を bbox つきで答える。"""

    def __init__(self, env: ToyEnv, noise_px: float = 0.0, miss_p: float = 0.0, seed: int = 0, view_range: float = 7.0):
        import random
        self.env, self.noise, self.miss_p, self.view_range = env, noise_px, miss_p, view_range
        self.rng = random.Random(seed)
        self.calls = 0
        self._snap = None
        env.oracle = self

    def snapshot(self, env):
        self._snap = (env.nav.pose, env.t)

    def chat(self, messages, image=None, max_tokens=None) -> str:
        self.calls += 1
        env = self.env
        pose, t = self._snap if self._snap is not None else (env.nav.pose, env.t)
        cam, W, H = env.cam, env.cam.width, env.cam.height
        x, y, yaw = pose
        items = []

        def add(label, color, text, cx, cy, hw, z0, z1, extra=None):
            dx, dy = cx - x, cy - y
            c, s = math.cos(yaw), math.sin(yaw)
            rx, ry = c * dx + s * dy, -s * dx + c * dy
            d = math.hypot(dx, dy)
            if d > self.view_range or d < 0.5:
                return
            b = math.atan2(ry, rx)
            if abs(b) > math.radians(cam.hfov_deg) / 2 * 0.95:
                return
            k = max(0.0, (d - 0.6) / d)
            if not env.grid.line_free((x, y), (x + dx * k, y + dy * k)):
                return
            if self.rng.random() < self.miss_p:
                return
            us, vs = [], []
            for sx in (-hw, hw):
                for z in (z0, z1):
                    # 対象の左右(視線に直交)
                    px_, py_ = rx - ry / max(d, 1e-6) * sx, ry + rx / max(d, 1e-6) * sx
                    pr = cam.project(px_, py_, z)
                    if pr is None:
                        return
                    us.append(pr[0]); vs.append(pr[1])
            x1, x2, y1, y2 = max(0, min(us)), min(W, max(us)), max(0, min(vs)), min(H, max(vs))
            if x2 - x1 < 4 or y2 - y1 < 4:
                return
            n = lambda v, m: int(max(0, min(1000, v / m * 1000 + self.rng.gauss(0, self.noise))))
            it = {"label": label, "color": color, "text": text, "bbox": [n(x1, W), n(y1, H), n(x2, W), n(y2, H)]}
            it.update(extra or {})
            items.append(it)

        for o in env.objects:
            if o.kind == "sign":
                add("sign", o.color, o.text, o.x, o.y, o.size / 2, o.z - 0.15, o.z + 0.15)
            else:
                add(o.label, o.color, o.text, o.x, o.y, o.size / 2, 0.0, o.height)
        for p in env.people:
            qx, qy = p.at(t)
            add("person", p.color, None, qx, qy, 0.25, 0.0, 1.75, {"bag_color": p.bag, "hat_color": None})
        return json.dumps({"items": items})
