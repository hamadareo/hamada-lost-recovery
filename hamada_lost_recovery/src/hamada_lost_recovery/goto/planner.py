"""目標点の計算(停止距離つき)と、探索の視点選び(カバレッジ)、禁止ゾーンのマスク。numpy のみ。cmd_vel は出さない。"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .geometry import CameraModel, Grid, wrap

DEFAULT_STOP = {"object": 1.0, "sign": 1.5, "person": 1.5, "place": 0.5}


def default_stop_distance(kind: str, relation: str = "at") -> float:
    d = DEFAULT_STOP.get(kind, 1.0)
    if relation == "near":
        d += 0.5
    return d


def keepout_mask(grid: Grid, zones: Sequence[dict]) -> np.ndarray:
    """禁止ゾーン(円)を格子のマスクにする。Nav2 の keepout filter に渡す PGM の元。"""
    m = np.zeros(grid.shape, bool)
    if not zones:
        return m
    jj, ii = np.mgrid[0:grid.shape[0], 0:grid.shape[1]]
    xs = grid.origin[0] + (ii + 0.5) * grid.res
    ys = grid.origin[1] + (jj + 0.5) * grid.res
    for z in zones:
        m |= (xs - z["x"]) ** 2 + (ys - z["y"]) ** 2 <= z["r"] ** 2
    return m


def write_keepout_pgm(grid: Grid, zones: Sequence[dict], path_stem: str) -> Tuple[str, str]:
    """Nav2 の keepout filter 用 mask(PGM + YAML)を書く。占有 = 禁止。"""
    from PIL import Image
    m = keepout_mask(grid, zones)
    img = np.where(m, 0, 254).astype(np.uint8)[::-1]
    Image.fromarray(img).save(path_stem + ".pgm")
    with open(path_stem + ".yaml", "w") as f:
        f.write(f"image: {path_stem.split('/')[-1]}.pgm\nmode: trinary\nresolution: {grid.res}\norigin: [{grid.origin[0]}, {grid.origin[1]}, 0.0]\n"
                "negate: 0\noccupied_thresh: 0.65\nfree_thresh: 0.196\n")
    return path_stem + ".pgm", path_stem + ".yaml"


def goal_for_target(grid: Grid, target_xy: Tuple[float, float], robot_xy: Tuple[float, float], stop_distance: float, robot_radius: float = 0.3,
                    keepout: Optional[np.ndarray] = None, n_angles: int = 24, min_clear: float = 0.35) -> Optional[dict]:
    """対象から stop_distance 離れた、自由で余裕のある点(対象が見える = 視線が通る)のうち、ロボットからの経路が最短のもの。向きは対象を向く。
    戻り値 {x, y, yaw, path_len, stop_distance} または None(到達できる点が無い)。"""
    tx, ty = target_xy
    cands = []
    for rr in (stop_distance, stop_distance + 0.3, stop_distance + 0.6, max(0.5, stop_distance - 0.3)):
        for k in range(n_angles):
            a = 2 * math.pi * k / n_angles
            x, y = tx + rr * math.cos(a), ty + rr * math.sin(a)
            j, i = grid.to_ij(x, y)
            if not grid.inside(j, i) or grid.occ[j, i] or grid.unknown[j, i]:
                continue
            if grid.clearance(x, y) < min_clear:
                continue
            if keepout is not None and keepout[j, i]:
                continue
            # 視線: 対象の手前(0.4 m)まで自由
            ex, ey = tx - 0.4 * math.cos(a), ty - 0.4 * math.sin(a)
            if not grid.line_free((x, y), (ex, ey)):
                continue
            cands.append((abs(rr - stop_distance), x, y, rr))
    corrected = False
    if not cands:
        # 対象が棚の中・箱の山の中などで視線が通らない/通行不能: 停止距離を広げ、視線の条件を外して、到達できる最も近い点に補正する
        for rr in [stop_distance + 0.3 * k for k in range(0, 8)]:
            for k in range(n_angles):
                a = 2 * math.pi * k / n_angles
                x, y = tx + rr * math.cos(a), ty + rr * math.sin(a)
                j, i = grid.to_ij(x, y)
                if not grid.inside(j, i) or grid.occ[j, i] or grid.unknown[j, i] or grid.clearance(x, y) < min_clear:
                    continue
                if keepout is not None and keepout[j, i]:
                    continue
                cands.append((abs(rr - stop_distance), x, y, rr))
            if len(cands) >= 6:
                break
        corrected = True
    if not cands:
        return None
    cands.sort()
    best = None
    seen = 0
    for _, x, y, rr in cands:
        path = grid.astar(robot_xy, (x, y), radius=min(robot_radius, 0.3), blocked_extra=keepout)
        if path is None:
            continue
        L = grid.path_length(path)
        # 手前(停止距離に近い)を優先しつつ、経路が短いものを選ぶ
        score = L + 3.0 * abs(rr - stop_distance)
        if best is None or score < best[0]:
            best = (score, x, y, L, rr)
        seen += 1
        if seen >= 12:
            break
    if best is None:
        return None
    _, x, y, L, rr = best
    return {"x": x, "y": y, "yaw": math.atan2(ty - y, tx - x), "path_len": L, "stop_distance": rr, "corrected": corrected}


class CoverageExplorer:
    """探索: 地図上の自由領域のうち、カメラで「見た」ことがないセルを減らす視点を順に選ぶ(既知地図の上の探索。未知セルがある SLAM 地図なら、
    新しく自由になったセルが未見として加わるのでそのまま使える)。探索中に目標が見つかれば、呼び出し側が止める。"""

    def __init__(self, grid: Grid, cam: CameraModel, view_range: float = 6.0, spacing: float = 1.5, min_clear: float = 0.6):
        self.grid, self.cam, self.view_range = grid, cam, view_range
        free = ~(grid.occ | grid.unknown)
        self.seen = np.zeros(grid.shape, bool)
        self.free = free
        self.visited: List[Tuple[float, float]] = []
        self.failed: List[Tuple[float, float]] = []
        step = max(1, int(round(spacing / grid.res)))
        self.nodes = []
        for j in range(0, grid.shape[0], step):
            for i in range(0, grid.shape[1], step):
                if free[j, i] and grid.dist[j, i] >= min_clear:
                    self.nodes.append(grid.to_xy(j, i))
        self._vis: Dict[Tuple[float, float], Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

    def _full_view(self, x: float, y: float):
        """(x, y) から 360 度の視線が通る自由セルとその方位(キャッシュ)。"""
        key = (round(x, 2), round(y, 2))
        if key in self._vis:
            return self._vis[key]
        g = self.grid
        nr = int(2 * math.pi * self.view_range / g.res) + 1
        A = np.linspace(-math.pi, math.pi, nr, endpoint=False)
        c, s = np.cos(A), np.sin(A)
        alive = np.ones(nr, bool)
        js, is_, bs = [], [], []
        d = 0.0
        step = g.res * 0.7
        while d < self.view_range and alive.any():
            px, py = x + c * d, y + s * d
            j = np.floor((py - g.origin[1]) / g.res).astype(int)
            i = np.floor((px - g.origin[0]) / g.res).astype(int)
            ok = (j >= 0) & (j < g.shape[0]) & (i >= 0) & (i < g.shape[1])
            jj, ii = np.where(ok, j, 0), np.where(ok, i, 0)
            blocked = ~ok | g.occ[jj, ii] | g.unknown[jj, ii]
            vis = alive & ok & ~blocked
            js.append(jj[vis]); is_.append(ii[vis]); bs.append(A[vis])
            alive &= ~blocked
            d += step
        J, I, B = np.concatenate(js), np.concatenate(is_), np.concatenate(bs)
        flat = J * g.shape[1] + I
        _, u = np.unique(flat, return_index=True)
        out = (J[u], I[u], B[u])
        self._vis[key] = out
        return out

    def view_mask(self, x: float, y: float, yaw: float, hfov: Optional[float] = None) -> np.ndarray:
        """(x, y, yaw) のカメラが見える自由セル(視線が通るもの)。"""
        hf = math.radians(self.cam.hfov_deg) if hfov is None else hfov
        J, I, B = self._full_view(x, y)
        a = (B - yaw + math.pi) % (2 * math.pi) - math.pi
        sel = np.abs(a) <= hf / 2
        m = np.zeros(self.grid.shape, bool)
        m[J[sel], I[sel]] = True
        return m & self.free

    def mark_seen(self, x: float, y: float, yaw: float) -> int:
        m = self.view_mask(x, y, yaw)
        new = int((m & ~self.seen).sum())
        self.seen |= m
        self.visited.append((x, y))
        return new

    @property
    def coverage(self) -> float:
        tot = int(self.free.sum())
        return float(self.seen.sum()) / tot if tot else 1.0

    def next_view(self, robot_xy: Tuple[float, float], n_yaw: int = 8, blocked: Optional[np.ndarray] = None, min_gain_m2: float = 1.0) -> Optional[dict]:
        """次の視点 {x, y, yaw, gain, path_len}。見ていないセルが最も増える(利得 / (距離 + 3))視点。無ければ None。"""
        g = self.grid
        for _ in range(60):
            best = None
            for (x, y) in self.nodes:
                if any(math.hypot(x - fx, y - fy) < 0.8 for fx, fy in self.failed):
                    continue
                d = math.hypot(x - robot_xy[0], y - robot_xy[1])
                J, I, B = self._full_view(x, y)
                unseen = ~self.seen[J, I]
                if not unseen.any():
                    continue
                Bu = B[unseen]
                for k in range(n_yaw):
                    yaw = wrap(2 * math.pi * k / n_yaw)
                    a = (Bu - yaw + math.pi) % (2 * math.pi) - math.pi
                    gain = int((np.abs(a) <= math.radians(self.cam.hfov_deg) / 2).sum()) * g.res ** 2
                    if gain < min_gain_m2:
                        continue
                    score = gain / (d + 3.0)
                    if best is None or score > best[0]:
                        best = (score, x, y, yaw, gain)
            if best is None:
                return None
            _, x, y, yaw, gain = best
            path = g.astar(robot_xy, (x, y), radius=0.3, blocked_extra=blocked)
            if path is None:
                self.failed.append((x, y))
                continue
            return {"x": x, "y": y, "yaw": yaw, "gain": gain, "path_len": g.path_length(path)}
        return None
