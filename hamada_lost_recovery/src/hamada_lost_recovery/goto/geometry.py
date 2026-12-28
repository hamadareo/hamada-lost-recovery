"""カメラ・LiDAR の幾何と占有格子(numpy だけ。Jetson でも動く)。カメラ-LiDAR 外部パラメータは設定値(CameraModel)。"""
from __future__ import annotations

import heapq
import math
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np


def wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


@dataclass
class CameraModel:
    """ピンホールカメラ。ロボット座標: x 前、y 左、z 上。カメラはロボット座標の pos に付き、pitch_deg だけ上向き(正)。
    lidar_pos は LiDAR の取り付け位置(外部パラメータ)。LiDAR とカメラの角度基準は同じ(前方 = 0)と仮定し、yaw_deg で補正できる。"""
    width: int = 640
    height: int = 480
    hfov_deg: float = 90.0
    pos: Tuple[float, float, float] = (0.15, 0.0, 0.9)
    pitch_deg: float = 10.0
    yaw_deg: float = 0.0
    lidar_pos: Tuple[float, float, float] = (0.0, 0.0, 0.6)

    @property
    def f(self) -> float:
        return (self.width / 2.0) / math.tan(math.radians(self.hfov_deg) / 2.0)

    def ray(self, u: float, v: float) -> Tuple[float, float, float]:
        """画素 (u, v) の方向ベクトル(ロボット座標、正規化しない)。"""
        r = (u - self.width / 2.0) / self.f
        d = (v - self.height / 2.0) / self.f
        p = math.radians(self.pitch_deg)
        fw = (math.cos(p), 0.0, math.sin(p))
        up = (-math.sin(p), 0.0, math.cos(p))
        dx = fw[0] - d * up[0]
        dy = -r
        dz = fw[2] - d * up[2]
        c, s = math.cos(math.radians(self.yaw_deg)), math.sin(math.radians(self.yaw_deg))
        return (c * dx - s * dy, s * dx + c * dy, dz)

    def bearing(self, u: float) -> float:
        """画素の列 u → ロボット前方からの水平方位(rad。左が正)。LiDAR の角度と同じ基準(カメラの取り付け位置のずれは無視できる遠方向け)。"""
        x, y, _ = self.ray(u, self.height / 2.0)
        return math.atan2(y, x)

    def ground_range(self, u: float, v: float) -> Optional[Tuple[float, float]]:
        """画素 (u, v) が床の点なら、ロボット中心からの (水平距離, 方位)。水平線より上なら None。"""
        dx, dy, dz = self.ray(u, v)
        if dz >= -1e-6:
            return None
        h = math.hypot(dx, dy)
        rho = self.pos[2] * h / (-dz)
        ux, uy = dx / h, dy / h
        px, py = self.pos[0] + rho * ux, self.pos[1] + rho * uy
        return math.hypot(px, py), math.atan2(py, px)

    def project(self, X: float, Y: float, Z: float) -> Optional[Tuple[float, float]]:
        """ロボット座標の点 → 画素 (u, v)。カメラの後ろなら None。"""
        px, py, pz = X - self.pos[0], Y - self.pos[1], Z - self.pos[2]
        c, s = math.cos(math.radians(self.yaw_deg)), math.sin(math.radians(self.yaw_deg))
        px, py = c * px + s * py, -s * px + c * py
        p = math.radians(self.pitch_deg)
        fw = px * math.cos(p) + pz * math.sin(p)
        up = -px * math.sin(p) + pz * math.cos(p)
        if fw <= 0.05:
            return None
        u = self.width / 2.0 + self.f * (-py) / fw
        v = self.height / 2.0 + self.f * (-up) / fw
        return u, v

    def elevation(self, v: float) -> float:
        _, _, dz = self.ray(self.width / 2.0, v)
        dx, dy, _ = self.ray(self.width / 2.0, v)
        return math.atan2(dz, math.hypot(dx, dy))

    def to_dict(self) -> dict:
        return dict(width=self.width, height=self.height, hfov_deg=self.hfov_deg, pos=list(self.pos), pitch_deg=self.pitch_deg,
                    yaw_deg=self.yaw_deg, lidar_pos=list(self.lidar_pos))


def scan_points(ranges, angle_min: float, angle_inc: float, pose, range_max: float = 30.0) -> np.ndarray:
    """スキャン → 地図座標の点(N, 2)と、元のビーム番号。返り値: (pts, idx)。"""
    r = np.asarray(ranges, float)
    ok = np.isfinite(r) & (r > 0.05) & (r < range_max)
    idx = np.nonzero(ok)[0]
    ang = angle_min + angle_inc * idx + pose[2]
    pts = np.stack([pose[0] + r[idx] * np.cos(ang), pose[1] + r[idx] * np.sin(ang)], axis=1)
    return pts, idx


class Grid:
    """占有格子。occ: True = 占有。unknown: True = 未知(既定は全部既知)。座標 (x, y) は m、origin は左下のセルの左下角。"""

    def __init__(self, occ: np.ndarray, resolution: float, origin: Tuple[float, float], unknown: Optional[np.ndarray] = None):
        self.occ = np.asarray(occ, bool)
        self.res = float(resolution)
        self.origin = (float(origin[0]), float(origin[1]))
        self.unknown = np.zeros_like(self.occ) if unknown is None else np.asarray(unknown, bool)
        self.shape = self.occ.shape
        self._dist = None

    # ---- 入出力: Nav2 の map.yaml + pgm
    @classmethod
    def from_yaml(cls, path: str) -> "Grid":
        import os
        import yaml
        from PIL import Image
        y = yaml.safe_load(open(path))
        img = np.array(Image.open(os.path.join(os.path.dirname(path), y["image"])).convert("L"))
        img = img[::-1]            # 画像の最下行 = 世界の y 最小
        if int(y.get("negate", 0)):
            p = img / 255.0
        else:
            p = (255 - img) / 255.0
        occ_t, free_t = float(y.get("occupied_thresh", 0.65)), float(y.get("free_thresh", 0.196))
        occ = p > occ_t
        unknown = (p <= occ_t) & (p >= free_t)
        return cls(occ, y["resolution"], tuple(y["origin"][:2]), unknown)

    def to_ij(self, x: float, y: float) -> Tuple[int, int]:
        return int(math.floor((y - self.origin[1]) / self.res)), int(math.floor((x - self.origin[0]) / self.res))

    def to_xy(self, j: int, i: int) -> Tuple[float, float]:
        return self.origin[0] + (i + 0.5) * self.res, self.origin[1] + (j + 0.5) * self.res

    def inside(self, j: int, i: int) -> bool:
        return 0 <= j < self.shape[0] and 0 <= i < self.shape[1]

    def is_free(self, x: float, y: float) -> bool:
        j, i = self.to_ij(x, y)
        return self.inside(j, i) and not self.occ[j, i] and not self.unknown[j, i]

    @property
    def dist(self) -> np.ndarray:
        """最も近い占有セルまでの距離(m)。上限 3 m。"""
        if self._dist is None:
            self._dist = distance_to(self.occ | self.unknown, self.res, 3.0)
        return self._dist

    def clearance(self, x: float, y: float) -> float:
        j, i = self.to_ij(x, y)
        return float(self.dist[j, i]) if self.inside(j, i) else 0.0

    def raycast(self, x: float, y: float, ang: float, max_d: float) -> float:
        """最初の占有(または未知・範囲外)までの距離。"""
        step = self.res * 0.5
        c, s = math.cos(ang), math.sin(ang)
        d = 0.0
        while d < max_d:
            j, i = self.to_ij(x + c * d, y + s * d)
            if not self.inside(j, i) or self.occ[j, i] or self.unknown[j, i]:
                return d
            d += step
        return max_d

    def raycast_many(self, x: float, y: float, angles, max_d: float) -> np.ndarray:
        """複数の方向を一度に(numpy)。"""
        A = np.asarray(angles, float)
        c, s = np.cos(A), np.sin(A)
        out = np.full(len(A), max_d)
        alive = np.ones(len(A), bool)
        step = self.res * 0.5
        d = 0.0
        while d < max_d and alive.any():
            j = np.floor((y + s * d - self.origin[1]) / self.res).astype(int)
            i = np.floor((x + c * d - self.origin[0]) / self.res).astype(int)
            ok = (j >= 0) & (j < self.shape[0]) & (i >= 0) & (i < self.shape[1])
            jj, ii = np.where(ok, j, 0), np.where(ok, i, 0)
            blk = ~ok | self.occ[jj, ii] | self.unknown[jj, ii]
            hit = alive & blk
            out[hit] = d
            alive &= ~blk
            d += step
        return out

    def line_free(self, a, b, margin_cells: int = 0) -> bool:
        n = int(max(abs(b[0] - a[0]), abs(b[1] - a[1])) / (self.res * 0.5)) + 1
        for k in range(n + 1):
            t = k / n
            j, i = self.to_ij(a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t)
            if not self.inside(j, i) or self.occ[j, i] or self.unknown[j, i]:
                return False
        return True

    # ---- 経路(A*。8 近傍、占有 + ロボット半径で膨らませる)
    def inflated(self, radius: float) -> np.ndarray:
        return (self.dist < radius) | self.occ | self.unknown

    def astar(self, a, b, radius: float = 0.25, blocked_extra: Optional[np.ndarray] = None, max_nodes: int = 400000):
        """a, b = (x, y)。戻り値: [(x, y), ...](a→b、セル中心)または None。"""
        blk = self.inflated(radius)
        if blocked_extra is not None:
            blk = blk | blocked_extra
        sj, si = self.to_ij(*a)
        gj, gi = self.to_ij(*b)
        if not (self.inside(sj, si) and self.inside(gj, gi)):
            return None
        # 出発点・目標が膨らみの中なら、最も近い自由セルへ寄せる
        sj, si = self._nearest_free(blk, sj, si)
        gj, gi = self._nearest_free(blk, gj, gi)
        if sj is None or gj is None:
            return None
        H = lambda j, i: math.hypot(j - gj, i - gi)
        openq = [(H(sj, si), 0.0, sj, si)]
        g = {(sj, si): 0.0}
        par = {}
        nn = 0
        nb = [(-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0), (-1, -1, 1.4142), (-1, 1, 1.4142), (1, -1, 1.4142), (1, 1, 1.4142)]
        while openq:
            _, gc, j, i = heapq.heappop(openq)
            if (j, i) == (gj, gi):
                path = [(j, i)]
                while (j, i) in par:
                    j, i = par[(j, i)]
                    path.append((j, i))
                return [self.to_xy(*p) for p in reversed(path)]
            if gc > g.get((j, i), 1e18) + 1e-9:
                continue
            nn += 1
            if nn > max_nodes:
                return None
            for dj, di, c in nb:
                nj, ni = j + dj, i + di
                if not (0 <= nj < self.shape[0] and 0 <= ni < self.shape[1]) or blk[nj, ni]:
                    continue
                if dj and di and (blk[j + dj, i] or blk[j, i + di]):
                    continue
                ng = gc + c
                if ng < g.get((nj, ni), 1e18):
                    g[(nj, ni)] = ng
                    par[(nj, ni)] = (j, i)
                    heapq.heappush(openq, (ng + H(nj, ni), ng, nj, ni))
        return None

    def _nearest_free(self, blk, j, i, rmax: int = 12):
        if self.inside(j, i) and not blk[j, i]:
            return j, i
        for r in range(1, rmax):
            best = None
            for dj in range(-r, r + 1):
                for di in range(-r, r + 1):
                    if max(abs(dj), abs(di)) != r:
                        continue
                    nj, ni = j + dj, i + di
                    if self.inside(nj, ni) and not blk[nj, ni]:
                        d = math.hypot(dj, di)
                        if best is None or d < best[0]:
                            best = (d, nj, ni)
            if best:
                return best[1], best[2]
        return None, None

    def path_length(self, path) -> float:
        return sum(math.hypot(path[k + 1][0] - path[k][0], path[k + 1][1] - path[k][1]) for k in range(len(path) - 1)) if path else float("inf")


def distance_to(mask: np.ndarray, res: float, cap: float) -> np.ndarray:
    """mask が True のセルまでの距離(m、上限 cap)。2 パスのチャンファー近似(外部ライブラリなし)。"""
    big = cap / res + 2
    d = np.where(mask, 0.0, big).astype(np.float32)
    ny, nx = d.shape
    s2 = 1.4142
    for j in range(ny):
        row = d[j]
        if j > 0:
            prev = d[j - 1]
            row[:] = np.minimum(row, prev + 1.0)
            row[1:] = np.minimum(row[1:], prev[:-1] + s2)
            row[:-1] = np.minimum(row[:-1], prev[1:] + s2)
        for i in range(1, nx):
            if row[i - 1] + 1.0 < row[i]:
                row[i] = row[i - 1] + 1.0
    for j in range(ny - 1, -1, -1):
        row = d[j]
        if j < ny - 1:
            nxt = d[j + 1]
            row[:] = np.minimum(row, nxt + 1.0)
            row[1:] = np.minimum(row[1:], nxt[:-1] + s2)
            row[:-1] = np.minimum(row[:-1], nxt[1:] + s2)
        for i in range(nx - 2, -1, -1):
            if row[i + 1] + 1.0 < row[i]:
                row[i] = row[i + 1] + 1.0
    return np.minimum(d * res, cap)
