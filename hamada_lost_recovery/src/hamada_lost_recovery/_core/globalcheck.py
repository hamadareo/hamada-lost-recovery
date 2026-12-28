# 由来: vlm_gloc/explore/demo/vlm_globalcheck.py (sha256 70abaa803a10a1ce9d9359b5879b49f23ed001366c426671f2e91e8765afea39) のコピー。import 行だけ相対 import に変更。
# 凍結ハッシュ対象の原本は改変していない。この複製は tests/test_parity.py で原本と同じ出力になることを確かめる。
"""全域の整合チェック(誤った場所への収束の検出)。experiments/evaluation/cond3x_core.py の GlobalChecker と同じ計算(計画 8.3。凍結: outputs/cond3x/frozen_A.yaml、gap 0.06・n 1)を、
デモ(実 LiDAR 3600 本・Nav2 の占有格子)の入力に合わせて移したもの。純 numpy。入力はスキャン・推定姿勢・地図だけ(正解位置は読まない)。
  gap = (推定から離れた(2 m または 0.6 rad より遠い)最良の候補の尤度) − (推定の尤度)。
  手順: 地図の自由空間の 2 m 格子 × 24 向きに、幅の広い尤度場(σ 1.0 m)で 1 スキャン(30 本)を当てる → 上位の山(最大 10、互いに 2.5 m・0.8 rad 以上離れる)を
        細かい尤度場(σ 0.2 m、60 本)で局所探索(±0.8 m・±0.2 rad)で精密化 → 推定の尤度と比べる。
しきい値などの数値は変えていない(cond3x_core.GlobalChecker と同じ。ビームの間引きだけ、シミュレーションの 180 本に対し実機の本数から等間隔に取る)。
"""
import math

import numpy as np

from .map_score import likelihood_field


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


class GlobalChecker:
    def __init__(self, occ, res, org, step=2.0, n_yaw=24):
        """occ: 占有 bool(行 0 = 上。localization.map_score.load_map と同じ)、res、org(左下の x, y)。"""
        self.occ, self.res, self.org = occ, res, org
        self.H, self.W = occ.shape
        self.field = likelihood_field(occ, res)                           # 細かい(σ 0.2 m)
        self.coarse = likelihood_field(occ, res, sigma=1.0, max_dist=4.0)   # 粗い(σ 1.0 m)
        xs = np.arange(org[0], org[0] + self.W * res, step)
        ys = np.arange(org[1], org[1] + self.H * res, step)
        X, Y = np.meshgrid(xs, ys)
        X, Y = X.ravel(), Y.ravel()
        r, c, ins = self.cell(X, Y)
        ok = ins & ~occ[np.clip(r, 0, self.H - 1), np.clip(c, 0, self.W - 1)] & (self.field[np.clip(r, 0, self.H - 1), np.clip(c, 0, self.W - 1)] < 0.5)
        yaws = np.linspace(-np.pi, np.pi, n_yaw, endpoint=False)
        self.grid = np.array([(x, y, a) for x, y in zip(X[ok], Y[ok]) for a in yaws])
        self.kappa = 30.0

    def cell(self, x, y):
        c = np.floor((np.asarray(x) - self.org[0]) / self.res).astype(int)
        r = self.H - 1 - np.floor((np.asarray(y) - self.org[1]) / self.res).astype(int)
        return r, c, (c >= 0) & (c < self.W) & (r >= 0) & (r < self.H)

    def _score(self, field, poses, ranges, ang, nb):
        n = len(ranges)
        idx = np.arange(0, n, max(1, n // nb))[:nb]
        r = ranges[idx]
        ok = np.isfinite(r) & (r > 0.05) & (r < 24.5)
        if not ok.any():
            return np.zeros(len(poses))
        bm = ang[idx][ok]
        a = poses[:, 2:3] + bm[None]
        px = poses[:, 0:1] + r[ok][None] * np.cos(a)
        py = poses[:, 1:2] + r[ok][None] * np.sin(a)
        rr, cc, ins = self.cell(px, py)
        v = field[np.clip(rr, 0, self.H - 1), np.clip(cc, 0, self.W - 1)]
        return np.where(ins, v, 0.0).mean(1)

    def check(self, ranges, angle_min, angle_inc, est):
        ranges = np.asarray(ranges, dtype=float)
        ang = angle_min + angle_inc * np.arange(len(ranges))
        sc = self._score(self.coarse, self.grid, ranges, ang, 30)
        order = np.argsort(-sc)[:150]
        peaks = []
        for i in order:
            g = self.grid[i]
            if all(math.hypot(g[0] - q[0], g[1] - q[1]) > 2.5 or abs(float(wrap(g[2] - q[2]))) > 0.8 for q in peaks):
                peaks.append(g)
            if len(peaks) >= 10:
                break
        peaks = np.array(peaks)
        offs = np.array([(dx, dy, da) for dx in (-0.8, -0.4, 0, 0.4, 0.8) for dy in (-0.8, -0.4, 0, 0.4, 0.8) for da in (-0.2, -0.1, 0, 0.1, 0.2)])
        cand = (peaks[:, None, :] + offs[None]).reshape(-1, 3)
        fs = self._score(self.field, cand, ranges, ang, 60).reshape(len(peaks), -1).max(1)
        s_est = float(self._score(self.field, np.asarray(est, float)[None], ranges, ang, 60)[0])
        far = [f for p_, f in zip(peaks, fs) if math.hypot(p_[0] - est[0], p_[1] - est[1]) > 2.0 or abs(float(wrap(p_[2] - est[2]))) > 0.6]
        s_alt = max(far) if far else 0.0
        return {"s_est": s_est, "s_alt": float(s_alt), "gap": float(s_alt - s_est)}
