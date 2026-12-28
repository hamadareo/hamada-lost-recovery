"""LiDAR 側(地図との一致度・全域の整合チェック・全域スキャン照合)。計算は _core の複製(凍結済みの実装)をそのまま使う。"""
from __future__ import annotations

import math
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

from ._core.globalcheck import GlobalChecker, wrap
from ._core.map_score import load_map, score_pose
from .types import Pose, Scan


class MapContext:
    """Nav2 の地図(map.yaml + pgm)1 枚ぶんの、採点用の場(尤度場)とチェッカー。作るのに数秒かかる(地図の大きさによる)。"""

    def __init__(self, map_yaml):
        if isinstance(map_yaml, dict):
            occ, res, org = np.asarray(map_yaml["occ"], bool), float(map_yaml["resolution"]), tuple(map_yaml["origin"][:2])
        else:
            occ, res, org = load_map(str(map_yaml))
        self.occ, self.res, self.org = occ, res, org
        self.gc = GlobalChecker(occ, res, org)
        self.field = self.gc.field          # σ 0.2 m の細かい尤度場(Monitor が使う likelihood_field(occ, res) と同じ)

    def score(self, pose: Pose, scan: Scan) -> float:
        """スキャンの端点を地図に当てた平均尤度 0..1(AMCL 監視の scan_score と同じ計算)。"""
        return float(score_pose(self.field, self.res, self.org, pose, scan.ranges, scan.angle_min, scan.angle_increment, scan.range_max))

    def check(self, pose: Pose, scan: Scan) -> dict:
        """全域の整合チェック(凍結 frozen_A): gap = 推定から離れた最良候補の尤度 − 推定の尤度。"""
        return self.gc.check(scan.ranges, scan.angle_min, scan.angle_increment, pose)

    def global_search(self, scan: Scan, k: int = 5) -> List[Tuple[Pose, float]]:
        """姿勢の事前情報なしで、スキャンだけから地図上の姿勢の上位 k 件を探す(粗い尤度場で全格子 → 上位の山を細かい場で精密化)。
        凍結チェッカーの候補生成と同じ手順(GlobalChecker.check の前半)。戻り値は [(姿勢, 細かい場での尤度)] を尤度の降順。"""
        gc = self.gc
        ranges = np.asarray(scan.ranges, dtype=float)
        ang = scan.angle_min + scan.angle_increment * np.arange(len(ranges))
        sc = gc._score(gc.coarse, gc.grid, ranges, ang, 30)
        order = np.argsort(-sc)[:max(150, 15 * k)]
        peaks = []
        for i in order:
            g = gc.grid[i]
            if all(math.hypot(g[0] - q[0], g[1] - q[1]) > 2.5 or abs(float(wrap(g[2] - q[2]))) > 0.8 for q in peaks):
                peaks.append(g)
            if len(peaks) >= max(10, k):
                break
        if not peaks:
            return []
        peaks = np.array(peaks)
        offs = np.array([(dx, dy, da) for dx in (-0.8, -0.4, 0, 0.4, 0.8) for dy in (-0.8, -0.4, 0, 0.4, 0.8) for da in (-0.2, -0.1, 0, 0.1, 0.2)])
        cand = (peaks[:, None, :] + offs[None]).reshape(-1, 3)
        fine = gc._score(gc.field, cand, ranges, ang, 60).reshape(len(peaks), -1)
        best = fine.argmax(1)
        res = []
        for pi in range(len(peaks)):
            p = cand.reshape(len(peaks), -1, 3)[pi, best[pi]]
            res.append(((float(p[0]), float(p[1]), float(wrap(p[2]))), float(fine[pi, best[pi]])))
        res.sort(key=lambda r: -r[1])
        return res[:k]

    def refine(self, pose: Pose, scan: Scan) -> Tuple[Pose, float]:
        """姿勢 1 つを、全域照合の山の精密化と同じ局所探索(±0.8 m・±0.2 rad の 5×5×5 = 125 点、細かい尤度場、60 本)で精密化する。
        戻り値 (精密化後の姿勢, 細かい場での尤度)。F2 方式(画像・VLM の候補を全域候補と同じ土俵で比べる)用。"""
        gc = self.gc
        ranges = np.asarray(scan.ranges, dtype=float)
        ang = scan.angle_min + scan.angle_increment * np.arange(len(ranges))
        offs = np.array([(dx, dy, da) for dx in (-0.8, -0.4, 0, 0.4, 0.8) for dy in (-0.8, -0.4, 0, 0.4, 0.8) for da in (-0.2, -0.1, 0, 0.1, 0.2)])
        cand = np.asarray(pose, float)[None] + offs
        fine = gc._score(gc.field, cand, ranges, ang, 60)
        i = int(fine.argmax())
        return (float(cand[i, 0]), float(cand[i, 1]), float(wrap(cand[i, 2]))), float(fine[i])
