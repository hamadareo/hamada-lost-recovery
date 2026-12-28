"""入出力の型。姿勢は (x [m], y [m], yaw [rad]) の地図座標系(ROS の map フレーム)。"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

Pose = Tuple[float, float, float]


def wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


@dataclass
class Scan:
    """LiDAR の 1 周分。ROS の sensor_msgs/LaserScan と同じ意味(反時計回りが正、ranges は m)。"""
    ranges: np.ndarray
    angle_min: float
    angle_increment: float
    range_max: float = 30.0

    def __post_init__(self):
        self.ranges = np.asarray(self.ranges, dtype=float)

    @classmethod
    def from_any(cls, s) -> "Scan":
        """Scan / dict({ranges, angle_min, angle_increment[, range_max]}) / LaserScan 風のオブジェクト / [[角度deg, 距離mm], ...]。"""
        if isinstance(s, Scan):
            return s
        if isinstance(s, dict):
            if "polar" in s:
                return cls.from_polar_deg_mm(s["polar"])
            return cls(s["ranges"], float(s["angle_min"]), float(s["angle_increment"]), float(s.get("range_max", 30.0)))
        if hasattr(s, "ranges") and hasattr(s, "angle_min"):
            return cls(np.asarray(s.ranges, dtype=float), float(s.angle_min), float(s.angle_increment),
                       float(getattr(s, "range_max", 30.0) or 30.0))
        if isinstance(s, (list, tuple, np.ndarray)) and len(s) and np.asarray(s[0]).shape == (2,):
            return cls.from_polar_deg_mm(s)
        raise TypeError(f"scan の形式が分かりません: {type(s)}")

    @classmethod
    def from_polar_deg_mm(cls, pairs: Sequence, n_beams: int = 720, clockwise: bool = True) -> "Scan":
        """[[角度 deg, 距離 mm], ...](RPLIDAR の生出力の並び。Jetson の stream_client が送る形)を等間隔のスキャンにする。
        RPLIDAR の角度は時計回りが正なので、既定(clockwise=True)で反時計回りに直す。同じ方向に複数点が落ちるときは最短を採る。
        注意: 実機の取り付け向き(前方が 0 度か)は機体ごとに違う。実機での向き合わせは未確認。"""
        a = np.asarray(pairs, dtype=float).reshape(-1, 2)
        th = np.deg2rad(a[:, 0]) * (-1.0 if clockwise else 1.0)
        th = (th + np.pi) % (2 * np.pi) - np.pi
        d = a[:, 1] / 1000.0
        inc = 2 * np.pi / n_beams
        idx = np.floor((th + np.pi) / inc).astype(int) % n_beams
        r = np.full(n_beams, np.inf)
        for i, v in zip(idx, d):
            if v > 0 and v < r[i]:
                r[i] = v
        return cls(r, -np.pi, inc, 30.0)

    def to_dict(self) -> dict:
        return {"ranges": [None if not np.isfinite(v) else round(float(v), 4) for v in self.ranges],
                "angle_min": self.angle_min, "angle_increment": self.angle_increment, "range_max": self.range_max}


@dataclass
class Candidate:
    x: float
    y: float
    yaw: float
    source: str                      # vlm / retrieval / prior / lidar_global
    rank: int = 0
    score: Optional[float] = None    # 由来ごとの値(retrieval: 画像の類似度、lidar_global: スキャン一致度)
    scan_score: Optional[float] = None   # LiDAR スキャンと地図の一致度(0..1)。地図とスキャンがあるときだけ。参考値(並べ替えには使わない)
    meta: Dict[str, Any] = field(default_factory=dict)

    @property
    def pose(self) -> Pose:
        return (self.x, self.y, self.yaw)

    def to_dict(self) -> dict:
        d = {"rank": self.rank, "x": round(self.x, 4), "y": round(self.y, 4), "yaw": round(self.yaw, 5),
             "yaw_deg": round(math.degrees(self.yaw), 2), "source": self.source}
        if self.score is not None:
            d["score"] = round(float(self.score), 4)
        if self.scan_score is not None:
            d["scan_score"] = round(float(self.scan_score), 4)
        if self.meta:
            d["meta"] = self.meta
        return d


def initialpose_dict(pose: Pose, cov_xy: float = 0.25, cov_yaw: float = 0.1, frame_id: str = "map") -> dict:
    """geometry_msgs/PoseWithCovarianceStamped と同じ形の dict(/initialpose にそのまま詰め替えられる)。
    既定の共分散は、凍結済みデモと同じ(位置の分散 0.25 = σ 0.5 m、向き 0.1 = 約 18 度)。"""
    c = [0.0] * 36
    c[0] = c[7] = cov_xy
    c[35] = cov_yaw
    return {"header": {"frame_id": frame_id},
            "pose": {"pose": {"position": {"x": float(pose[0]), "y": float(pose[1]), "z": 0.0},
                              "orientation": {"x": 0.0, "y": 0.0, "z": math.sin(pose[2] / 2), "w": math.cos(pose[2] / 2)}},
                     "covariance": c}}


@dataclass
class LocalizeResult:
    mode: str
    route: str                       # lidar_only / lidar_global / vlm / retrieval_fallback / retrieval_only / none
    vlm_called: bool
    candidates: List[Candidate]
    confidence: Optional[float]
    confidence_kind: str             # scan_likelihood / retrieval_similarity / none。較正した確率ではない
    reason: str
    timings_ms: Dict[str, float]
    model: str = ""
    fallback: bool = False           # True = VLM が使えず、別の経路で答えた
    error: str = ""
    assessment: Optional[dict] = None
    vlm: Optional[dict] = None       # choice / raw / tokens(VLM を呼んだとき)
    seed_plan: Optional[List[dict]] = None   # lidar_fusion="multi" のとき: 複数の種(姿勢・由来・重み。重みの合計 1。2026-12-18)
    fusion: Optional[dict] = None    # lidar_fusion を使ったとき: 方式・足した候補数・選んだ由来(2026-12-17)

    @property
    def pose(self) -> Optional[Pose]:
        return self.candidates[0].pose if self.candidates else None

    def initialpose(self, cov_xy: float = 0.25, cov_yaw: float = 0.1, frame_id: str = "map") -> Optional[dict]:
        return None if self.pose is None else initialpose_dict(self.pose, cov_xy, cov_yaw, frame_id)

    def particle_seeds(self, n: int = 200, pos_sigma: float = 0.5, yaw_sigma: float = 0.3, seed: int = 0, top_k: Optional[int] = None) -> np.ndarray:
        """上位候補を中心にした粒子 (n, 3)。AMCL の初期粒子にする。localization.init_particles と同じ撒き方(候補を等確率で選び、ガウス雑音)。"""
        from ._core.init_particles import particles_from_candidates
        if self.seed_plan and not top_k:
            # 複数の種(multi): 重みに従って粒子数を配分し、それぞれの種の周りに撒く(後続の観測で収束させる前提)。
            rng = np.random.default_rng(seed)
            w = np.array([s["weight"] for s in self.seed_plan], float)
            cnt = np.floor(w / w.sum() * n).astype(int)
            cnt[0] += n - cnt.sum()
            pick = np.repeat(np.array([[s["x"], s["y"], s["yaw"]] for s in self.seed_plan], float), cnt, axis=0)
            pick[:, :2] += rng.normal(0.0, pos_sigma, size=(n, 2))
            pick[:, 2] += rng.normal(0.0, yaw_sigma, size=n)
            return pick
        cs = self.candidates[:top_k] if top_k else self.candidates
        return particles_from_candidates([c.pose for c in cs], n, pos_sigma, yaw_sigma, seed)

    def to_dict(self, seeds: int = 0) -> dict:
        d = {"model": self.model, "mode": self.mode, "route": self.route, "vlm_called": self.vlm_called, "fallback": self.fallback,
             "pose": None if self.pose is None else {"x": self.pose[0], "y": self.pose[1], "yaw": self.pose[2]},
             "candidates": [c.to_dict() for c in self.candidates], "confidence": self.confidence,
             "confidence_kind": self.confidence_kind, "reason": self.reason, "timings_ms": self.timings_ms,
             "initialpose": self.initialpose(), "assessment": self.assessment, "vlm": self.vlm, "error": self.error}
        if self.fusion is not None:
            d["fusion"] = self.fusion
        if self.seed_plan is not None:
            d["seed_plan"] = self.seed_plan
        if seeds:
            d["particle_seeds"] = np.round(self.particle_seeds(seeds), 4).tolist()
        return d
