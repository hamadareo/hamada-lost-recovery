# 由来: vlm_gloc/trigger/uncertainty.py (sha256 cb3bec2b8a6c24d70775b3cf78391a3f6fd34bac4fdf9e67168cffa79bc43654) のコピー。compute_uncertainty と、それが使う関数だけ(far_particles などの診断用は除く)。
# 凍結ハッシュ対象の原本は改変していない。この複製は tests/test_parity.py で原本と同じ出力になることを確かめる。
"""粒子群から「どれだけ迷っているか」の指標を計算する。純 numpy。位置の正解は受け取らない。"""
import numpy as np


def _norm_weights(weights, n):
    w = np.ones(n) if weights is None else np.asarray(weights, dtype=float).copy()
    if w.shape != (n,) or np.any(w < 0) or not np.isfinite(w).all():
        raise ValueError("重みは粒子数と同じ長さの非負の有限値")
    s = w.sum()
    if s <= 0:
        return np.full(n, 1.0 / n)
    return w / s


def position_spread(particles, weights=None):
    """重み付き共分散の固有値から (major_std, minor_std) [m] を返す。"""
    p = np.asarray(particles, dtype=float)
    w = _norm_weights(weights, len(p))
    mu = w @ p[:, :2]
    d = p[:, :2] - mu
    cov = (d * w[:, None]).T @ d
    ev = np.clip(np.linalg.eigvalsh(cov), 0.0, None)
    return float(np.sqrt(ev[1])), float(np.sqrt(ev[0]))


def effective_sample_size(weights):
    w = _norm_weights(weights, len(weights))
    return float(1.0 / np.sum(w ** 2))


def circular_variance(yaws, weights=None):
    """向きの円分散 1-R (0=そろっている, 1=ばらばら)。"""
    y = np.asarray(yaws, dtype=float)
    w = _norm_weights(weights, len(y))
    r = np.hypot(w @ np.cos(y), w @ np.sin(y))
    return float(1.0 - min(r, 1.0))


def compute_uncertainty(particles, weights=None, scan_score=None):
    """指標の辞書。scan_score は 0..1(大きいほど良い)のスキャン一致度。無ければ None。"""
    p = np.asarray(particles, dtype=float)
    if p.ndim != 2 or p.shape[1] < 3 or len(p) == 0:
        raise ValueError("particles は (N, 3) 以上")
    major, minor = position_spread(p, weights)
    w = _norm_weights(weights, len(p))
    return {
        "spread_major": major,
        "spread_minor": minor,
        "ess_ratio": effective_sample_size(w) / len(p),
        "yaw_circ_var": circular_variance(p[:, 2], w),
        "scan_score": None if scan_score is None else float(scan_score),
    }


