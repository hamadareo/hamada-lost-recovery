# 由来: vlm_gloc/localization/init_particles.py (sha256 88bf771c5d8801dac5b8c5f1663a573ec050b61ceda43b08092b129b8161217b) のコピー。本文は無改変。
# 凍結ハッシュ対象の原本は改変していない。この複製は tests/test_parity.py で原本と同じ出力になることを確かめる。
"""誘拐後の初期粒子。入力は候補位置(リトリーバル+VLMの出力)だけ。正解位置は受け取らず、読まない。"""
import numpy as np


def particles_from_candidates(candidates, n, pos_sigma, yaw_sigma, seed):
    """candidates: [(x, y, yaw), ...] を中心に n 個の粒子 (x, y, yaw) を撒く。"""
    if not candidates:
        raise ValueError("候補がありません")
    rng = np.random.default_rng(seed)
    c = np.asarray(candidates, dtype=float)
    pick = c[rng.integers(0, len(c), size=n)]
    pick[:, :2] += rng.normal(0.0, pos_sigma, size=(n, 2))
    pick[:, 2] += rng.normal(0.0, yaw_sigma, size=n)
    return pick
