"""LiDAR 全域候補の併用(lidar_fusion、2026-12-17。docs/notes/hlr_fix_plan_20261217.md)の試験。合成データだけ。"""
import math

import pytest

from conftest import DB_POSES, TRUE_POSE, place_image, raycast
from hamada_lost_recovery import HamadaLostRecovery
from hamada_lost_recovery.retrieval import ColorEmbedder
from hamada_lost_recovery.vlm import MockBackend

WRONG_IMG_POSE = (7.5, 5.0, math.pi)       # 画像は遠い別の場所の見た目(画像検索も VLM も外れる世界)
LOST_PRIOR = (7.5, 1.0, 0.0)


def mk(map_ctx, db_dir, **kw):
    return HamadaLostRecovery.from_pretrained("hamada-lost-recovery-4b", map=map_ctx, db=str(db_dir), embedder=ColorEmbedder(), vlm_backend=MockBackend(), **kw)


def err(p, g=TRUE_POSE):
    return math.hypot(p[0] - g[0], p[1] - g[1])


def test_off_reproduces_old_behaviour_and_image_fails(map_ctx, db_dir, occ):
    m = mk(map_ctx, db_dir, lidar_fusion="off")
    r = m.localize(image=place_image(WRONG_IMG_POSE), scan=raycast(occ, TRUE_POSE), prior_pose=LOST_PRIOR)
    assert r.vlm_called and r.fusion is None and all(c.source in ("vlm", "retrieval") for c in r.candidates)
    assert err(r.pose) > 2.0          # 画像が外れると、従来の proposed は外れた姿勢を返す(今回の欠陥の再現)


@pytest.mark.parametrize("method", ["f1", "f2"])
def test_fusion_falls_back_to_lidar_global(map_ctx, db_dir, occ, method):
    m = mk(map_ctx, db_dir, lidar_fusion=method)
    r = m.localize(image=place_image(WRONG_IMG_POSE), scan=raycast(occ, TRUE_POSE), prior_pose=LOST_PRIOR)
    assert r.fusion["method"] == method and r.fusion["n_lidar_global"] == 5
    assert r.route == "lidar_global" and r.candidates[0].source == "lidar_global"
    assert err(r.pose) < 0.5 and r.confidence_kind == "scan_likelihood"
    ss = [c.scan_score for c in r.candidates]
    assert ss == sorted(ss, reverse=True) and [c.rank for c in r.candidates] == list(range(1, len(ss) + 1))
    assert r.timings_ms["fusion_ms"] > 0 and m.backend.calls == 1


def test_fusion_keeps_good_image_candidate(map_ctx, db_dir, occ):
    m = mk(map_ctx, db_dir)               # 既定 auto = proposed で multi(先頭の姿勢は f2 と同じ。2026-12-18)
    r = m.localize(image=place_image(TRUE_POSE), scan=raycast(occ, TRUE_POSE), prior_pose=LOST_PRIOR)
    assert r.fusion["method"] == "multi" and err(r.pose) < 0.5 and r.seed_plan


def test_default_only_proposed_and_other_modes_unchanged(map_ctx, db_dir, occ):
    m = mk(map_ctx, db_dir)
    r = m.localize(image=place_image(WRONG_IMG_POSE), scan=raycast(occ, TRUE_POSE), mode="always_vlm")
    assert r.fusion is None and all(c.source != "lidar_global" for c in r.candidates)
    r2 = m.localize(image=place_image(WRONG_IMG_POSE), scan=raycast(occ, TRUE_POSE), mode="always_vlm", lidar_fusion="f1")
    assert r2.fusion is not None and err(r2.pose) < 0.5          # 呼び出しごとの指定


def test_no_scan_no_fusion_and_not_lost_no_vlm(map_ctx, db_dir, occ):
    m = mk(map_ctx, db_dir)
    r = m.localize(image=place_image(TRUE_POSE), prior_pose=None)
    assert r.fusion is None and r.route in ("vlm", "retrieval_fallback")
    r2 = m.localize(image=place_image(TRUE_POSE), scan=raycast(occ, TRUE_POSE), prior_pose=TRUE_POSE)
    assert r2.route == "lidar_only" and not r2.vlm_called and r2.fusion is None


def test_refine_moves_to_local_peak(map_ctx, occ):
    sc = raycast(occ, TRUE_POSE)
    p, s = map_ctx.refine((TRUE_POSE[0] + 0.4, TRUE_POSE[1] - 0.4, TRUE_POSE[2] + 0.1), sc)
    assert err(p) < 0.25 and s >= map_ctx.score((TRUE_POSE[0] + 0.4, TRUE_POSE[1] - 0.4, TRUE_POSE[2] + 0.1), sc)


def test_invalid_fusion_value(map_ctx, db_dir):
    with pytest.raises(ValueError):
        mk(map_ctx, db_dir, lidar_fusion="x")
