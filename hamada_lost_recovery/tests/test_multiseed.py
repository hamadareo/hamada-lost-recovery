"""複数の種(lidar_fusion="multi"、2026-12-18。docs/notes/hlr_multiseed_plan_20261218.md)の試験。合成データだけ。"""
import math

import numpy as np
import pytest

from conftest import TRUE_POSE, place_image, raycast
from hamada_lost_recovery import HamadaLostRecovery
from hamada_lost_recovery.model import SEED_PLANS
from hamada_lost_recovery.retrieval import ColorEmbedder
from hamada_lost_recovery.vlm import MockBackend
from test_fusion import LOST_PRIOR, WRONG_IMG_POSE, err


def mk(map_ctx, db_dir, **kw):
    return HamadaLostRecovery.from_pretrained("hamada-lost-recovery-4b", map=map_ctx, db=str(db_dir), embedder=ColorEmbedder(), vlm_backend=MockBackend(), **kw)


@pytest.mark.parametrize("plan", sorted(SEED_PLANS))
def test_multi_top_equals_f2_and_weights_sum_to_one(map_ctx, db_dir, occ, plan):
    mm = mk(map_ctx, db_dir, lidar_fusion="multi", seed_plan=plan)
    mf = mk(map_ctx, db_dir, lidar_fusion="f2")
    for img in (WRONG_IMG_POSE, TRUE_POSE):
        a = mm.localize(image=place_image(img), scan=raycast(occ, TRUE_POSE), prior_pose=LOST_PRIOR)
        b = mf.localize(image=place_image(img), scan=raycast(occ, TRUE_POSE), prior_pose=LOST_PRIOR)
        assert a.pose == b.pose and [c.source for c in a.candidates] == [c.source for c in b.candidates]
        assert a.seed_plan and abs(sum(s["weight"] for s in a.seed_plan) - 1.0) < 1e-5
        assert {s["role"] for s in a.seed_plan} <= {"img", "g1", "g2"} and b.seed_plan is None
        assert a.to_dict()["seed_plan"] == a.seed_plan


def test_multi_keeps_lidar_and_image_seeds(map_ctx, db_dir, occ):
    m = mk(map_ctx, db_dir, lidar_fusion="multi", seed_plan="M1")
    r = m.localize(image=place_image(WRONG_IMG_POSE), scan=raycast(occ, TRUE_POSE), prior_pose=LOST_PRIOR)
    roles = [s["role"] for s in r.seed_plan]
    assert roles == ["img", "g1"] and r.seed_plan[0]["source"] in ("vlm", "retrieval") and r.seed_plan[1]["source"] == "lidar_global"
    assert err((r.seed_plan[1]["x"], r.seed_plan[1]["y"])) < 0.5          # LiDAR 側の種は真の姿勢
    p = r.particle_seeds(200)
    assert p.shape == (200, 3)
    near = np.hypot(p[:, 0] - r.seed_plan[0]["x"], p[:, 1] - r.seed_plan[0]["y"]) < 1.5
    assert 60 < near.sum() < 140           # 重み 0.5 ずつ(M1)
    assert r.particle_seeds(50, top_k=1).shape == (50, 3)     # top_k 指定は従来どおり


def test_off_f1_f2_have_no_seed_plan_and_invalid_plan(map_ctx, db_dir, occ):
    for fu in ("off", "f1", "f2"):
        r = mk(map_ctx, db_dir, lidar_fusion=fu).localize(image=place_image(TRUE_POSE), scan=raycast(occ, TRUE_POSE), prior_pose=LOST_PRIOR)
        assert r.seed_plan is None and "seed_plan" not in r.to_dict()
    with pytest.raises(ValueError):
        mk(map_ctx, db_dir, seed_plan="M9")
