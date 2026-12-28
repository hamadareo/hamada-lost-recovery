"""LiDAR 距離プロファイル照合(候補生成のオプション)の試験。合成の部屋だけを使う(実データ・test / unseen は使わない)。"""
import json
import math

import numpy as np
import pytest

from conftest import DB_POSES, TRUE_POSE, place_image, raycast
from hamada_lost_recovery import HamadaLostRecovery
from hamada_lost_recovery.lidar_place import LidarPlaceDB, beams_from_scan, profile, profile_dist
from hamada_lost_recovery.retrieval import ColorEmbedder
from hamada_lost_recovery.vlm import MockBackend

POSES = [(x, y, 0.0) for x in (1.0, 2.5, 4.0, 5.5, 7.5) for y in (1.0, 3.0, 5.0)]


@pytest.fixture(scope="module")
def beams_db(occ):
    beams = np.stack([beams_from_scan(raycast(occ, p, n=720)) for p in POSES])
    return beams, LidarPlaceDB.from_scans(beams, POSES)


def test_beams_from_scan_convention(occ):
    sc = raycast(occ, (2.5, 3.0, 0.0), n=720)
    b = beams_from_scan(sc)
    assert b.shape == (3600,) and (b > 0).all() and b.max() <= 30.0
    sc2 = raycast(occ, (2.5, 3.0, 0.0), n=720)
    sc2.ranges[:] = np.inf
    assert (beams_from_scan(sc2) == 0).all()          # 無効は 0


def test_profile_is_rotation_covariant(occ):
    a = profile(beams_from_scan(raycast(occ, (2.5, 3.0, 0.0), n=720)))
    b = profile(beams_from_scan(raycast(occ, (2.5, 3.0, math.radians(30), ), n=720)))
    d, s = profile_dist(b, a[None])
    assert d[0] < 0.08 and int(s[0]) in (10, 110)       # 30 度 = 3 度 x 10 ビン(符号は規約)


def test_search_finds_place_regardless_of_yaw(occ, beams_db):
    _, db = beams_db
    for yaw in (0.0, 1.0, -2.0, 3.0):
        c = db.search(beams_from_scan(raycast(occ, (4.0, 3.0, yaw), n=720)), k=5)
        assert math.hypot(c[0]["x"] - 4.0, c[0]["y"] - 3.0) < 0.2
        err = abs((c[0]["yaw"] - yaw + math.pi) % (2 * math.pi) - math.pi)
        assert err < math.radians(8)                    # プロファイルの 3 度刻み + 離散化


@pytest.mark.parametrize("refine", ["none", "rerank_keep", "pose", "rerank"])
def test_refine_modes_run_and_keep_order_contract(occ, beams_db, refine):
    _, db = beams_db
    c = db.search(beams_from_scan(raycast(occ, (4.0, 3.0, 0.5), n=720)), k=5, refine=refine)
    assert 1 <= len(c) <= 5
    assert all({"x", "y", "yaw", "score", "frame", "support"} <= set(x) for x in c)
    assert math.hypot(c[0]["x"] - 4.0, c[0]["y"] - 3.0) < 1.0


def test_merge_dist_dedups_positions(occ, beams_db):
    _, db = beams_db
    c = db.search(beams_from_scan(raycast(occ, (4.0, 3.0, 0.0), n=720)), k=5, merge_dist=1.0)
    for i in range(len(c)):
        for j in range(i):
            assert math.hypot(c[i]["x"] - c[j]["x"], c[i]["y"] - c[j]["y"]) > 1.0


def test_save_load_roundtrip_and_rejects_test_split(tmp_path, beams_db):
    beams, db = beams_db
    db.save(tmp_path, beams, {"split": "synthetic"})
    db2 = LidarPlaceDB.load(tmp_path)
    assert np.allclose(db2.poses, db.poses) and np.allclose(db2.prof, db.prof)
    meta = json.loads((tmp_path / "lidar_db_meta.json").read_text())
    meta["split"] = "unseen"
    (tmp_path / "lidar_db_meta.json").write_text(json.dumps(meta))
    with pytest.raises(ValueError):
        LidarPlaceDB.load(tmp_path)


def test_default_candidates_still_from_images(map_ctx, db_dir):
    m = HamadaLostRecovery.from_pretrained("hamada-lost-recovery-4b", map=map_ctx, db=str(db_dir), embedder=ColorEmbedder(), vlm_backend=MockBackend())
    assert m.lidar_db is None                       # 既定は変わらない(v0.3.0 の挙動)


def test_model_option_uses_lidar_candidates(occ, map_ctx, db_dir, beams_db):
    _, db = beams_db
    m = HamadaLostRecovery.from_pretrained("hamada-lost-recovery-4b", map=map_ctx, db=str(db_dir), embedder=ColorEmbedder(), vlm_backend=MockBackend(),
                                           lidar_db=db)
    pose = (4.0, 3.0, 0.7)
    r = m.localize(image=place_image(TRUE_POSE), scan=raycast(occ, pose, n=720), mode="always_vlm")
    assert r.timings_ms.get("embed_ms") == 0.0          # 画像の埋め込みを使っていない
    srcs = [c for c in r.candidates if c.source == "retrieval"]
    assert srcs and math.hypot(srcs[0].x - 4.0, srcs[0].y - 3.0) < 0.3


def test_scan_offset_fixes_icp_sign(occ):
    """ビーム 0 が後方(offset = pi)のデータ: offset を指定すると ICP の補正量が真の変位に近づく。指定しないと符号が逆になる。"""
    poses = [(x, y, 0.0) for x in (2.0, 3.0, 4.0, 5.0, 6.0) for y in (2.0, 3.0, 4.0)]

    def rear(p):                                   # 前方 0 の規約のビーム列を 180 度回して、ビーム 0 が後方のデータにする
        return np.roll(beams_from_scan(raycast(occ, p, n=720)), 1800)
    true = (3.6, 3.3, 0.0)
    q = rear(true); beams = np.stack([rear(p) for p in poses])
    err = {}
    for off in (0.0, math.pi):
        db = LidarPlaceDB.from_scans(beams, poses, scan_offset_rad=off)
        c = db.search(q, k=1, refine="pose")[0]
        err[off] = math.hypot(c["x"] - true[0], c["y"] - true[1])
    base = db.search(q, k=1, refine="none")[0]
    e0 = math.hypot(base["x"] - true[0], base["y"] - true[1])
    assert err[math.pi] < e0 and err[math.pi] < err[0.0], (e0, err)


def test_scan_offset_saved_and_loaded(tmp_path, beams_db):
    beams, _ = beams_db
    db = LidarPlaceDB.from_scans(beams, POSES, scan_offset_rad=math.pi)
    db.save(tmp_path, beams)
    assert abs(LidarPlaceDB.load(tmp_path).scan_offset_rad - math.pi) < 1e-9


def test_preset_c_option_and_default(occ, beams_db):
    """lidar_preset 既定は従来(rerank_keep)、'c' は rerank・n_refine 20・merge 0.5。不正値は拒否。"""
    import inspect
    from hamada_lost_recovery.model import HamadaLostRecovery as H
    sig = inspect.signature(H.__init__)
    assert sig.parameters["lidar_preset"].default is None and sig.parameters["lidar_refine"].default == "rerank_keep"
    beams, db = beams_db
    c = db.search(beams[0], k=5, refine="rerank", n_refine=20, pool=60, merge_dist=0.5)
    assert 1 <= len(c) <= 5 and all("icp_inlier" in x for x in c)
