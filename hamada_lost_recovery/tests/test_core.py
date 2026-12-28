import hashlib
import math
import shutil

import numpy as np
import pytest

from conftest import DB_POSES, TRUE_POSE, place_image, raycast
from hamada_lost_recovery import HamadaLostRecovery, Registry, Scan, list_models
from hamada_lost_recovery.vlm import build_prompt, parse_answer


# ---------- レジストリ
def test_registry_lists_three_sizes():
    names = list_models()
    assert set(names) == {"hamada-lost-recovery-4b", "hamada-lost-recovery-9b", "hamada-lost-recovery-27b"}


def test_registry_frozen_hashes_ok():
    for n in Registry().names():
        Registry().get(n).verify_frozen()


def test_registry_detects_changed_frozen_file(tmp_path):
    spec = Registry().get("hamada-lost-recovery-4b")
    f = tmp_path / "t.yaml"
    shutil.copy(spec.trigger_file, f)
    f.write_text(f.read_text().replace("spread_hi: 0.8", "spread_hi: 0.9"))
    spec.trigger_file = f
    with pytest.raises(RuntimeError, match="凍結した設定が変わっています"):
        spec.verify_frozen()


def test_registry_unknown_model():
    with pytest.raises(KeyError):
        Registry().get("hamada-lost-recovery-1b")


def test_registry_env_home(monkeypatch):
    monkeypatch.setenv("HAMADA_LOST_RECOVERY_HOME", "/opt/elsewhere")
    assert Registry().get("hamada-lost-recovery-9b").lora_path.startswith("/opt/elsewhere/")


def test_registry_has_no_embedded_addresses():
    import re
    from pathlib import Path
    import hamada_lost_recovery
    txt = (Path(hamada_lost_recovery.__file__).parent / "hamada_models.yaml").read_text()
    assert not re.search(r"\b\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}\b", txt.replace("127.0.0.1", ""))
    assert "@" not in txt


# ---------- 形式
def test_prompt_and_parse():
    p = build_prompt([(1.0, 2.0, math.pi / 2)])
    assert "候補1: x=1.00 m, y=2.00 m, 向き=90 度" in p
    assert parse_answer('{"choice": 1, "x": 1.0, "y": 2.0, "yaw_deg": 90}', 5)["choice"] == 1
    assert parse_answer('{"choice": 7, "x": 1, "y": 2, "yaw_deg": 90}', 5) is None
    assert parse_answer("no json", 5) is None
    assert parse_answer('{"choice": true, "x": 1, "y": 2, "yaw_deg": 90}', 5) is None


def test_scan_polar_conversion():
    # 真正面(0 度)に 2 m、時計回り 90 度(= 反時計回りの -90 度)に 1 m
    s = Scan.from_polar_deg_mm([[0.0, 2000], [90.0, 1000]], n_beams=360)
    i0 = int(round((0 + math.pi) / s.angle_increment)) % 360
    i1 = int(round((-math.pi / 2 + math.pi) / s.angle_increment)) % 360
    assert s.ranges[i0] == pytest.approx(2.0) and s.ranges[i1] == pytest.approx(1.0)
    assert Scan.from_any([[0, 1000]]).ranges.shape == (720,)


# ---------- 迷い検出
def test_assess_good_pose_not_lost(model, occ):
    a = model.assess(raycast(occ, TRUE_POSE), TRUE_POSE)
    assert a["lost"] is False and a["scan_score"] > 0.8 and a["call_vlm"] is False


def test_assess_wrong_pose_lost(model, occ):
    a = model.assess(raycast(occ, TRUE_POSE), (7.5, 5.0, -1.0))
    assert a["lost"] and a["call_vlm"] and a["cause"] in ("scan_score", "global_check")


def test_assess_no_prior_lost(model, occ):
    assert model.assess(raycast(occ, TRUE_POSE), None)["cause"] == "no_prior"


def test_assess_tuned_requires_consecutive_bad(map_ctx, db_dir, occ):
    from hamada_lost_recovery.retrieval import ColorEmbedder
    m = HamadaLostRecovery.from_pretrained("hamada-lost-recovery-4b", map=map_ctx, db=str(db_dir), embedder=ColorEmbedder(), backend="mock", trigger="tuned")
    m.gap_threshold = 1e9      # 全域チェック(n=1 で即「迷い」にする)を切り離して、凍結した迷い判定そのものだけを見る
    sc, bad = raycast(occ, TRUE_POSE), (7.5, 5.0, -1.0)
    res = [m.assess(sc, bad, t=float(i))["lost"] for i in range(6)]
    assert res[:4] == [False] * 4 and res[4] is True     # enter_n = 5(凍結した規則)
    assert m.assess(sc, bad, t=5.0)["call_vlm"] is False   # 再呼び出しは 20 s 以上あけてから
    assert m.assess(sc, bad, t=25.0)["call_vlm"] is True


def test_assess_tuned_global_check_forces_lost(map_ctx, db_dir, occ):
    from hamada_lost_recovery.retrieval import ColorEmbedder
    m = HamadaLostRecovery.from_pretrained("hamada-lost-recovery-4b", map=map_ctx, db=str(db_dir), embedder=ColorEmbedder(), backend="mock", trigger="tuned")
    a = m.assess(raycast(occ, TRUE_POSE), (7.5, 5.0, -1.0), t=0.0)
    assert a["lost"] and a["cause"] == "global_check" and a["call_vlm"]


# ---------- モード
def test_lidar_only_with_prior_returns_prior_no_vlm(model, occ):
    r = model.localize(image=place_image(TRUE_POSE), scan=raycast(occ, TRUE_POSE), prior_pose=TRUE_POSE, mode="lidar_only")
    assert r.route == "lidar_only" and not r.vlm_called and r.pose == TRUE_POSE and r.confidence > 0.8
    assert model.backend.calls == 0


def test_lidar_only_global_search_finds_pose(model, occ):
    r = model.localize(scan=raycast(occ, TRUE_POSE), mode="lidar_only", k=3)
    assert r.route == "lidar_global" and len(r.candidates) == 3
    best = r.pose
    assert math.hypot(best[0] - TRUE_POSE[0], best[1] - TRUE_POSE[1]) < 0.5
    assert abs((best[2] - TRUE_POSE[2] + math.pi) % (2 * math.pi) - math.pi) < 0.3


def test_proposed_does_not_call_vlm_when_confident(model, occ):
    r = model.localize(image=place_image(TRUE_POSE), scan=raycast(occ, TRUE_POSE), prior_pose=TRUE_POSE)
    assert r.route == "lidar_only" and not r.vlm_called and "迷っていない" in r.reason
    assert model.backend.calls == 0


def test_proposed_calls_vlm_when_lost(model, occ):
    wrong = (7.5, 5.0, -1.0)
    r = model.localize(image=place_image(TRUE_POSE), scan=raycast(occ, TRUE_POSE), prior_pose=wrong)
    assert r.vlm_called and r.route == "vlm" and model.backend.calls == 1
    assert "迷っている" in r.reason and r.assessment["lost"]
    assert [c.rank for c in r.candidates] == list(range(1, len(r.candidates) + 1))
    assert r.candidates[0].source == "vlm" and all(c.scan_score is not None for c in r.candidates)
    assert {"embed_ms", "search_ms", "vlm_ms", "total_ms"} <= set(r.timings_ms)


def test_always_vlm_calls_every_time(model, occ):
    for _ in range(2):
        model.localize(image=place_image(TRUE_POSE), prior_pose=TRUE_POSE, mode="always_vlm")
    assert model.backend.calls == 2


def test_retrieval_top1_matches_true_place(model):
    r = model.localize(image=place_image(TRUE_POSE), mode="always_vlm")
    top = [c for c in r.candidates if c.source == "retrieval"][0]
    assert math.hypot(top.x - TRUE_POSE[0], top.y - TRUE_POSE[1]) < 1e-6


def test_vlm_failure_falls_back_to_retrieval(map_ctx, db_dir, occ):
    from hamada_lost_recovery.retrieval import ColorEmbedder
    from hamada_lost_recovery.vlm import MockBackend

    def boom(prompt):
        raise ConnectionError("down")
    m = HamadaLostRecovery.from_pretrained("hamada-lost-recovery-4b", map=map_ctx, db=str(db_dir), embedder=ColorEmbedder(), vlm_backend=MockBackend(boom))
    r = m.localize(image=place_image(TRUE_POSE), scan=raycast(occ, TRUE_POSE), prior_pose=(7.5, 5.0, -1.0))
    assert r.fallback and r.route == "retrieval_fallback" and r.pose is not None and "VLM が使えません" in r.error


def test_invalid_vlm_answer_falls_back(map_ctx, db_dir):
    from hamada_lost_recovery.retrieval import ColorEmbedder
    from hamada_lost_recovery.vlm import MockBackend
    m = HamadaLostRecovery.from_pretrained("hamada-lost-recovery-4b", map=map_ctx, db=str(db_dir), embedder=ColorEmbedder(), vlm_backend=MockBackend(lambda p: "分かりません"))
    r = m.localize(image=place_image(TRUE_POSE), mode="always_vlm")
    assert r.route == "retrieval_fallback" and "形式" in r.error


def test_lost_without_image_uses_lidar_global(model, occ):
    r = model.localize(scan=raycast(occ, TRUE_POSE), prior_pose=(7.5, 5.0, -1.0))
    assert r.route == "lidar_global" and r.fallback and not r.vlm_called


def test_odom_advance(model):
    r = model.localize(image=place_image(TRUE_POSE), mode="always_vlm", odom_then=(0.0, 0.0, 0.0), odom_now=(1.0, 0.0, 0.0))
    v = r.candidates[0]       # 画像を撮った後に 1 m 前進 → 向き 90 度の候補は y 方向に 1 m 進む
    assert (v.x, v.y) == pytest.approx((2.5, 4.0), abs=1e-6) and v.meta["advanced_by_odom"]


# ---------- AMCL 向けの出力
def test_initialpose_and_seeds(model):
    r = model.localize(image=place_image(TRUE_POSE), mode="always_vlm")
    ip = r.initialpose()
    assert ip["header"]["frame_id"] == "map" and len(ip["pose"]["covariance"]) == 36
    assert ip["pose"]["covariance"][0] == 0.25 and ip["pose"]["covariance"][35] == 0.1
    q = ip["pose"]["pose"]["orientation"]
    assert 2 * math.atan2(q["z"], q["w"]) == pytest.approx(r.pose[2], abs=1e-6)
    s = r.particle_seeds(100, seed=1)
    assert s.shape == (100, 3)
    assert np.array_equal(s, r.particle_seeds(100, seed=1))
    d = r.to_dict(seeds=10)
    assert len(d["particle_seeds"]) == 10 and d["initialpose"] and d["candidates"][0]["rank"] == 1


# ---------- DB の安全
def test_db_split_guard(map_ctx, tmp_path, db_dir):
    import json
    shutil.copytree(db_dir, tmp_path / "d")
    meta = json.loads((tmp_path / "d" / "db_meta.json").read_text()); meta["split"] = "test"
    (tmp_path / "d" / "db_meta.json").write_text(json.dumps(meta))
    from hamada_lost_recovery.retrieval import ColorEmbedder
    m = HamadaLostRecovery.from_pretrained("hamada-lost-recovery-4b", map=map_ctx, db=str(tmp_path / "d"), embedder=ColorEmbedder(), backend="mock")
    with pytest.raises(ValueError, match="test / unseen"):
        m.localize(image=place_image(TRUE_POSE), mode="always_vlm")


def test_db_embedder_mismatch(map_ctx, tmp_path, db_dir):
    import json
    shutil.copytree(db_dir, tmp_path / "d")
    meta = json.loads((tmp_path / "d" / "db_meta.json").read_text()); meta["model"] = "siglip2"
    (tmp_path / "d" / "db_meta.json").write_text(json.dumps(meta))
    from hamada_lost_recovery.retrieval import ColorEmbedder
    m = HamadaLostRecovery.from_pretrained("hamada-lost-recovery-4b", map=map_ctx, db=str(tmp_path / "d"), embedder=ColorEmbedder(), backend="mock")
    with pytest.raises(ValueError, match="siglip2"):
        m.localize(image=place_image(TRUE_POSE), mode="always_vlm")


def test_build_db_from_dir(tmp_path):
    import json
    from hamada_lost_recovery.retrieval import ColorEmbedder, build_db_from_dir
    poses = {}
    for i, p in enumerate(DB_POSES[:6]):
        place_image(p).save(tmp_path / f"{i}.png"); poses[f"{i}.png"] = list(p)
    (tmp_path / "poses.json").write_text(json.dumps(poses))
    db = build_db_from_dir(tmp_path, ColorEmbedder(), tmp_path / "out")
    assert len(db) == 6 and (tmp_path / "out" / "db.npz").exists()
