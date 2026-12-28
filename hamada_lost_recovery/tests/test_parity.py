"""同梱した凍結実装の複製が、vlm_gloc の原本と同じ出力になること(原本があるときだけ。無ければ skip)。"""
import hashlib
import importlib
import math
import os
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(os.environ.get("VLM_GLOC_ROOT", "./vlm_gloc_data"))
pytestmark = pytest.mark.skipif(not (ROOT / "trigger" / "policy.py").exists(), reason="vlm_gloc の原本が見つからない")

ORIG = {"map_score.py": "localization/map_score.py", "globalcheck.py": "explore/demo/vlm_globalcheck.py", "policy.py": "trigger/policy.py",
        "se2.py": "localization/se2.py", "uncertainty.py": "trigger/uncertainty.py", "init_particles.py": "localization/init_particles.py"}


@pytest.fixture(scope="module")
def repo():
    sys.path.insert(0, str(ROOT))
    yield
    sys.path.remove(str(ROOT))


def test_core_copies_record_current_original_hash():
    import hamada_lost_recovery._core as c
    for name, rel in ORIG.items():
        head = (Path(c.__file__).parent / name).read_text().splitlines()[0]
        sha = hashlib.sha256((ROOT / rel).read_bytes()).hexdigest()
        assert sha in head, f"{rel} が複製の作成後に変わっています(原本の sha256 {sha})。複製と parity を確かめ直すこと"


def test_scan_score_and_global_check_parity(repo, occ):
    from conftest import TRUE_POSE, raycast
    from hamada_lost_recovery._core import globalcheck as g1, map_score as m1
    from explore.demo import vlm_globalcheck as g0
    from localization import map_score as m0
    sc = raycast(occ, TRUE_POSE)
    f0, f1 = m0.likelihood_field(occ, 0.05), m1.likelihood_field(occ, 0.05)
    assert np.array_equal(f0, f1)
    p = (2.6, 3.1, 1.5)
    assert m0.score_pose(f0, 0.05, (-1, -1), p, sc.ranges, sc.angle_min, sc.angle_increment) == m1.score_pose(f1, 0.05, (-1, -1), p, sc.ranges, sc.angle_min, sc.angle_increment)
    r0 = g0.GlobalChecker(occ, 0.05, (-1.0, -1.0)).check(sc.ranges, sc.angle_min, sc.angle_increment, (7.5, 5.0, -1.0))
    r1 = g1.GlobalChecker(occ, 0.05, (-1.0, -1.0)).check(sc.ranges, sc.angle_min, sc.angle_increment, (7.5, 5.0, -1.0))
    assert r0 == r1


def test_policy_and_uncertainty_parity(repo):
    from hamada_lost_recovery._core import policy as p1, uncertainty as u1
    from trigger import policy as p0, uncertainty as u0
    rng = np.random.default_rng(0)
    cfg = str(ROOT / "configs/trigger_tuned_20261213.yaml")
    a, b = p0.TriggerPolicy(p0.TriggerConfig.from_yaml(cfg)), p1.TriggerPolicy(p1.TriggerConfig.from_yaml(cfg))
    for i in range(60):
        parts = rng.normal(0, rng.uniform(0.1, 2.0), (50, 3))
        s = float(rng.uniform(0, 1))
        m0, m1 = u0.compute_uncertainty(parts, None, s), u1.compute_uncertainty(parts, None, s)
        assert m0 == m1
        assert a.update(i * 3.0, m0) == b.update(i * 3.0, m1)


def test_prompt_parity(repo):
    from training.data import build_prompt as b0
    from hamada_lost_recovery.vlm import build_prompt as b1
    c = [(1.234, -5.678, 2.0), (0.0, 0.0, -3.0)]
    assert b0(c) == b1(c)


def test_parse_parity(repo):
    from explore.demo.vlm_service import parse_answer as p0
    from hamada_lost_recovery.vlm import parse_answer as p1
    for t in ['{"choice": 2, "x": 1.0, "y": 2, "yaw_deg": 3}', '{"choice": 9, "x": 1, "y": 2, "yaw_deg": 3}', "x", '{"choice": 0, "x": NaN, "y": 2, "yaw_deg": 3}']:
        assert p0(t) == p1(t)


def test_retrieval_search_parity(repo):
    from retrieval.query import Retriever
    from hamada_lost_recovery.retrieval import PlaceDB
    rng = np.random.default_rng(1)
    emb = rng.normal(size=(300, 16)).astype(np.float32); emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    pose = np.c_[rng.uniform(0, 8, 300), rng.uniform(0, 8, 300), rng.uniform(-3, 3, 300)]
    db = PlaceDB(emb, pose, {"model": "x"}, ["r"] * 300, [str(i) for i in range(300)])
    r = Retriever.__new__(Retriever)
    r.db = {"emb": emb, "pose": pose, "run_id": db.run_id, "rel": db.rel}
    q = emb[7] + 0.1 * rng.normal(size=16).astype(np.float32)
    assert r.search_embeddings(q) == db.search(q)


def test_registry_trigger_files_match_repo():
    from hamada_lost_recovery import Registry
    s = Registry().get("hamada-lost-recovery-4b")
    assert hashlib.sha256((ROOT / "configs/trigger_tuned_20261213.yaml").read_bytes()).hexdigest() == s.trigger_sha256
    assert hashlib.sha256((ROOT / "outputs/cond3x/frozen_A.yaml").read_bytes()).hexdigest() == s.global_check_sha256


def test_registry_lora_exists():
    from hamada_lost_recovery import Registry
    for n in Registry().names():
        s = Registry().get(n)
        assert (Path(s.lora_path) / "adapter_model.safetensors").exists(), s.lora_path
