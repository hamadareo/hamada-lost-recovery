"""意味地図の品質改善(計画 6): 統合・偽検出の抑制・古い記録・検証・壊れたファイル。"""
import json
import math
import os

from hamada_lost_recovery.goto.semantic_map import SemanticMap
from hamada_lost_recovery.goto.types import GroundedObject, TargetSpec

T = TargetSpec(label="box", color="green")


def g(x, y, c=0.8, **kw):
    return GroundedObject("box", "object", x, y, c, color="green", sigma=0.1, **kw)


def test_consolidate_merges_and_keeps_far():
    m = SemanticMap()
    m.add(g(3.44, 4.92)); m.add(g(3.90, 5.73)); m.add(g(9.0, 5.0))
    assert m.consolidate(0) == 0 and len(m.objects) == 3
    assert m.consolidate(1.5) == 1 and len(m.objects) == 2
    near = [o for o in m.objects.values() if o.x < 5][0]
    assert near.n_obs == 2 and 3.4 < near.x < 3.95
    assert m.consolidate(1.5) == 0                                   # 2 回目は何もしない(冪等)


def test_consolidate_keeps_different_colors():
    m = SemanticMap()
    m.add(g(1, 1)); m.add(GroundedObject("box", "object", 1.2, 1.0, 0.8, color="red", sigma=0.1))
    assert m.consolidate(1.5) == 0


def test_min_obs_suppresses_single_detection():
    m = SemanticMap()
    m.add(g(1, 1)); a = m.add(g(8, 8)); m.add(g(1.05, 1.0))
    assert len(m.query(T)) == 2
    c = m.query(T, min_obs=2)
    assert len(c) == 1 and abs(c[0]["x"] - 1.0) < 0.2


def test_conf_mode_count_grows_with_observations():
    m = SemanticMap(conf_mode="count"); n = SemanticMap()
    for mm in (m, n):
        mm.add(g(1, 1, 0.6))
    assert m.objects[1].conf < n.objects[1].conf                       # 1 回だけの検出は低く見える
    for mm in (m, n):
        mm.add(g(1, 1, 0.6)); mm.add(g(1, 1, 0.6))
    assert m.objects[1].conf > 0.4 and m.objects[1].conf <= n.objects[1].conf


def test_mark_stale_excluded_and_revived():
    m = SemanticMap()
    m.add(g(1, 1), now=0.0); m.add(g(8, 8), now=0.0)
    m.add(g(1, 1), now=100.0)
    assert m.mark_stale(now=200.0, max_age_s=150.0) == 1
    assert len(m.query(T)) == 1 and len(m.query(T, include_stale=True)) == 2
    assert len(m.objects) == 2                                         # 消さない


def test_validate_skips_bad_records(tmp_path):
    p = tmp_path / "v.json"
    good = {"id": 1, "label": "box", "kind": "object", "x": 1.0, "y": 2.0, "conf": 0.7}
    bad = [{"id": 2, "label": "box", "kind": "object", "x": float("nan"), "y": 0, "conf": 0.5},
           {"id": 3, "label": "box", "kind": "object", "x": 1, "y": 0, "conf": 1.7},
           {"id": 1, "label": "box", "kind": "object", "x": 5, "y": 5, "conf": 0.5},
           {"id": 4, "label": "person", "kind": "person", "x": 1, "y": 0, "conf": 0.5}, {"label": "box"}, 7]
    p.write_text(json.dumps({"schema": 2, "objects": [good] + bad}))
    m = SemanticMap(str(p))
    assert list(m.objects) == [1] and m.meta["load_skipped"] == 6 and len(m.load_problems) == 6


def test_corrupt_file_quarantined_and_bak_restores(tmp_path):
    p = str(tmp_path / "c.json")
    m = SemanticMap(p); m.add(g(1, 1)); m.save()
    m.add(g(8, 8)); m.save()                                           # 2 回目の保存で 1 回目が .bak に残る
    assert os.path.exists(p + ".bak") and len(json.load(open(p + ".bak"))["objects"]) == 1
    open(p, "w").write("{ not json")
    m2 = SemanticMap(p)
    assert os.path.exists(p + ".corrupt") and len(m2.objects) == 1 and any(".bak から復元" in x for x in m2.load_problems)
    open(p, "w").write("[1,2]")
    os.remove(p + ".bak")
    assert len(SemanticMap(p).objects) == 0


def test_conf_sum_survives_roundtrip(tmp_path):
    p = str(tmp_path / "r.json")
    m = SemanticMap(p, conf_mode="count"); m.add(g(1, 1)); m.add(g(1, 1)); m.save()
    m2 = SemanticMap(p, conf_mode="count"); m2.add(g(1, 1))
    assert m2.objects[1].n_obs == 3 and abs(m2.objects[1].conf_sum - 2.4) < 1e-6
