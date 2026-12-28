"""意味地図の永続化・通信断の退避・探索の巡回(2026-12-25 計画 5)。GPU・Isaac なし(toy + OracleVLM)。"""
import json
import math
import os

from hamada_lost_recovery.goto.semantic_map import SemanticMap
from hamada_lost_recovery.goto.types import GroundedObject
from test_goto_e2e import BOXES, build
from hamada_lost_recovery.goto.toy import ToyObject
from hamada_lost_recovery.goto.transport import InProcessTransport


def test_view_direction_and_roundtrip(tmp_path):
    p = str(tmp_path / "m.json")
    m = SemanticMap(p)
    g = GroundedObject("box", "object", 5.0, 2.0, 0.8, color="blue", robot_pose=(5.0, 4.0, -1.57), range_m=2.0, t=3.0)
    o = m.add(g)
    assert o.view_range == 2.0 and abs(o.view_bearing - math.pi / 2) < 1e-6
    g2 = GroundedObject("box", "object", 5.05, 2.0, 0.8, color="blue", robot_pose=(4.0, 2.0, 0.0), t=9.0)
    o2 = m.add(g2)
    assert o2.id == o.id and abs(o2.view_range - 1.05) < 1e-6 and abs(abs(o2.view_bearing) - math.pi) < 1e-6      # 近い観測に更新
    m.meta["coverage"] = 0.9
    m.save()
    assert not os.path.exists(p + ".tmp")
    m3 = SemanticMap(p)
    assert len(m3.objects) == 1 and m3.meta["coverage"] == 0.9 and abs(m3.objects[1].view_range - 1.05) < 1e-6 and m3.objects[1].last_seen == 9.0


def test_old_and_future_files_load(tmp_path):
    p = tmp_path / "old.json"
    p.write_text(json.dumps({"version": 3, "objects": [{"id": 1, "label": "box", "kind": "object", "x": 1, "y": 2, "conf": 0.7, "future_field": 1}]}))
    m = SemanticMap(str(p))
    assert m.objects[1].label == "box" and m.objects[1].view_bearing is None


def test_person_never_persisted(tmp_path):
    p = tmp_path / "x.json"
    p.write_text(json.dumps({"objects": [{"id": 1, "label": "person", "kind": "person", "x": 1, "y": 2, "conf": 0.7}]}))
    assert len(SemanticMap(str(p)).objects) == 0


def test_survey_saves_map_and_second_run_needs_no_exploration(tmp_path):
    p = str(tmp_path / "s.json")
    env, svc, tr, ag = build(BOXES)
    svc.smap = SemanticMap(p)
    r = ag.map_survey(max_s=300.0)
    assert r["saved"] and r["n_objects"] >= 2, r
    m = SemanticMap(p)
    assert any(o.label == "box" and o.color == "blue" for o in m.objects.values())
    env2, svc2, tr2, ag2 = build(BOXES)
    svc2.smap = SemanticMap(p)
    r2 = ag2.execute("青い箱まで行って")
    assert r2.status == "arrived", r2.to_dict()
    assert svc2.stats["next_view"] == 0


def _offline(tmp_path, **kw):
    p = str(tmp_path / "o.json")
    env, svc, tr, ag = build(BOXES, offline_known_goto=True, **kw)
    svc.smap = SemanticMap(p)
    ag.map_survey(max_s=300.0)
    env2, svc2, tr2, ag2 = build(BOXES, offline_known_goto=True)
    svc2.smap = SemanticMap(p)
    assert ag2.sync_local_map()
    tr2.drop_p = 1.0                              # 通信断
    return env2, svc2, tr2, ag2


def test_offline_known_goal_reached_without_vlm(tmp_path):
    env, svc, tr, ag = _offline(tmp_path)
    obs0 = svc.stats["observe"]
    r = ag.execute("青い箱まで行って")
    assert r.status == "arrived" and r.info["offline"] is True and r.info["verified"] is False, r.to_dict()
    assert math.hypot(env.pose()[0] - 5.0, env.pose()[1] - 2.0) < 1.8
    assert svc.stats["observe"] == obs0 and svc.stats["verify"] == 0 and svc.stats["next_view"] == 0     # VLM を使っていない


def test_offline_unknown_target_stops_and_reports(tmp_path):
    env, svc, tr, ag = _offline(tmp_path)
    p0 = env.pose()
    r = ag.execute("緑の消火器まで行って")
    assert r.status == "not_found" and r.info["reason"] == "offline_unknown"
    assert env.pose() == p0 and ag.stats["goals"] == 0


def test_offline_default_off_refuses(tmp_path):
    env, svc, tr, ag = build(BOXES)
    tr.drop_p = 1.0
    r = ag.execute("青い箱まで行って")
    assert r.status == "refused" and r.info["reason"] == "link_down"


def test_offline_stop_and_follow_unchanged(tmp_path):
    env, svc, tr, ag = _offline(tmp_path)
    assert ag.execute("止まれ").status == "aborted"
    r = ag.execute("あの人についてきて"); assert r.status in ("aborted", "refused") and ag.stats["goals"] == 0


def test_dedupe_merges_near_duplicates_only_when_enabled():
    from hamada_lost_recovery.goto.types import TargetSpec
    m = SemanticMap()
    m.add(GroundedObject("box", "object", 3.44, 4.92, 0.84, color="green", sigma=0.1))
    m.add(GroundedObject("box", "object", 3.90, 5.73, 0.84, color="green", sigma=0.1))
    m.add(GroundedObject("box", "object", 9.0, 5.0, 0.84, color="green", sigma=0.1))
    c = m.query(TargetSpec(label="box", color="green"))
    assert len(c) == 3 and len(SemanticMap.dedupe(c, 0.0)) == 3
    d = SemanticMap.dedupe(c, 1.5)
    assert len(d) == 2 and sum(k.get("merged", 0) for k in d) == 1
