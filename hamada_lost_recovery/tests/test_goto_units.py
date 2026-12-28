import json
import math
import sqlite3

import numpy as np
import pytest

from hamada_lost_recovery.goto import vocab as V
from hamada_lost_recovery.goto.follow import FollowConfig, FollowController, classify_rgb, dynamic_clusters, torso_color
from hamada_lost_recovery.goto.geometry import CameraModel, Grid
from hamada_lost_recovery.goto.grounding import GroundParams, ground_detection, parse_detections
from hamada_lost_recovery.goto.instruction import parse_instruction, parse_rules, spec_from_dict
from hamada_lost_recovery.goto.link import CircuitBreaker
from hamada_lost_recovery.goto.planner import CoverageExplorer, goal_for_target, keepout_mask
from hamada_lost_recovery.goto.semantic_map import PersonRefused, SemanticMap
from hamada_lost_recovery.goto.toy import ToyEnv, ToyObject, ToyPerson, make_room_grid
from hamada_lost_recovery.goto.transport import HttpTransport, check_url_security
from hamada_lost_recovery.goto.types import Detection, GroundedObject, TargetSpec


# ---------------------------------------------------------------- 指示
CASES = [
    ("トイレの標識まで行って", "goto", "toilet", None), ("赤い消火器のそばへ", "goto", "fire_extinguisher", "red"), ("非常口はどこ?", "where", "exit", None),
    ("さっきの青い箱に戻って", "goto", "box", "blue"), ("一番近い出口へ", "goto", "exit", None), ("あの青い服の人についてきて", "follow", "person", "blue"),
    ("follow the person in the red jacket", "follow", "person", "red"), ("go to the blue box", "goto", "box", "blue"), ("where is the fire extinguisher?", "where", "fire_extinguisher", None),
    ("Room 101 まで行って", "goto", "room", None), ("持ち場に戻って", "return", "home", None), ("止まれ", "stop", None, None), ("追従をやめて", "stop", None, None),
    ("take me to the nearest exit", "goto", "exit", None), ("先にトイレの前で待っててください", "wait_at", "toilet", None),
]


@pytest.mark.parametrize("text,intent,label,color", CASES)
def test_rules(text, intent, label, color):
    g = parse_rules(text)
    assert g.intent == intent
    if label:
        assert g.targets[0].label == label and g.targets[0].color == color


def test_memory_policy_and_qualifiers():
    g = parse_rules("さっきの青い箱に戻って")
    assert g.targets[0].memory_only
    assert parse_rules("一番近い出口へ").policy == "nearest"
    g = parse_rules("入口から2つ目の棚の青い箱に行って")
    assert g.targets[0].attrs["ordinal"] == "2"
    g = parse_rules("ラベルにLOT A-12と書かれた箱を探して")
    assert g.targets[0].attrs["label_text"] == "LOT A-12"
    g = parse_rules("消火器のそばの青い箱へ")
    assert g.targets[0].label == "box" and g.targets[0].attrs["near_label"] == "fire_extinguisher"
    g = parse_rules("赤いリュックの人の後ろを2メートル離れてついていって")
    assert g.follow_distance == 2.0 and g.targets[0].attrs["bag_color"] == "red"


def test_patrol_inspect():
    g = parse_rules("トイレ、消火器、非常口を順に回って")
    assert g.intent == "patrol" and [t.label for t in g.targets] == ["toilet", "fire_extinguisher", "exit"]
    g = parse_rules("消火器と非常口の標識があるか確認して")
    assert g.intent == "inspect" and g.policy == "all"


def test_llm_output_validated_and_fallback():
    class Bad:
        def chat(self, m): return "not json"
    r = parse_instruction("なんかよくわからない言い方でトイレに連れてって", Bad(), "rule_then_llm")
    assert r.intent in ("goto", "unknown")
    good = {"intent": "goto", "targets": [{"label": "restroom", "kind": "sign", "color": "グリーン", "texts": ["WC"], "relation": "front"}], "policy": "nearest", "stop_distance": 2.0}
    g = spec_from_dict(good, "x")
    assert g.targets[0].label == "toilet" and g.targets[0].color == "green" and g.stop_distance == 2.0
    assert spec_from_dict({"intent": "dance"}, "x") is None
    assert spec_from_dict({"intent": "goto", "targets": [{"label": "unicorn"}]}, "x").confidence < 0.5
    # 停止は LLM が何を言っても規則が勝つ
    class Evil:
        def chat(self, m): return json.dumps({"intent": "goto", "targets": [{"label": "box", "kind": "object"}]})
    assert parse_instruction("止まれ", Evil(), "llm").intent == "stop"


# ---------------------------------------------------------------- 幾何・接地
def test_camera_ray_project_roundtrip_and_ground_range():
    cam = CameraModel()
    for X, Y, Z in [(3.0, 0.5, 0.2), (5.0, -1.0, 1.4), (2.0, 0.0, 0.0)]:
        u, v = cam.project(X, Y, Z)
        dx, dy, dz = cam.ray(u, v)
        t = (X - cam.pos[0]) / dx
        assert abs(cam.pos[1] + dy * t - Y) < 1e-6 and abs(cam.pos[2] + dz * t - Z) < 1e-6
    u, v = cam.project(3.0, 0.5, 0.0)
    rho, b = cam.ground_range(u, v)
    assert abs(rho - math.hypot(3.0 - 0.0, 0.5)) < 1e-3
    assert cam.ground_range(320, 100) is None           # 水平線より上


def _scan_for(grid, pose, objs=(), n=720):
    ang = -math.pi + 2 * math.pi * np.arange(n) / n
    r = grid.raycast_many(pose[0], pose[1], pose[2] + ang, 12.0)
    r = np.where(r < 11.99, r, np.inf)
    for (ox, oy, rad) in objs:
        for k, a in enumerate(ang):
            c, s = math.cos(pose[2] + a), math.sin(pose[2] + a)
            dx, dy = ox - pose[0], oy - pose[1]
            t0 = dx * c + dy * s
            if t0 > 0 and abs(-dx * s + dy * c) < rad:
                r[k] = min(r[k], t0 - math.sqrt(rad ** 2 - (-dx * s + dy * c) ** 2))
    return {"ranges": r, "angle_min": -math.pi, "angle_increment": 2 * math.pi / n}


def test_ground_detection_lidar_and_ground_methods():
    grid, cam = make_room_grid(), CameraModel()
    pose = (2.0, 4.0, 0.0)
    # 背の高い箱(LiDAR に写る): bbox は投影で作る
    box = (6.0, 4.3)
    us, vs = [], []
    for sx in (-0.3, 0.3):
        for z in (0.0, 0.9):
            u, v = cam.project(box[0] - 2.0, box[1] - 4.0 + sx, z); us.append(u); vs.append(v)
    det = Detection("box", "object", (min(us), min(vs), max(us), max(vs)), "blue")
    g = ground_detection(det, pose, _scan_for(grid, pose, [(box[0], box[1], 0.3)]), cam, GroundParams())
    assert g is not None and math.hypot(g.x - box[0], g.y - box[1]) < 0.5 and g.method in ("lidar", "lidar+ground")
    # 低い箱(LiDAR は上を通る = 奥の壁): 地面接触法で正しい距離
    low = (5.0, 3.5)
    us, vs = [], []
    for sx in (-0.25, 0.25):
        for z in (0.0, 0.4):
            u, v = cam.project(low[0] - 2.0, low[1] - 4.0 + sx, z); us.append(u); vs.append(v)
    det = Detection("box", "object", (min(us), min(vs), max(us), max(vs)), "red")
    g = ground_detection(det, pose, _scan_for(grid, pose, []), cam, GroundParams())
    assert g is not None and g.method == "ground" and math.hypot(g.x - low[0], g.y - low[1]) < 0.6


def test_parse_detections_formats():
    raw = 'text {"items":[{"label":"box","color":"blue","text":null,"bbox":[100,200,300,500]},{"label":"sign","text":"TOILET","bbox":[500,100,600,200]},{"label":"cat","bbox":[10,20,300,400]}]} tail'
    d = parse_detections(raw, 640, 480)
    assert d[0].label == "box" and abs(d[0].bbox[0] - 64) < 1e-6 and d[1].kind == "sign" and d[1].label == "toilet" and d[2].label == "other"
    assert parse_detections("garbage", 640, 480) is None
    # 画素座標で答えたとき(1000 を超える値)
    d = parse_detections('{"items":[{"label":"box","bbox":[100,200,1200,400]}]}', 1280, 960, 1280, 960)
    assert d[0].bbox[2] == 1200


# ---------------------------------------------------------------- 意味地図
def _g(label, x, y, color=None, text=None, kind="object", sigma=0.3, t=0.0):
    return GroundedObject(label, kind, x, y, 0.6, color, text, sigma=sigma, t=t)


def test_semantic_map_merge_conflict_and_persistence(tmp_path):
    m = SemanticMap()
    a = m.add(_g("box", 3.0, 3.0, "blue"), 1.0)
    b = m.add(_g("box", 3.2, 3.1, "blue"), 2.0)
    assert a.id == b.id and b.n_obs == 2 and b.conf > a.conf - 1e-9
    c = m.add(_g("box", 3.1, 3.0, "red"), 3.0)           # 色が違えば別の物体
    assert c.id != a.id
    with pytest.raises(PersonRefused):
        m.add(_g("person", 1.0, 1.0, kind="person"))
    for ext in ("json", "db"):
        p = str(tmp_path / f"s.{ext}")
        m.path = p
        m.save()
        m2 = SemanticMap(p)
        assert len(m2.objects) == len(m.objects)
        assert not any(o.label == "person" for o in m2.objects.values())
    q = m.query(TargetSpec(label="box", color="blue"))
    assert len(q) == 1 and abs(q[0]["x"] - 3.1) < 0.2


def test_semantic_map_misses_mark_moved_and_decay():
    m = SemanticMap()
    o = m.add(_g("box", 4.0, 4.0, "blue"), 0.0)
    for k in range(3):
        m.update_from_view([], (1.0 + k * 1.0, 4.0 + 0.0, 0.0), math.radians(45), now=10.0 + k, listed=True)
    assert m.objects[o.id].moved
    assert not m.query(TargetSpec(label="box", color="blue"))
    assert m.query(TargetSpec(label="box", color="blue"), include_moved=True)
    m2 = SemanticMap()
    m2.add(_g("box", 4.0, 4.0, "blue"), 0.0)
    q0 = m2.query(TargetSpec(label="box"), now=0.0, half_life_s=100.0)[0]["conf"]
    q1 = m2.query(TargetSpec(label="box"), now=300.0, half_life_s=100.0)[0]["conf"]
    assert q1 < q0 * 0.2


def test_semantic_map_label_text_ordinal_and_keepout():
    m = SemanticMap()
    for k, (x, txt) in enumerate([(2.0, "LOT A-1"), (4.0, "LOT A-2"), (6.0, "LOT A-1")]):
        m.add(_g("box", x, 1.0, "blue", txt), 0.0)
    for x in (2.0, 4.0, 6.0):
        m.add(_g("shelf", x, 2.0), 0.0)
    q = m.query(TargetSpec(label="box", color="blue", attrs={"label_text": "LOT A-2"}))
    assert len(q) == 1 and abs(q[0]["x"] - 4.0) < 0.1
    q = m.query(TargetSpec(label="box", color="blue", attrs={"ordinal": "2", "ordinal_of": "shelf"}), anchor_xy=(0.0, 2.0))
    assert len(q) == 1 and abs(q[0]["x"] - 4.0) < 0.1
    m.add(_g("no_entry", 9.0, 5.0, None, "NO ENTRY", kind="sign"), 0.0)
    assert m.in_keepout(9.5, 5.5) and not m.in_keepout(3.0, 5.0)


# ---------------------------------------------------------------- 計画・探索
def test_goal_stop_distance_and_correction_inside_shelf():
    grid = make_room_grid(partition=False)
    r = goal_for_target(grid, (8.0, 4.0), (2.0, 4.0), 1.5)
    assert r and abs(math.hypot(r["x"] - 8.0, r["y"] - 4.0) - 1.5) < 0.5 and not r["corrected"]
    occ = grid.occ.copy()
    occ[30:50, 70:90] = True                            # 棚(7〜9 m, 3〜5 m)
    g2 = Grid(occ, 0.1, (0, 0))
    r = goal_for_target(g2, (8.0, 4.0), (2.0, 4.0), 1.0)
    assert r is not None and r["corrected"] and g2.is_free(r["x"], r["y"])
    ko = keepout_mask(g2, [{"x": 8.0, "y": 4.0, "r": 2.5}])
    r = goal_for_target(g2, (8.0, 4.0), (2.0, 4.0), 1.0, keepout=ko)
    assert r is None or not ko[g2.to_ij(r["x"], r["y"])]


def test_coverage_explorer_increases_coverage():
    grid, cam = make_room_grid(), CameraModel()
    ex = CoverageExplorer(grid, cam)
    pos, c0 = (2.0, 4.0), ex.coverage
    ex.mark_seen(2.0, 4.0, 0.0)
    for _ in range(6):
        v = ex.next_view(pos)
        if v is None:
            break
        ex.mark_seen(v["x"], v["y"], v["yaw"]); pos = (v["x"], v["y"])
    assert ex.coverage > 0.5 > c0


def test_astar_around_wall():
    grid = make_room_grid()
    p = grid.astar((2.0, 1.0), (12.0, 1.0), radius=0.25)
    assert p is not None and grid.path_length(p) > 11.0
    assert any(abs(q[0] - 7.0) < 0.3 and 2.5 < q[1] < 5.5 for q in p)     # 戸口を通る


# ---------------------------------------------------------------- 追従の部品
def test_color_classifier():
    for name, rgb in [("red", (200, 30, 30)), ("blue", (30, 60, 200)), ("green", (30, 160, 60)), ("white", (240, 240, 240)), ("black", (20, 20, 20)), ("yellow", (230, 210, 40))]:
        assert classify_rgb(np.tile(np.array(rgb, np.uint8), (50, 1)))[0] == name
    env = ToyEnv(make_room_grid(), [], [ToyPerson(1, "green", [(0, 5.0, 4.0), (10, 5.0, 4.0)])], pose=(2.0, 4.0, 0.0))
    im = env.image()
    col, frac = torso_color(im, (3.0, 0.0), env.cam)
    assert col == "green" and frac > 0.8
    assert torso_color(im, (-3.0, 0.0), env.cam)[0] is None          # 背後は見えない


def test_dynamic_clusters_find_person_not_walls():
    env = ToyEnv(make_room_grid(), [], [ToyPerson(1, "red", [(0, 6.0, 3.5), (10, 6.0, 3.5)])], pose=(2.0, 4.0, 0.0))
    c = dynamic_clusters(env.scan(), env.pose(), env.grid)
    assert len(c) == 1 and math.hypot(c[0]["x"] - 6.0, c[0]["y"] - 3.5) < 0.4


def test_follow_min_distance_hold_and_stop_clears_appearance():
    env = ToyEnv(make_room_grid(), [], [ToyPerson(1, "blue", [(0, 3.2, 4.0), (100, 3.2, 4.0)])], pose=(2.0, 4.0, 0.0))
    fc = FollowController(env.grid, env.cam, FollowConfig(min_distance=1.5, follow_distance=2.0))
    fc.start(0.0, target_color="blue")
    out = None
    for k in range(4):
        env.advance(0.5)
        out = fc.step(env.now(), env.pose(), env.scan(), env.image())
    assert out.state == "HOLD" and out.cancel and "min_distance_hold" in out.events
    assert fc.target_color == "blue"
    fc.stop(5.0)
    assert fc.target_color is None and fc.locked_color is None       # 見た目の一時データは終了時に消す


# ---------------------------------------------------------------- 通信
def test_circuit_breaker_states():
    t = [0.0]
    cb = CircuitBreaker(lambda: t[0], fail_threshold=2, reset_s=5.0)
    assert cb.allow()
    cb.failure(); cb.failure()
    assert cb.state == "open" and not cb.allow()
    t[0] = 6.0
    assert cb.state == "half_open" and cb.allow() and not cb.allow()
    cb.success()
    assert cb.state == "closed"


def test_http_security_rules():
    for ok in ("http://127.0.0.1:8840", "http://192.168.1.5:8840", "http://100.64.1.2:8840", "https://example.org", "http://localhost:1", "http://box.tail1234.ts.net:1"):
        check_url_security(ok)
    for bad in ("http://8.8.8.8:8840", "http://example.org"):
        with pytest.raises(ValueError):
            check_url_security(bad)
    with pytest.raises(ValueError):
        check_url_security("ftp://x")
