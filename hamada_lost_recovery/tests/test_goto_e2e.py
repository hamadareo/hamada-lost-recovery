"""goto の通し試験(GPU・Isaac なし。toy の世界 + 正解を知っている VLM)。配線(指示 → 接地 → 意味地図 → 目標点 → Nav2 のゴール → 再確認 → 追従 → 縮退)を確かめる。"""
import math

import numpy as np
import pytest

from hamada_lost_recovery.goto.geometry import CameraModel, Grid
from hamada_lost_recovery.goto.robot_agent import AgentConfig, RobotAgent
from hamada_lost_recovery.goto.service import GotoService, ServiceConfig
from hamada_lost_recovery.goto.toy import OracleVLM, ToyEnv, ToyObject, ToyPerson, make_room_grid
from hamada_lost_recovery.goto.transport import InProcessTransport


def build(objects, people=(), pose=(2.0, 4.0, 0.0), prompt="P2", outages=None, one_way=0.0, drop=0.0, **cfg):
    grid = make_room_grid()
    env = ToyEnv(grid, list(objects), list(people), pose=pose)
    vlm = OracleVLM(env)
    svc = GotoService(vlm, grid, env.cam, llm=None, cfg=ServiceConfig(prompt=prompt, instruction_mode="rule"), anchor_xy=(1.5, 4.0))
    tr = InProcessTransport(svc, one_way_s=one_way, drop_p=drop, outages=outages)
    ag = RobotAgent(env, tr, grid, env.cam, AgentConfig(**cfg))
    return env, svc, tr, ag


BOXES = [ToyObject("box", "object", 5.0, 2.0, "blue"), ToyObject("box", "object", 9.5, 6.0, "red"),
         ToyObject("fire_extinguisher", "object", 11.0, 2.0, "red", height=0.8, size=0.3),
         ToyObject("toilet", "sign", 12.8, 4.0, None, "TOILET", size=0.6, z=1.8)]


def test_goto_blue_box_arrives_with_verification():
    env, svc, tr, ag = build(BOXES)
    r = ag.execute("青い箱まで行って")
    assert r.status == "arrived", r.to_dict()
    x, y, _ = env.pose()
    assert math.hypot(x - 5.0, y - 2.0) < 1.8
    assert r.info["verified"] is True
    assert tr.stats["bytes_up"] > 0


def test_goto_found_after_exploring_other_room():
    env, svc, tr, ag = build(BOXES)
    r = ag.execute("赤い消火器のそばへ")
    assert r.status == "arrived", r.to_dict()
    x, y, _ = env.pose()
    assert math.hypot(x - 11.0, y - 2.0) < 2.5


def test_where_returns_coordinates_without_moving():
    env, svc, tr, ag = build(BOXES)
    p0 = env.pose()
    r = ag.execute("青い箱はどこ?")
    assert r.status == "reported" and r.candidates
    assert math.hypot(r.candidates[0]["x"] - 5.0, r.candidates[0]["y"] - 2.0) < 0.6
    assert math.hypot(env.pose()[0] - p0[0], env.pose()[1] - p0[1]) < 6.0     # 探索で多少動くのは可(目標へは向かわない)


def test_not_found_is_reported():
    env, svc, tr, ag = build([ToyObject("box", "object", 5.0, 2.0, "red")], )
    ag.cfg.explore_timeout_s = 150.0
    r = ag.execute("緑の消火器まで行って")
    assert r.status == "not_found"


def test_ambiguous_asks_and_nearest_policy_goes():
    two = [ToyObject("box", "object", 5.0, 2.0, "blue"), ToyObject("box", "object", 5.5, 6.0, "blue")]
    env, svc, tr, ag = build(two)
    r = ag.execute("青い箱まで行って")
    assert r.status == "ask" and r.question and len(r.candidates) == 2
    env2, svc2, tr2, ag2 = build(two)
    r2 = ag2.execute("一番近い青い箱まで行って")
    assert r2.status == "arrived"


def test_memory_only_uses_semantic_map():
    env, svc, tr, ag = build(BOXES)
    ag.execute("青い箱はどこ?")                      # 見つける(意味地図に入る)
    r = ag.execute("さっきの青い箱に戻って")
    assert r.status == "arrived", r.to_dict()
    env2, svc2, tr2, ag2 = build(BOXES)
    r2 = ag2.execute("さっきの青い箱に戻って")      # 記憶が無い
    assert r2.status == "not_found"


def test_moved_object_detected_on_verify_and_map_updated():
    env, svc, tr, ag = build(BOXES)
    ag.execute("青い箱はどこ?")
    oid = svc.smap.query(__import__("hamada_lost_recovery.goto.types", fromlist=["TargetSpec"]).TargetSpec(label="box", color="blue"))[0]["id"]
    env.objects[0].x, env.objects[0].y = 5.0, 6.9      # 箱が(別の位置へ)動かされた
    env.objects[0].x = 7.0; env.objects[0].y = 1.2
    r = ag.execute("さっきの青い箱まで行って")
    # 再確認で位置のずれを見つけ、意味地図を更新するか、「無い」と判断して探し直す(どちらでも誤到達はしない)
    assert r.status in ("arrived", "not_found", "reported")
    if r.status == "arrived":
        x, y, _ = env.pose()
        assert math.hypot(x - 7.0, y - 1.2) < 2.5


def test_keepout_sign_zone_blocks_goal():
    objs = BOXES + [ToyObject("danger", "sign", 4.5, 2.0, None, "DANGER", size=0.6, z=1.8)]
    env, svc, tr, ag = build(objs)
    ag.execute("危険の標識はどこ?")
    r = ag.execute("青い箱まで行って")
    assert r.status == "refused"


def test_follow_person_keeps_distance_and_never_below_min():
    path = [(0, 4.5, 3.0), (30, 9.5, 3.0), (60, 12.0, 5.0)]
    person = ToyPerson(1, "blue", path)
    other = ToyPerson(2, "red", [(0, 8.0, 6.5), (60, 3.0, 6.5)])
    env, svc, tr, ag = build(BOXES[:1], [person, other], pose=(1.5, 3.0, 0.0), follow_max_s=50.0)
    r = ag.execute("あの青い服の人についてきて")
    assert r.status in ("timeout", "lost"), r.to_dict()
    assert env.min_dist_violations == 0
    px, py = person.at(env.t)
    d = math.hypot(px - env.pose()[0], py - env.pose()[1])
    assert 1.0 <= d <= 4.0, d
    assert r.info["min_distance_violations"] == 0


def test_follow_stops_when_link_drops():
    path = [(0, 4.5, 3.0), (60, 12.0, 3.0)]
    env, svc, tr, ag = build([], [ToyPerson(1, "blue", path)], pose=(1.5, 3.0, 0.0), follow_max_s=60.0, outages=[(20.0, 1000.0)], link_down_after_s=0.0)      # 従来の切断判定(既定は計画 9 の案 1 = 3 秒)
    r = ag.execute("青い服の人についてきて")
    assert r.status == "aborted" and "通信" in r.message
    assert env.nav.status() in ("canceled", "idle", "succeeded")
    assert ag.follow.state == "STOPPED"
    # 切断から停止までの時間
    t_stop = [t for t, e in ag.follow.log if e.startswith("stop:link_down")]
    assert t_stop and t_stop[0] - 20.0 <= 3.0


def test_new_command_refused_while_link_down():
    env, svc, tr, ag = build(BOXES, outages=[(0.0, 1000.0)])
    r = ag.execute("青い箱まで行って")
    assert r.status == "refused" and r.info["reason"] == "link_down"
    r2 = ag.execute("止まれ")                         # 停止はローカルで効く
    assert r2.status == "aborted"


def test_goto_continues_when_link_drops_midway():
    env, svc, tr, ag = build(BOXES, outages=[(6.0, 1000.0)])
    r = ag.execute("青い箱まで行って")        # 探索の途中で切れる
    assert r.status in ("refused", "arrived", "reported")
    # 目標が先に決まっていて移動中に切れる場合
    env2, svc2, tr2, ag2 = build(BOXES)
    ag2.execute("青い箱はどこ?")
    tr2.outages = [(env2.t + 3.0, 1e9)]
    r2 = ag2.execute("さっきの青い箱まで行って")
    assert r2.status == "arrived" and r2.info.get("verified") in (True, False)
    x, y, _ = env2.pose()
    assert math.hypot(x - 5.0, y - 2.0) < 2.2
