"""計画 9: リンクの欠落への頑健化オプション(既定 off)。既定で従来動作が変わらないこと、オプションが意図どおり働くこと、安全(最小距離)を保つこと。"""
import math

from hamada_lost_recovery.goto.robot_agent import AgentConfig
from hamada_lost_recovery.goto.toy import ToyObject, ToyPerson
from test_goto_e2e import BOXES, build

PATH = [(0, 4.5, 3.0), (60, 6.5, 3.0)]


def _follow(outages=None, drop=0.0, **cfg):
    env, svc, tr, ag = build([], [ToyPerson(1, "blue", PATH)], pose=(1.5, 3.0, 0.0), follow_max_s=45.0, outages=outages, drop=drop, **cfg)
    r = ag.execute("青い服の人についてきて")
    return env, ag, r


def test_defaults_final():
    # 完成版の既定(2026-12-28): 案 1 = N 3 秒(案 2・案 3 は off)
    c = AgentConfig()
    assert c.link_down_after_s == 3.0 and c.follow_auto_resume is False and c.goto_retry_on_link is False


def test_legacy_stops_on_short_outage():
    env, ag, r = _follow(outages=[(10.0, 11.5)], link_down_after_s=0.0)
    assert r.status == "aborted" and "通信" in r.message
    assert ag.follow.state == "STOPPED"


def test_option1_short_outage_does_not_stop():
    env, ag, r = _follow(outages=[(10.0, 11.5)], link_down_after_s=3.0)
    assert r.status == "timeout", r.to_dict()
    assert env.min_dist_violations == 0


def test_option1_real_outage_still_stops_within_n_plus_margin():
    env, ag, r = _follow(outages=[(10.0, 1000.0)], link_down_after_s=3.0)
    assert r.status == "aborted" and "通信" in r.message
    assert 10.0 <= ag._follow_stop_t <= 10.0 + 3.0 + 1.5
    assert ag.follow.state == "STOPPED"


def test_option2_pauses_then_resumes_same_target_safely():
    env, ag, r = _follow(outages=[(10.0, 20.0)], link_down_after_s=3.0, follow_auto_resume=True)
    assert r.status == "timeout", r.to_dict()
    assert ag.resume_stats["paused"] == 1 and ag.resume_stats["resumed"] == 1
    assert env.min_dist_violations == 0
    px, py = ToyPerson(1, "blue", PATH).at(env.t)
    d = math.hypot(px - env.pose()[0], py - env.pose()[1])
    assert 1.0 <= d <= 5.0, d


def test_option2_off_does_not_resume():
    env, ag, r = _follow(outages=[(10.0, 20.0)], link_down_after_s=3.0)
    assert r.status == "aborted"
    assert ag.resume_stats["resumed"] == 0


def test_option2_long_outage_gives_up():
    env, ag, r = _follow(outages=[(10.0, 1000.0)], link_down_after_s=3.0, follow_auto_resume=True, follow_resume_max_s=10.0)
    assert r.status == "aborted" and "通信" in r.message
    assert ag.resume_stats["resumed"] == 0


def test_option3_retries_goto_after_link_returns():
    env, svc, tr, ag = build(BOXES, outages=[(0.0, 8.0)], goto_retry_on_link=True)
    r = ag.execute("青い箱まで行って")
    assert r.status == "arrived", r.to_dict()
    assert r.info.get("retried_after_link") is True


def test_option3_off_refuses_as_before():
    env, svc, tr, ag = build(BOXES, outages=[(0.0, 8.0)])
    r = ag.execute("青い箱まで行って")
    assert r.status == "refused" and r.info["reason"] == "link_down"
