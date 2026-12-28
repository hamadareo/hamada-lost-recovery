"""計画 11: 位置を見失ったときの復帰(LocEnv / LocGuard)。tune の世界の地図だけを使う(s109 に無ければ skip)。既定 off: ガードなしの LocEnv は従来の環境と同じ振る舞い。"""
import math
import os
import sys

import pytest

from hamada_lost_recovery.goto.relocalize import GuardConfig, LocEnv, compose, inverse

WD = "./vlm_gloc_data/outputs/goto_worlds/gw_tune_00_lab_A"
needs_world = pytest.mark.skipif(not os.path.isdir(WD), reason="tune world not available")
sys.path[:0] = ["./vlm_gloc_data", "./vlm_gloc_data/experiments/goto"]


def test_compose_inverse():
    a = (1.0, -2.0, 0.7)
    x = compose(a, inverse(a))
    assert abs(x[0]) < 1e-9 and abs(x[1]) < 1e-9 and abs(x[2]) < 1e-9


def _env(guard=False, kidnap_to=None, kt=-1.0):
    from datagen.goto_sim_client import FakeSim
    from hamada_lost_recovery.lidar import MapContext
    from sim_env import SimEnv, load_world
    gt, grid, ppl, wd = load_world("gw_tune_00_lab_A")
    st = gt["start_candidates"][0]
    inner = SimEnv(FakeSim(str(wd)), grid, (st["x"], st["y"], st["yaw"]), people=None, interp=None)
    mc = MapContext(f"{wd}/map_full.yaml") if guard else None
    return LocEnv(inner, grid, GuardConfig(score_lo=0.6, gap_hi=0.08, theta_c=0.5, theta_m=0.09) if guard else None, mc, kidnap_t=kt, kidnap_to=kidnap_to), grid


@needs_world
def test_locenv_transparent_without_kidnap():
    env, grid = _env()
    assert all(abs(p - q) < 1e-9 for p, q in zip(env.pose(), env.inner.nav.pose)) and env.est_err() < 1e-9
    env.nav.send_goal(*env.pose())
    env.advance(0.5)
    assert env.est_err() < 1e-9 and env.guard is None


@needs_world
def test_kidnap_keeps_estimate_continuous_and_goal_frames():
    env, grid = _env(kidnap_to=lambda cur: (cur[0] + 3.0, cur[1], 0.0), kt=1.0)
    est0 = env.pose()
    for _ in range(4):
        env.advance(0.5)
    assert env.kidnapped
    e = env.pose()
    assert math.hypot(e[0] - est0[0], e[1] - est0[1]) < 0.3         # 推定は連続
    assert abs(env.est_err() - 3.0) < 0.3                            # 真の姿勢は 3 m 飛んだ
    env.nav.send_goal(e[0], e[1], e[2])                              # 推定の座標系で「いまの推定位置」を指すゴール → 真の座標では「いまの真の位置」
    g = env.inner.nav._goal
    assert math.hypot(g[0] - env.true_pose()[0], g[1] - env.true_pose()[1]) < 0.3
    ge = env.nav.last_goal_est
    assert ge == (e[0], e[1], e[2])


@needs_world
def test_guard_no_false_alarm_without_kidnap():
    env, grid = _env(guard=True)
    for _ in range(80):
        env.advance(0.5)
    assert env.guard.n_rec == 0


@needs_world
def test_guard_detects_stops_and_recovers_in_lab():
    env, grid = _env(guard=True, kidnap_to=lambda cur: (cur[0] + 3.0, cur[1] + 1.0, 1.0), kt=1.0)
    est = env.pose()
    env.nav.send_goal(est[0] + 2.0, est[1], 0.0)
    for _ in range(40):
        env.advance(0.5)
    g = env.guard
    assert g.n_rec >= 1 and g.rec[0]["outcome"] in ("recovered", "ask")
    if g.rec[0]["outcome"] == "recovered":
        assert g.rec[0]["err_after"] < 1.0
        assert env.inner.nav.limit <= 0.2 + 1e-9 or g.verify_left <= 0   # 検証中は低速
    assert g.rec[0]["kidnap_to_detect_s"] <= 3.0


@needs_world
def test_guard_asks_and_stops_agent_when_not_confident():
    class A:
        stopped = False
        def request_stop(self): self.stopped = True
    env, grid = _env(guard=True, kidnap_to=lambda cur: (cur[0] + 3.0, cur[1], 1.0), kt=1.0)
    env.guard.cfg.theta_c = 1.1                                       # どうしても確信しない設定
    env.agent = A()
    for _ in range(40):
        env.advance(0.5)
    assert env.guard.asked and env.agent.stopped and env.inner.nav.status() != "active"


@needs_world
def test_scoring_numbers_without_exposing_body_pose():
    env, grid = _env(kidnap_to=lambda cur: (cur[0] + 3.0, cur[1], 0.0), kt=1.0)
    for _ in range(4):
        env.advance(0.5)
    p = env.inner.nav.pose
    assert abs(env.dist_to((p[0] + 3.0, p[1]))) - 3.0 < 1e-6
    e = env.pose()
    assert env.track_err_to((e[0], e[1]), (p[0], p[1])) < 1e-6       # 推定の座標の追跡点 = 本当の位置の点
    assert env.speed() >= 0.0
