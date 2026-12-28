"""計画 13: 標識の文字による候補の追加確認(既定 off。VLM が単独で位置を決めない)。tune の世界の地図だけを使う。"""
import json
import os
import sys

import pytest

from hamada_lost_recovery.goto.relocalize import GuardConfig, LocEnv, LocGuard

WD = "./vlm_gloc_data/outputs/goto_worlds/gw_tune_00_lab_A"
SV = "./vlm_gloc_data/outputs/goto_semmap/work_gw_tune_00_lab_A_s21/survey_map.json"
needs_world = pytest.mark.skipif(not (os.path.isdir(WD) and os.path.exists(SV)), reason="tune world not available")
sys.path[:0] = ["./vlm_gloc_data", "./vlm_gloc_data/experiments/goto"]


def _env(sign, reader, signdir):
    from datagen.goto_sim_client import FakeSim
    from hamada_lost_recovery.lidar import MapContext
    from sim_env import SimEnv, load_world
    gt, grid, ppl, wd = load_world("gw_tune_00_lab_A")
    st = gt["start_candidates"][0]
    inner = SimEnv(FakeSim(str(wd)), grid, (st["x"], st["y"], st["yaw"]), people=None, interp=None)
    mc = MapContext(f"{wd}/map_full.yaml")
    cfg = GuardConfig(score_lo=0.6, gap_hi=0.08, theta_c=0.99, theta_m=0.99, sign_confirm=sign)   # 確信条件を満たさない(必ず確信に達しない)設定
    env = LocEnv(inner, grid, cfg, mc, kidnap_t=1.0, kidnap_to=lambda cur: (cur[0] + 3.0, cur[1] + 1.0, 1.0))
    env.reader, env.signdir = reader, signdir
    return env


def _run(env):
    est = env.pose()
    env.nav.send_goal(est[0] + 2.0, est[1], 0.0)
    for _ in range(80):
        env.advance(0.5)
    return env.guard


def _signdir():
    return [{"text": o["text"], "x": o["x"], "y": o["y"], "kind": "sign"} for o in json.load(open(SV))["objects"] if o.get("kind") == "sign" and o.get("text")]


@needs_world
def test_default_off_never_calls_reader():
    calls = []
    g = _run(_env(False, lambda im: calls.append(1) or ["ZZZ"], _signdir()))
    assert not calls and g.rec and "sign" not in g.rec[0]


@needs_world
def test_empty_survey_equals_baseline():
    calls = []
    g0 = _run(_env(False, None, None))
    g1 = _run(_env(True, lambda im: calls.append(1) or ["ZZZ"], []))
    assert not calls
    assert [r["outcome"] for r in g0.rec] == [r["outcome"] for r in g1.rec]


@needs_world
def test_garbage_reads_never_confirm():
    g = _run(_env(True, lambda im: ["ZZZ", "QQQ"], _signdir()))
    assert g.rec and all(not r.get("via_sign") for r in g.rec)
    assert g.rec[0]["outcome"] == "ask"                 # 確信条件(0.99)に届かず、標識も読めない = 従来と同じく聞き返し
    assert g.rec[0]["sign"]["matched"] is None
