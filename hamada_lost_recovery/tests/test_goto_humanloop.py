"""計画 12: 聞き返しの後に人が現在地を教える(humanloop + LocGuard の対話)。tune の世界の地図と、過去の survey の意味地図を使う(s109 に無ければ skip)。"""
import os
import random
import sys

import pytest

from hamada_lost_recovery.goto.humanloop import Gazetteer, Region, make_utterance
from hamada_lost_recovery.goto.relocalize import GuardConfig, LocEnv

SURVEY = "./vlm_gloc_data/outputs/goto_semmap/work_gw_tune_01_warehouse_A_s21/survey_map.json"
needs = pytest.mark.skipif(not os.path.exists(SURVEY), reason="survey map not available")
sys.path[:0] = ["./vlm_gloc_data", "./vlm_gloc_data/experiments/goto"]


def test_gazetteer_toy():
    g = Gazetteer([("AISLE 5", 1.0, 2.0), ("AISLE 6", 9.0, 2.0), ("EXIT", 20.0, 0.5), ("ROOM 265", 3.0, 8.0)])
    r = g.resolve("いまはAISLE 5の近くです。")
    assert r is not None and r.contains((1.5, 2.5)) and not r.contains((9.0, 2.0))
    assert g.resolve("6番の通路です").contains((9.0, 2.0))
    assert g.resolve("265号室の前").contains((3.0, 8.0))
    assert g.resolve("通路の途中です。").contains((1.0, 2.0)) and g.resolve("通路の途中です。").contains((9.0, 2.0))
    assert g.resolve("出口の近く").contains((20.0, 0.5))
    assert g.resolve("今日はいい天気ですね。") is None and g.resolve("") is None and g.resolve(None) is None


def test_make_utterance_categories():
    signs = [{"text": "AISLE 5", "x": 1.0, "y": 1.0, "kind": "aisle"}, {"text": "EXIT", "x": 30.0, "y": 1.0, "kind": "exit"}, {"text": "LOT D-9", "x": 1.2, "y": 1.0, "kind": "box_label"}]
    rng = random.Random(0)
    assert "AISLE 5" in make_utterance("exact", (1.5, 1.0, 0.0), signs, rng)
    assert "EXIT" in make_utterance("wrong", (1.5, 1.0, 0.0), signs, rng)             # 8 m 以上離れた目印の名前(誤情報)
    assert "LOT" not in make_utterance("exact", (1.5, 1.0, 0.0), signs, rng)          # 箱の札は挙げない
    assert "通路" in make_utterance("vague", (1.5, 1.0, 0.0), signs, rng)
    assert Gazetteer([("AISLE 5", 1.0, 1.0)]).resolve(make_utterance("irrelevant", (1.5, 1.0, 0.0), signs, rng)) is None


def test_region_contains():
    assert Region([(0.0, 0.0, 6.0)]).contains((3.0, 3.0)) and not Region([(0.0, 0.0, 6.0)]).contains((6.0, 6.0))


def _env(category, ask_turns=3, first_theta_c=0.5):
    from datagen.goto_sim_client import FakeSim
    from hamada_lost_recovery.lidar import MapContext
    from loc11_common import world_signs
    from sim_env import SimEnv, load_world
    gt, grid, ppl, wd = load_world("gw_tune_01_warehouse_A")
    st = gt["start_candidates"][0]
    inner = SimEnv(FakeSim(str(wd)), grid, (st["x"], st["y"], st["yaw"]), people=None, interp=None)
    cfg = GuardConfig(score_lo=0.6, gap_hi=0.08, theta_c=first_theta_c, theta_m=0.09, ask_turns=ask_turns, human_amb="global", seed=3)
    env = LocEnv(inner, grid, cfg, MapContext(f"{wd}/map_full.yaml"), kidnap_t=1.0, kidnap_to=lambda cur: (cur[0] + 3.0, cur[1] + 1.0, 1.0))
    if category != "none":
        env.human = {"category": category, "signs": world_signs(gt), "rng": random.Random(5)}
        env.resolver = Gazetteer.from_survey_map(SURVEY).resolve
    return env


class _Agent:
    stopped = False
    def request_stop(self): self.stopped = True


@needs
def test_default_off_asks_and_stops_without_dialogue():
    env = _env("exact", ask_turns=0, first_theta_c=1.1)      # 最初の確信条件を満たせない + 対話なし(従来)
    env.agent = _Agent()
    for _ in range(80):
        env.advance(0.5)
    assert env.guard.asked and env.agent.stopped and env.log.get("turns", 0) == 0


@needs
def test_irrelevant_utterance_gives_up_after_max_turns():
    env = _env("irrelevant", first_theta_c=1.1)
    env.agent = _Agent()
    for _ in range(120):
        env.advance(0.5)
    assert env.guard.asked and env.agent.stopped and env.log["turns"] == 3
    assert env.guard.rec[0]["outcome"] == "ask" and env.guard.rec[0]["n_turns"] == 3


@needs
def test_dialogue_runs_and_never_runs_the_agent_while_unconfident():
    env = _env("exact", first_theta_c=1.1)
    env.agent = _Agent()
    for _ in range(120):
        env.advance(0.5)
    r = env.guard.rec[0]
    assert env.log["turns"] >= 1 and r["turns"][0]["resolved"] is True
    assert r["outcome"] in ("recovered", "ask")
    assert env.log["max_speed_verify"] <= 0.25
