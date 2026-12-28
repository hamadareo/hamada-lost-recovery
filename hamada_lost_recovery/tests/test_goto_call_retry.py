"""計画 10: 呼び出しごとの短い検出時間と再試行(既定 off)。既定で従来どおり、再試行で refused が減る、合計の待ちに上限、冪等(重複実行しない)。"""
from hamada_lost_recovery.goto.robot_agent import AgentConfig
from hamada_lost_recovery.goto.toy import ToyObject
from test_goto_e2e import BOXES, build


def test_defaults_final():
    # 完成版の既定(2026-12-28): R22 = 応答待ち 2 秒、再試行 2 回。従来に戻すときは call_retries=0、call_ack_timeout_s=0
    c = AgentConfig()
    assert c.call_retries == 2 and c.call_ack_timeout_s == 2.0


def test_retry_recovers_from_lossy_link():
    # 欠落 30%: 再試行なしでは失敗が出る確率が高いが、再試行ありなら到達する
    ok = 0
    for seed in range(4):
        env, svc, tr, ag = build(BOXES, drop=0.3, call_retries=3, call_ack_timeout_s=2.0)
        tr.rng.seed(seed)
        r = ag.execute("青い箱まで行って")
        ok += r.status == "arrived"
    assert ok >= 3


def test_total_wait_is_bounded():
    env, svc, tr, ag = build(BOXES, outages=[(0.0, 1000.0)], call_retries=3, call_ack_timeout_s=2.0, call_total_budget_s=6.0)
    t0 = env.now()
    try:
        ag.call("parse", {"text": "青い箱まで行って"})
    except Exception:
        pass
    assert env.now() - t0 <= 6.0 + 2.0 + 0.5      # 予算 + 最後の試行の検出時間 + 余裕


def test_ack_timeout_shortens_failure_detection():
    env, svc, tr, ag = build(BOXES, outages=[(0.0, 1000.0)], call_ack_timeout_s=2.0, call_retries=0)
    t0 = env.now()
    try:
        ag.call("parse", {"text": "x"})
    except Exception:
        pass
    assert env.now() - t0 <= 2.5
    env2, svc2, tr2, ag2 = build(BOXES, outages=[(0.0, 1000.0)], call_ack_timeout_s=0.0, call_retries=0)
    t0 = env2.now()
    try:
        ag2.call("parse", {"text": "x"})
    except Exception:
        pass
    assert env2.now() - t0 >= 7.0                  # 従来は deadline_s(8 s)待つ


def test_idempotent_no_double_execution_on_response_loss():
    # サーバーが処理したあとに応答が失われる(応答欠落 50%)。再試行しても、同じ要求を二重に実行しない
    env, svc, tr, ag = build(BOXES, call_retries=3, call_ack_timeout_s=2.0)
    tr.resp_drop_p = 0.5
    tr.rng.seed(3)
    n_ok = 0
    for i in range(12):
        try:
            ag.call("parse", {"text": f"青い箱まで行って{i}"})
            n_ok += 1
        except Exception:
            pass
    assert svc.dedup_hits >= 1
    assert svc.exec_count.get("parse", 0) <= 12            # 論理的な要求数を超えて実行しない
    assert svc.exec_count["parse"] + svc.dedup_hits == tr.stats["ok"] + tr.stats["resp_dropped"]


def test_ping_not_retried():
    env, svc, tr, ag = build(BOXES, outages=[(0.0, 1000.0)], call_retries=3, call_ack_timeout_s=2.0)
    t0 = tr.stats["calls"]
    try:
        ag.call("ping", {}, 0.5)
    except Exception:
        pass
    assert tr.stats["calls"] - t0 == 1
