"""プライバシー(画像・人を保存しない)と、サーバー REST の認証・縮退。"""
import builtins
import io
import json
import threading

import numpy as np
import pytest
from PIL import Image

from hamada_lost_recovery.goto.link import LinkError
from hamada_lost_recovery.goto.server import make_server
from hamada_lost_recovery.goto.toy import ToyObject, ToyPerson
from hamada_lost_recovery.goto.transport import HttpTransport

from test_goto_e2e import BOXES, build


def test_no_disk_writes_and_no_person_persisted(monkeypatch, tmp_path):
    real_open, real_save = builtins.open, Image.Image.save
    writes = []

    def guard_open(f, mode="r", *a, **k):
        if any(c in mode for c in "wax+"):
            writes.append(str(f))
            raise AssertionError(f"ファイルに書こうとした: {f}")
        return real_open(f, mode, *a, **k)

    def guard_save(self, fp, *a, **k):
        if not isinstance(fp, io.BytesIO):
            writes.append(str(fp))
            raise AssertionError("画像をファイルに保存しようとした")
        return real_save(self, fp, *a, **k)
    monkeypatch.setattr(builtins, "open", guard_open)
    monkeypatch.setattr(Image.Image, "save", guard_save)
    path = [(0, 4.5, 3.0), (60, 12.0, 3.0)]
    env, svc, tr, ag = build(BOXES[:1], [ToyPerson(1, "blue", path)], pose=(1.5, 3.0, 0.0), follow_max_s=30.0)
    r1 = ag.execute("青い箱はどこ?")
    r = ag.execute("青い服の人についてきて")
    assert not writes
    assert not any(o.label == "person" or o.kind == "person" for o in svc.smap.objects.values())
    snap = json.dumps(svc.smap.snapshot())
    assert "person" not in snap and "blue_shirt" not in snap
    out = json.dumps(r.to_dict(), default=str) + json.dumps(r1.to_dict(), default=str) + json.dumps(ag.log, default=str)
    assert "image" not in out.lower() or "image" in "verified"          # 結果・ログに画像は入らない
    assert len(out) < 20000
    assert ag.follow.target_color is None and ag.follow.locked_color is None    # 追従を終えたので見た目の一時データは消えている


def test_http_server_auth_roundtrip_and_errors(tmp_path):
    env, svc, tr, ag = build(BOXES)
    srv = make_server(svc, "127.0.0.1", 0, token="s3cret")
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        ok = HttpTransport(f"http://127.0.0.1:{port}", "s3cret")
        resp, el = ok.call("ping", {})
        assert resp["ok"] is True
        resp, _ = ok.call("parse", {"text": "青い箱まで行って"})
        assert resp["spec"]["intent"] == "goto"
        img = np.full((480, 640, 3), 100, np.uint8)
        resp, _ = ok.call("observe", {"image": img, "scan": {"ranges": [3.0] * 36, "angle_min": -3.14, "angle_increment": 0.17, "range_max": 12.0}, "pose": [2, 4, 0], "t": 0.0})
        assert "map_version" in resp
        bad = HttpTransport(f"http://127.0.0.1:{port}", "wrong")
        with pytest.raises(LinkError):
            bad.call("ping", {})
        with pytest.raises(LinkError):
            ok.call("nope", {})
    finally:
        srv.shutdown()
    with pytest.raises(LinkError):                          # サーバー停止後は通信失敗
        ok.call("ping", {}, deadline_s=1.0)


def test_server_requires_token_when_not_loopback():
    env, svc, tr, ag = build([])
    with pytest.raises(ValueError):
        make_server(svc, "0.0.0.0", 0, token=None)


def test_link_loss_between_calls_degrades_agent_over_http():
    """HTTP 越しでもサーバー停止 → 新規指示は断る(縮退)。"""
    env, svc, tr, ag = build(BOXES)
    srv = make_server(svc, "127.0.0.1", 0, token="t")
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    from hamada_lost_recovery.goto.robot_agent import AgentConfig, RobotAgent
    ag2 = RobotAgent(env, HttpTransport(f"http://127.0.0.1:{port}", "t"), env.grid, env.cam, AgentConfig(deadline_s=1.0, heartbeat_deadline_s=0.5))
    assert ag2.execute("青い箱はどこ?").status == "reported"
    srv.shutdown(); srv.server_close()
    r = ag2.execute("赤い箱まで行って")
    assert r.status == "refused" and r.info["reason"] == "link_down"
