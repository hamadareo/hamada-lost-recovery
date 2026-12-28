import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from conftest import TRUE_POSE, place_image, raycast
from hamada_lost_recovery import HamadaLostRecovery
from hamada_lost_recovery.client import HamadaLostRecoveryClient
from hamada_lost_recovery.retrieval import ColorEmbedder


class FakeVLLM(BaseHTTPRequestHandler):
    seen = []

    def log_message(self, *a):
        pass

    def do_POST(self):
        n = int(self.headers["Content-Length"])
        body = json.loads(self.rfile.read(n))
        FakeVLLM.seen.append((self.path, body))
        txt = self.headers.get("X-Never")
        out = {"choices": [{"message": {"content": '{"choice": 1, "x": 2.5, "y": 3.0, "yaw_deg": 90}'}}], "usage": {"completion_tokens": 20}}
        b = json.dumps(out).encode()
        self.send_response(200); self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(b))); self.end_headers()
        self.wfile.write(b)


@pytest.fixture
def fake_vllm():
    srv = HTTPServer(("127.0.0.1", 0), FakeVLLM)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    FakeVLLM.seen.clear()
    yield f"http://127.0.0.1:{srv.server_port}/v1"
    srv.shutdown()


def test_openai_backend_request_format(map_ctx, db_dir, fake_vllm):
    m = HamadaLostRecovery.from_pretrained("hamada-lost-recovery-4b", map=map_ctx, db=str(db_dir), embedder=ColorEmbedder(), backend="openai", vlm_url=fake_vllm)
    r = m.localize(image=place_image(TRUE_POSE), mode="always_vlm")
    path, body = FakeVLLM.seen[0]
    assert path == "/v1/chat/completions" and body["model"] == "gloc-lora" and body["temperature"] == 0
    assert body["chat_template_kwargs"] == {"enable_thinking": False}
    parts = body["messages"][0]["content"]
    assert parts[0]["image_url"]["url"].startswith("data:image/png;base64,") and "候補1:" in parts[1]["text"]
    assert r.route == "vlm" and r.vlm["tokens"] == 20 and r.pose == pytest.approx(TRUE_POSE, abs=1e-6)


def test_openai_backend_connection_refused_falls_back(map_ctx, db_dir):
    m = HamadaLostRecovery.from_pretrained("hamada-lost-recovery-4b", map=map_ctx, db=str(db_dir), embedder=ColorEmbedder(), backend="openai", vlm_url="http://127.0.0.1:9/v1", vlm_timeout=1)
    r = m.localize(image=place_image(TRUE_POSE), mode="always_vlm")
    assert r.fallback and r.route == "retrieval_fallback"


# ---------- REST サーバー
fastapi = pytest.importorskip("fastapi")
pytest.importorskip("httpx")


@pytest.fixture
def app_client(map_ctx, db_dir):
    from fastapi.testclient import TestClient
    from hamada_lost_recovery.server import ModelPool, create_app
    pool = ModelPool(default="hamada-lost-recovery-4b", map=map_ctx, db=str(db_dir), embedder=ColorEmbedder(), backend="mock")
    return TestClient(create_app(pool, token="t0k"))


def _b64(img):
    import base64, io
    b = io.BytesIO(); img.save(b, "JPEG", quality=95)
    return base64.b64encode(b.getvalue()).decode()


def test_server_health_and_models(app_client):
    assert app_client.get("/health").json()["ok"]
    r = app_client.get("/v1/models", headers={"X-Token": "t0k"}).json()
    assert {m["id"] for m in r["data"]} == {"hamada-lost-recovery-4b", "hamada-lost-recovery-9b", "hamada-lost-recovery-27b"}


def test_server_auth(app_client):
    assert app_client.post("/v1/localize", json={}).status_code == 403
    assert app_client.post("/v1/localize", json={}, headers={"X-Token": "bad"}).status_code == 403


def test_server_localize_roundtrip(app_client, occ):
    sc = raycast(occ, TRUE_POSE).to_dict()
    r = app_client.post("/v1/localize", headers={"X-Token": "t0k"}, json={
        "image_b64": _b64(place_image(TRUE_POSE)), "scan": sc, "prior_pose": [7.5, 5.0, -1.0], "seeds": 5})
    assert r.status_code == 200, r.text
    d = r.json()
    assert d["vlm_called"] and d["route"] == "vlm" and len(d["particle_seeds"]) == 5 and d["initialpose"]["header"]["frame_id"] == "map"


def test_server_lidar_only_polar_scan(app_client, occ):
    import math
    sc = raycast(occ, TRUE_POSE)
    polar = [[-math.degrees(a), r * 1000] for a, r in zip((sc.angle_min + sc.angle_increment * i for i in range(len(sc.ranges))), sc.ranges) if r < 30]
    r = app_client.post("/v1/localize", headers={"X-Token": "t0k"}, json={"scan": polar, "mode": "lidar_only", "k": 2})
    assert r.status_code == 200 and r.json()["route"] == "lidar_global"


def test_server_errors(app_client):
    h = {"X-Token": "t0k"}
    assert app_client.post("/v1/localize", headers=h, json={"model": "nope"}).status_code == 404
    assert app_client.post("/v1/localize", headers=h, json={"mode": "xx"}).status_code == 400


def test_client_fallback_when_unreachable():
    r = HamadaLostRecoveryClient("http://127.0.0.1:9", timeout=1).localize(image=place_image(TRUE_POSE))
    assert r.fallback and not r.ok and r.get("error")


def test_client_against_live_server(map_ctx, db_dir, occ):
    import uvicorn, time
    from hamada_lost_recovery.server import ModelPool, create_app
    pool = ModelPool(default="hamada-lost-recovery-4b", map=map_ctx, db=str(db_dir), embedder=ColorEmbedder(), backend="mock")
    cfg = uvicorn.Config(create_app(pool), host="127.0.0.1", port=0, log_level="error")
    srv = uvicorn.Server(cfg)
    th = threading.Thread(target=srv.run, daemon=True); th.start()
    for _ in range(100):
        if srv.started:
            break
        time.sleep(0.05)
    port = srv.servers[0].sockets[0].getsockname()[1]
    try:
        r = HamadaLostRecoveryClient(f"http://127.0.0.1:{port}", timeout=20).localize(image=place_image(TRUE_POSE), scan=raycast(occ, TRUE_POSE), prior_pose=(7.5, 5.0, -1.0))
        assert r.ok and r["vlm_called"] and r.initialpose()["header"]["frame_id"] == "map"
    finally:
        srv.should_exit = True; th.join(5)
