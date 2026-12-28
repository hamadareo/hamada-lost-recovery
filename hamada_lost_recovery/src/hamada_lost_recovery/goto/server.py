"""サーバー側の REST(標準ライブラリだけ): POST /v1/goto/<op>、GET /health。X-Token 認証。既定は 127.0.0.1。
LAN/インターネットに出すときは --token-file 必須 + TLS(--certfile / --keyfile)または VPN(Tailscale など)。ポートをインターネットに直接公開しない。
画像は受け取ってメモリ上で処理するだけ(保存しない・ログに残さない)。"""
from __future__ import annotations

import hmac
import json
import ssl
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Optional

from .transport import _jsonable, _unjson

MAX_BODY = 12 * 1024 * 1024
OPS = ("parse", "observe", "resolve", "next_view", "verify", "persons", "snapshot", "ping")


def make_server(service, host: str = "127.0.0.1", port: int = 8840, token: Optional[str] = None, certfile: Optional[str] = None,
                keyfile: Optional[str] = None, lock: Optional[threading.Lock] = None) -> ThreadingHTTPServer:
    loop = host in ("127.0.0.1", "localhost", "::1")
    if not loop and not token:
        raise ValueError("127.0.0.1 以外で待ち受けるときは --token-file(認証トークン)が必須です")
    lk = lock or threading.Lock()          # 意味地図・探索の状態を持つので、要求は 1 つずつ処理する

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):          # アクセスログを出さない(画像・指示文を残さない)
            pass

        def _send(self, code: int, obj: dict):
            b = json.dumps(_jsonable(obj), ensure_ascii=False).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)

        def _auth(self) -> bool:
            if not token:
                return True
            got = self.headers.get("X-Token", "")
            return hmac.compare_digest(got.encode(), token.encode())

        def do_GET(self):
            if self.path == "/health":
                return self._send(200, {"ok": True})
            self._send(404, {"error": "not found"})

        def do_POST(self):
            if not self._auth():
                return self._send(403, {"error": "forbidden"})
            pre = "/v1/goto/"
            if not self.path.startswith(pre) or self.path[len(pre):] not in OPS:
                return self._send(404, {"error": "unknown op"})
            n = int(self.headers.get("Content-Length", "0"))
            if n <= 0 or n > MAX_BODY:
                return self._send(413, {"error": "bad size"})
            try:
                body = _unjson(json.loads(self.rfile.read(n)))
            except ValueError:
                return self._send(400, {"error": "bad json"})
            with lk:
                try:
                    out = service.handle(self.path[len(pre):], body)
                except Exception as e:     # サーバー内部の失敗は内容を返さない(指示文・画像を含みうる)
                    return self._send(500, {"error": type(e).__name__})
            out.pop("_compute_s", None)
            self._send(200, out)

    srv = ThreadingHTTPServer((host, port), H)
    if certfile:
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        ctx.load_cert_chain(certfile, keyfile)
        srv.socket = ctx.wrap_socket(srv.socket, server_side=True)
    return srv
