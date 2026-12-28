"""ロボット ↔ サーバーの通信。HttpTransport(実運用: トークン + TLS または VPN)と InProcessTransport(評価用: 遅延・欠落・切断を注入)。
画像はロボット側で縮小 + JPEG 圧縮して送る。サーバーは保存しない。"""
from __future__ import annotations

import base64
import io
import ipaddress
import json
import random
import time
import urllib.parse
import urllib.request
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

from .link import LinkError


def encode_image(image, max_side: int = 640, quality: int = 80) -> bytes:
    """numpy(H,W,3) / PIL → 縮小して JPEG の bytes(メモリ上のみ)。"""
    from PIL import Image
    im = image if isinstance(image, Image.Image) else Image.fromarray(np.asarray(image)[:, :, :3].astype("uint8"))
    im = im.convert("RGB")
    if max(im.size) > max_side:
        k = max_side / max(im.size)
        im = im.resize((round(im.size[0] * k), round(im.size[1] * k)))
    b = io.BytesIO()
    im.save(b, "JPEG", quality=quality)
    return b.getvalue()


def decode_image(b: bytes) -> np.ndarray:
    from PIL import Image
    return np.asarray(Image.open(io.BytesIO(b)).convert("RGB"))


def _jsonable(o):
    if isinstance(o, dict):
        return {k: _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return [None if not np.isfinite(v) else float(v) for v in o.ravel().tolist()] if o.ndim == 1 else o.tolist()
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, bytes):
        return {"__b64__": base64.b64encode(o).decode()}
    return o


def _unjson(o):
    if isinstance(o, dict):
        if set(o) == {"__b64__"}:
            return base64.b64decode(o["__b64__"])
        return {k: _unjson(v) for k, v in o.items()}
    if isinstance(o, list):
        return [_unjson(v) for v in o]
    return o


class InProcessTransport:
    """サーバー(GotoService)を同じプロセスで呼ぶ。模擬の時間で遅延(片道)・欠落・切断窓を注入する。
    call(op, payload, t_now, deadline_s) -> (response, elapsed_s)。失敗は LinkError(elapsed = 待った時間)を投げる。"""

    def __init__(self, service, one_way_s: float = 0.0, drop_p: float = 0.0, outages: Optional[List[Tuple[float, float]]] = None, seed: int = 0,
                 bandwidth_Bps: float = 2.0e6, extra_compute_s: Optional[Dict[str, float]] = None, resp_drop_p: float = 0.0):
        self.service, self.one_way_s, self.drop_p = service, one_way_s, drop_p
        self.outages = list(outages or [])
        self.rng = random.Random(seed)
        self.bw = bandwidth_Bps
        self.extra = extra_compute_s or {}
        self.resp_drop_p = resp_drop_p            # サーバーが処理したあとに応答が失われる確率(既定 0)。要求の重複実行の確認用
        self.stats = {"calls": 0, "dropped": 0, "outage": 0, "bytes_up": 0, "ok": 0, "resp_dropped": 0}
        self.real_time = False

    def down(self, t: float) -> bool:
        return any(a <= t < b for a, b in self.outages)

    def call(self, op: str, payload: dict, t_now: float, deadline_s: float = 8.0, ack_s: Optional[float] = None):
        """ack_s: 要求が届かないこと(切断・欠落)を検出するまでの時間(接続・受領の短い締め切り)。None なら deadline_s(従来)。"""
        self.stats["calls"] += 1
        lost_after = deadline_s if not ack_s else min(ack_s, deadline_s)
        if self.down(t_now):
            self.stats["outage"] += 1
            e = LinkError("outage"); e.elapsed = lost_after
            raise e
        if self.rng.random() < self.drop_p:
            self.stats["dropped"] += 1
            e = LinkError("dropped"); e.elapsed = lost_after
            raise e
        pl = dict(payload)
        up = 0
        if "image" in pl and pl["image"] is not None and not isinstance(pl["image"], bytes):
            pl["image"] = encode_image(pl["image"])
        if isinstance(pl.get("image"), bytes):
            up += len(pl["image"])
        up += len(json.dumps(_jsonable({k: v for k, v in pl.items() if k != "image"})))
        self.stats["bytes_up"] += up
        resp = self.service.handle(op, pl)
        if self.resp_drop_p > 0 and self.rng.random() < self.resp_drop_p:      # 処理は済んだが応答が届かない
            self.stats["resp_dropped"] += 1
            e = LinkError("resp_dropped"); e.elapsed = deadline_s
            raise e
        compute = float(resp.pop("_compute_s", 0.0)) + self.extra.get(op, 0.0)
        elapsed = 2 * self.one_way_s + up / self.bw + compute
        if self.down(t_now + elapsed / 2):      # 要求の往復の途中で切れた
            self.stats["outage"] += 1
            e = LinkError("outage_mid"); e.elapsed = deadline_s
            raise e
        self.stats["ok"] += 1
        return resp, elapsed


def check_url_security(url: str, allow_insecure: bool = False) -> None:
    """平文 http で送ってよいのは、loopback と私的/VPN アドレス(RFC1918・Tailscale の 100.64/10・リンクローカル)だけ。"""
    u = urllib.parse.urlparse(url)
    if u.scheme == "https":
        return
    if u.scheme != "http":
        raise ValueError(f"未対応のスキーム: {u.scheme}")
    host = u.hostname or ""
    try:
        ip = ipaddress.ip_address(host)
        ok = ip.is_loopback or ip.is_private or ip in ipaddress.ip_network("100.64.0.0/10")
    except ValueError:
        ok = host in ("localhost",) or host.endswith(".ts.net")
    if not ok and not allow_insecure:
        raise ValueError("平文 http は loopback と私的/VPN アドレスにだけ使えます。インターネット越しは https(TLS)か VPN を使ってください")


class HttpTransport:
    """実運用。POST {url}/v1/goto/<op>。ヘッダー X-Token。画像は base64(JPEG)。締め切りは接続・応答の合計。"""

    def __init__(self, url: str, token: Optional[str] = None, allow_insecure: bool = False, cafile: Optional[str] = None):
        check_url_security(url, allow_insecure)
        self.url, self.token, self.cafile = url.rstrip("/"), token, cafile
        self.real_time = True
        self.stats = {"calls": 0, "ok": 0, "bytes_up": 0}

    def call(self, op: str, payload: dict, t_now: float = 0.0, deadline_s: float = 8.0, ack_s: Optional[float] = None):
        # ack_s は現状ヒント(urllib では接続と応答の締め切りを分けられないため、deadline_s だけを使う)
        pl = dict(payload)
        if "image" in pl and pl["image"] is not None and not isinstance(pl["image"], bytes):
            pl["image"] = encode_image(pl["image"])
        body = json.dumps(_jsonable(pl)).encode()
        h = {"Content-Type": "application/json"}
        if self.token:
            h["X-Token"] = self.token
        req = urllib.request.Request(f"{self.url}/v1/goto/{op}", body, h)
        self.stats["calls"] += 1
        self.stats["bytes_up"] += len(body)
        t0 = time.time()
        try:
            ctx = None
            if self.cafile:
                import ssl
                ctx = ssl.create_default_context(cafile=self.cafile)
            o = json.load(urllib.request.urlopen(req, timeout=deadline_s, context=ctx))
        except Exception as e:      # 接続拒否・タイムアウト・HTTP エラーはすべて通信失敗として扱う
            err = LinkError(f"{type(e).__name__}: {e}")
            err.elapsed = time.time() - t0
            raise err
        self.stats["ok"] += 1
        return _unjson(o), time.time() - t0
