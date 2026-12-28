"""サーバーを呼ぶクライアント(標準ライブラリ + numpy だけ。Jetson に余計なものを入れない)。
通信断・遅延・サーバーのエラーのときは、規定時間内に fallback=True の結果(姿勢なし)を返し、呼び出し側は LiDAR だけで続けられる
(vlm_gloc の serving/client.py と同じ考え方)。"""
from __future__ import annotations

import base64
import json
import time
import urllib.error
import urllib.request
from typing import Optional

from .imageio import to_pil
from .types import initialpose_dict


class RemoteResult(dict):
    """サーバーの JSON(LocalizeResult.to_dict と同じキー)。.pose / .ok / .fallback で読める。"""
    @property
    def pose(self):
        p = self.get("pose")
        return None if not p else (p["x"], p["y"], p["yaw"])

    @property
    def fallback(self) -> bool:
        return bool(self.get("fallback"))

    @property
    def ok(self) -> bool:
        return self.pose is not None

    def initialpose(self, **kw):
        return None if self.pose is None else initialpose_dict(self.pose, **kw)


class HamadaLostRecoveryClient:
    def __init__(self, url: str, token: Optional[str] = None, timeout: float = 10.0, model: Optional[str] = None, jpeg_quality: int = 85):
        self.url, self.token, self.timeout, self.model, self.q = url.rstrip("/"), token, timeout, model, jpeg_quality

    def _encode(self, image) -> Optional[str]:
        if image is None:
            return None
        if isinstance(image, (bytes, bytearray)):
            return base64.b64encode(bytes(image)).decode()
        import io
        b = io.BytesIO()
        to_pil(image).save(b, "JPEG", quality=self.q)
        return base64.b64encode(b.getvalue()).decode()

    def localize(self, image=None, scan=None, prior_pose=None, **kw) -> RemoteResult:
        from .types import Scan
        t0 = time.perf_counter()
        body = {"image_b64": self._encode(image), "prior_pose": None if prior_pose is None else list(prior_pose), **kw}
        if scan is not None:
            body["scan"] = scan if isinstance(scan, (list, dict)) else Scan.from_any(scan).to_dict()
        if self.model:
            body.setdefault("model", self.model)
        h = {"Content-Type": "application/json"}
        if self.token:
            h["X-Token"] = self.token
        try:
            req = urllib.request.Request(self.url + "/v1/localize", json.dumps(body).encode(), h)
            r = RemoteResult(json.load(urllib.request.urlopen(req, timeout=self.timeout)))
            r["round_trip_ms"] = round((time.perf_counter() - t0) * 1000, 1)
            return r
        except (urllib.error.URLError, TimeoutError, OSError, ValueError) as e:
            return RemoteResult({"fallback": True, "route": "none", "pose": None, "candidates": [], "vlm_called": False,
                                 "error": f"{type(e).__name__}: {str(e)[:120]}", "reason": "サーバーに届かないので LiDAR だけで続ける",
                                 "round_trip_ms": round((time.perf_counter() - t0) * 1000, 1)})
