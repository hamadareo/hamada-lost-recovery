"""ローカル VLM/LLM の呼び出し口(OpenAI 互換 = vLLM)。サーバー側で動く。画像はメモリ上で JPEG にして送るだけ(ディスクに書かない)。"""
from __future__ import annotations

import base64
import io
import json
import urllib.request
from typing import Callable, List, Optional


def jpeg_data_url(image, max_side: int = 640, quality: int = 85) -> str:
    """image: PIL か numpy(H,W,3)。縮小 + JPEG 圧縮してデータ URL にする(ロボット側でもサーバー側でも使う)。"""
    from PIL import Image
    import numpy as np
    im = image if isinstance(image, Image.Image) else Image.fromarray(np.asarray(image)[:, :, :3].astype("uint8"))
    im = im.convert("RGB")
    if max(im.size) > max_side:
        k = max_side / max(im.size)
        im = im.resize((round(im.size[0] * k), round(im.size[1] * k)))
    b = io.BytesIO()
    im.save(b, "JPEG", quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(b.getvalue()).decode()


class OpenAIChat:
    """/chat/completions。thinking なし・temperature 0。image があれば最後の user メッセージに付ける。"""

    def __init__(self, url: str, model: str, timeout: float = 60.0, max_tokens: int = 700, api_key: Optional[str] = None, max_side: int = 640, extra: Optional[dict] = None):
        self.url = url.rstrip("/") + "/chat/completions"
        self.model, self.timeout, self.max_tokens, self.api_key, self.max_side = model, timeout, max_tokens, api_key, max_side
        self.extra = extra or {}
        self.calls = 0
        self.last_latency_s = 0.0

    def chat(self, messages: List[dict], image=None, max_tokens: Optional[int] = None, max_side: Optional[int] = None) -> str:
        import time
        msgs = [dict(m) for m in messages]
        if image is not None:
            last = msgs[-1]
            last["content"] = [{"type": "image_url", "image_url": {"url": jpeg_data_url(image, max_side or self.max_side)}},
                               {"type": "text", "text": last["content"] if isinstance(last["content"], str) else json.dumps(last["content"])}]
        body = {"model": self.model, "messages": msgs, "max_tokens": max_tokens or self.max_tokens, "temperature": 0,
                "chat_template_kwargs": {"enable_thinking": False}, **self.extra}
        h = {"Content-Type": "application/json"}
        if self.api_key:
            h["Authorization"] = "Bearer " + self.api_key
        t0 = time.time()
        req = urllib.request.Request(self.url, json.dumps(body).encode(), h)
        o = json.load(urllib.request.urlopen(req, timeout=self.timeout))
        self.calls += 1
        self.last_latency_s = time.time() - t0
        return o["choices"][0]["message"]["content"]


class MockChat:
    """試験用。fn(messages, image) -> str。"""

    def __init__(self, fn: Callable):
        self.fn, self.calls = fn, 0

    def chat(self, messages, image=None, max_tokens=None) -> str:
        self.calls += 1
        return self.fn(messages, image)
