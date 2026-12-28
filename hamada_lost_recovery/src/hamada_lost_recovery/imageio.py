"""画像の受け取り。パス / bytes / PIL / numpy(H,W,3 RGB) / base64 文字列 → PIL RGB。"""
from __future__ import annotations

import base64
import io
from pathlib import Path

import numpy as np
from PIL import Image


def to_pil(img) -> Image.Image:
    if isinstance(img, Image.Image):
        return img.convert("RGB")
    if isinstance(img, (bytes, bytearray)):
        return Image.open(io.BytesIO(bytes(img))).convert("RGB")
    if isinstance(img, np.ndarray):
        a = np.asarray(img)
        if a.ndim != 3 or a.shape[2] not in (3, 4):
            raise ValueError("numpy 画像は (H, W, 3) の RGB")
        return Image.fromarray(a[:, :, :3].astype(np.uint8), "RGB")
    if isinstance(img, (str, Path)):
        s = str(img)
        if len(s) > 512 and not Path(s).exists():          # base64 文字列とみなす
            return to_pil(base64.b64decode(s))
        with Image.open(s) as im:
            return im.convert("RGB")
    raise TypeError(f"画像の形式が分かりません: {type(img)}")


def png_data_url(im: Image.Image, size=None) -> str:
    """VLM に送る形(vlm_service.py と同じ: 指定サイズへ resize → PNG → data URL)。"""
    if size is not None:
        im = im.resize(tuple(size))
    b = io.BytesIO()
    im.save(b, "PNG")
    return "data:image/png;base64," + base64.b64encode(b.getvalue()).decode()
