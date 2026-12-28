"""計画 13: 局所 VLM(r4 LoRA 9B)で、画像に写った標識の文字を読む(画像は保存しない。文字のリストだけを返す)。
検出(P3 のリスト)→ 標識の枠ごとに crop を切って再読(reread_box_text。読めなければ null)。null・誤読は呼び出し側が無視する(確信には、候補の標識の文字との一致が 2 回要る)。"""
from __future__ import annotations

import time

from .grounding import Grounder, reread_box_text


class SignReader:
    def __init__(self, vlm, cam, prompt: str = "P3"):
        self.vlm, self.cam = vlm, cam
        self.g = Grounder(vlm, cam, prompt=prompt)
        self.g.tiles = False
        self.stats = {"views": 0, "vlm_calls": 0, "latency_s": 0.0, "sign_boxes": 0, "texts": 0}

    def __call__(self, image):
        t0 = time.time()
        out = []
        self.stats["views"] += 1
        try:
            dets = self.g.detect(image)
            self.stats["vlm_calls"] += 1
            for d in dets:
                if d.kind != "sign":
                    continue
                self.stats["sign_boxes"] += 1
                try:
                    t = reread_box_text(self.vlm, image, d.bbox, self.cam.width, self.cam.height)
                except Exception:                                # noqa: BLE001
                    t = None
                self.stats["vlm_calls"] += 1
                if t:
                    out.append(t)
        except Exception:                                        # noqa: BLE001
            pass
        self.stats["texts"] += len(out)
        self.stats["latency_s"] += time.time() - t0
        return out
