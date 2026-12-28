"""VLM の呼び出し口。OpenAI 互換サーバー(vLLM)/ 同じプロセス内の transformers+peft / 試験用の偽物。"""
from __future__ import annotations

import json
import math
import time
import urllib.error
import urllib.request
from typing import Optional

from .imageio import png_data_url


def parse_answer(text: str, k: int = 5) -> Optional[dict]:
    """experiments/evaluation/lora_eval.parse(explore/demo/vlm_service.parse_answer)と同じ検査。形式が正しければ dict、違えば None。"""
    i, j = text.find("{"), text.rfind("}")
    if i < 0 or j < i:
        return None
    try:
        d = json.loads(text[i:j + 1])
        ch = d["choice"]
        if isinstance(ch, bool) or not isinstance(ch, int) or not 0 <= ch <= k:
            return None
        for key in ("x", "y", "yaw_deg"):
            if isinstance(d[key], bool) or not isinstance(d[key], (int, float)) or not math.isfinite(d[key]):
                return None
        return d
    except (ValueError, KeyError, TypeError):
        return None


# 学習と同じ書式(vlm_gloc の training/data.py の PROMPT_HEAD / format_candidates / build_prompt)。変えると学習時と食い違う。
PROMPT_HEAD = ("これはロボットのカメラ画像です。次の候補位置のうち、画像を撮った位置に最も近いものを選んでください。"
               "どれも違うときは choice を 0 にしてください。最後に、画像を撮った位置を x, y(メートル)と向き(度)で答えてください。"
               "JSON だけで答えること。\n")


def format_candidates(cands) -> str:
    return "\n".join(f"候補{i}: x={x:.2f} m, y={y:.2f} m, 向き={math.degrees(yaw):.0f} 度" for i, (x, y, yaw) in enumerate(cands, 1))


def build_prompt(cands) -> str:
    return PROMPT_HEAD + format_candidates(cands)


class OpenAIBackend:
    """vLLM などの OpenAI 互換サーバー(/chat/completions)。LoRA は --lora-modules の名前を model に指定する。
    explore/demo/vlm_service.py と同じ要求(画像 1 枚 + プロンプト、temperature 0、thinking なし)。"""
    kind = "openai"

    def __init__(self, url: str, model: str, timeout: float = 60.0, max_tokens: int = 64, api_key: Optional[str] = None):
        self.url = url.rstrip("/") + "/chat/completions"
        self.model, self.timeout, self.max_tokens, self.api_key = model, timeout, max_tokens, api_key

    def generate(self, image, prompt: str, image_size) -> dict:
        body = {"model": self.model, "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": png_data_url(image, image_size)}}, {"type": "text", "text": prompt}]}],
            "max_tokens": self.max_tokens, "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}}
        h = {"Content-Type": "application/json"}
        if self.api_key:
            h["Authorization"] = "Bearer " + self.api_key
        req = urllib.request.Request(self.url, json.dumps(body).encode(), h)
        o = json.load(urllib.request.urlopen(req, timeout=self.timeout))
        return {"raw": o["choices"][0]["message"]["content"], "tokens": o.get("usage", {}).get("completion_tokens")}


class HFBackend:
    """同じプロセスの中で transformers + peft で動かす(サーバー不要。GPU メモリは 4B で約 9 GB)。
    読み込み・推論は vlm_gloc の training/infer_bench.py / lora_eval.py と同じ手順(LoRA を重みに統合して貪欲に生成)。"""
    kind = "hf"

    def __init__(self, base: str, adapter: Optional[str], device: str = "cuda", max_tokens: int = 64):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor
        self.torch, self.device, self.max_tokens = torch, device, max_tokens
        self.proc = AutoProcessor.from_pretrained(base)
        m = AutoModelForImageTextToText.from_pretrained(base, dtype=torch.bfloat16).to(device)
        if adapter:
            from peft import PeftModel
            m = PeftModel.from_pretrained(m, adapter).merge_and_unload()
        self.model = m.eval()

    def generate(self, image, prompt: str, image_size) -> dict:
        torch = self.torch
        img = image.resize(tuple(image_size))
        msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
        text = self.proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, enable_thinking=False)
        inp = self.proc(text=[text], images=[img], return_tensors="pt").to(self.device)
        with torch.no_grad():
            out = self.model.generate(**inp, max_new_tokens=self.max_tokens, do_sample=False)
        n0 = inp["input_ids"].shape[1]
        return {"raw": self.proc.batch_decode(out[:, n0:], skip_special_tokens=True)[0], "tokens": int(out.shape[1] - n0)}


class MockBackend:
    """試験用。fn(prompt) -> 応答文字列。既定は「候補 1 を選び、その座標を答える」(プロンプトから座標を読む)。"""
    kind = "mock"

    def __init__(self, fn=None, delay_s: float = 0.0):
        self.fn, self.delay_s, self.calls = fn, delay_s, 0

    def generate(self, image, prompt: str, image_size) -> dict:
        import re
        self.calls += 1
        if self.delay_s:
            time.sleep(self.delay_s)
        if self.fn is not None:
            return {"raw": self.fn(prompt), "tokens": 0}
        m = re.search(r"候補1: x=(-?[\d.]+) m, y=(-?[\d.]+) m, 向き=(-?\d+) 度", prompt)
        if not m:
            return {"raw": "{}", "tokens": 0}
        x, y, yaw = float(m.group(1)), float(m.group(2)), int(m.group(3)) % 360
        return {"raw": json.dumps({"choice": 1, "x": x, "y": y, "yaw_deg": yaw}), "tokens": 20}
