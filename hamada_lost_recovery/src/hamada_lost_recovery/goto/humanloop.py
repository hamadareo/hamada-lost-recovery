"""計画 12: 聞き返しの後に人が自然言語で現在地を伝える流れ(模擬の人の発話と、人の言葉 → 候補領域の解釈)。
- Gazetteer: 既存の意味地図(survey で溜めた標識の文字と位置)から、場所の名簿を作る。resolve(発話) → Region(候補領域)か None。
  規則だけ(LLM なし): 標識の文字そのまま、「N 番の通路」「N 号室」、総称(通路・部屋・出口・救護・置き場)。
- make_utterance: 模擬の人の発話。カテゴリ exact(正確な場所名)/ vague(曖昧な説明)/ wrong(間違った場所名 = 誤情報)/ irrelevant(無関係)。
  人は本当のロボット位置を知っている想定なので、LocEnv.speak() の内部から呼ぶ(評価スクリプトは姿勢を持たない)。
人の言葉は候補の絞り込みにだけ使う。確信するかどうかは LiDAR の一致度だけで決める(LocGuard)。"""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from typing import List, Optional, Tuple

R_EXACT = 6.0      # 標識の文字そのままのとき、標識から何 m 以内を候補領域とするか(「〇〇の近く」= 6 m 以内)
R_GENERIC = 5.0    # 総称(通路など)のとき
NEAR_M = 6.0       # 模擬の人が「近く」と言って名前を挙げる目印の最大距離


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", str(s).strip().upper())


@dataclass
class Region:
    centers: List[Tuple[float, float, float]]          # (x, y, 半径)

    def contains(self, p) -> bool:
        return any(math.hypot(p[0] - cx, p[1] - cy) <= r for cx, cy, r in self.centers)


class Gazetteer:
    def __init__(self, entries):
        self.entries = [(_norm(t), float(x), float(y)) for t, x, y in entries if t]

    @classmethod
    def from_survey_map(cls, path):
        d = json.load(open(path))
        return cls([(o.get("text"), o["x"], o["y"]) for o in d["objects"] if o.get("kind") == "sign" and o.get("text")])

    def _by(self, pred):
        return [(x, y) for t, x, y in self.entries if pred(t)]

    def resolve(self, utt: Optional[str]) -> Optional[Region]:
        if not utt:
            return None
        u = _norm(utt)
        centers: List[Tuple[float, float, float]] = []
        used = False
        texts = sorted({t for t, _, _ in self.entries if 3 <= len(t) <= 24}, key=lambda t: -len(t))
        rest = u
        for t in texts:
            if t in rest:
                used = True
                centers += [(x, y, R_EXACT) for x, y in self._by(lambda q, t=t: q == t)]
                rest = rest.replace(t, " ")
        for n in re.findall(r"(\d+)\s*番(?:目)?(?:の)?通路", utt):
            used = True
            centers += [(x, y, R_EXACT) for x, y in self._by(lambda q, n=n: q == f"AISLE {n}")]
        for n in re.findall(r"(\d+)\s*(?:号)?室", utt):
            used = True
            centers += [(x, y, R_EXACT) for x, y in self._by(lambda q, n=n: q == f"ROOM {n}")]
        if not used:                                   # 総称は、具体的な名前が無いときだけ
            if "通路" in utt:
                centers += [(x, y, R_GENERIC) for x, y in self._by(lambda q: q.startswith("AISLE"))]
            if "部屋" in utt:
                centers += [(x, y, R_GENERIC) for x, y in self._by(lambda q: q.startswith("ROOM"))]
            if "出口" in utt or "非常口" in utt:
                centers += [(x, y, R_GENERIC) for x, y in self._by(lambda q: q in ("EXIT", "非常口", "EMERGENCY EXIT"))]
            if "救護" in utt:
                centers += [(x, y, R_GENERIC) for x, y in self._by(lambda q: q == "FIRST AID")]
            if "置き場" in utt or "ロット" in utt:
                centers += [(x, y, R_GENERIC) for x, y in self._by(lambda q: q.startswith("LOT"))]
        return Region(centers) if centers else None


EXACT_T = ["いまは{t}の近くです。", "{t}の前にいます。", "ここは{t}のあたりだよ。", "{t}の横です。"]
IRRELEVANT = ["今日はいい天気ですね。", "了解です、ありがとう。", "さっきの荷物はどうなりましたか。", "えっと、ちょっと待ってください。", "お昼はもう食べましたか。"]


def _named(signs):
    """人が場所の名前として挙げる目印(通路・出口・救護・部屋・ゾーンなど。箱の札は挙げない)。"""
    return [s for s in signs if s.get("text") and len(str(s["text"])) <= 20 and s.get("kind") != "box_label"]


def make_utterance(category: str, pose, signs, rng, turn: int = 0) -> str:
    """signs: world の標識(text, x, y)。pose: 本当のロボット位置(この関数は LocEnv の中からだけ呼ぶ)。"""
    named = _named(signs)
    dist = lambda s: math.hypot(s["x"] - pose[0], s["y"] - pose[1])
    near = [s for s in sorted(named, key=dist) if dist(s) <= NEAR_M]
    if category == "irrelevant" or not named:
        return rng.choice(IRRELEVANT)
    if category == "wrong":
        near_txt = {s["text"] for s in near}
        far = [s for s in named if dist(s) >= 8.0 and s["text"] not in near_txt] or [s for s in named if dist(s) >= 8.0 and s["text"] != (near[0]["text"] if near else None)] or named[-1:]
        return rng.choice(EXACT_T).format(t=rng.choice(far)["text"])
    if not near:
        return "このあたりには目立つものがありません。"
    if category == "exact":
        return rng.choice(EXACT_T).format(t=near[0]["text"])
    if category == "vague":
        t = str(near[0]["text"]).upper()
        if t.startswith("AISLE"):
            return "通路の途中です。"
        if t.startswith("ROOM"):
            return "どこかの部屋の前です。"
        if t.startswith("LOT"):
            return "置き場のあたりです。"
        if t in ("EXIT", "非常口", "EMERGENCY EXIT"):
            return "出口の近くです。"
        if t == "FIRST AID":
            return "救護の近くです。"
        return "倉庫の奥のほうです。"
    return rng.choice(IRRELEVANT)
