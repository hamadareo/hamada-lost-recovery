"""語彙(日本語・英語の言い換え → 正規名)。tune の指示文と開発用の例から作る。val / frozen の指示文は書いた後に見て変えない。

label: 正規名 / kind: object|sign|person|place / texts: 標識の文字の候補(照合は大文字小文字・空白を無視)/ words: 指示文での言い方。
"""
from __future__ import annotations

import re
import unicodedata
from typing import Dict, List, Optional, Tuple

COLORS: Dict[str, List[str]] = {
    "red": ["赤", "あか", "レッド", "red"], "blue": ["青", "あお", "ブルー", "blue"], "green": ["緑", "みどり", "グリーン", "green"],
    "yellow": ["黄", "き", "イエロー", "yellow"], "white": ["白", "しろ", "ホワイト", "white"], "black": ["黒", "くろ", "ブラック", "black"],
    "orange": ["オレンジ", "橙", "だいだい", "orange"], "purple": ["紫", "むらさき", "パープル", "purple"], "gray": ["灰", "グレー", "灰色", "gray", "grey"],
    "brown": ["茶", "茶色", "ブラウン", "brown"], "pink": ["ピンク", "桃", "pink"],
}
COLOR_NAMES = tuple(COLORS)

# label -> dict(kind, texts, words)
LEXICON: Dict[str, dict] = {
    "box": dict(kind="object", texts=[], words=["段ボール", "ダンボール", "ボックス", "箱", "コンテナ", "crate", "cardboard box", "box"]),
    "fire_extinguisher": dict(kind="object", texts=["FIRE EXTINGUISHER", "消火器"], words=["消火器", "fire extinguisher", "extinguisher"]),
    "trash_bin": dict(kind="object", texts=[], words=["ゴミ箱", "ごみ箱", "くずかご", "ダストボックス", "trash can", "trash bin", "garbage can", "wastebasket", "bin", "trash"]),
    "chair": dict(kind="object", texts=[], words=["椅子", "イス", "いす", "チェア", "chair"]),
    "table": dict(kind="object", texts=[], words=["テーブル", "机", "デスク", "table", "desk"]),
    "plant": dict(kind="object", texts=[], words=["観葉植物", "植木", "鉢植え", "植物", "plant"]),
    "shelf": dict(kind="object", texts=[], words=["棚", "ラック", "shelf", "shelves", "rack"]),
    "pallet": dict(kind="object", texts=[], words=["パレット", "pallet"]),
    "whiteboard": dict(kind="object", texts=[], words=["ホワイトボード", "whiteboard"]),
    "locker": dict(kind="object", texts=[], words=["ロッカー", "locker"]),
    "aisle": dict(kind="sign", texts=["AISLE"], words=["通路", "aisle"]),
    "toilet": dict(kind="sign", texts=["TOILET", "WC", "RESTROOM", "トイレ", "お手洗い", "化粧室", "LAVATORY"], words=["お手洗い", "化粧室", "トイレ", "便所", "restroom", "toilet", "lavatory", "washroom", "wc"]),
    "exit": dict(kind="sign", texts=["EXIT", "非常口", "出口"], words=["非常口", "出口", "emergency exit", "exit"]),
    "first_aid": dict(kind="sign", texts=["FIRST AID", "救護室", "救急"], words=["救護室", "救急", "first aid"]),
    "elevator": dict(kind="sign", texts=["ELEVATOR", "エレベーター", "LIFT"], words=["エレベーター", "エレベータ", "elevator", "lift"]),
    "stairs": dict(kind="sign", texts=["STAIRS", "階段"], words=["階段", "stairs", "staircase"]),
    "office": dict(kind="sign", texts=["OFFICE", "事務室"], words=["事務室", "オフィス", "office"]),
    "cafe": dict(kind="sign", texts=["CAFE", "カフェ"], words=["カフェ", "cafe", "café"]),
    "reception": dict(kind="sign", texts=["RECEPTION", "受付"], words=["受付", "reception"]),
    "no_entry": dict(kind="sign", texts=["NO ENTRY", "立入禁止", "立ち入り禁止"], words=["立入禁止", "立ち入り禁止", "進入禁止", "no entry"]),
    "danger": dict(kind="sign", texts=["DANGER", "危険"], words=["危険", "danger"]),
    "person": dict(kind="person", texts=[], words=["作業員", "男の人", "女の人", "男性", "女性", "人", "方", "person", "people", "man", "woman", "guy", "someone", "him", "her"]),
    "home": dict(kind="place", texts=[], words=["持ち場", "ホーム", "充電ステーション", "充電器", "元の場所", "home", "station", "dock", "starting point"]),
}
SIGN_WORDS = ["標識", "サイン", "看板", "表示", "案内板", "プレート", "sign", "signage", "placard"]
CLOTHES_SHIRT = ["服", "シャツ", "ジャケット", "上着", "コート", "パーカー", "セーター", "制服", "shirt", "jacket", "coat", "top", "hoodie", "sweater", "clothes", "uniform"]
CLOTHES_BAG = ["リュック", "バックパック", "バッグ", "かばん", "鞄", "荷物", "backpack", "bag", "rucksack"]
CLOTHES_HAT = ["帽子", "ヘルメット", "キャップ", "hat", "cap", "helmet"]

_ROOM_RE = re.compile(r"(?:room|rm\.?|部屋|号室)?\s*(\d{2,4})\s*(?:号室|号|番)|(?:room|rm\.?)\s*(\d{2,4})|(\d{2,4})\s*(?:room)", re.I)


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", s)).strip().lower()


def is_ja(s: str) -> bool:
    return any("぀" <= c <= "ヿ" or "一" <= c <= "鿿" for c in s)


def canon_color(w: Optional[str]) -> Optional[str]:
    if not w:
        return None
    w = norm(w)
    for c, ws in COLORS.items():
        if w == c or w in [norm(x) for x in ws]:
            return c
    return None


def canon_label(w: Optional[str]) -> Tuple[Optional[str], Optional[str]]:
    """言い方(日英)→ (正規ラベル, kind)。分からなければ (None, None)。"""
    if not w:
        return None, None
    n = norm(w).replace(" ", "_")
    if n in LEXICON:
        return n, LEXICON[n]["kind"]
    nn = norm(w)
    best = None
    for lab, d in LEXICON.items():
        for x in d["words"]:
            if norm(x) == nn:
                return lab, d["kind"]
        for x in d["words"]:
            if len(norm(x)) >= 3 and norm(x) in nn and (best is None or len(norm(x)) > best[0]):
                best = (len(norm(x)), lab, d["kind"])
    if best:
        return best[1], best[2]
    return None, None


def room_texts(s: str) -> Optional[List[str]]:
    m = _ROOM_RE.search(norm(s))
    if not m:
        return None
    n = next(g for g in m.groups() if g)
    return [f"ROOM {n}", n, f"{n}号室"]


def texts_for(label: str) -> List[str]:
    return list(LEXICON.get(label, {}).get("texts", []))


def text_match(a: str, b: str) -> bool:
    """標識の文字の照合(空白・記号・大文字小文字を無視。部分一致は両側 3 文字以上のときだけ)。"""
    x = re.sub(r"[\s\-_.,:;/]+", "", norm(a)); y = re.sub(r"[\s\-_.,:;/]+", "", norm(b))
    if not x or not y:
        return False
    if x == y:
        return True
    if len(x) >= 3 and len(y) >= 3 and (x in y or y in x):
        return True
    return False
