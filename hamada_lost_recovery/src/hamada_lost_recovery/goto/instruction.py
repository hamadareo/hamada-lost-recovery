"""指示の理解: 日本語/英語の自然文 → GoalSpec。規則(辞書 + 正規表現)で決まるものは規則で、足りないときだけローカル LLM(JSON)。
LLM の出力は検証し、壊れていれば規則の結果か「聞き返し」に落とす。LLM が無くても動く(サーバー不達でもロボット側は規則だけで停止・追従解除ができる)。"""
from __future__ import annotations

import json
import re
from typing import List, Optional, Tuple

from . import vocab as V
from .types import INTENTS, KINDS, POLICIES, GoalSpec, TargetSpec

_STOP = re.compile(r"止まれ|止まって|とまって|とまれ|ストップ|やめて|やめろ|中止|キャンセル|取り消|中断|待機解除|\b(stop|cancel|abort|halt|stand down|never ?mind)\b|stop following|追従.*(終|止|やめ)|ついてこなくて")
_FOLLOW = re.compile(r"ついてき|ついて来|付いてき|付いて来|ついていっ|ついて行っ|付いて行|ついていく|ついていけ|追いかけ|追って|追従|後をつけ|後に続|あとをつけ|同行|随伴|follow|go after|chase|tail|accompany|come with|keep up")
_WAIT = re.compile(r"待って|待ってて|待機|待ち合わせ|\bwait\b")
_WHERE = re.compile(r"どこ|どちら|場所を|探して|さがして|見つけて|みつけて|\bwhere\b|find|locate|look for|search for")
_RETURN = re.compile(r"戻って|戻れ|戻る|もどって|帰って|帰れ|戻ってきて|\b(go back|return|come back|get back)\b|back to")
_PATROL = re.compile(r"巡回|順に|順番に|回って|めぐって|ぐるっと|それから|その後|次に|→|\bpatrol\b|in order|one by one|\bthen\b|tour|each of|round")
_INSPECT = re.compile(r"点検|確認して|確認を|チェック|あるか|ありますか|あるかどうか|\binspect|\bcheck\b|is there|are there|make sure|verify")
_GOTO = re.compile(r"行って|いって|行け|向かって|むかって|まで|へ行|に行|のそば|の近く|案内|連れて|つれて|移動|\bgo to\b|\bgo\b|head to|take me|navigate|move to|bring me|walk to|get to|reach|come to|approach|案内して")
_MEM = re.compile(r"さっき|先ほど|さきほど|前に見た|さっきの|さきほどの|見た(?:ばかり|あの)|\b(earlier|just now|last seen|that one|the one (?:we|you|i) saw|previously|again)\b|もう一度|また")
_NEAR = re.compile(r"のそば|の近く|の横|付近|の傍|そばへ|\b(near|next to|beside|close to|by the)\b")
_FRONT = re.compile(r"の前|\b(in front of|front of)\b")
_NEAREST = re.compile(r"一番近い|いちばん近い|最も近い|もっとも近い|近い(?:ほう|方)?の|一番手前|\b(nearest|closest|nearby)\b|近くの|あの|そこの|その|this|that")
_ALL = re.compile(r"全部|すべて|全て|両方|どちらも|\b(all|every|each|both)\b")
_LAST = re.compile(r"最後に見た|最後の|\b(last seen|most recent|latest)\b")
_ANY = re.compile(r"どれでも|どこでも|どれか|\b(any|whichever)\b")
_DEIXIS = re.compile(r"あの|そこの|その|この|あそこの|\b(that|this|the person over there)\b")
_DIST = re.compile(r"(\d+(?:\.\d+)?)\s*(?:m\b|メートル|メーター|ｍ)", re.I)
_GUIDE = re.compile(r"案内役|ガイド|先導|\bguide\b|leader")
_BEHIND = re.compile(r"後ろ|うしろ|後方|\bbehind\b")
_AHEAD = re.compile(r"先に|さきに|先行|\bahead\b|\bfirst\b|\bgo ahead\b")
_SETHOME = re.compile(r"ここを(?:持ち場|ホーム|定位置|待機位置)|(?:持ち場|ホーム|定位置)にして|(?:持ち場|ホーム|定位置)を(?:ここに|登録|設定)|set (?:the )?home|this is (?:your )?home|remember this (?:place|spot) as home")
_WATCH = re.compile(r"見守|見ていて|見張|watch over|keep an eye|stay (?:close|near) (?:to )?(?:him|her|them|the person)")
_QUESTION = re.compile(r"[?？]|どこ|ですか|ますか|\bwhere\b|\bis there\b|\bare there\b")

_CLOTHES_RE = {"shirt": V.CLOTHES_SHIRT, "bag": V.CLOTHES_BAG, "hat": V.CLOTHES_HAT}


def _mentions(t: str) -> List[Tuple[int, int, str, str, List[str]]]:
    """文中の目標の言及を位置つきで返す: (start, end, label, kind, texts)。最長一致・重なりなし。"""
    cands = []
    for lab, d in V.LEXICON.items():
        for w in d["words"]:
            nw = V.norm(w)
            for m in re.finditer(re.escape(nw), t):
                if len(nw) <= 2 and re.fullmatch(r"[a-z]+", nw):
                    # 短い英単語は単語境界を要求(bin, wc, her, him)
                    if (m.start() > 0 and t[m.start() - 1].isalpha()) or (m.end() < len(t) and t[m.end()].isalpha()):
                        continue
                elif re.fullmatch(r"[a-z ]+", nw):
                    if (m.start() > 0 and t[m.start() - 1].isalpha()) or (m.end() < len(t) and t[m.end()].isalpha() and not t[m.end():m.end() + 1] == "s"):
                        continue
                cands.append((m.start(), m.end(), lab, d["kind"], list(d["texts"])))
    for m in V._ROOM_RE.finditer(t):
        n = next(g for g in m.groups() if g)
        cands.append((m.start(), m.end(), "room", "sign", [f"ROOM {n}", n]))
    cands.sort(key=lambda c: (-(c[1] - c[0]), c[0]))
    taken, out = [], []
    for c in cands:
        if all(c[1] <= a or c[0] >= b for a, b in taken):
            taken.append((c[0], c[1])); out.append(c)
    out.sort()
    # 「人」は他の語の中(「人の」「のひと」)に現れすぎるので、色・服の語が前に無く、直前が助詞でないときだけ残す(下で調整)
    return out


def _colors(t: str) -> List[Tuple[int, int, str]]:
    out = []
    for c, ws in V.COLORS.items():
        for w in sorted(ws, key=len, reverse=True):
            nw = V.norm(w)
            for m in re.finditer(re.escape(nw), t):
                # 日本語の 1 字の色(赤・青・黄・白・黒・緑・灰・茶・紫・橙・桃)は直後が「い・色・の・っぽい」のときだけ色とみなす
                if len(nw) == 1 or nw in ("あか", "あお", "しろ", "くろ", "き", "みどり"):
                    nxt = t[m.end():m.end() + 2]
                    if not (nxt.startswith("い") or nxt.startswith("色") or nxt.startswith("の") or nxt.startswith("っぽ")):
                        continue
                    if nw == "き" or nw in ("あか", "あお"):
                        continue
                if re.fullmatch(r"[a-z]+", nw):
                    if (m.start() > 0 and t[m.start() - 1].isalpha()) or (m.end() < len(t) and t[m.end()].isalpha()):
                        continue
                out.append((m.start(), m.end(), c))
    out.sort()
    res, last = [], -1
    for a, b, c in out:
        if a >= last:
            res.append((a, b, c)); last = b
    return res


def _build_targets(t: str) -> List[TargetSpec]:
    ms = _mentions(t)
    cols = _colors(t)
    targets: List[TargetSpec] = []
    used_colors = set()
    for i, (a, b, lab, kind, texts) in enumerate(ms):
        ts = TargetSpec(label=lab, kind=kind, texts=texts if lab != "room" else texts, raw=t[a:b])
        prev_end = ms[i - 1][1] if i > 0 else 0
        seg = t[prev_end:a]
        # 色: 直前の区間(前の言及の後ろから、この言及の前)で、この言及に最も近い色
        near = [(ca, cb, cc) for (ca, cb, cc) in cols if ca >= prev_end and cb <= a]
        if lab == "person":
            # 服・持ち物・帽子の語と色の対応: 「青い服の人」「赤いリュックの人」「in a blue shirt」「with the red backpack」
            for part, words in _CLOTHES_RE.items():
                for w in words:
                    nw = V.norm(w)
                    for m in re.finditer(re.escape(nw), seg):
                        if re.fullmatch(r"[a-z]+", nw) and ((m.start() > 0 and seg[m.start() - 1].isalpha()) or (m.end() < len(seg) and seg[m.end()].isalpha())):
                            continue
                        before = [c for c in near if c[1] <= prev_end + m.start() + 0 and prev_end + m.start() - c[1] <= 4]
                        if before:
                            col = before[-1][2]
                            used_colors.add(before[-1][0])
                            if part == "shirt":
                                ts.color = col
                            else:
                                ts.attrs["bag_color" if part == "bag" else "hat_color"] = col
            nxt_start = ms[i + 1][0] if i + 1 < len(ms) else len(t)
            after = t[b:nxt_start]
            if re.search(r"\b(in|wearing|with|who has|dressed in)\b|を着た|を着て|を持った|を背負った|をかぶった|の服|を着ている", after):
                for part, words in _CLOTHES_RE.items():
                    for w in words:
                        nw = V.norm(w)
                        for m in re.finditer(re.escape(nw), after):
                            if re.fullmatch(r"[a-z]+", nw) and ((m.start() > 0 and after[m.start() - 1].isalpha()) or (m.end() < len(after) and after[m.end()].isalpha())):
                                continue
                            cs = [c for c in cols if c[0] >= b and c[1] <= b + m.start() and b + m.start() - c[1] <= 6]
                            if cs:
                                if part == "shirt" and not ts.color:
                                    ts.color = cs[-1][2]
                                elif part == "bag":
                                    ts.attrs.setdefault("bag_color", cs[-1][2])
                                elif part == "hat":
                                    ts.attrs.setdefault("hat_color", cs[-1][2])
            if not ts.color and not ts.attrs:
                # 色だけ(「青い人」「the blue guy」)
                if near and not any(w in seg for w in V.CLOTHES_BAG + V.CLOTHES_HAT):
                    ts.color = near[-1][2]; used_colors.add(near[-1][0])
            if not ts.color and not ts.attrs and near:
                ts.color = near[-1][2]; used_colors.add(near[-1][0])
        else:
            if near and near[-1][0] not in used_colors and a - near[-1][1] <= 4:
                ts.color = near[-1][2]
                used_colors.add(near[-1][0])
        if lab in ("toilet", "exit", "first_aid", "elevator", "stairs", "office", "cafe", "reception", "no_entry", "danger") and V.norm("") == "":
            pass
        ts.kind = kind
        targets.append(ts)
    # 「人」の語は、助詞の直後の「〜の人」でしか使わない: 「あの人」「青い服の人」「一人」などを含め、そのまま人とする。単独の「人」が他の言及の一部の誤検出は上で重なりなし処理
    # 標識の語があれば kind = sign(「消火器の標識」「トイレの標識」)。ただし対象が物体のままのときは物体の標識として textsを使う
    has_sign_word = any(V.norm(w) in t for w in V.SIGN_WORDS)
    for ts in targets:
        if has_sign_word and ts.kind == "object" and ts.label in V.LEXICON:
            ts.attrs["via"] = "sign"
            ts.texts = V.texts_for(ts.label) or ts.texts
    # 同じ言及の重複を除く(連続で同じラベル・色)
    out = []
    for ts in targets:
        if out and out[-1].label == ts.label and out[-1].color == ts.color and ts.kind == "person":
            continue
        out.append(ts)
    return out


_LABEL_RE = re.compile(r"(?:ラベル|タグ|札|label(?:l?ed)?|tag(?:ged)?|marked)\s*(?:に|が|は|:)?\s*[\"'「『]?\s*([a-z0-9][a-z0-9\- _]*[a-z0-9])\s*[\"'」』]?\s*(?:と書|の|が付|と表示|と|$|\s)", re.I)
_LOT_RE = re.compile(r"\b(lot\s*[a-z]?[-\s]?\d+|[a-z]-?\d{1,4}|no\.?\s*\d+)\b", re.I)
_ORD_RE = re.compile(r"(?:入口|出入口|ドア|エントランス|entrance|door|entry)から\s*(\d+|[一二三四五六七八九十])\s*(?:つ目|番目|個目|列目)|(\d+)(?:st|nd|rd|th)\s+(?:\w+\s+)?(?:from|after)\s+the\s+(?:entrance|door|entry)|(first|second|third|fourth|fifth)\s+(?:\w+\s+)?(?:from|after)\s+the\s+(?:entrance|door|entry)")
_KANJI_NUM = {"一": 1, "二": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9, "十": 10}
_EN_NUM = {"first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5}
_LEVEL_RE = re.compile(r"(上段|一番上|最上段|top shelf|upper|top)|(中段|middle)|(下段|一番下|最下段|bottom shelf|lower|bottom)")
_NEAR_OBJ_RE = re.compile(r"(消火器|非常口|出口|トイレ|ごみ箱|ゴミ箱|机|テーブル|椅子|ホワイトボード|ロッカー|fire extinguisher|exit|toilet|trash can|bin|table|desk|chair|whiteboard|locker)(?:の|に)(?:そば|近く|横|隣)の|(?:next to|near|beside|by) the (fire extinguisher|exit|toilet|trash can|bin|table|desk|chair|whiteboard|locker)")


def _qualifiers(t: str, g: GoalSpec) -> None:
    """絞り込みの修飾(ラベル文字・入口からの序数・段・近くの物)を主目標の attrs に入れる。棚そのものは修飾にして目標から外す。"""
    if not g.targets:
        return
    has_ord, has_lvl = bool(_ORD_RE.search(t)), bool(_LEVEL_RE.search(t))
    if len(g.targets) > 1 and (has_ord or has_lvl):
        non_shelf = [y for y in g.targets if y.label != "shelf"]
        if non_shelf:
            g.targets = non_shelf
    x = g.targets[0]
    m = _NEAR_OBJ_RE.search(t)
    if m and len(g.targets) >= 2:
        w = next(v for v in m.groups() if v)
        lab, _ = V.canon_label(w)
        refs = [y for y in g.targets if y.label == lab]
        others = [y for y in g.targets if y.label != lab]
        if lab and refs and others:
            x = others[-1]
            x.attrs["near_label"] = lab
            g.targets = [x] + [y for y in others if y is not x]
    m = _ORD_RE.search(t)
    if m:
        k = next(v for v in m.groups() if v)
        n = int(k) if k.isdigit() else _KANJI_NUM.get(k, _EN_NUM.get(k.lower(), 0))
        if n:
            x.attrs["ordinal"] = str(n); x.attrs["ordinal_ref"] = "entrance"
            x.attrs["ordinal_of"] = "shelf" if re.search(r"棚|shelf|shelves|rack", t) else x.label
    m = _LEVEL_RE.search(t)
    if m:
        x.attrs["level"] = "top" if m.group(1) else ("middle" if m.group(2) else "bottom")
    m = _LABEL_RE.search(t) or (_LOT_RE.search(t) if re.search(r"ラベル|label|lot|書かれ|書いて|tag", t) else None)
    if m:
        txt = m.group(1).strip().upper()
        if txt and txt not in ("A", "THE"):
            x.attrs["label_text"] = txt


def parse_rules(text: str) -> GoalSpec:
    t = V.norm(text)
    ja = V.is_ja(text)
    g = GoalSpec(language="ja" if ja else "en", source="rule", text=text)
    targets = _build_targets(t)
    # 「持ち場に戻って」「home」: place
    if _STOP.search(t) and not (_FOLLOW.search(t) and not re.search(r"やめ|stop following|止ま|stop|終|ついてこなくて", t)):
        g.intent = "stop"
        g.confidence = 1.0
        if _FOLLOW.search(t):
            g.notes.append("stop_follow")
        return g
    if _SETHOME.search(t):
        g.intent = "set_home"
        return g
    g.targets = targets
    _qualifiers(t, g)
    targets = g.targets
    m = _DIST.search(t)
    dist = float(m.group(1)) if m else None
    g.policy = "ask"
    if _NEAREST.search(t) and not _DEIXIS.search(t) or re.search(r"一番近い|最も近い|nearest|closest", t):
        g.policy = "nearest"
    if _DEIXIS.search(t) and any(x.kind == "person" for x in targets):
        g.policy = "nearest"
    if _ALL.search(t):
        g.policy = "all"
    if _LAST.search(t):
        g.policy = "most_recent"
    if _ANY.search(t):
        g.policy = "nearest"
    mem = bool(_MEM.search(t))
    for x in g.targets:
        x.memory_only = mem and x.kind != "person"
        if _FRONT.search(t):
            x.relation = "front"
        elif _NEAR.search(t):
            x.relation = "near"
    has_person = any(x.kind == "person" for x in targets)
    n_t = len(targets)
    if _WATCH.search(t) and not _FOLLOW.search(t):
        g.intent = "follow"
        p = next((x for x in targets if x.kind == "person"), TargetSpec(label="person", kind="person", raw="person"))
        p.attrs["role"] = "watch"
        g.targets = [p]
        g.follow_distance = dist if dist is not None else 3.0
        g.policy = "nearest" if g.policy == "ask" else g.policy
        return _finish(g)
    if _FOLLOW.search(t) and (has_person or _GUIDE.search(t) or _BEHIND.search(t) or not targets):
        g.intent = "follow"
        if not has_person:
            p = TargetSpec(label="person", kind="person", raw="person")
            g.targets = [x for x in targets if x.kind != "person"] and [p] or [p]
            if _GUIDE.search(t):
                p.attrs["role"] = "guide"
                g.policy = "nearest"
        if dist is not None:
            g.follow_distance = dist
        return _finish(g)
    if _AHEAD.search(t) and _WAIT.search(t):
        g.intent = "wait_at"
        g.targets = [x for x in targets if x.kind != "person"]
        return _finish(g)
    if _WAIT.search(t) and targets and not _GOTO.search(t.replace("待って", "")):
        g.intent = "wait_at"
        g.targets = [x for x in targets if x.kind != "person"] or targets
        return _finish(g)
    if _RETURN.search(t):
        g.intent = "return"
        if not targets:
            g.targets = [TargetSpec(label="home", kind="place", raw="home")]
        elif targets[0].label != "home":
            g.intent = "goto"     # 「さっきの青い箱に戻って」= 記憶の物体へ行く
        return _finish(g)
    if _INSPECT.search(t) and targets and not _GOTO.search(t.replace("まで", "")) or (_INSPECT.search(t) and re.search(r"あるか|ありますか|is there|are there", t) and targets):
        g.intent = "inspect"
        if n_t >= 2 and g.policy == "ask":
            g.policy = "all"
        return _finish(g)
    if _PATROL.search(t) and n_t >= 2:
        g.intent = "patrol"
        g.policy = "all" if g.policy == "ask" else g.policy
        return _finish(g)
    if _WHERE.search(t) and targets and not re.search(r"行って|いって|向かって|連れて|案内して|まで|go to|take me", t):
        g.intent = "where"
        return _finish(g)
    if targets and (_GOTO.search(t) or _MEM.search(t) or n_t == 1):
        g.intent = "goto"
        if n_t >= 2 and g.policy == "ask" and _ANY.search(t):
            g.policy = "nearest"
        return _finish(g)
    g.intent = "unknown"
    g.confidence = 0.2
    return g


def _finish(g: GoalSpec) -> GoalSpec:
    if g.intent in ("goto", "where", "inspect", "patrol", "return", "wait_at") and not g.targets:
        g.confidence = 0.3
    d = None
    m = _DIST.search(V.norm(g.text))
    if m and g.intent in ("goto", "wait_at", "return"):
        d = float(m.group(1))
    if d is not None:
        g.stop_distance = d
    if g.intent in ("goto", "patrol", "wait_at", "return") and g.stop_distance is None:
        g.stop_distance = None  # 既定(物体 1.0 m、標識 1.5 m)は planner が対象の種類で決める
    return g


# ------------------------------------------------------------------ LLM
LLM_SYSTEM = """You convert a robot instruction (Japanese or English) into JSON. Output JSON only.
Schema: {"intent": one of goto|where|patrol|return|inspect|follow|stop|wait_at|unknown,
 "targets": [{"label": canonical English noun (box, fire_extinguisher, trash_bin, chair, table, plant, toilet, exit, first_aid, elevator, stairs, office, cafe, reception, no_entry, danger, room, person, home),
              "kind": object|sign|person|place, "color": english color or null, "texts": [sign text candidates, any language],
              "attrs": {"bag_color":..,"hat_color":..,"role":"guide","label_text":"text written on a box label, upper case","ordinal":"N for the N-th shelf from the entrance","near_label":"label of a nearby reference object"}, "relation": at|near|front, "memory_only": true if the user refers to something seen earlier}],
 "stop_distance": meters or null, "follow_distance": meters or null,
 "policy": ask|nearest|all|most_recent|best (what to do when several match; ask if unspecified)}
Intents: goto = go to / take me to / approach; where = asked where something is, or told to find/locate/search for it (report only, do not move); patrol = visit several targets in order;
return = go back to the home position (target label home) ; inspect = check whether something exists / is present; follow = follow a person; wait_at = wait at a place; stop = stop/cancel/stop following.
Words like "さっき", "earlier", "again" mean memory_only=true. "nearest/一番近い" means policy nearest. "all/全部" means policy all. A distance like "2メートル手前" is stop_distance (follow_distance for follow).
Colors for a person mean the shirt color. Never invent targets that are not in the instruction. "stop"/"cancel"/"やめて" is intent stop with no targets."""

LLM_FEWSHOT = [
    ("トイレの標識まで行って", {"intent": "goto", "targets": [{"label": "toilet", "kind": "sign", "color": None, "texts": ["TOILET", "WC", "トイレ"], "attrs": {}, "relation": "at", "memory_only": False}], "stop_distance": None, "follow_distance": None, "policy": "ask"}),
    ("follow the person in the red jacket", {"intent": "follow", "targets": [{"label": "person", "kind": "person", "color": "red", "texts": [], "attrs": {}, "relation": "at", "memory_only": False}], "stop_distance": None, "follow_distance": None, "policy": "ask"}),
]


def spec_from_dict(d: dict, text: str = "", source: str = "llm") -> Optional[GoalSpec]:
    """LLM の JSON → GoalSpec(検証つき。壊れていれば None)。ラベル・色は辞書で正規化し、語彙外のラベルは捨てる。"""
    if not isinstance(d, dict):
        return None
    intent = d.get("intent")
    if intent not in INTENTS:
        return None
    g = GoalSpec(intent=intent, language="ja" if V.is_ja(text) else "en", source=source, text=text)
    pol = d.get("policy", "ask")
    g.policy = pol if pol in POLICIES else "ask"
    for key in ("stop_distance", "follow_distance"):
        v = d.get(key)
        if isinstance(v, (int, float)) and not isinstance(v, bool) and 0.2 <= float(v) <= 20:
            setattr(g, key, float(v))
    ts = d.get("targets") or []
    if not isinstance(ts, list):
        return None
    for x in ts:
        if not isinstance(x, dict):
            return None
        lab, kind = V.canon_label(x.get("label"))
        if lab is None and str(x.get("label", "")).lower() == "room":
            lab, kind = "room", "sign"
        if lab is None:
            continue
        col = V.canon_color(x.get("color"))
        texts = [str(s) for s in (x.get("texts") or []) if isinstance(s, (str, int))][:8] or V.texts_for(lab)
        attrs = {str(k): str(v) for k, v in (x.get("attrs") or {}).items() if isinstance(v, (str, int))} if isinstance(x.get("attrs"), dict) else {}
        rel = x.get("relation") if x.get("relation") in ("at", "near", "front") else "at"
        g.targets.append(TargetSpec(label=lab, kind=kind if kind in KINDS else "object", color=col, texts=texts, attrs=attrs, relation=rel,
                                    memory_only=bool(x.get("memory_only")) and kind != "person", raw=str(x.get("label"))))
    if intent not in ("stop", "unknown") and not g.targets:
        g.confidence = 0.3
    return g


def parse_llm(text: str, llm) -> Optional[GoalSpec]:
    """llm: .chat(messages) -> str(JSON)。失敗は None。"""
    msgs = [{"role": "system", "content": LLM_SYSTEM}]
    for q, a in LLM_FEWSHOT:
        msgs += [{"role": "user", "content": q}, {"role": "assistant", "content": json.dumps(a, ensure_ascii=False)}]
    msgs.append({"role": "user", "content": text})
    try:
        raw = llm.chat(msgs)
    except Exception:
        return None
    i, j = raw.find("{"), raw.rfind("}")
    if i < 0 or j <= i:
        return None
    try:
        return spec_from_dict(json.loads(raw[i:j + 1]), text)
    except (ValueError, TypeError):
        return None


def parse_instruction(text: str, llm=None, mode: str = "rule_then_llm") -> GoalSpec:
    """mode: rule(規則のみ) / llm(LLM のみ。失敗なら規則) / rule_then_llm(既定。規則の確信が低いときだけ LLM)。"""
    if mode not in ("rule", "llm", "rule_then_llm"):
        raise ValueError(mode)
    r = parse_rules(text)
    if mode == "rule" or llm is None:
        return r
    if mode == "rule_then_llm" and r.confidence >= 0.9 and r.intent != "unknown":
        return r
    g = parse_llm(text, llm)
    if g is None:
        return r
    if mode == "rule_then_llm":
        g.source = "rule+llm"
    # 停止・解除は安全側: 規則が stop と判定したら LLM の答えに関係なく stop
    if r.intent == "stop":
        return r
    return g


def ask_question(g: GoalSpec, cands) -> str:
    """複数候補・曖昧なときの聞き返しの文(日本語/英語)。"""
    ja = g.language == "ja"
    t = g.target
    name = _display(t, ja) if t else ("対象" if ja else "target")
    n = len(cands)
    if n == 0:
        return f"{name}が見つかりません。探索しますか?" if ja else f"I can't find {name}. Shall I search for it?"
    where = "、".join(f"({c['x']:.1f}, {c['y']:.1f})" for c in cands[:3])
    return (f"{name}が{n}か所あります({where})。どれに向かいますか? 一番近い所でよければ『一番近い』と答えてください。" if ja
            else f"There are {n} matches for {name} ({where}). Which one? Say 'nearest' to go to the closest.")


def _display(t: TargetSpec, ja: bool) -> str:
    col = t.color
    if ja:
        jc = {"red": "赤い", "blue": "青い", "green": "緑の", "yellow": "黄色い", "white": "白い", "black": "黒い", "orange": "オレンジの", "purple": "紫の", "gray": "灰色の", "brown": "茶色の", "pink": "ピンクの"}
        jl = {"box": "箱", "fire_extinguisher": "消火器", "trash_bin": "ごみ箱", "chair": "椅子", "table": "机", "plant": "植物", "toilet": "トイレ", "exit": "非常口", "person": "人",
              "first_aid": "救護室", "elevator": "エレベーター", "stairs": "階段", "office": "事務室", "cafe": "カフェ", "reception": "受付", "no_entry": "立入禁止", "danger": "危険", "home": "持ち場", "room": "部屋"}
        return (jc.get(col, "") if col else "") + jl.get(t.label, t.label) + ("の標識" if t.kind == "sign" and t.label not in ("room",) else "")
    return ((col + " ") if col else "") + t.label.replace("_", " ") + (" sign" if t.kind == "sign" else "")
