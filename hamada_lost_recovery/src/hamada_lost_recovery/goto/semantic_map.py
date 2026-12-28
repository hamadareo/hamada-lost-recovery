"""意味地図: 見つけた物体・標識を、種類・属性・地図座標・信頼度・観測時刻つきで蓄積する(SQLite または JSON)。

- 同種・近い位置(merge_dist 以内)・色が矛盾しない観測は統合(位置は 1/σ² で加重、信頼度は 1 - Π(1 - c))。
- 視野内にあるはずなのに複数回(2 回以上、別の視点から)見えなかった物体は「移動の疑い」(moved=True、信頼度を下げる)。
- 立入禁止・危険の標識は禁止ゾーンとして保存する。
- **人は保存しない**(`add` が拒否する。追従の追跡は follow.py のメモリ上だけ)。画像・人の属性は一切保存しない。
"""
from __future__ import annotations

import json
import math
import sqlite3
import time
from dataclasses import dataclass, field, asdict
from typing import Dict, Iterable, List, Optional, Tuple

from . import vocab as V
from .types import GroundedObject, TargetSpec

FORBIDDEN_KINDS = ("person",)
KEEPOUT_LABELS = ("no_entry", "danger")


@dataclass
class SemObject:
    id: int
    label: str
    kind: str
    x: float
    y: float
    conf: float
    color: Optional[str] = None
    text: Optional[str] = None
    attrs: Dict[str, str] = field(default_factory=dict)
    n_obs: int = 1
    first_seen: float = 0.0
    last_seen: float = 0.0
    sigma: float = 0.3
    misses: int = 0
    moved: bool = False
    last_miss_pose: Optional[Tuple[float, float]] = None
    view_bearing: Optional[float] = None    # 物体 → 最も近くで見たロボット位置の方向(map フレーム rad)。「どちら側から見えたか」
    view_range: Optional[float] = None      # そのときの距離 m
    stale: bool = False                     # 最終観測が古い(mark_stale)。既定の問い合わせから除く(消さない)
    conf_sum: float = 0.0                   # 観測ごとの信頼度の和(conf_mode="count" 用)

    def to_dict(self) -> dict:
        d = asdict(self)
        return d


class PersonRefused(ValueError):
    pass


class SemanticMap:
    def __init__(self, path: Optional[str] = None, merge_dist: float = 0.8, obs_conf: float = 0.6, keepout_radius: float = 2.0, conf_mode: str = "noisy_or"):
        self.conf_mode = conf_mode              # noisy_or(従来)/ count(観測ごとの平均 × (1 − 0.5^n_obs)。1 回だけの偽検出を高く見せない)
        self.path = path
        self.merge_dist = merge_dist
        self.obs_conf = obs_conf
        self.keepout_radius = keepout_radius
        self.objects: Dict[int, SemObject] = {}
        self._next = 1
        self.version = 0
        self.load_problems: List[str] = []
        self.meta: Dict[str, object] = {}       # 永続ファイルの付帯情報(世界の名前・探索の被覆率・保存時刻など。画像・人の情報は入れない)
        if path and path != ":memory:":
            self._load()

    # ---------------- 追加・統合
    def add(self, g: GroundedObject, now: Optional[float] = None) -> SemObject:
        if g.kind in FORBIDDEN_KINDS or g.label == "person":
            raise PersonRefused("人は意味地図に保存しない(追従の追跡はメモリ上だけ)")
        t = g.t if now is None else now
        c = min(max(g.conf, 0.05), 0.95)
        best, bd = None, 1e9
        md = max(self.merge_dist, 2.5 * g.sigma)
        for o in self.objects.values():
            if o.label != g.label or o.kind != g.kind:
                continue
            if g.kind == "sign" and g.text and o.text and not V.text_match(g.text, o.text) and g.label in ("room", "sign"):
                continue
            if o.color and g.color and o.color != g.color:
                continue
            d = math.hypot(o.x - g.x, o.y - g.y)
            if d <= md and d < bd:
                best, bd = o, d
        if best is None:
            o = SemObject(self._next, g.label, g.kind, g.x, g.y, c, g.color, g.text, dict(g.attrs), 1, t, t, g.sigma)
            o.conf_sum = c
            if self.conf_mode == "count":
                o.conf = c * 0.5
            self._set_view(o, g)
            self.objects[o.id] = o
            self._next += 1
            self.version += 1
            return o
        o = best
        self._set_view(o, g)
        w_old, w_new = 1.0 / (o.sigma ** 2), 1.0 / (g.sigma ** 2)
        o.x = (o.x * w_old + g.x * w_new) / (w_old + w_new)
        o.y = (o.y * w_old + g.y * w_new) / (w_old + w_new)
        o.sigma = math.sqrt(1.0 / (w_old + w_new))
        o.conf = 1.0 - (1.0 - o.conf) * (1.0 - c)
        o.conf = min(o.conf, 0.98)
        o.n_obs += 1
        o.conf_sum = (o.conf_sum or c * (o.n_obs - 1)) + c
        if self.conf_mode == "count":
            o.conf = min(0.98, o.conf_sum / o.n_obs * (1.0 - 0.5 ** o.n_obs))
        o.last_seen = max(o.last_seen, t)
        o.color = o.color or g.color
        if g.text and g.attrs.get("reread"):
            o.text = g.text                         # 近距離の切り出し再読は、遠距離の文字より優先
            o.attrs["reread"] = "1"                  # 読めた(別の方向の検査は不要)
        elif g.text and (not o.text or len(g.text) > len(o.text)):
            o.text = g.text
        o.misses, o.moved, o.last_miss_pose = 0, False, None
        self.version += 1
        return o

    @staticmethod
    def _set_view(o: SemObject, g: GroundedObject) -> None:
        """見た向きの記録: 一番近くで見たときのロボット位置の方向と距離(近いほど文字・種類が確かなので、近い観測で更新する)。"""
        if g.robot_pose is None:
            return
        rx, ry = g.robot_pose[0], g.robot_pose[1]
        r = math.hypot(rx - g.x, ry - g.y)
        if r < 0.2:
            return
        if o.view_range is None or r < o.view_range:
            o.view_bearing = math.atan2(ry - g.y, rx - g.x)
            o.view_range = r

    def update_from_view(self, grounded: Iterable[GroundedObject], robot_pose, fov_half: float, expected_range=(0.8, 5.0), now: float = 0.0,
                         listed: bool = True, view_clear=None) -> Dict[str, int]:
        """1 枚の画像から得た接地結果を反映する。listed=True(全部リストした応答)のときだけ、視野内で見えなかった物体の「見えなかった」を数える。
        view_clear(x, y) -> bool: 物体の位置が(壁などで遮られず)見える位置か。無ければ距離と視野角だけで判断。"""
        matched = set()
        n_add = 0
        for g in grounded:
            before = len(self.objects)
            o = self.add(g, now)
            matched.add(o.id)
            n_add += len(self.objects) - before
        n_miss = 0
        if listed:
            rx, ry, ryaw = robot_pose
            for o in list(self.objects.values()):
                if o.id in matched or o.kind in FORBIDDEN_KINDS:
                    continue
                dx, dy = o.x - rx, o.y - ry
                d = math.hypot(dx, dy)
                if not (expected_range[0] <= d <= expected_range[1]):
                    continue
                b = (math.atan2(dy, dx) - ryaw + math.pi) % (2 * math.pi) - math.pi
                if abs(b) > fov_half * 0.85:
                    continue
                if view_clear is not None and not view_clear(o.x, o.y):
                    continue
                if o.last_miss_pose is not None and math.hypot(rx - o.last_miss_pose[0], ry - o.last_miss_pose[1]) < 0.7:
                    continue                      # 同じ視点の繰り返しは数えない
                o.misses += 1
                o.last_miss_pose = (rx, ry)
                n_miss += 1
                if o.misses >= 2 and o.kind != "sign":
                    o.moved = True
                    o.conf = max(0.05, o.conf * 0.4)
        if n_add or n_miss:
            self.version += 1
        return {"added": n_add, "misses": n_miss}

    # ---------------- 検索
    def query(self, t: TargetSpec, robot_xy: Optional[Tuple[float, float]] = None, include_moved: bool = False, min_conf: float = 0.0, include_stale: bool = False, min_obs: int = 1,
              now: Optional[float] = None, half_life_s: float = 0.0, anchor_xy: Optional[Tuple[float, float]] = None) -> List[dict]:
        """目標の記述に合う候補(スコア降順)。各要素 = {id, label, x, y, conf, score, color, text, n_obs, last_seen, moved, dist}。"""
        out = []
        for o in self.objects.values():
            if o.moved and not include_moved:
                continue
            if (o.stale and not include_stale) or o.n_obs < min_obs:
                continue
            if o.conf < min_conf:
                continue
            s = self._match(o, t)
            if s <= 0:
                continue
            lt = t.attrs.get("label_text")
            if lt and not (o.text and (V.text_match(o.text, lt) or V.norm(lt).replace(" ", "") in V.norm(o.text).replace(" ", ""))):
                continue
            nl = t.attrs.get("near_label")
            if nl and not any(p.label == nl and not p.moved and math.hypot(p.x - o.x, p.y - o.y) <= 2.5 for p in self.objects.values()):
                continue
            d = math.hypot(o.x - robot_xy[0], o.y - robot_xy[1]) if robot_xy else None
            c = self.decayed_conf(o, now, half_life_s)
            out.append({"id": o.id, "label": o.label, "kind": o.kind, "x": o.x, "y": o.y, "conf": c, "score": s * c, "color": o.color, "text": o.text,
                        "n_obs": o.n_obs, "last_seen": o.last_seen, "age_s": (None if now is None else now - o.last_seen), "moved": o.moved, "dist": d})
        out.sort(key=lambda c: -c["score"])
        od = t.attrs.get("ordinal")
        if od and out:
            out = self._ordinal_filter(out, t, int(od), anchor_xy)
        return out

    def mark_stale(self, now: float, max_age_s: float) -> int:
        """最終観測が max_age_s より古い記録に stale を付ける(消さない)。再び観測されたら add が解除する。付けた数を返す。"""
        n = 0
        for o in self.objects.values():
            if not o.stale and now - o.last_seen > max_age_s:
                o.stale, n = True, n + 1
        if n:
            self.version += 1
        return n

    def consolidate(self, radius: float) -> int:
        """保存済みの地図の重複を統合する(同種・同色・radius 以内。位置は 1/σ² 加重、n_obs は合計、信頼度は大きい方、見た向きは近い方)。消した件数を返す。"""
        if radius <= 0:
            return 0
        removed = 0
        for o in sorted(self.objects.values(), key=lambda o: (-o.n_obs, o.id)):
            if o.id not in self.objects:
                continue
            for k in list(self.objects.values()):
                if k.id == o.id or k.id not in self.objects or k.label != o.label or k.kind != o.kind or o.kind == "person":
                    continue
                if o.color and k.color and o.color != k.color:
                    continue
                if o.kind == "sign" and o.text and k.text and not V.text_match(o.text, k.text) and o.label in ("room", "sign"):
                    continue
                if math.hypot(o.x - k.x, o.y - k.y) > radius:
                    continue
                w1, w2 = 1.0 / (o.sigma ** 2), 1.0 / (k.sigma ** 2)
                o.x, o.y = (o.x * w1 + k.x * w2) / (w1 + w2), (o.y * w1 + k.y * w2) / (w1 + w2)
                o.sigma = math.sqrt(1.0 / (w1 + w2))
                o.conf, o.n_obs, o.conf_sum = max(o.conf, k.conf), o.n_obs + k.n_obs, o.conf_sum + k.conf_sum
                o.first_seen, o.last_seen = min(o.first_seen, k.first_seen), max(o.last_seen, k.last_seen)
                o.color, o.text = o.color or k.color, o.text or k.text
                if k.view_range is not None and (o.view_range is None or k.view_range < o.view_range):
                    o.view_bearing, o.view_range = k.view_bearing, k.view_range
                o.moved = o.moved and k.moved
                o.stale = o.stale and k.stale
                del self.objects[k.id]
                removed += 1
        if removed:
            self.version += 1
        return removed

    @staticmethod
    def validate_snapshot(d) -> Tuple[List[dict], List[str]]:
        """読み込み前の検証。(有効な記録のリスト, 問題の一覧)。人・非有限の数・範囲外の信頼度・重複 id・必須項目の欠落は読み飛ばす。"""
        probs: List[str] = []
        if not isinstance(d, dict) or not isinstance(d.get("objects", []), list):
            return [], ["構造が不正(objects が配列でない)"]
        if int(d.get("schema", 1)) > 2:
            probs.append("新しい schema(%s)。未知の項目は無視して読む" % d.get("schema"))
        ok, seen = [], set()
        for i, x in enumerate(d.get("objects", [])):
            try:
                if not isinstance(x, dict):
                    raise ValueError("記録が dict でない")
                for k in ("id", "label", "kind", "x", "y", "conf"):
                    if k not in x:
                        raise ValueError("必須項目 %s なし" % k)
                if x["kind"] in FORBIDDEN_KINDS or x["label"] == "person":
                    raise ValueError("人は保存しない")
                for k in ("x", "y", "conf"):
                    if not isinstance(x[k], (int, float)) or isinstance(x[k], bool) or not math.isfinite(x[k]):
                        raise ValueError("%s が有限な数でない" % k)
                if not (0.0 <= x["conf"] <= 1.0):
                    raise ValueError("conf が範囲外")
                if abs(x["x"]) > 1e4 or abs(x["y"]) > 1e4:
                    raise ValueError("座標が範囲外")
                if int(x["id"]) in seen:
                    raise ValueError("id が重複")
                seen.add(int(x["id"]))
                ok.append(x)
            except (ValueError, TypeError) as e:
                probs.append("objects[%d]: %s" % (i, e))
        return ok, probs

    @staticmethod
    def dedupe(cands: List[dict], radius: float) -> List[dict]:
        """同種(・同色)で radius m 以内の候補を 1 つにまとめる(スコアの高い方を残す)。同じ物を別の視点で見て位置が少しずれて別の記録になった場合の対策。
        radius <= 0 なら何もしない。まとめた数は merged に入る。"""
        if radius <= 0 or len(cands) < 2:
            return cands
        out: List[dict] = []
        for c in sorted(cands, key=lambda c: -c["score"]):
            for k in out:
                if k["label"] == c["label"] and (k.get("color") == c.get("color") or k.get("color") is None or c.get("color") is None) and math.hypot(k["x"] - c["x"], k["y"] - c["y"]) <= radius:
                    k["merged"] = k.get("merged", 0) + 1
                    break
            else:
                out.append(dict(c))
        return out

    def _ordinal_filter(self, cands: List[dict], t: TargetSpec, n: int, anchor_xy) -> List[dict]:
        """「入口から n つ目の棚の ○○」: 棚(shelf)を anchor からの距離順に並べ、n 番目の棚の近く(1.5 m 以内)の候補だけ残す。棚が地図に無ければ、候補自体を距離順の n 番目にする。"""
        if anchor_xy is None:
            return cands
        of = t.attrs.get("ordinal_of", "shelf")
        if of == "shelf":
            shelves = sorted([o for o in self.objects.values() if o.label == "shelf" and not o.moved], key=lambda o: math.hypot(o.x - anchor_xy[0], o.y - anchor_xy[1]))
            if len(shelves) >= n:
                sh = shelves[n - 1]
                near = [c for c in cands if math.hypot(c["x"] - sh.x, c["y"] - sh.y) <= 1.5]
                return near
            return []
        srt = sorted(cands, key=lambda c: math.hypot(c["x"] - anchor_xy[0], c["y"] - anchor_xy[1]))
        return [srt[n - 1]] if len(srt) >= n else []

    def decayed_conf(self, o: SemObject, now: Optional[float], half_life_s: float) -> float:
        """配置変更で古くなった記憶の信頼度の減衰(半減期 half_life_s。0.1 を下限)。"""
        if now is None or half_life_s <= 0:
            return o.conf
        age = max(0.0, now - o.last_seen)
        return max(0.1 * o.conf, o.conf * 0.5 ** (age / half_life_s))

    def mark_gone(self, oid: int, now: float = 0.0) -> None:
        """近距離の再確認で「もうここにない」と分かった物体。消さずに moved=True(履歴は残す。問い合わせの既定では出ない)。"""
        o = self.objects.get(oid)
        if o is not None:
            o.moved, o.conf, o.last_seen = True, max(0.05, o.conf * 0.2), max(o.last_seen, now)
            self.version += 1

    def _match(self, o: SemObject, t: TargetSpec) -> float:
        s = 0.0
        if t.label and t.label == o.label:
            s = 1.0
        elif t.label == "room" and o.label == "room":
            s = 1.0
        if s == 0.0 and t.texts and o.text and any(V.text_match(o.text, x) for x in t.texts):
            s = 0.9
        if s == 0.0:
            return 0.0
        if t.label == "room" and t.texts and o.text:
            if not any(V.text_match(o.text, x) or (x.isdigit() and x in o.text) for x in t.texts):
                return 0.0
        if t.color:
            if o.color == t.color:
                s *= 1.0
            elif o.color is None:
                s *= 0.5
            else:
                return 0.0
        return s

    def by_label(self, label: str) -> List[SemObject]:
        return [o for o in self.objects.values() if o.label == label and not o.moved]

    def zones(self) -> List[dict]:
        """禁止ゾーン(立入禁止・危険の標識の周り)。円(中心・半径)で返す。"""
        return [{"kind": o.label, "x": o.x, "y": o.y, "r": self.keepout_radius, "id": o.id} for o in self.objects.values() if o.label in KEEPOUT_LABELS and not o.moved]

    def in_keepout(self, x: float, y: float) -> bool:
        return any(math.hypot(z["x"] - x, z["y"] - y) <= z["r"] for z in self.zones())

    # ---------------- 永続化(人は入らない・画像は入らない)
    def snapshot(self) -> dict:
        return {"schema": 2, "version": self.version, "meta": dict(self.meta), "objects": [o.to_dict() for o in self.objects.values()]}

    def load_snapshot(self, d: dict) -> None:
        self.objects = {}
        valid, probs = self.validate_snapshot(d)
        self.load_problems = probs
        for x in valid:
            if x.get("kind") in FORBIDDEN_KINDS or x.get("label") == "person":
                continue
            x = dict(x)
            if x.get("last_miss_pose") is not None:
                x["last_miss_pose"] = tuple(x["last_miss_pose"])
            x = {k: v for k, v in x.items() if k in SemObject.__dataclass_fields__}      # 古い版・新しい版のファイルでも読めるようにする
            o = SemObject(**x)
            self.objects[o.id] = o
        self._next = max(self.objects, default=0) + 1
        self.version = int(d.get("version", 0))
        self.meta = dict(d.get("meta") or {})
        if probs:
            self.meta["load_skipped"] = len(probs)

    def save(self) -> None:
        if not self.path or self.path == ":memory:":
            return
        if self.path.endswith(".json"):
            import os
            tmp = self.path + ".tmp"                  # 途中で電源が切れても壊れないように、書いてから置き換える
            with open(tmp, "w") as f:
                json.dump(self.snapshot(), f, ensure_ascii=False)
                f.flush()
                os.fsync(f.fileno())
            if os.path.exists(self.path):
                try:
                    os.replace(self.path, self.path + ".bak")        # 直前の版を残す(読めなくなったときの戻し先)
                except OSError:
                    pass
            os.replace(tmp, self.path)
            return
        con = sqlite3.connect(self.path)
        con.execute("CREATE TABLE IF NOT EXISTS objects (id INTEGER PRIMARY KEY, data TEXT)")
        con.execute("DELETE FROM objects")
        con.executemany("INSERT INTO objects VALUES (?, ?)", [(o.id, json.dumps(o.to_dict(), ensure_ascii=False)) for o in self.objects.values()])
        con.commit(); con.close()

    def _load(self) -> None:
        import os
        if not os.path.exists(self.path):
            return
        if self.path.endswith(".json"):
            try:
                d = json.load(open(self.path))
                if not isinstance(d, dict):
                    raise ValueError("トップが dict でない")
            except (ValueError, OSError) as e:                 # 壊れたファイルは .corrupt に退避し、直前の版(.bak)があればそれで起動、無ければ空の地図
                os.replace(self.path, self.path + ".corrupt")
                self.load_problems = ["読めないファイルを退避: %s" % e]
                if os.path.exists(self.path + ".bak"):
                    try:
                        d = json.load(open(self.path + ".bak"))
                        self.load_snapshot(d)
                        self.load_problems.append(".bak から復元")
                        return
                    except (ValueError, OSError):
                        pass
                return
            self.load_snapshot(d)
            return
        con = sqlite3.connect(self.path)
        try:
            rows = con.execute("SELECT data FROM objects").fetchall()
        except sqlite3.OperationalError:
            rows = []
        con.close()
        self.load_snapshot({"objects": [json.loads(r[0]) for r in rows], "version": 0})
