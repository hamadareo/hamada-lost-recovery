"""サーバー側(GotoService): 指示理解(LLM)・接地(VLM)・意味地図・探索の判断・再確認。ロボットごとのセッション 1 つ。
画像は受け取ってメモリ上で処理するだけで、保存しない(ログにも残さない)。人は意味地図に入れない。"""
from __future__ import annotations

import math
import os
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from . import vocab as V
from .geometry import CameraModel, Grid, wrap
from .grounding import GroundParams, Grounder, describe
from .instruction import ask_question, parse_instruction
from .planner import CoverageExplorer, default_stop_distance, goal_for_target, keepout_mask
from .semantic_map import SemanticMap
from .transport import decode_image
from .types import GoalSpec, GroundedObject, TargetSpec


@dataclass
class ServiceConfig:
    half_life_s: float = 1800.0            # 古い記憶の信頼度の半減期(配置変更の前提)
    min_conf: float = 0.3
    verify_radius_m: float = 1.0           # 再確認: 期待位置とこの範囲内の同種の検出があれば「ある」
    verify_view_range: Tuple[float, float] = (0.5, 6.0)
    instruction_mode: str = "rule_then_llm"
    prompt: str = "P2"
    min_obs: int = 1                       # 観測がこの回数未満の記録は候補にしない(既定 1 = 従来)
    dedupe_radius_m: float = 0.0           # >0 なら、同種・同色で近い候補を 1 つにまとめて判断する(既定 0 = 従来)


class GotoService:
    def __init__(self, vlm, grid: Grid, cam: CameraModel, llm=None, cfg: ServiceConfig = ServiceConfig(), params: GroundParams = GroundParams(),
                 smap: Optional[SemanticMap] = None, anchor_xy: Optional[Tuple[float, float]] = None):
        self.vlm, self.llm, self.grid, self.cam, self.cfg = vlm, llm or vlm, grid, cam, cfg
        self.grounder = Grounder(vlm, cam, params, prompt=cfg.prompt)
        self.smap = smap or SemanticMap()
        self.explorer = CoverageExplorer(grid, cam)
        self.anchor_xy = anchor_xy
        self._rid_cache: dict = {}
        self.dedup_hits = 0
        self.exec_count: dict = {}
        self.stats = {"parse": 0, "observe": 0, "verify": 0, "persons": 0, "resolve": 0, "next_view": 0}

    # ------------------------------------------------------------ 入口(トランスポートから)
    def handle(self, op: str, p: dict) -> dict:
        fn = getattr(self, "op_" + op, None)
        if fn is None:
            return {"error": f"unknown op {op}"}
        # 冪等性: 再試行は同じ _rid を付けて送る。すでに処理した要求なら、再実行せず前回の応答を返す(副作用が二重に起きない)
        rid = p.pop("_rid", None) if isinstance(p, dict) else None
        if rid is not None and rid in self._rid_cache:
            self.dedup_hits += 1
            out = dict(self._rid_cache[rid])
            out["_compute_s"] = 0.0
            return out
        t0 = time.time()
        out = fn(p)
        out["_compute_s"] = time.time() - t0
        self.exec_count[op] = self.exec_count.get(op, 0) + 1
        if rid is not None:
            self._rid_cache[rid] = {k: v for k, v in out.items() if k != "_compute_s"}
            while len(self._rid_cache) > 256:
                self._rid_cache.pop(next(iter(self._rid_cache)))
        return out

    # ------------------------------------------------------------ 各操作
    def op_parse(self, p) -> dict:
        self.stats["parse"] += 1
        g = parse_instruction(p["text"], self.llm, self.cfg.instruction_mode)
        return {"spec": g.to_dict()}

    def _img(self, p) -> Optional[np.ndarray]:
        im = p.get("image")
        if im is None:
            return None
        return decode_image(im) if isinstance(im, (bytes, bytearray)) else np.asarray(im)

    def op_observe(self, p) -> dict:
        """画像 1 枚 + スキャン → 意味地図を更新。戻り値は要約(画像は返さない)。"""
        self.stats["observe"] += 1
        img = self._img(p)
        pose = tuple(p["pose"])
        t = float(p.get("t", 0.0))
        self.grounder.reread = bool(p.get("reread"))
        try:
            gs = self.grounder.observe(img, p["scan"], pose, t)
        finally:
            self.grounder.reread = False
        gs_obj = [g for g in gs if g.label != "person" and g.kind != "person"]
        n_people = len(gs) - len(gs_obj)
        fov = math.radians(self.cam.hfov_deg) / 2
        res = self.smap.update_from_view(gs_obj, pose, fov, now=t, listed=(self.cfg.prompt == "P2"), view_clear=lambda x, y: self._clear(pose, x, y))
        self.explorer.mark_seen(pose[0], pose[1], pose[2])
        return {"n_grounded": len(gs_obj), "n_people_ignored": n_people, "map_version": self.smap.version, **res}

    def _clear(self, pose, x, y) -> bool:
        a = (pose[0], pose[1])
        d = math.hypot(x - a[0], y - a[1])
        if d < 0.3:
            return True
        k = max(0.0, (d - 0.6) / d)
        return self.grid.line_free(a, (a[0] + (x - a[0]) * k, a[1] + (y - a[1]) * k))

    def op_resolve(self, p) -> dict:
        """目標の記述 → 候補・判断(go / ask / none / explore)・目標点。"""
        self.stats["resolve"] += 1
        t = TargetSpec(**{k: v for k, v in p["target"].items() if k in TargetSpec.__dataclass_fields__})
        rxy = tuple(p["robot_xy"])
        now = float(p.get("t", 0.0))
        policy = p.get("policy", "ask")
        cands = [c for c in self.smap.query(t, rxy, now=now, half_life_s=self.cfg.half_life_s, anchor_xy=p.get("anchor_xy") or self.anchor_xy, min_obs=self.cfg.min_obs)
                 if c["conf"] >= self.cfg.min_conf]
        cands = self.smap.dedupe(cands, self.cfg.dedupe_radius_m)
        spec = GoalSpec(targets=[t], policy=policy, language=p.get("language", "ja"))
        out = {"candidates": cands[:8], "n_candidates": len(cands)}
        if not cands:
            out["decision"] = "none" if t.memory_only else "explore"
            return out
        pick = None
        if len(cands) == 1:
            pick = cands[0]
        elif policy == "nearest":
            pick = min(cands, key=lambda c: c["dist"] if c["dist"] is not None else 1e9)
        elif policy == "best":
            pick = cands[0]
        elif policy == "most_recent":
            pick = max(cands, key=lambda c: c["last_seen"])
        elif policy == "all":
            out["decision"] = "all"
            return out
        if pick is None:
            out["decision"] = "ask"
            out["question"] = ask_question(spec, cands)
            return out
        out["decision"] = "go"
        out["pick"] = pick
        stop = p.get("stop_distance") or default_stop_distance(pick["kind"], t.relation)
        ko = keepout_mask(self.grid, self.smap.zones()) if self.smap.zones() else None
        pj, pi = self.grid.to_ij(pick["x"], pick["y"])
        if ko is not None and self.grid.inside(pj, pi) and ko[pj, pi] and not p.get("allow_keepout"):
            out["decision"] = "refused"
            out["reason"] = "keepout"
            return out
        goal = goal_for_target(self.grid, (pick["x"], pick["y"]), rxy, stop, keepout=ko)
        if goal is None:
            out["decision"] = "unreachable"
            return out
        out["goal"] = goal
        return out

    def op_inspect_next(self, p) -> dict:
        """[計画 3 追記: ラベル検査] 文字(label_text)で指名された箱のうち、まだ文字が読めていない/一致しない箱を 1 つ選び、
        近距離(inspect_dist_m)の 4 方向の見る位置を返す。p: target, robot_xy, done(検査済みの [id, 方向] の組)。"""
        t = TargetSpec(**{k: v for k, v in p["target"].items() if k in TargetSpec.__dataclass_fields__})
        lt = t.attrs.get("label_text")
        rxy = tuple(p["robot_xy"])
        done = {(int(a), int(b)) for a, b in p.get("done", [])}
        dist = float(p.get("inspect_dist_m", 1.4))
        best = None
        for o in self.smap.objects.values():
            if o.moved or o.label != t.label or o.kind == "sign":
                continue
            if t.color and o.color and o.color != t.color:
                continue
            if o.text and o.attrs.get("reread") == "1" and os.environ.get("GOTO_INSPECT_SKIP_READ") == "1":
                continue                          # 近距離で読めた(一致しなかった)箱は、別の方向を検査しない(評価用の環境変数)
            if lt and o.text and (V.text_match(o.text, lt) or V.norm(lt).replace(" ", "") in V.norm(o.text).replace(" ", "")):
                continue
            for side in range(4):
                if (o.id, side) in done:
                    continue
                a = math.radians(90 * side)
                for r in (dist, dist + 0.4, dist - 0.3):
                    vx, vy = o.x + r * math.cos(a), o.y + r * math.sin(a)
                    if not self.grid.is_free(vx, vy) or self.grid.clearance(vx, vy) < 0.3:
                        continue
                    if not self.grid.line_free((vx, vy), (o.x + (vx - o.x) * 0.2, o.y + (vy - o.y) * 0.2)):
                        continue
                    d = math.hypot(vx - rxy[0], vy - rxy[1])
                    if best is None or d < best[0]:
                        best = (d, o, side, vx, vy)
                    break
        if best is None:
            return {"view": None}
        d, o, side, vx, vy = best
        yaw = math.atan2(o.y - vy, o.x - vx)
        return {"view": {"x": vx, "y": vy, "yaw": yaw}, "id": o.id, "side": side}

    def op_next_view(self, p) -> dict:
        self.stats["next_view"] += 1
        pose = p.get("pose")
        if pose:
            self.explorer.mark_seen(pose[0], pose[1], pose[2])
        ko = keepout_mask(self.grid, self.smap.zones()) if self.smap.zones() else None
        v = self.explorer.next_view(tuple(p["robot_xy"]), blocked=ko)
        return {"view": v, "coverage": self.explorer.coverage}

    def op_verify(self, p) -> dict:
        """到達前の近距離の再確認(再接地)。期待位置の近くに同種の検出があるか。"""
        self.stats["verify"] += 1
        img = self._img(p)
        pose = tuple(p["pose"])
        t = float(p.get("t", 0.0))
        tg = p["target"]
        lab = tg["label"]
        gs = self.grounder.observe(img, p["scan"], pose, t, target_desc=p.get("desc"))
        gs_obj = [g for g in gs if g.label != "person"]
        match, alt = None, None
        for g in gs_obj:
            if g.label != lab:
                continue
            if tg.get("color") and g.color and g.color != tg["color"]:
                continue
            d = math.hypot(g.x - tg["x"], g.y - tg["y"])
            if d <= self.cfg.verify_radius_m and (match is None or d < match[0]):
                match = (d, g)
            elif d > self.cfg.verify_radius_m and (alt is None or d < alt[0]):
                alt = (d, g)
        dx, dy = tg["x"] - pose[0], tg["y"] - pose[1]
        rng = math.hypot(dx, dy)
        b = wrap(math.atan2(dy, dx) - pose[2])
        in_view = (self.cfg.verify_view_range[0] <= rng <= self.cfg.verify_view_range[1] and abs(b) <= math.radians(self.cam.hfov_deg) / 2 * 0.8
                   and self._clear(pose, tg["x"], tg["y"]))
        fov = math.radians(self.cam.hfov_deg) / 2
        self.smap.update_from_view(gs_obj, pose, fov, now=t, listed=(self.cfg.prompt == "P2"), view_clear=lambda x, y: self._clear(pose, x, y))
        if match is not None:
            return {"present": True, "dist": match[0], "pos": [match[1].x, match[1].y], "in_view": True}
        if in_view:
            if tg.get("id") is not None:
                self.smap.mark_gone(int(tg["id"]), t)
            return {"present": False, "in_view": True, "alt": ([alt[1].x, alt[1].y] if alt else None)}
        return {"present": None, "in_view": False}

    def op_persons(self, p) -> dict:
        """人の指名(追従の開始)。人は保存しない。見た目(服の色・持ち物・帽子)と位置だけ返す。"""
        self.stats["persons"] += 1
        img = self._img(p)
        gs = self.grounder.observe(img, p["scan"], tuple(p["pose"]), float(p.get("t", 0.0)))
        ps = [g for g in gs if g.label == "person"]
        want = p.get("target") or {}
        out = []
        for g in ps:
            m = True
            if want.get("color") and g.color != want["color"]:
                m = False
            for k in ("bag_color", "hat_color"):
                v = (want.get("attrs") or {}).get(k)
                if v and g.attrs.get(k) != v:
                    m = False
            out.append({"x": g.x, "y": g.y, "color": g.color, "attrs": g.attrs, "range": g.range_m, "match": m})
        return {"persons": out}

    def op_save_map(self, p) -> dict:
        """意味地図を永続ファイルへ保存する(パスは起動時の設定。クライアントからは指定できない)。meta は世界の名前・探索の被覆率など。"""
        for k, v in (p.get("meta") or {}).items():
            if isinstance(v, (int, float, str, bool)) or v is None:
                self.smap.meta[k] = v
        self.smap.meta["saved_at_sim"] = float(p.get("t", 0.0))
        self.smap.save()
        return {"saved": bool(self.smap.path), "n_objects": len(self.smap.objects), "version": self.smap.version}

    def op_snapshot(self, p) -> dict:
        return {"snapshot": self.smap.snapshot()}

    def op_ping(self, p) -> dict:
        return {"ok": True}
