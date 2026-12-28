"""HamadaLostRecovery: 「hamada モデル」本体。LLM のように名前で読み込み、1 回の呼び出しで答えを返す。

    m = HamadaLostRecovery.from_pretrained("hamada-lost-recovery-4b", map="map.yaml", db="my_place_db/")
    res = m.localize(image=img, scan=scan, prior_pose=(x, y, yaw))

mode:
  lidar_only   LiDAR だけ。姿勢の事前情報があればそれと一致度を返し(追跡は AMCL の仕事)、なければ地図に対する全域スキャン照合。VLM は呼ばない。
  always_vlm   毎回 画像検索 + VLM(比較用の条件)。
  proposed     提案手法。LiDAR の一致度が十分なら VLM を呼ばない。迷っている(一致度低下・全域チェックの gap 超過・事前姿勢なし)ときだけ 画像検索 + VLM。
"""
from __future__ import annotations

import math
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

from ._core.policy import TriggerConfig, TriggerPolicy
from ._core.se2 import advance
from ._core.uncertainty import compute_uncertainty
from .imageio import to_pil
from .registry import ModelSpec, Registry
from .retrieval import PlaceDB, SigLIP2Embedder
from .types import Candidate, LocalizeResult, Pose, Scan
from .vlm import HFBackend, MockBackend, OpenAIBackend, build_prompt, parse_answer

MODES = ("lidar_only", "always_vlm", "proposed")

# 複数の種の配分(2026-12-18。docs/notes/hlr_multiseed_plan_20261218.md)。名前 -> [(種の名前, 割合)]。
# img = 画像・VLM 側の候補を精密化して一致度が最大のもの、g1・g2 = LiDAR 全域照合の上位(精密化後の一致度の降順)。種がない場合は残りの割合を 1 に正規化する。
SEED_PLANS = {
    "M1": [("img", 0.50), ("g1", 0.50)],
    "M2": [("img", 0.50), ("g1", 0.25), ("g2", 0.25)],
    "M3": [("img", 0.75), ("g1", 0.25)],
}


class HamadaLostRecovery:
    def __init__(self, spec: ModelSpec, *, map=None, db=None, mode: str = "proposed", backend="openai", vlm_url: Optional[str] = None,
                 vlm_model: Optional[str] = None, device: str = "cuda", trigger: str = "oneshot", embedder=None, vlm_backend=None,
                 vlm_timeout: float = 60.0, registry: Optional[Registry] = None, lidar_fusion: Optional[str] = "auto", seed_plan: str = "M1",
                 lidar_db=None, lidar_refine: str = "rerank_keep", lidar_preset: Optional[str] = None):
        if mode not in MODES:
            raise ValueError(f"mode は {MODES} のどれか: {mode!r}")
        if trigger not in ("oneshot", "tuned"):
            raise ValueError("trigger は oneshot か tuned")
        if lidar_fusion not in (None, "auto", "off", "f1", "f2", "multi"):
            raise ValueError("lidar_fusion は None / auto / off / f1 / f2 / multi")
        if seed_plan not in SEED_PLANS:
            raise ValueError(f"seed_plan は {tuple(SEED_PLANS)} のどれか: {seed_plan!r}")
        self.seed_plan = seed_plan
        spec.verify_frozen()
        self.lidar_fusion = lidar_fusion
        self.spec, self.mode, self.trigger_kind, self.device = spec, mode, trigger, device
        self.name = spec.name
        self.registry = registry
        self._backend_kind, self._vlm_url, self._vlm_model, self._vlm_timeout = backend, vlm_url or spec.vllm_url, vlm_model or spec.vllm_model, vlm_timeout
        self._backend = vlm_backend
        self._embedder = embedder
        self._map_arg, self._db_arg = map, db
        # 候補の生成を LiDAR 距離プロファイル照合にする(任意。既定 None = 従来の画像検索。docs/notes/retrdb_results_20261219.md)。
        # lidar_db は LidarPlaceDB かそのディレクトリ。スキャンがあるときだけ使い、なければ画像検索にもどる。
        if lidar_refine not in ("none", "rerank_keep", "pose", "rerank"):
            raise ValueError("lidar_refine は none / rerank_keep / pose / rerank")
        self._lidar_db_arg, self.lidar_refine = lidar_db, lidar_refine
        # lidar_preset: None(既定 = v0.3.0 の挙動)か "c"(retrdb_results4 の設定 C: 位置補正つき ICP 並べ替え、調べる件数 20、
        # 統合距離 0.5 m、候補プール 60)。"c" は lidar_refine を "rerank" にする。DB のビーム 0 の向きが前方でないデータは
        # LidarPlaceDB(scan_offset_rad=...) を合わせて指定すること(ずれたままだと位置補正が逆向きになる)。
        if lidar_preset not in (None, "c"):
            raise ValueError("lidar_preset は None か 'c'")
        self.lidar_preset = lidar_preset
        self._lidar_kwargs = {}
        if lidar_preset == "c":
            self.lidar_refine = "rerank"
            self._lidar_kwargs = {"n_refine": 20, "pool": 60, "merge_dist": 0.5}
        self._lidar_db = None
        self._map = None
        self._db: Optional[PlaceDB] = None
        self._lock = threading.RLock()
        import yaml
        self.trigger_cfg = TriggerConfig.from_yaml(spec.trigger_file)
        self.gap_threshold = float(yaml.safe_load(open(spec.global_check_file))["check"]["gap"])
        self._policies: Dict[str, TriggerPolicy] = {}
        self._last_call: Dict[str, float] = {}

    # ------------------------------------------------------------------ 読み込み
    @classmethod
    def from_pretrained(cls, name: str, *, map=None, db=None, registry=None, **kw) -> "HamadaLostRecovery":
        """name は hamada_models.yaml のモデル名(hamada-lost-recovery-4b など)。map は Nav2 の map.yaml、db は場所画像 DB のディレクトリ。
        map="sample" / db="sample" で開発世界のサンプル(動作確認用)を使う。"""
        reg = registry if isinstance(registry, Registry) else Registry(registry)
        if map == "sample":
            map = reg.samples()["dev_world"]["map"]
        if db == "sample":
            db = reg.samples()["dev_world"]["db"]
        return cls(reg.get(name), map=map, db=db, registry=reg, **kw)

    @property
    def map(self):
        if self._map is None and self._map_arg is not None:
            from .lidar import MapContext
            self._map = self._map_arg if hasattr(self._map_arg, "gc") else MapContext(self._map_arg)
        return self._map

    @property
    def db(self) -> PlaceDB:
        if self._db is None:
            if self._db_arg is None:
                raise RuntimeError("場所画像 DB(db=)が指定されていません")
            d = self._db_arg if isinstance(self._db_arg, PlaceDB) else PlaceDB.load(self._db_arg)
            if str(d.meta.get("split", "")).lower() in ("test", "unseen", "heldout", "held-out"):
                raise ValueError("DB のメタ情報が test / unseen の画像を示しています。評価用データは DB に入れられません")
            emb = self.embedder
            if d.meta.get("model") != emb.name:
                raise ValueError(f"DB は {d.meta.get('model')} で作られています(このモデルの埋め込みは {emb.name})")
            self._db = d
        return self._db

    @property
    def lidar_db(self):
        if self._lidar_db is None and self._lidar_db_arg is not None:
            from .lidar_place import LidarPlaceDB
            self._lidar_db = self._lidar_db_arg if isinstance(self._lidar_db_arg, LidarPlaceDB) else LidarPlaceDB.load(self._lidar_db_arg)
        return self._lidar_db

    @property
    def embedder(self):
        if self._embedder is None:
            self._embedder = SigLIP2Embedder(self.spec.retrieval["embedder_path"], device=self.device)
        return self._embedder

    @property
    def backend(self):
        if self._backend is None:
            k = self._backend_kind
            vi = self.spec.vlm_input
            if k == "openai":
                self._backend = OpenAIBackend(self._vlm_url, self._vlm_model, timeout=self._vlm_timeout, max_tokens=vi["max_tokens"])
            elif k == "hf":
                self._backend = HFBackend(self.spec.base, self.spec.lora_path, self.device, vi["max_tokens"])
            elif k == "mock":
                self._backend = MockBackend()
            else:
                raise ValueError(f"backend は openai / hf / mock: {k!r}")
        return self._backend

    def info(self) -> dict:
        s = self.spec
        return {"name": s.name, "description": s.description, "base": s.base, "lora": s.lora_path, "lora_selected_by": s.selected_by,
                "status": s.status, "embedder": s.retrieval["embedder"], "backend": self._backend_kind if self._backend is None else self._backend.kind,
                "trigger_sha256": s.trigger_sha256, "global_check_sha256": s.global_check_sha256, "mode": self.mode,
                "has_map": self._map_arg is not None, "has_db": self._db_arg is not None}

    # ------------------------------------------------------------------ 迷い検出
    def _policy(self, session: str) -> TriggerPolicy:
        if session not in self._policies:
            self._policies[session] = TriggerPolicy(self.trigger_cfg)
        return self._policies[session]

    def assess(self, scan, prior_pose: Optional[Pose], particles=None, weights=None, t: Optional[float] = None, session: str = "default") -> dict:
        """いま迷っているか(VLM を呼ぶべきか)の判定。画像・GPU は使わない(地図とスキャンだけ。数十 ms の CPU 計算)。
        particles(N,3) があれば AMCL と同じ spread・向きの分散も使う。なければスキャン一致度と全域チェックだけ。
        trigger=oneshot: その 1 回だけで判定(一致度 < しきい値、または gap > しきい値)。呼び出しが単発(REST など)向き。
        trigger=tuned : 凍結した TriggerPolicy を状態つきで毎回更新(連続 5 回悪いと迷い、再呼び出しは 20 s 以上あける)。ROS の周期ノード向き。"""
        out = {"policy": self.trigger_kind, "lost": False, "call_vlm": False, "scan_score": None, "gap": None,
               "spread_major": None, "yaw_circ_var": None, "cause": "none"}
        if prior_pose is None:
            out.update(lost=True, call_vlm=True, cause="no_prior")
            return out
        if scan is None or self.map is None:
            out.update(cause="no_lidar_info")      # 一致度が測れないので「迷い」とは言えない(呼ばない)
            return out
        scan = Scan.from_any(scan)
        score = self.map.score(prior_pose, scan)
        if particles is not None:
            m = compute_uncertainty(np.asarray(particles, float), None if weights is None else np.asarray(weights, float), score)
        else:
            m = {"spread_major": 0.0, "spread_minor": 0.0, "ess_ratio": 1.0, "yaw_circ_var": 0.0, "scan_score": score}
        out.update(scan_score=round(score, 4), spread_major=round(m["spread_major"], 4), yaw_circ_var=round(m["yaw_circ_var"], 4))
        t = time.time() if t is None else t
        if self.trigger_kind == "oneshot":
            pol = TriggerPolicy(self.trigger_cfg)
            bad = pol._is_bad(m)
            if bad:
                out.update(lost=True, call_vlm=True, cause="scan_score" if score < self.trigger_cfg.score_lo else "spread")
                return out
            gap = float(self.map.check(prior_pose, scan)["gap"])
            out["gap"] = round(gap, 4)
            if gap > self.gap_threshold:
                out.update(lost=True, call_vlm=True, cause="global_check")
            return out
        with self._lock:
            pol = self._policy(session)
            d = pol.update(t, m)
            lost, call = bool(d["lost"]), bool(d["call_vlm"])
            gap = float(self.map.check(prior_pose, scan)["gap"])
            out["gap"] = round(gap, 4)
            cause = "policy" if lost else "none"
            if not lost and gap > self.gap_threshold and t - self._last_call.get(session, -1e9) >= 10.0:
                pol.lost = True; pol._last_call = t; pol._bad = 0; pol._good = 0     # デモのノード(vlm_recovery._gc_tick)と同じ扱い
                lost = call = True; cause = "global_check"
            if call:
                self._last_call[session] = t
            out.update(lost=lost, call_vlm=call, cause=cause)
        return out

    # ------------------------------------------------------------------ 本体
    def localize(self, image=None, scan=None, prior_pose: Optional[Pose] = None, *, mode: Optional[str] = None, k: int = 5,
                 particles=None, weights=None, odom_then: Optional[Pose] = None, odom_now: Optional[Pose] = None,
                 t: Optional[float] = None, session: str = "default", lidar_fusion: Optional[str] = "default") -> LocalizeResult:
        """image: パス/bytes/PIL/RGB の numpy。scan: LaserScan 風 / dict / [[角度deg, 距離mm],...]。prior_pose: いまの推定(x, y, yaw)。
        odom_then / odom_now: 画像を撮った時刻と今のオドメトリ姿勢(あれば、答えを「いま」の位置まで進める)。
        lidar_fusion(2026-12-17 追加。docs/notes/hlr_fix_plan_20261217.md): 画像検索 + VLM の候補に LiDAR 全域照合の上位 5 を足し、LiDAR の一致度で並べ替えてから返す。
          "f1" = 一致度の降順(しきい値なし)/ "f2" = f1 + 画像・VLM の候補も全域候補と同じ局所探索で精密化してから比べる / "off" = 従来(参考値として一致度を付けるだけ)。
          "default"(省略)= コンストラクタの設定。コンストラクタが "auto" のときは、proposed モードで "multi"(2026-12-18 に tune で選ばれた方式。docs/notes/hlr_multiseed_results_20261218.md)、それ以外のモードは "off"(従来の出力を変えない)。
          "multi" = f2 と同じ候補・同じ先頭の姿勢 + `result.seed_plan`(複数の種: 画像側の最良 + LiDAR 全域の上位。重みの合計 1。配分は seed_plan="M1" 既定 = 画像 0.5 / 全域 1 位 0.5)。1 件に絞らず粒子へ配分して後続の観測で収束させる用(`result.particle_seeds(n)` が重みに従って撒く)。
          scan または map がなければ何もしない。"""
        t0 = time.perf_counter()
        mode = mode or self.mode
        if mode not in MODES:
            raise ValueError(f"mode は {MODES} のどれか: {mode!r}")
        tm: Dict[str, float] = {}
        sc = Scan.from_any(scan) if scan is not None else None
        prior = None if prior_pose is None else (float(prior_pose[0]), float(prior_pose[1]), float(prior_pose[2]))
        res = LocalizeResult(mode=mode, route="none", vlm_called=False, candidates=[], confidence=None, confidence_kind="none",
                             reason="", timings_ms=tm, model=self.name)

        def done():
            tm["total_ms"] = round((time.perf_counter() - t0) * 1000, 1)
            return res

        if mode == "lidar_only":
            return self._lidar_route(res, sc, prior, k, tm, done, "lidar_only モード")

        assessment = None
        if mode == "proposed":
            a0 = time.perf_counter()
            assessment = self.assess(sc, prior, particles, weights, t, session)
            tm["assess_ms"] = round((time.perf_counter() - a0) * 1000, 1)
            res.assessment = assessment
            if not assessment["call_vlm"]:
                what = "一致度の情報がない" if assessment["cause"] == "no_lidar_info" else f"LiDAR の一致度 {assessment['scan_score']}(しきい値 {self.trigger_cfg.score_lo} 以上)で全域チェックも異常なし"
                return self._lidar_route(res, sc, prior, k, tm, done, f"迷っていない({what})ので VLM を呼ばない")
            why = {"no_prior": "事前の姿勢がない", "scan_score": f"LiDAR の一致度 {assessment['scan_score']} が低い(< {self.trigger_cfg.score_lo})",
                   "global_check": f"全域チェックの gap {assessment['gap']} が大きい(> {self.gap_threshold})=誤った場所に収束している疑い",
                   "spread": "粒子の広がりが大きい", "policy": "凍結した迷い判定が「迷い」"}.get(assessment["cause"], assessment["cause"])
            res.reason = f"迷っている({why})ので 画像検索 + VLM を呼ぶ"
        else:
            res.reason = "always_vlm モード: 毎回 画像検索 + VLM"

        if image is None:
            if sc is not None and self.map is not None:
                res = self._lidar_route(res, sc, None, k, tm, done, f"{res.reason}が、画像がない")
                res.fallback = True
                res.error = "image がありません(LiDAR の全域照合で代用)"
                return res
            res.error = "image がありません"
            res.route = "none"
            return done()
        fu = self.lidar_fusion if lidar_fusion == "default" else lidar_fusion
        if fu == "auto":
            fu = "multi" if mode == "proposed" else "off"
        return self._vision_route(res, image, sc, k, tm, done, odom_then, odom_now, fusion=fu if fu in ("f1", "f2", "multi") else None)

    # ---- LiDAR だけの経路
    def _lidar_route(self, res, sc, prior, k, tm, done, why):
        if prior is not None:
            c = Candidate(*prior, source="prior", rank=1)
            if sc is not None and self.map is not None:
                l0 = time.perf_counter()
                c.scan_score = c.score = self.map.score(prior, sc)
                tm["lidar_ms"] = round((time.perf_counter() - l0) * 1000, 1)
                res.confidence, res.confidence_kind = c.scan_score, "scan_likelihood"
            res.candidates, res.route, res.reason = [c], "lidar_only", f"{why}。事前の姿勢をそのまま返す(追跡は AMCL に任せる)"
            return done()
        if sc is None or self.map is None:
            res.route, res.error, res.reason = "none", "事前姿勢も scan・map もないので答えられません", why
            return done()
        l0 = time.perf_counter()
        found = self.map.global_search(sc, k)
        tm["lidar_ms"] = round((time.perf_counter() - l0) * 1000, 1)
        res.candidates = [Candidate(*p, source="lidar_global", rank=i + 1, score=s, scan_score=s) for i, (p, s) in enumerate(found)]
        if found:
            res.confidence, res.confidence_kind = found[0][1], "scan_likelihood"
        res.route, res.reason = "lidar_global", f"{why}。事前姿勢がないので、スキャンだけで地図に対する全域照合を行った"
        return done()

    # ---- 画像検索 + VLM の経路
    def _vision_route(self, res, image, sc, k, tm, done, odom_then, odom_now, fusion=None):
        sp = self.spec
        r = sp.retrieval
        im = to_pil(image)
        if self.lidar_db is not None and sc is not None:
            from .lidar_place import beams_from_scan
            tm["embed_ms"] = 0.0
            s0 = time.perf_counter()
            kw = {"merge_dist": float(r["merge_dist_m"]), **self._lidar_kwargs}
            cands = self.lidar_db.search(beams_from_scan(sc), k=int(r["k"]), refine=self.lidar_refine, **kw)
        else:
            e0 = time.perf_counter()
            with self._lock:
                q = self.embedder.embed_images([im])[0]
            tm["embed_ms"] = round((time.perf_counter() - e0) * 1000, 1)
            s0 = time.perf_counter()
            cands = self.db.search(q, k=int(r["k"]), pool=int(r["pool"]), merge_dist=float(r["merge_dist_m"]), merge_yaw=math.radians(float(r["merge_yaw_deg"])))
        tm["search_ms"] = round((time.perf_counter() - s0) * 1000, 1)
        retr = [Candidate(c["x"], c["y"], c["yaw"], "retrieval", score=c["score"], meta={"support": c["support"], "frame": c["frame"]}) for c in cands]
        vlm_c: Optional[Candidate] = None
        if cands:
            prompt = build_prompt([(c["x"], c["y"], c["yaw"]) for c in cands])
            v0 = time.perf_counter()
            res.vlm_called = True
            try:
                out = self.backend.generate(im, prompt, sp.vlm_input["image_size"])
                tm["vlm_ms"] = round((time.perf_counter() - v0) * 1000, 1)
                d = parse_answer(out["raw"], len(cands))
                res.vlm = {"choice": None if d is None else int(d["choice"]), "raw": out["raw"], "tokens": out.get("tokens"), "n_candidates": len(cands)}
                if d is None:
                    res.error = "VLM の答えの形式が正しくありません"
                else:
                    vlm_c = Candidate(float(d["x"]), float(d["y"]), (math.radians(float(d["yaw_deg"])) + math.pi) % (2 * math.pi) - math.pi, "vlm",
                                      meta={"choice": int(d["choice"])})
            except Exception as ex:          # 通信断・タイムアウトなど。VLM なしで続ける(検索の候補を返す)
                tm["vlm_ms"] = round((time.perf_counter() - v0) * 1000, 1)
                res.error = f"VLM が使えません: {type(ex).__name__}: {str(ex)[:120]}"
        else:
            res.error = "DB に候補がありません"
        allc = ([vlm_c] if vlm_c else []) + retr
        if odom_then is not None and odom_now is not None:
            for c in allc:
                c.x, c.y, c.yaw = advance(c.pose, tuple(odom_then), tuple(odom_now))
                c.meta["advanced_by_odom"] = True
        if fusion and sc is not None and self.map is not None:
            allc = self._fuse_lidar(res, allc, sc, fusion, tm)
        for i, c in enumerate(allc[:k], 1):
            c.rank = i
        res.candidates = allc[:k]
        if sc is not None and self.map is not None:
            l0 = time.perf_counter()
            for c in res.candidates:
                if c.scan_score is None:
                    c.scan_score = self.map.score(c.pose, sc)
            tm["lidar_ms"] = round(tm.get("lidar_ms", 0.0) + (time.perf_counter() - l0) * 1000, 1)
        if res.fusion is not None and res.candidates:
            top = res.candidates[0]
            res.route = {"lidar_global": "lidar_global", "vlm": "vlm"}.get(top.source, "retrieval_verified" if vlm_c is not None else "retrieval_fallback")
            res.confidence, res.confidence_kind = top.scan_score, "scan_likelihood"
            res.fallback = res.fallback or (vlm_c is None and bool(retr))
            res.reason += f"。LiDAR 全域照合の候補を足し、スキャンの一致度が最大の {top.source} を先頭にした(lidar_fusion={fusion})"
        elif vlm_c is not None:
            res.route = "vlm"
            top = res.candidates[0]
            if top.scan_score is not None:
                res.confidence, res.confidence_kind = top.scan_score, "scan_likelihood"
            elif vlm_c.meta.get("choice", 0) > 0:
                res.confidence, res.confidence_kind = retr[vlm_c.meta["choice"] - 1].score, "retrieval_similarity"
        elif retr:
            res.route, res.fallback = "retrieval_fallback", True
            res.confidence, res.confidence_kind = retr[0].score, "retrieval_similarity"
            res.reason += "。VLM の答えが得られなかったので、画像検索の候補をそのまま返す"
        else:
            res.route = "none"
        return done()

    # ---- 複数の種(2026-12-18)
    def _make_seed_plan(self, img_cands, glob):
        """候補を 1 件に絞らず、複数の種として粒子へ配分する計画。返す先頭の姿勢(candidates[0])は f2 と同じ。受け取る側(Result.particle_seeds・AMCL の初期化)が重みに従って粒子を撒く。"""
        img = sorted(img_cands, key=lambda c: (-(c.scan_score or 0.0), self._SRC_PRIORITY.get(c.source, 9)))[:1]
        avail = {"img": img[:1], "g1": glob[:1], "g2": glob[1:2]}
        seeds = [(avail[n][0], w, n) for n, w in SEED_PLANS[self.seed_plan] if avail[n]]
        tot = sum(w for _, w, _ in seeds)
        return [{"x": c.x, "y": c.y, "yaw": c.yaw, "source": c.source, "role": n, "weight": round(w / tot, 6), "scan_score": c.scan_score} for c, w, n in seeds]

    # ---- LiDAR 全域候補の併用(2026-12-17)
    _SRC_PRIORITY = {"vlm": 0, "retrieval": 1, "lidar_global": 2}

    def _fuse_lidar(self, res, allc, sc, fusion, tm):
        """画像検索 + VLM の候補(allc)に LiDAR 全域照合の上位 5 を足し、スキャンの一致度の降順に並べ替える(F1)。
        F2 では画像・VLM の候補も、全域の候補と同じ局所探索で精密化してから比べる(精密化後の姿勢を返す)。しきい値なし。"""
        l0 = time.perf_counter()
        n_img = len(allc)
        if fusion in ("f2", "multi"):
            for c in allc:
                p, s = self.map.refine(c.pose, sc)
                c.meta["refined_from"] = [round(c.x, 4), round(c.y, 4), round(c.yaw, 5)]
                c.x, c.y, c.yaw = p
                c.scan_score = s
        else:
            for c in allc:
                c.scan_score = self.map.score(c.pose, sc)
        found = self.map.global_search(sc, 5)
        glob = [Candidate(*p, source="lidar_global", score=s, scan_score=s) for p, s in found]
        merged = sorted(allc + glob, key=lambda c: (-(c.scan_score or 0.0), self._SRC_PRIORITY.get(c.source, 9)))
        if fusion == "multi":
            res.seed_plan = self._make_seed_plan(allc, glob)
        tm["fusion_ms"] = round((time.perf_counter() - l0) * 1000, 1)
        tm["lidar_ms"] = tm["fusion_ms"]
        res.fusion = {"method": fusion, "n_image_candidates": n_img, "n_lidar_global": len(glob), "top_source": merged[0].source if merged else None,
                      "image_best_scan_score": max([c.scan_score for c in allc], default=None), "lidar_best_scan_score": glob[0].scan_score if glob else None}
        return merged
