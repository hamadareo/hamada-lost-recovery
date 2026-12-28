"""ロボット側の司令塔(RobotAgent)。ローカル(Jetson)で動き、サーバー(GotoService)へは Transport 越しに頼む。

ローカルが持つもの: Nav2 へのゴール送信・取消、追従中の LiDAR 追跡(FollowController)、最小距離の安全、サーキットブレーカーと縮退制御、規則による指示解釈(停止・追従解除は常にローカルで効く)。
サーバーに頼むもの: LLM による指示解釈、VLM による接地・再確認・人の指名、意味地図、探索の判断。
縮退: サーバー不達なら新規目標を受けない / 移動中のゴールは Nav2 が継続 / 追従は安全に停止(追従の再開は人の再指示)。
**cmd_vel は出さない**。
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

from . import vocab as V
from .follow import FollowConfig, FollowController, FollowOutput, classify_rgb, dynamic_clusters, torso_color
from .geometry import CameraModel, Grid, wrap
from .instruction import ask_question, parse_rules
from .link import CircuitBreaker, LinkError
from .planner import default_stop_distance, goal_for_target
from .types import GoalSpec, GotoResult, TargetSpec


@dataclass
class AgentConfig:
    deadline_s: float = 8.0                 # サーバー呼び出しの締め切り
    parse_deadline_s: float = 6.0
    heartbeat_s: float = 0.5
    heartbeat_deadline_s: float = 0.5
    heartbeat_fails: int = 2
    explore_timeout_s: float = 300.0
    goto_timeout_s: float = 240.0
    tick_s: float = 0.5
    observe_period_s: float = 2.5           # 移動中・探索中に画像を送る間隔
    observe_min_move_m: float = 0.8
    verify_dist_m: float = 3.5              # この距離まで近づいたら再確認
    verify_final: bool = True
    follow_requires_link: bool = True       # 追従中にリンクが切れたら安全に停止する(ユーザー決定)
    follow_max_s: float = 600.0
    follow_designate_retry_s: float = 12.0
    robot_radius: float = 0.3
    breaker_fails: int = 3
    breaker_reset_s: float = 5.0
    use_remote_parse: bool = True
    reverify_conf_stop: bool = True
    inspect_labels: bool = True             # 文字で指名された箱が読めていないとき、箱へ近づいて読み直す(label_text があるときだけ働く)
    inspect_dist_m: float = field(default_factory=lambda: float(os.environ.get("GOTO_INSPECT_DIST", "1.4")))   # 評価用に環境変数で上書き(既定 1.4)
    inspect_max_views: int = field(default_factory=lambda: int(os.environ.get("GOTO_INSPECT_MAX", "12")))
    inspect_reread: bool = field(default_factory=lambda: os.environ.get("GOTO_INSPECT_REREAD", "0") == "1")   # 検査の観測で、箱を切り出して文字を読み直す(評価用に環境変数、既定 0)
    home: Optional[Tuple[float, float, float]] = None
    # 通信断のとき、ロボット側に持つ意味地図のコピーだけで「地図にある物」へ向かう(既定 False = 従来どおり、切断中は新しい指示を受けない)。
    # 探索・VLM による確認はしない。地図に無い物は動かずに報告する。停止・禁止ゾーン・Nav2 の衝突回避は従来どおり。
    offline_known_goto: bool = False
    # --- 計画 9(リンクの欠落への頑健化。すべて既定 off = 従来どおり。環境変数でも設定できる)
    # 案 1: 追従の切断判定。0 = 従来(ping が heartbeat_fails 回連続で失敗)。> 0: 失敗が連続してこの秒数続いたら切断とみなす(短い欠落では止めない)
    link_down_after_s: float = field(default_factory=lambda: float(os.environ.get("GOTO_LINK_DOWN_AFTER_S", "3")))
    # 案 2: 切断と判定したあと、停止して待ち、リンクが follow_resume_stable_s 秒安定したら、同じ対象(トラックが継続している人)に限って自動で再開する
    follow_auto_resume: bool = field(default_factory=lambda: os.environ.get("GOTO_FOLLOW_AUTO_RESUME", "0") == "1")
    follow_resume_stable_s: float = 3.0
    follow_resume_max_s: float = 60.0       # これを超えて切れていたら再開せず、従来どおり停止して報告
    follow_resume_max_dist_m: float = 6.0   # 再開してよい人の距離の範囲 [最小距離, この値]
    # 案 3: goto が「通信が切れた」で refused になったら、リンクが goto_retry_stable_s 秒安定してから 1 回だけ同じ指示を再試行する
    goto_retry_on_link: bool = field(default_factory=lambda: os.environ.get("GOTO_RETRY_ON_LINK", "0") == "1")
    goto_retry_stable_s: float = 3.0
    goto_retry_wait_max_s: float = 60.0
    # --- 計画 10: 呼び出しごとの短い検出時間と即時再試行(既定 off = 従来)。ping は対象外
    call_ack_timeout_s: float = field(default_factory=lambda: float(os.environ.get("GOTO_CALL_ACK_S", "2")))     # 要求が届かないことを検出するまでの時間(0 = deadline_s)
    call_retries: int = field(default_factory=lambda: int(os.environ.get("GOTO_CALL_RETRIES", "2")))             # 失敗時の再試行の最大回数
    call_backoff_s: float = 0.5             # 再試行の前の待ち(指数: 0.5, 1, 2, ...)
    call_total_budget_s: float = 20.0       # 1 回の問い合わせ(再試行を含む)の待ち時間の上限
    offline_min_conf: float = 0.3
    offline_half_life_s: float = 1800.0
    offline_min_obs: int = 2                # 完成版の既定 = 計画 7 の O_D2(count 地図 + dedupe 1.5 m + min_obs 2)。通信断の地図検索側だけ。オンラインの ServiceConfig は変えない
    offline_dedupe_radius_m: float = 1.5    # 通信断の地図検索で、同種・同色で近い候補をまとめる半径(既定 0 = まとめない)


class RobotAgent:
    def __init__(self, env, transport, grid: Grid, cam: CameraModel, cfg: AgentConfig = AgentConfig(), follow_cfg: FollowConfig = FollowConfig()):
        self.env, self.transport, self.grid, self.cam, self.cfg, self.follow_cfg = env, transport, grid, cam, cfg, follow_cfg
        self.breaker = CircuitBreaker(env.now, cfg.breaker_fails, cfg.breaker_reset_s)
        self.follow: Optional[FollowController] = None
        self._follow_active = False
        self._stop_requested = False
        self._hb_t = -1e9
        self._hb_fails = 0
        self.link_down_since: Optional[float] = None
        self._hb_ok_since: Optional[float] = None
        self._follow_paused = False
        self._pause_t0: Optional[float] = None
        self.resume_stats = {"paused": 0, "resumed": 0, "pause_s": 0.0}
        self.home = cfg.home
        self.log: List[Tuple[float, str]] = []
        self.stats = {"calls": 0, "link_errors": 0, "goals": 0}
        self.keepout: Optional[np.ndarray] = None
        self.local_map = None                   # 意味地図のコピー(通信が生きているときに sync_local_map で更新)。人・画像は入っていない
        self.local_map_sync_t: Optional[float] = None

    # ================================================================ 低レベル
    def _log(self, m: str) -> None:
        self.log.append((self.env.now(), m))

    @property
    def link_up(self) -> bool:
        return self.breaker.up and self._hb_fails < self.cfg.heartbeat_fails

    def _wait(self, sec: float, hook: Optional[Callable] = None) -> None:
        """模擬時間で sec 秒、ローカル制御を続けながら待つ(実時間の Transport では何もしない: すでに待っている)。"""
        if getattr(self.transport, "real_time", False):
            return
        left = sec
        while left > 1e-9:
            dt = min(self.cfg.tick_s, left)
            self.env.advance(dt)
            left -= dt
            self._local_hooks()

    def _local_hooks(self) -> None:
        if self._follow_active and self.follow is not None:
            self._follow_tick(self.env.now())

    def call(self, op: str, payload: dict, deadline: Optional[float] = None) -> dict:
        deadline = deadline or self.cfg.deadline_s
        if not self.breaker.allow():
            raise LinkError("breaker_open")
        cfg = self.cfg
        if op == "ping" or (cfg.call_retries <= 0 and cfg.call_ack_timeout_s <= 0):
            return self._call_once(op, payload, deadline)
        # 計画 10: 短い検出時間 + 指数バックオフの再試行(合計の待ちに上限)。同じ _rid を付け、サーバーは再実行しない(冪等)
        self._rid_n = getattr(self, "_rid_n", 0) + 1
        payload = dict(payload, _rid=f"{id(self) & 0xffffff:x}-{self._rid_n}")
        t_start = self.env.now()
        backoff = cfg.call_backoff_s
        attempt = 0
        while True:
            try:
                return self._call_once(op, payload, deadline, ack_s=(cfg.call_ack_timeout_s or None), record=False)
            except LinkError as e:
                if getattr(e, "server", False) or attempt >= cfg.call_retries or self.env.now() + backoff - t_start > cfg.call_total_budget_s or self._stop_requested:
                    self.breaker.failure()
                    self.stats["link_errors"] += 1
                    if self.link_down_since is None:
                        self.link_down_since = t_start
                    raise
                self.stats["retries"] = self.stats.get("retries", 0) + 1
                self._wait(backoff)
                backoff *= 2
                attempt += 1

    def _call_once(self, op: str, payload: dict, deadline: float, ack_s: Optional[float] = None, record: bool = True) -> dict:
        t0 = self.env.now()
        self.stats["calls"] += 1
        try:
            resp, elapsed = self.transport.call(op, payload, t0, deadline) if ack_s is None else self.transport.call(op, payload, t0, deadline, ack_s)
        except LinkError as e:
            if record:
                self.breaker.failure()
                self.stats["link_errors"] += 1
            self._wait(getattr(e, "elapsed", deadline))
            if record and self.link_down_since is None:
                self.link_down_since = t0
            raise
        if elapsed > deadline:
            if record:
                self.breaker.failure()
                self.stats["link_errors"] += 1
            self._wait(deadline)
            e = LinkError("deadline"); e.elapsed = deadline
            raise e
        self._wait(elapsed)
        self.breaker.success()
        self._hb_fails = 0
        self.link_down_since = None
        if "error" in resp:
            e = LinkError(resp["error"]); e.server = True
            raise e
        return resp

    def heartbeat(self) -> bool:
        """定期の ping(追従中のリンク監視)。成功で True。連続 heartbeat_fails 回の失敗で「切断」とみなす。"""
        t = self.env.now()
        if t - self._hb_t < self.cfg.heartbeat_s - 1e-9:
            return self._hb_fails == 0
        self._hb_t = t
        try:
            self.transport.call("ping", {}, t, self.cfg.heartbeat_deadline_s)
            self._hb_fails = 0
            self.link_down_since = None
            if self._hb_ok_since is None:
                self._hb_ok_since = t
            return True
        except LinkError:
            self._hb_ok_since = None
            self._hb_fails += 1
            if self.link_down_since is None:
                self.link_down_since = t
            return False

    def sync_local_map(self) -> bool:
        """サーバーの意味地図のコピーをロボット側へ取り込む(通信が生きているときだけ)。成功で True。"""
        from .semantic_map import SemanticMap
        try:
            r = self.call("snapshot", {})
        except LinkError:
            return False
        m = SemanticMap()
        m.load_snapshot(r["snapshot"])
        self.local_map, self.local_map_sync_t = m, self.env.now()
        return True

    def request_stop(self) -> None:
        """「止まれ」「追従をやめて」: ローカルで即時に効く(サーバー不要)。"""
        self._stop_requested = True

    def _send_goal(self, x, y, yaw) -> None:
        self.env.nav.send_goal(x, y, yaw)
        self.stats["goals"] += 1

    def _pose(self):
        return self.env.pose()

    # ================================================================ 指示
    def parse(self, text: str) -> Optional[GoalSpec]:
        g = parse_rules(text)
        if g.intent == "stop":
            return g
        if g.confidence >= 0.9 and g.intent != "unknown":
            return g
        if self.cfg.use_remote_parse and self.breaker.allow():
            try:
                r = self.call("parse", {"text": text}, self.cfg.parse_deadline_s)
                d = r["spec"]
                d["targets"] = [TargetSpec(**t) for t in d.get("targets", [])]
                d.pop("wait_target", None)
                return GoalSpec(**{k: v for k, v in d.items() if k in GoalSpec.__dataclass_fields__})
            except LinkError:
                pass
        return g if g.intent != "unknown" else None

    def execute(self, text: str) -> GotoResult:
        r = self._execute_once(text)
        # 案 3(既定 off): 通信断で refused になったら、リンクが安定してから 1 回だけ同じ指示を再試行する
        if self.cfg.goto_retry_on_link and r.status == "refused" and (r.info or {}).get("reason") == "link_down" and not self._stop_requested:
            t_end = self.env.now() + self.cfg.goto_retry_wait_max_s
            while self.env.now() < t_end:
                if self._probe():
                    self._wait(self.cfg.goto_retry_stable_s)
                    if self._probe():
                        r2 = self._execute_once(text)
                        r2.info = {**(r2.info or {}), "retried_after_link": True}
                        return r2
                else:
                    self._wait(1.0)
            r.info = {**(r.info or {}), "retry_gave_up": True}
        return r

    def _execute_once(self, text: str) -> GotoResult:
        t0 = self.env.now()
        self._stop_requested = False
        spec = None
        # 停止は常にローカルで即時
        pre = parse_rules(text)
        if pre.intent == "stop":
            self.env.nav.cancel()
            was = self._follow_active
            self._follow_active = False
            if self.follow is not None:
                self.follow.stop(self.env.now(), "user")
            return GotoResult("aborted", "停止しました" + ("(追従を終了)" if was else ""), spec=pre.to_dict(), sim_time_s=self.env.now() - t0)
        # 新規の指示は、サーバーに届くときだけ受け付ける(切断中は受けない)。例外: offline_known_goto が有効なら、地図にある物への移動だけ受ける
        offline_ok = False
        if self.cfg.offline_known_goto and self.breaker.allow():
            offline_ok = not self.sync_local_map() and self.local_map is not None      # 地図のコピーを更新できなければ、いまは切れているとみなす
        if offline_ok:
            r = self._offline_goto(text, t0)
            if r is not None:
                return r
        if not self.link_up and not self._probe():
            return GotoResult("refused", "サーバーに届かないため、新しい指示は受け付けません(現在の目標があれば Nav2 が続けます)", info={"reason": "link_down"}, sim_time_s=self.env.now() - t0)
        spec = self.parse(text)
        if spec is None or spec.intent == "unknown":
            return GotoResult("ask", "指示を理解できませんでした。例: 『トイレの標識まで行って』『青い箱はどこ?』", question="どこへ行きますか?", sim_time_s=self.env.now() - t0)
        res = self._dispatch(spec)
        res.spec = spec.to_dict()
        res.sim_time_s = self.env.now() - t0
        return res

    def _offline_goto(self, text: str, t0: float) -> Optional[GotoResult]:
        """通信断。ロボット側の地図のコピーだけで、規則で解釈できる「〜まで行って」に答える。
        地図にある → Nav2(LiDAR の衝突回避)だけで向かう(VLM の再確認なし)。地図に無い → 動かずに報告(探索には VLM が要る)。解釈できない/移動以外 → None(従来の拒否)。"""
        spec = parse_rules(text)
        if spec.intent not in ("goto", "where") or not spec.targets or spec.confidence < 0.9:
            return None
        t = spec.targets[0]
        if t.kind == "person":
            return None
        m = self.local_map
        pose = self._pose()
        cands = [c for c in m.query(t, (pose[0], pose[1]), now=self.env.now(), half_life_s=self.cfg.offline_half_life_s, min_obs=self.cfg.offline_min_obs) if c["conf"] >= self.cfg.offline_min_conf]
        cands = m.dedupe(cands, self.cfg.offline_dedupe_radius_m)
        age = None if self.local_map_sync_t is None else round(self.env.now() - self.local_map_sync_t, 1)
        info = {"offline": True, "map_copy_age_s": age, "verified": False}
        if not cands:
            return GotoResult("not_found", "通信が切れていて、地図に記憶がありません。探索には通信が必要なので、その場で止まって報告します", spec=spec.to_dict(),
                              info={**info, "reason": "offline_unknown"}, sim_time_s=self.env.now() - t0)
        pick = None
        if len(cands) == 1 or spec.policy in ("best",):
            pick = cands[0]
        elif spec.policy == "nearest":
            pick = min(cands, key=lambda c: c["dist"] if c["dist"] is not None else 1e9)
        elif spec.policy == "most_recent":
            pick = max(cands, key=lambda c: c["last_seen"])
        if pick is None:
            return GotoResult("ask", ask_question(spec, cands), candidates=cands[:8], question=ask_question(spec, cands), spec=spec.to_dict(), info=info, sim_time_s=self.env.now() - t0)
        ko = None
        if m.zones():
            from .planner import keepout_mask
            ko = keepout_mask(self.grid, m.zones())
            j, i = self.grid.to_ij(pick["x"], pick["y"])
            if self.grid.inside(j, i) and ko[j, i]:
                return GotoResult("refused", "立入禁止・危険の標識がある区域のため向かいません", candidates=[pick], spec=spec.to_dict(), info={**info, "reason": "keepout"}, sim_time_s=self.env.now() - t0)
        stop = spec.stop_distance or default_stop_distance(pick["kind"], t.relation)
        goal = goal_for_target(self.grid, (pick["x"], pick["y"]), (pose[0], pose[1]), stop, keepout=ko)
        if goal is None:
            return GotoResult("reported", "地図に記憶はありますが、到達できる位置がありません", candidates=[pick], spec=spec.to_dict(), info={**info, "reason": "unreachable"}, sim_time_s=self.env.now() - t0)
        if spec.intent == "where":
            return GotoResult("reported", f"{self._name(t)} は地図の記憶では ({pick['x']:.1f}, {pick['y']:.1f}) にあります(通信が切れているため再確認なし)", candidates=[pick],
                              goal_pose=(goal["x"], goal["y"], goal["yaw"]), spec=spec.to_dict(), info=info, sim_time_s=self.env.now() - t0)
        self._send_goal(goal["x"], goal["y"], goal["yaw"])
        res = self._run_nav_until(lambda: None, self.cfg.goto_timeout_s)
        gp = (goal["x"], goal["y"], goal["yaw"])
        if res == "stopped":
            return GotoResult("aborted", "停止しました", goal_pose=gp, spec=spec.to_dict(), info=info, sim_time_s=self.env.now() - t0)
        if res == "nav_succeeded":
            return GotoResult("arrived", "到着しました(通信が切れていたため、地図の記憶だけで向かいました。再確認はしていません)", goal_pose=gp, candidates=[pick],
                              evidence=self._evidence([pick]), spec=spec.to_dict(), info=info, sim_time_s=self.env.now() - t0)
        if res == "timeout":
            return GotoResult("timeout", "制限時間内に到達できませんでした", goal_pose=gp, spec=spec.to_dict(), info=info, sim_time_s=self.env.now() - t0)
        return GotoResult("error", "Nav2 が目標に到達できませんでした", goal_pose=gp, spec=spec.to_dict(), info=info, sim_time_s=self.env.now() - t0)

    def map_survey(self, max_s: float = 400.0, coverage_goal: float = 0.9, meta: Optional[dict] = None) -> dict:
        """探索の巡回(目標なし): 見て → 次の視点へ → 見て、を繰り返し、VLM が検出したものを意味地図に溜めて保存する。一度走れば地図ができる。"""
        t_start = self.env.now()
        views, cov, why = 0, 0.0, "time"
        try:
            self._observe()
            while self.env.now() - t_start < max_s:
                v = self.call("next_view", {"robot_xy": list(self._pose()[:2]), "pose": list(self._pose())})
                cov = float(v.get("coverage") or cov)
                if v.get("view") is None:
                    why = "no_view"
                    break
                if cov >= coverage_goal:
                    why = "coverage"
                    break
                views += 1
                self._send_goal(v["view"]["x"], v["view"]["y"], v["view"]["yaw"])
                res = self._run_nav_until(lambda: None, min(60.0, max_s - (self.env.now() - t_start)), observe=True)
                if res == "stopped":
                    why = "stopped"
                    break
                self._observe()
            r = self.call("save_map", {"t": self.env.now(), "meta": {"coverage": cov, "survey_views": views, "survey_s": round(self.env.now() - t_start, 1), **(meta or {})}})
        except LinkError:
            return {"views": views, "coverage": cov, "stopped": "link", "saved": False}
        return {"views": views, "coverage": cov, "stopped": why, "saved": r.get("saved"), "n_objects": r.get("n_objects"), "survey_s": self.env.now() - t_start}

    def _probe(self) -> bool:
        """リンクが切れていると思っているとき、1 回だけ ping して確かめる。"""
        if not self.breaker.allow():
            return False
        try:
            self.call("ping", {}, self.cfg.heartbeat_deadline_s)
            self._hb_fails = 0
            return True
        except LinkError:
            return False

    def _dispatch(self, spec: GoalSpec) -> GotoResult:
        it = spec.intent
        if it == "follow":
            return self.do_follow(spec)
        if it in ("goto", "where", "wait_at"):
            return self.do_goto(spec, spec.targets[0] if spec.targets else None, go=(it != "where"))
        if it == "set_home":
            self.set_home()
            return GotoResult("reported", "今の位置を持ち場にしました", info={"home": [round(v, 2) for v in self.home]})
        if it == "return":
            return self.do_return(spec)
        if it == "patrol":
            return self.do_patrol(spec)
        if it == "inspect":
            return self.do_inspect(spec)
        return GotoResult("error", f"未対応の指示: {it}")

    # ================================================================ 探して行く
    def _resolve(self, spec: GoalSpec, t: TargetSpec) -> dict:
        pose = self._pose()
        return self.call("resolve", {"target": t.to_dict(), "robot_xy": [pose[0], pose[1]], "t": self.env.now(), "policy": spec.policy,
                                     "stop_distance": spec.stop_distance, "language": spec.language})

    def _observe(self, reread: bool = False) -> Optional[dict]:
        img = self.env.image()
        if img is None:
            return None
        pose = self._pose()
        p = {"image": img, "scan": self.env.scan(), "pose": list(pose), "t": self.env.now()}
        if reread:
            p["reread"] = True
        return self.call("observe", p)

    def _run_nav_until(self, until: Callable[[], Optional[str]], timeout_s: float, observe: bool = False) -> str:
        """ゴールの最中、ローカルで時間を進める。until() が文字列を返したらそれを返す。observe=True なら一定の間隔で画像をサーバーへ送る。"""
        t_start = self.env.now()
        last_obs_t, last_obs_xy = -1e9, None
        while True:
            if self._stop_requested:
                self.env.nav.cancel()
                return "stopped"
            r = until()
            if r:
                return r
            st = self.env.nav.status()
            if st in ("succeeded", "failed", "canceled"):
                return "nav_" + st
            if self.env.now() - t_start > timeout_s:
                self.env.nav.cancel()
                return "timeout"
            if observe and self.breaker.allow() and self.link_up:
                p = self._pose()
                moved = last_obs_xy is None or math.hypot(p[0] - last_obs_xy[0], p[1] - last_obs_xy[1]) >= self.cfg.observe_min_move_m
                if self.env.now() - last_obs_t >= self.cfg.observe_period_s and moved:
                    last_obs_t, last_obs_xy = self.env.now(), (p[0], p[1])
                    try:
                        self._observe()
                    except LinkError:
                        pass
                    continue
            self.env.advance(self.cfg.tick_s)
            self._local_hooks()

    def locate(self, spec: GoalSpec, t: TargetSpec, allow_explore: bool = True) -> Tuple[str, dict]:
        """目標を意味地図から探し、無ければ探索して見つける。戻り値 (status, resolve 結果)。status: go / ask / none / all / refused / unreachable / link / stopped / timeout。"""
        t_start = self.env.now()
        explored = False
        n_view = 0
        n_insp, insp_done = 0, []
        while True:
            try:
                r = self._resolve(spec, t)
            except LinkError:
                return "link", {}
            d = r["decision"]
            if d in ("go", "ask", "all", "refused", "unreachable"):
                return d, r
            if d == "none" or not allow_explore:
                return "none", r
            # 探索
            if self.env.now() - t_start > self.cfg.explore_timeout_s:
                return "timeout", r
            if self.cfg.inspect_labels and t.attrs.get("label_text") and explored and n_insp < self.cfg.inspect_max_views:
                try:
                    iv = self.call("inspect_next", {"target": t.to_dict(), "robot_xy": list(self._pose()[:2]), "done": insp_done, "inspect_dist_m": self.cfg.inspect_dist_m})
                except LinkError:
                    return "link", {}
                if iv.get("view"):
                    n_insp += 1
                    insp_done.append([iv["id"], iv["side"]])
                    self._send_goal(iv["view"]["x"], iv["view"]["y"], iv["view"]["yaw"])
                    res = self._run_nav_until(lambda: None, min(45.0, self.cfg.explore_timeout_s - (self.env.now() - t_start)), observe=True)
                    if res == "stopped":
                        return "stopped", r
                    try:
                        self._observe(reread=self.cfg.inspect_reread)
                    except LinkError:
                        return "link", {}
                    continue
            if not explored:
                explored = True
                try:
                    self._observe()           # まずここで 1 枚見る
                except LinkError:
                    return "link", {}
                continue
            try:
                v = self.call("next_view", {"robot_xy": list(self._pose()[:2]), "pose": list(self._pose())})
            except LinkError:
                return "link", {}
            if v.get("view") is None:
                return "none", r
            n_view += 1
            self._send_goal(v["view"]["x"], v["view"]["y"], v["view"]["yaw"])
            res = self._run_nav_until(lambda: None, min(60.0, self.cfg.explore_timeout_s - (self.env.now() - t_start)), observe=True)
            if res == "stopped":
                return "stopped", r
            if self.env.now() - t_start > self.cfg.explore_timeout_s:
                return "timeout", r
            try:
                self._observe()
            except LinkError:
                return "link", {}

    def do_goto(self, spec: GoalSpec, t: Optional[TargetSpec], go: bool = True) -> GotoResult:
        if t is None:
            return GotoResult("ask", "どこへ行きますか?", question="目標を教えてください")
        if t.kind == "person":
            return GotoResult("refused", "人を目標に移動するには「ついてきて」と指示してください(静止した目標だけを扱います)")
        for attempt in range(4):
            st, r = self.locate(spec, t)
            if st == "go":
                break
            if st == "ask":
                return GotoResult("ask", r.get("question", ""), candidates=r["candidates"], question=r.get("question"))
            if st == "all":
                return GotoResult("reported", f"{r['n_candidates']} 件あります", candidates=r["candidates"], evidence=self._evidence(r["candidates"]))
            if st in ("none", "timeout"):
                return GotoResult("not_found", ("見つかりませんでした" if st == "none" else "制限時間内に見つかりませんでした")
                                  + ("(記憶にありません)" if t.memory_only else ""), info={"explore": st})
            if st == "refused":
                return GotoResult("refused", "立入禁止・危険の標識がある区域のため向かいません", candidates=r["candidates"], info={"reason": r.get("reason")})
            if st == "unreachable":
                return GotoResult("reported", "対象は見つかりましたが、到達できる位置がありません", candidates=r["candidates"], evidence=self._evidence(r["candidates"]))
            if st == "link":
                return GotoResult("refused", "通信が切れたため、新しい目標の探索・判断を中止しました", info={"reason": "link_down"})
            if st == "stopped":
                return GotoResult("aborted", "停止しました")
        else:
            return GotoResult("not_found", "見つかりませんでした")
        pick, goal = r["pick"], r["goal"]
        if not go:
            return GotoResult("reported", f"{self._name(t)} は ({pick['x']:.1f}, {pick['y']:.1f}) にあります", candidates=[pick], evidence=self._evidence([pick]), goal_pose=(goal["x"], goal["y"], goal["yaw"]))
        res = self._approach(spec, t, pick, goal)
        if spec.intent == "wait_at" and res.status == "arrived":
            res.message += "。ここで待機します(新しい指示か『止まれ』まで動きません)"
        return res

    def _name(self, t: TargetSpec) -> str:
        from .instruction import _display
        return _display(t, True)

    def _evidence(self, cands) -> List[dict]:
        return [{"id": c["id"], "x": round(c["x"], 2), "y": round(c["y"], 2), "n_obs": c["n_obs"], "conf": round(c["conf"], 2), "last_seen": round(c["last_seen"], 1),
                 "text": c.get("text"), "color": c.get("color")} for c in cands]

    def _approach(self, spec: GoalSpec, t: TargetSpec, pick: dict, goal: dict) -> GotoResult:
        """目標点へ向かう。近づいたら再確認(再接地)。物が動いていたら意味地図を更新して探索し直す。"""
        verified = False
        link_lost_note = False
        for retry in range(3):
            self._send_goal(goal["x"], goal["y"], goal["yaw"])
            tgt = (pick["x"], pick["y"])
            did = {"v": False}

            def until():
                p = self._pose()
                d = math.hypot(p[0] - tgt[0], p[1] - tgt[1])
                if self.cfg.verify_dist_m >= d and not did["v"] and self.cfg.verify_final:
                    return "verify"
                return None
            res = self._run_nav_until(until, self.cfg.goto_timeout_s)
            if res == "stopped":
                return GotoResult("aborted", "停止しました", goal_pose=(goal["x"], goal["y"], goal["yaw"]))
            if res == "verify":
                did["v"] = True
                out = self._verify(t, pick)
                if out == "absent":
                    self.env.nav.cancel()
                    self._log("target gone: " + str(pick["id"]))
                    st, r = self.locate(spec, t)
                    if st != "go":
                        return GotoResult("not_found", "近づいて確認すると、そこには無くなっていました。探しましたが他に見つかりません", info={"verified": "absent", "next": st})
                    pick, goal = r["pick"], r["goal"]
                    continue
                if out == "link":
                    link_lost_note = True
                if out == "present":
                    verified = True
                # 続行(present / unknown)
                res = self._run_nav_until(lambda: None, self.cfg.goto_timeout_s)
            if res == "stopped":
                return GotoResult("aborted", "停止しました")
            if res == "nav_succeeded":
                break
            if res == "timeout":
                return GotoResult("timeout", "制限時間内に到達できませんでした", goal_pose=(goal["x"], goal["y"], goal["yaw"]))
            if res in ("nav_failed", "nav_canceled"):
                return GotoResult("error", "Nav2 が目標に到達できませんでした", goal_pose=(goal["x"], goal["y"], goal["yaw"]))
        # 到着後の最終確認
        if self.cfg.verify_final and not verified:
            out = self._verify(t, pick)
            if out == "present":
                verified = True
            elif out == "absent":
                return GotoResult("not_found", "到着して確認すると、対象は見当たりませんでした", goal_pose=(goal["x"], goal["y"], goal["yaw"]), info={"verified": "absent"})
            elif out == "link":
                link_lost_note = True
        msg = "到着しました" if verified else ("到着しました(通信が切れていて再確認できていません)" if link_lost_note else "到着しました(対象を再確認できていません)")
        if not verified and self.cfg.reverify_conf_stop and not link_lost_note:
            return GotoResult("reported", "到着しましたが、近距離の再確認で対象を確認できません。停止して報告します", goal_pose=(goal["x"], goal["y"], goal["yaw"]),
                              candidates=[pick], info={"verified": "unconfirmed"})
        return GotoResult("arrived", msg, goal_pose=(goal["x"], goal["y"], goal["yaw"]), candidates=[pick], evidence=self._evidence([pick]), info={"verified": verified})

    def _verify(self, t: TargetSpec, pick: dict) -> str:
        """近距離の再確認: present / absent / unknown / link。"""
        img = self.env.image()
        if img is None:
            return "unknown"
        pose = self._pose()
        from .grounding import describe
        try:
            r = self.call("verify", {"image": img, "scan": self.env.scan(), "pose": list(pose), "t": self.env.now(), "target": dict(pick), "desc": describe(t)})
        except LinkError:
            return "link"
        if r.get("present") is True:
            return "present"
        if r.get("present") is False:
            return "absent"
        return "unknown"

    # ================================================================ 巡回・戻る・点検
    def do_patrol(self, spec: GoalSpec) -> GotoResult:
        legs = []
        for t in spec.targets:
            if self._stop_requested:
                break
            sub = GoalSpec(intent="goto", targets=[t], policy="nearest" if spec.policy in ("all", "ask") else spec.policy, stop_distance=spec.stop_distance, language=spec.language)
            r = self.do_goto(sub, t)
            legs.append({"target": t.label, "status": r.status, "message": r.message})
            if r.status not in ("arrived", "reported"):
                break
        ok = all(l["status"] == "arrived" for l in legs) and len(legs) == len(spec.targets)
        return GotoResult("arrived" if ok else "reported", f"{sum(l['status']=='arrived' for l in legs)}/{len(spec.targets)} か所を巡回しました", info={"legs": legs})

    def do_return(self, spec: GoalSpec) -> GotoResult:
        if self.home is None:
            return GotoResult("ask", "持ち場が登録されていません。今の位置を持ち場にしますか?", question="set_home?")
        pose = self._pose()
        r = goal_for_target(self.grid, (self.home[0], self.home[1]), (pose[0], pose[1]), 0.3, self.cfg.robot_radius)
        gx, gy = (self.home[0], self.home[1]) if r is None else (r["x"], r["y"])
        self._send_goal(gx, gy, self.home[2])
        res = self._run_nav_until(lambda: None, self.cfg.goto_timeout_s)
        if res == "nav_succeeded":
            return GotoResult("arrived", "持ち場に戻りました", goal_pose=(gx, gy, self.home[2]))
        return GotoResult("aborted" if res == "stopped" else "error", "持ち場に戻れませんでした: " + res)

    def set_home(self) -> None:
        self.home = self._pose()

    def do_inspect(self, spec: GoalSpec) -> GotoResult:
        rows = []
        for t in spec.targets:
            st, r = self.locate(spec, t)
            if st in ("go", "all", "ask"):
                rows.append({"target": t.label, "present": True, "candidates": [(round(c["x"], 1), round(c["y"], 1)) for c in r["candidates"][:3]]})
            elif st in ("none", "timeout"):
                rows.append({"target": t.label, "present": False})
            else:
                rows.append({"target": t.label, "present": None, "reason": st})
        return GotoResult("reported", "点検結果: " + ", ".join(f"{x['target']}={'あり' if x['present'] else ('なし' if x['present'] is False else '不明')}" for x in rows), info={"rows": rows})

    # ================================================================ 追従
    def do_follow(self, spec: GoalSpec) -> GotoResult:
        cfg = self.cfg
        t = spec.targets[0] if spec.targets else TargetSpec(label="person", kind="person")
        fc = FollowConfig(**{**self.follow_cfg.__dict__})
        if spec.follow_distance:
            fc.follow_distance = max(spec.follow_distance, fc.min_distance + 0.3)
        if spec.min_distance:
            fc.min_distance = spec.min_distance
        if spec.max_speed:
            fc.max_speed = spec.max_speed
        self.env.nav.set_speed_limit(fc.max_speed)
        self.follow = FollowController(self.grid, self.cam, fc, self.keepout)
        t_start = self.env.now()
        self.follow.begin_tracking(t_start)          # 指名の問い合わせの間も、ローカルの追跡は止めない
        self._follow_active = True
        # --- 指名: サーバー(VLM)で見た目から人を特定 → その位置を種にしてローカルが追う。届かなければローカルの色判定
        seed_xy, color = None, t.color
        designated = False
        while self.env.now() - t_start < cfg.follow_designate_retry_s:
            if self._stop_requested:
                self._follow_active = False; return GotoResult("aborted", "停止しました")
            img = self.env.image()
            scan = self.env.scan()
            pose = self._pose()
            t_img = self.env.now()
            if img is not None and self.link_up:
                try:
                    r = self.call("persons", {"image": img, "scan": scan, "pose": list(pose), "t": self.env.now(), "target": t.to_dict()})
                    ms = [p for p in r["persons"] if p["match"]]
                    if len(ms) == 1:
                        seed_xy, color, designated = (ms[0]["x"], ms[0]["y"]), ms[0]["color"] or color, True
                    elif len(ms) > 1:
                        if spec.policy in ("nearest", "best"):
                            m = min(ms, key=lambda p: p["range"])
                            seed_xy, color, designated = (m["x"], m["y"]), m["color"] or color, True
                        else:
                            q = "それらしい人が複数います。どの人ですか?(服の色などを教えてください)"
                            self._follow_active = False; return GotoResult("ask", q, question=q, candidates=[{"x": round(p["x"], 1), "y": round(p["y"], 1), "color": p["color"]} for p in ms])
                    elif len(r["persons"]) > 0 and not t.color and not t.attrs:
                        m = min(r["persons"], key=lambda p: p["range"])
                        seed_xy, color, designated = (m["x"], m["y"]), m["color"], True
                except LinkError:
                    pass
            if designated:
                break
            if not self.link_up and (t.color or spec.policy == "nearest"):
                designated = True            # ローカルの色判定 / 最も近い人で始める(SEARCH 状態で判定)
                break
            self._wait(cfg.tick_s)
        if not designated:
            self._follow_active = False; return GotoResult("not_found", "対象の人が見つかりませんでした")
        self.follow.start(self.env.now(), target_color=color, target_xy=seed_xy, target_t=t_img if seed_xy else None)
        self._follow_active = True
        self._follow_log = []
        end = "timeout"
        while self.env.now() - t_start < cfg.follow_max_s:
            if self._stop_requested:
                end = "user_stop"
                break
            self.env.advance(cfg.tick_s)
            out = self._follow_tick(self.env.now())
            if self.follow.state == "STOPPED":
                end = "stopped_internal"
                break
        self._follow_active = False
        if end == "user_stop":
            self.follow.stop(self.env.now(), "user")
            self.env.nav.cancel()
            return GotoResult("aborted", "追従をやめました", info=self._follow_info())
        if end == "timeout":
            self.follow.stop(self.env.now(), "timeout")
            self.env.nav.cancel()
            return GotoResult("timeout", "追従の制限時間になりました", info=self._follow_info())
        rep = getattr(self, "_follow_report", None)
        return GotoResult("lost" if (rep and "見失" in rep) or (rep and "見つかりません" in rep) else "aborted", rep or "追従を終了しました", info=self._follow_info())

    def _follow_info(self) -> dict:
        f = self.follow
        return {"min_distance_violations": f.min_dist_violations, "events": [e for _, e in f.log][-20:], "state": f.state}

    def _follow_tick(self, t: float) -> Optional[FollowOutput]:
        f = self.follow
        if f is None or f.state in ("IDLE", "STOPPED"):
            return None
        # リンク監視(追従中は定期 ping)。切れたら安全に停止
        if self.cfg.follow_requires_link:
            hb_ok = self.heartbeat()
            if self.cfg.link_down_after_s > 0:             # 案 1: 失敗が連続して N 秒続いたら切断
                declared = (not hb_ok) and self.link_down_since is not None and t - self.link_down_since >= self.cfg.link_down_after_s
            else:
                declared = (not hb_ok) and self._hb_fails >= self.cfg.heartbeat_fails
            if self._follow_paused:                         # 案 2: 一時停止中(ロボットは止まって待つ。追跡は続ける)
                tr = f.tracker.tracks.get(f.target_tid) if f.target_tid is not None else None
                rx, ry, _ = self._pose()
                dist = None if tr is None else math.hypot(tr.x - rx, tr.y - ry)
                if t - self._pause_t0 > self.cfg.follow_resume_max_s or f.state not in ("FOLLOW", "HOLD", "OCCLUDED"):
                    return self._follow_link_stop(t)
                if (hb_ok and self._hb_ok_since is not None and t - self._hb_ok_since >= self.cfg.follow_resume_stable_s
                        and tr is not None and tr.misses == 0 and f.cfg.min_distance <= dist <= self.cfg.follow_resume_max_dist_m):
                    self._follow_paused = False
                    self.resume_stats["resumed"] += 1
                    self.resume_stats["pause_s"] += t - self._pause_t0
                    f.last_goal = None
                    f.log.append((t, "resumed_after_link"))
            elif declared:
                if self.cfg.follow_auto_resume and f.state in ("FOLLOW", "HOLD", "OCCLUDED"):
                    self._follow_paused = True
                    self._pause_t0 = t
                    self._follow_pause_t = t
                    self.resume_stats["paused"] += 1
                    self.env.nav.cancel()
                    f.log.append((t, "paused:link_down"))
                else:
                    return self._follow_link_stop(t)
        img = None
        if t - getattr(self, "_last_img_t", -1e9) >= self.follow_cfg.appearance_period_s - 1e-9:
            self._last_img_t = t
            img = self.env.image()
        out = f.step(t, self._pose(), self.env.scan(), img)
        if self._follow_paused:                              # 一時停止中は、ゴールを出さず止まったまま(追跡と見た目の更新だけ続ける)
            self.env.nav.cancel()
            return out
        if out.cancel:
            self.env.nav.cancel()
        if out.goal is not None:
            self._send_goal(*out.goal)
        if out.report:
            self._follow_report = out.report
        return out

    def _follow_link_stop(self, t: float) -> FollowOutput:
        f = self.follow
        self._follow_paused = False
        f.stop(t, "link_down")
        self.env.nav.cancel()
        self._follow_report = "通信が切れたため追従を中断しました(自動では再開しません。再指示してください)"
        self._follow_stop_reason = "link_down"
        self._follow_stop_t = t
        self._follow_active = False
        return FollowOutput("STOPPED", cancel=True, events=["stopped:link_down"], report=self._follow_report)
