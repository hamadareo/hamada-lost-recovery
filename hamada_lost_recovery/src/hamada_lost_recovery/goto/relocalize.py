"""計画 11: 作業の途中で位置を見失ったときの復帰(LiDAR のみ。既定 off。評価の模擬環境用の包み LocEnv と、迷い検知・回復の LocGuard)。

  - LocEnv: 模擬環境(SimEnv)の包み。「エージェントが信じる姿勢(推定)」と「真の姿勢」を分ける。推定 = T ∘ 真。エージェントの目標は推定の座標系で受け取り、
    T の逆で真の座標系へ直して模擬 Nav2 に渡す。kidnap(持ち上げ・別の場所へ移動)で真の姿勢だけが飛ぶ(推定は連続 = オドメトリは動きを知らない)。
  - LocGuard: 迷い検知(地図に対するスキャンの一致度と全域整合の gap が連続して悪い)→ 即座に停止(ゴール取消)→ LiDAR 全域照合の上位 k を仮説にして、
    確信するまで低速で短く動いて再観測(オドメトリで仮説を動かし、新しいスキャンの一致度で支持を更新)→ 確信条件(plan16 の規則 a: 支持 c ≥ θc かつ曖昧さ m ≥ θm)を
    満たしたら推定を直し、最初の数 m は 0.2 m/s で検証しながら元のゴールを再送。確信できなければ停止して聞き返す(エージェントに停止を要求)。
    答えは「全域照合の 1 番」のまま(plan13: 合計点で 1 番を入れ替えると top1 が下がる)。入れ替えた場合の答えは反事実として記録だけする。
画像・個人属性は扱わない。cmd_vel は出さない(ゴールの送信・取消・速度上限だけ)。
"""
from __future__ import annotations

import math
import random
import time
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np

from .geometry import wrap


def compose(a, b):
    c, s = math.cos(a[2]), math.sin(a[2])
    return (a[0] + c * b[0] - s * b[1], a[1] + s * b[0] + c * b[1], wrap(a[2] + b[2]))


def inverse(a):
    c, s = math.cos(a[2]), math.sin(a[2])
    return (-(c * a[0] + s * a[1]), -(-s * a[0] + c * a[1]), wrap(-a[2]))


@dataclass
class GuardConfig:
    enabled: bool = True
    check_period_s: float = 1.0
    score_lo: float = 0.6          # 一致度がこれ未満が悪い(校正で固定)
    gap_hi: float = 0.08           # 全域整合の gap がこれより大きいと悪い(校正で固定)
    bad_ticks: int = 2             # 連続でこの回数悪いと「迷い」
    k: int = 5                     # 仮説の数(全域照合の上位)
    step_m: float = 1.0            # 再観測のための 1 回の移動距離
    max_steps: int = 5             # 再観測の最大回数(plan16: N≤5 を標準)
    theta_c: float = 0.50          # 支持(平均一致度)のしきい値(校正で固定)
    theta_m: float = 0.09          # 曖昧さ(3 m 以上離れた別の場所の最良支持との差)のしきい値(校正で固定)
    min_sep_m: float = 3.0
    move_speed: float = 0.2        # 回復中・検証中の速度(m/s)
    turn_rate: float = 1.0         # 向きを変える速度(rad/s)
    verify_dist_m: float = 2.0     # 回復後、この距離だけ低速で走りながら再検証
    max_recoveries: int = 3        # 1 エピソードの回復の最大回数(超えたら聞き返し)
    odom_scale_err: float = 0.03   # オドメトリの尺度誤差(plan13 と同じ)
    odom_yaw_err_deg: float = 1.0  # 1 ホップの向き誤差(度、ホップ数の平方根で増える)
    seed: int = 0
    # --- 計画 12: 聞き返しの後に人が現在地を教える(既定 off = ask_turns 0)
    ask_turns: int = 0               # 聞き返しの最大回数(0 = 従来: 聞き返して停止)
    turn_s: float = 8.0              # 1 往復(ロボットの質問 + 人の返事)にかかる模擬時間
    pool_k: int = 30                 # 人の言葉で絞り込む前の全域照合の候補数
    human_theta_c: float = 0.5       # 人の言葉で絞り込んだ候補の確信条件(校正で固定)
    human_theta_m: float = 0.09
    human_amb: str = "region"        # 曖昧さの比較相手: region(絞り込んだ候補だけ)/ global(絞り込む前の全候補)
    # --- 計画 13: 確信できないとき、候補地点の標識を低速で見に行って文字を読み、候補の追加確認にだけ使う(既定 off)
    sign_confirm: bool = False
    sign_theta_c: float = 0.50       # 確認の対象になる候補の LiDAR 支持の下限(計画 11 の θc と同じ)
    sign_band: float = 0.10          # 確認された候補の支持が、最良の支持よりこの値を超えて低くてはならない(VLM が悪い候補を持ち上げない)
    sign_d1: float = 1.4             # 1 回目に読む標識との距離(m)
    sign_d2: float = 1.0             # 2 回目(近づいて読み直す)
    sign_range_m: float = 6.0        # 候補の位置からこの距離以内の標識だけを見に行く
    sign_max_visits: int = 2         # 見に行く標識の最大数
    sign_max_move_m: float = 8.0     # 標識確認の移動距離の上限
    sign_vis_range: tuple = (0.6, 3.0)  # 「その候補なら見えるはず」の距離範囲(m)


class LocEnv:
    """SimEnv の包み。pose() は推定、真の姿勢は inner.nav.pose。未定義の属性は inner に委譲する。"""

    def __init__(self, inner, grid, guard_cfg: Optional[GuardConfig] = None, map_ctx=None, kidnap_t: float = -1.0, kidnap_to=None, kidnap_requires_active: bool = False):
        self.inner, self.grid = inner, grid
        self.T = (0.0, 0.0, 0.0)
        self.nav = _NavProxy(self)
        self.agent = None
        self.kidnap_t, self.kidnap_to, self.kidnap_requires_active = kidnap_t, kidnap_to, kidnap_requires_active   # kidnap_to: 姿勢 か、真の姿勢を受けて新しい姿勢を返す関数
        self.kidnapped = False
        self.human = None            # {"category", "signs", "rng"}: 模擬の人(採点側が設定)
        self.resolver = None         # 発話 → Region(Gazetteer.resolve)
        self.signdir = None          # 計画 13: 意味地図(survey)の標識 [{text,x,y,kind}]
        self.reader = None           # 計画 13: 画像 → 読めた標識の文字のリスト(局所 VLM)
        self.gt_signs = None         # 計画 13: 採点用(世界の標識)
        self.guard = LocGuard(self, guard_cfg, map_ctx) if (guard_cfg is not None and guard_cfg.enabled and map_ctx is not None) else None
        self.log = {"kidnap_t": None, "kidnap_dist": None, "wrong_run_m": 0.0, "wrong_run_s": 0.0, "polluted_obs": 0, "obs_total": 0, "max_speed_wrong": 0.0, "max_speed_verify": 0.0, "events": []}
        self._in_guard = False
        self._speed = 0.0
        self._prev_true = tuple(inner.nav.pose)

    def __getattr__(self, name):
        return getattr(self.__dict__["inner"], name)

    # ---- 推定と真の姿勢
    def true_pose(self):
        return tuple(self.inner.nav.pose)

    def pose(self):
        return compose(self.T, self.inner.nav.pose)

    # ---- 採点用の数値(本当の姿勢はこのクラスの外へ出さない。評価スクリプトはこれらの数値だけを受け取る)
    def dist_to(self, xy) -> float:
        """本当のロボット位置から、世界座標の点 xy までの距離(採点用)。"""
        p = self.inner.nav.pose
        return math.hypot(p[0] - xy[0], p[1] - xy[1])

    def track_err_to(self, est_xy, world_xy) -> float:
        """推定の座標系の点 est_xy(エージェントの追跡位置)を本当の世界座標へ直し、world_xy との距離を返す(採点用)。"""
        w = compose(inverse(self.T), (est_xy[0], est_xy[1], 0.0))
        return math.hypot(w[0] - world_xy[0], w[1] - world_xy[1])

    def speed(self) -> float:
        """直前の時間刻みの、エージェントの指示による本当の移動速度(m/s。回復中の移動は含まない)。"""
        return self._speed

    def speak(self, turn: int):
        """模擬の人の発話(本当のロボット位置を知っている人が話す)。人がいなければ None。"""
        h = self.human
        if not h:
            return None
        from .humanloop import make_utterance
        return make_utterance(h["category"], self.inner.nav.pose, h["signs"], h["rng"], turn)

    def region_has_body(self, region) -> bool:
        """人の言葉から作った候補領域に、本当のロボット位置が入っているか(採点用の真偽値)。"""
        return region.contains(self.inner.nav.pose)

    def score_reads(self, texts, lo=0.6, hi=3.5):
        """採点用: 本当の位置から見える標識の文字(距離 lo〜hi、視野内)と、読めた文字の照合。戻り値 (見えている数, 正しく読めた数, 見えていない文字を読んだ数)。"""
        if not self.gt_signs:
            return (0, 0, 0)
        import re as _re
        n = lambda t: _re.sub(r"[\s\-_.,:;/]+", "", str(t).lower())
        x, y, yaw = self.inner.nav.pose
        half = math.radians(self.inner.cam.hfov_deg) / 2 * 0.8
        vis = []
        for g in self.gt_signs:
            r = math.hypot(g["x"] - x, g["y"] - y)
            if lo <= r <= hi and abs(wrap(math.atan2(g["y"] - y, g["x"] - x) - yaw)) <= half:
                vis.append(n(g["text"]))
        ok = sum(1 for t in texts if n(t) in vis)
        return (len(set(vis)), ok, len(texts) - ok)

    def est_err(self) -> float:
        e, t = self.pose(), self.inner.nav.pose
        return math.hypot(e[0] - t[0], e[1] - t[1])

    def image(self):
        self.log["obs_total"] += 1
        if self.est_err() > 1.0:
            self.log["polluted_obs"] += 1
        return self.inner.image()

    # ---- 時間を進める(ここに kidnap と迷い検知を差し込む)
    def advance(self, dt):
        if self._in_guard:
            self._speed = 0.0
            return self.inner.advance(dt)
        before = self._prev_true
        self.inner.advance(dt)
        after = tuple(self.inner.nav.pose)
        step = math.hypot(after[0] - before[0], after[1] - before[1])
        self._speed = step / max(dt, 1e-6)
        if self.est_err() > 1.0:
            self.log["wrong_run_m"] += step
            self.log["wrong_run_s"] += dt if step > 1e-3 else 0.0
            self.log["max_speed_wrong"] = max(self.log["max_speed_wrong"], step / max(dt, 1e-6))
        if self.guard is not None and self.guard.verify_left > 0:
            self.log["max_speed_verify"] = max(self.log["max_speed_verify"], step / max(dt, 1e-6))
        self._prev_true = after
        if self.kidnap_t >= 0 and not self.kidnapped and self.inner.now() >= self.kidnap_t and self.kidnap_to is not None and (not self.kidnap_requires_active or self.inner.nav.status() == "active"):
            self.do_kidnap()
        if self.guard is not None:
            self._in_guard = True
            try:
                self.guard.tick()
            finally:
                self._in_guard = False
            self._prev_true = tuple(self.inner.nav.pose)

    def do_kidnap(self):
        est_before = self.pose()
        old = tuple(self.inner.nav.pose)
        new = tuple(self.kidnap_to(old) if callable(self.kidnap_to) else self.kidnap_to)
        goal_est = self.nav.last_goal_est if self.inner.nav.status() == "active" else None
        self.inner.nav.pose = new
        self.inner.nav._path, self.inner.nav._k = [], 0
        self.T = compose(est_before, inverse(new))            # 推定は連続(持ち上げ中のオドメトリは動きを知らない)
        self.kidnapped = True
        self.log["kidnap_t"] = round(self.inner.now(), 2)
        self.log["kidnap_dist"] = round(math.hypot(new[0] - old[0], new[1] - old[1]), 2)
        self.log["events"].append((round(self.inner.now(), 1), "kidnap", self.log["kidnap_dist"]))
        self._prev_true = new
        self.inner._scan = None
        if goal_est is not None:                              # Nav2 は推定の座標系で計画し直す(真の座標系では別の場所へ向かう)
            self.nav.send_goal(*goal_est)


class _NavProxy:
    def __init__(self, env: LocEnv):
        self.env = env
        self.last_goal_est = None

    def send_goal(self, x, y, yaw, frame="map"):
        self.last_goal_est = (x, y, yaw)
        gt = compose(inverse(self.env.T), (x, y, yaw))
        return self.env.inner.nav.send_goal(gt[0], gt[1], gt[2], frame)

    def __getattr__(self, name):
        return getattr(self.env.__dict__["inner"].nav, name)


class LocGuard:
    def __init__(self, env: LocEnv, cfg: GuardConfig, mc):
        self.env, self.cfg, self.mc = env, cfg, mc
        self.rng = random.Random(cfg.seed)
        self._last_check = -1e9
        self._bad = 0
        self.n_rec = 0
        self.verify_left = 0.0
        self._verify_prev = None
        self._saved_limit = None
        self.asked = False
        self.rec = []                      # 回復 1 回ごとの記録

    # ---- 一致度の測定
    def _measure(self):
        from ..types import Scan
        sc = Scan.from_any(self.env.inner.scan())
        est = self.env.pose()
        s = self.mc.score(est, sc)
        g = float(self.mc.check(est, sc)["gap"])
        return sc, s, g

    def tick(self):
        env, cfg = self.env, self.cfg
        if self.asked:
            return
        now = env.inner.now()
        if now - self._last_check < cfg.check_period_s:
            return
        self._last_check = now
        sc, s, g = self._measure()
        if self.verify_left > 0:                            # 回復後の検証中: 走った距離を数え、途中で悪くなったら再び迷い
            t = env.true_pose()
            if self._verify_prev is not None:
                self.verify_left -= math.hypot(t[0] - self._verify_prev[0], t[1] - self._verify_prev[1])
            self._verify_prev = t
            if self.verify_left <= 0:
                self._restore_speed()
        bad = (s < cfg.score_lo) or (g > cfg.gap_hi)
        self._bad = self._bad + 1 if bad else 0
        tk = env.log.setdefault("ticks", [])
        if len(tk) < 400:
            tk.append((round(now, 1), round(s, 2), round(g, 2), round(env.est_err(), 2)))
        if self._bad >= cfg.bad_ticks:
            self._bad = 0
            self.recover(detect_s=s, detect_gap=g)

    def _restore_speed(self):
        if self._saved_limit is not None:
            self.env.inner.nav.set_speed_limit(self._saved_limit)
            self._saved_limit = None
        self.verify_left = 0.0
        self._verify_prev = None

    # ---- 回復
    def recover(self, detect_s, detect_gap):
        env, cfg, inner = self.env, self.cfg, self.env.inner
        from ..types import Scan
        t_detect = inner.now()
        if self.n_rec >= cfg.max_recoveries:
            return self._ask("回復の上限")
        self.n_rec += 1
        rec = {"t_detect": round(t_detect, 1), "err_at_detect": round(env.est_err(), 2), "kidnap_to_detect_s": None if env.log["kidnap_t"] is None else round(t_detect - env.log["kidnap_t"], 1)}
        goal_est = env.nav.last_goal_est if inner.nav.status() == "active" else None
        inner.nav.cancel()                                   # 迷いを検知したら、まず止める(ローカル。サーバー不要)
        if self._saved_limit is None:
            self._saved_limit = inner.nav.limit
        inner.nav.set_speed_limit(cfg.move_speed)
        env.log["events"].append((round(t_detect, 1), "lost_detected", rec["err_at_detect"]))
        sc0 = Scan.from_any(inner.scan())
        found = self.mc.global_search(sc0, cfg.k)
        if not found:
            rec["outcome"] = "ask"; self.rec.append(rec)
            return self._ask("候補なし")
        hyps = [p for p, _ in found]
        sup = [[s] for _, s in found]
        odom = (0.0, 0.0, 0.0)
        steps, move_m = 0, 0.0
        decision = None
        while True:
            c, m = self._conf(hyps, sup)
            rec["c"], rec["m"] = round(c, 3), round(m, 3)
            if c >= cfg.theta_c and m >= cfg.theta_m:
                decision = 0
                break
            if steps >= cfg.max_steps:
                break
            moved = self._local_step(odom)
            if moved is None:
                break
            odom, d = moved
            move_m += d
            steps += 1
            sc = Scan.from_any(inner.scan())
            for i, h in enumerate(hyps):
                sup[i].append(self.mc.score(compose(h, odom), sc))
        rec["steps"], rec["move_m"] = steps, round(move_m, 2)
        env.log["recovery_move_m"] = env.log.get("recovery_move_m", 0.0) + move_m
        ans_idx = 0
        if decision is None and cfg.sign_confirm and env.signdir and env.reader is not None:
            j, odom = self._sign_stage(hyps, sup, odom, rec)
            if j is not None:
                decision, ans_idx = 0, j
        rec["t_end"] = round(inner.now(), 1)
        tp = env.true_pose()
        # 反事実(行動には使わない): 合計支持で 1 番を入れ替えた場合の答えの誤差、全域照合 1 番・上位 5 の最良の誤差
        errs = [math.hypot(compose(h, odom)[0] - tp[0], compose(h, odom)[1] - tp[1]) for h in hyps]
        j = int(np.argmax([float(np.mean(s)) for s in sup]))
        rec["top1_err"], rec["swap_err"], rec["top5_best_err"] = round(errs[0], 2), round(errs[j], 2), round(min(errs), 2)
        if decision is None:
            if cfg.ask_turns > 0 and env.resolver is not None and env.human is not None:
                return self._dialogue(rec, goal_est)
            rec["outcome"] = "ask"
            self.rec.append(rec)
            return self._ask("確信に達しない")
        ans = compose(hyps[ans_idx], odom)
        env.T = compose(ans, inverse(tp))                      # 推定を直す(答えが外れていれば、誤差が残る)
        rec["outcome"] = "recovered"
        if ans_idx:
            rec["via_sign"] = True
        rec["err_after"] = round(env.est_err(), 2)
        rec["t_recovered"] = round(inner.now(), 1)
        self.rec.append(rec)
        env.log["events"].append((round(inner.now(), 1), "recovered", rec["err_after"]))
        self.verify_left, self._verify_prev = cfg.verify_dist_m, env.true_pose()
        if goal_est is not None:                               # 元のゴールを再送(低速のまま最初の verify_dist_m を再検証しながら走る)
            env.nav.send_goal(*goal_est)

    def _idle(self, sec):
        n = max(1, int(round(sec / 0.5)))
        for _ in range(n):
            self.env.inner.advance(sec / n)

    def _dialogue(self, rec, goal_est):
        """聞き返す → 人の返事 → 領域に絞った仮説で再観測 → 確信すれば回復。確信しなければ、最大 ask_turns 回まで聞き返し、尽きたら停止。"""
        from ..types import Scan
        env, cfg, inner = self.env, self.cfg, self.env.inner
        rec["turns"] = []
        for turn in range(cfg.ask_turns):
            self._idle(cfg.turn_s)
            env.log["turns"] = env.log.get("turns", 0) + 1
            utt = env.speak(turn)
            region = env.resolver(utt) if utt else None
            t = {"turn": turn, "utt": utt, "resolved": region is not None}
            rec["turns"].append(t)
            env.log["events"].append((round(inner.now(), 1), "turn", turn))
            if region is None:
                continue
            t["region_has_body"] = env.region_has_body(region)
            sc0 = Scan.from_any(inner.scan())
            pool = self.mc.global_search(sc0, cfg.pool_k)
            inreg = [(p, s) for p, s in pool if region.contains(p)][: cfg.k]
            t["n_in_region"] = len(inreg)
            if not inreg:
                continue
            rest = [(p, s) for p, s in pool if all(p != q for q, _ in inreg)]
            hyps = [p for p, _ in inreg] + [p for p, _ in rest]
            sup = [[s] for _, s in inreg] + [[s] for _, s in rest]
            n_cmp = len(inreg) if cfg.human_amb == "region" else len(hyps)
            odom, steps, move_m, decision = (0.0, 0.0, 0.0), 0, 0.0, None
            while True:
                c, m = self._conf(hyps, sup, n_cmp)
                t["c"], t["m"] = round(c, 3), round(m, 3)
                if c >= cfg.human_theta_c and m >= cfg.human_theta_m:
                    decision = 0
                    break
                if steps >= cfg.max_steps:
                    break
                moved = self._local_step(odom)
                if moved is None:
                    break
                odom, d = moved
                move_m += d
                steps += 1
                sc = Scan.from_any(inner.scan())
                for i, h in enumerate(hyps):
                    sup[i].append(self.mc.score(compose(h, odom), sc))
            t["steps"], t["move_m"] = steps, round(move_m, 2)
            env.log["recovery_move_m"] = env.log.get("recovery_move_m", 0.0) + move_m
            if decision is not None:
                tp = env.true_pose()
                env.T = compose(compose(hyps[0], odom), inverse(tp))
                rec["outcome"] = "recovered"
                rec["via_human"] = True
                rec["n_turns"] = turn + 1
                rec["err_after"] = round(env.est_err(), 2)
                rec["t_recovered"] = round(inner.now(), 1)
                self.rec.append(rec)
                env.log["events"].append((round(inner.now(), 1), "recovered", rec["err_after"]))
                self.verify_left, self._verify_prev = cfg.verify_dist_m, env.true_pose()
                if goal_est is not None:
                    env.nav.send_goal(*goal_est)
                return
        rec["outcome"] = "ask"
        rec["n_turns"] = cfg.ask_turns
        self.rec.append(rec)
        return self._ask("人の言葉でも確信に達しない")

    # ---- 計画 13: 標識の文字による候補の追加確認(VLM は単独で位置を決めない。LiDAR の支持の条件は維持)
    def _visible_signs(self, pose):
        cfg, env = self.cfg, self.env
        half = math.radians(env.inner.cam.hfov_deg) / 2 * 0.8
        out = []
        for g in env.signdir:
            r = math.hypot(g["x"] - pose[0], g["y"] - pose[1])
            if cfg.sign_vis_range[0] <= r <= cfg.sign_vis_range[1] and abs(wrap(math.atan2(g["y"] - pose[1], g["x"] - pose[0]) - pose[2])) <= half \
                    and self._los(pose, g):
                out.append(g)
        return out

    def _los(self, pose, g):
        """壁に付いた標識の 0.3 m 手前までの視線が空いているか(標識自身は壁の占有セルにあるため手前で止める)。"""
        r = math.hypot(g["x"] - pose[0], g["y"] - pose[1])
        k = max(0.0, r - 0.3) / max(r, 1e-6)
        return self.env.grid.line_free((pose[0], pose[1]), (pose[0] + (g["x"] - pose[0]) * k, pose[1] + (g["y"] - pose[1]) * k))

    @staticmethod
    def _nt(t):
        import re
        return re.sub(r"[\s\-_.,:;/]+", "", str(t).lower())

    def _sign_move(self, odom, rel, sup, hyps, st):
        """仮説の座標系で計画した相対移動 rel=(x,y,yaw)(ロボット座標)を、低速で実行する。スキャンの空きを確認し、足りなければ中止(None)。戻り (odom, 移動距離)。"""
        env, cfg, inner = self.env, self.cfg, self.env.inner
        from ..types import Scan
        dist = math.hypot(rel[0], rel[1])
        a_rel = math.atan2(rel[1], rel[0]) if dist > 0.05 else 0.0
        plan = []
        if dist > 0.05:
            plan.append((a_rel, 0.0))
            n = max(1, int(math.ceil(dist / cfg.step_m)))
            plan += [(0.0, dist / n)] * n
            plan.append((wrap(rel[2] - a_rel), 0.0))
        else:
            plan.append((rel[2], 0.0))
        moved = 0.0
        for turn, seg in plan:
            x, y, yaw = inner.nav.pose
            nyaw = wrap(yaw + turn)
            nx, ny = x + seg * math.cos(nyaw), y + seg * math.sin(nyaw)
            if seg > 0:
                sc = inner.scan()
                r = np.asarray(sc["ranges"], float)
                ang = sc["angle_min"] + sc["angle_increment"] * np.arange(len(r))
                rr = np.where(np.isfinite(r), r, sc["range_max"])
                # 現在の向きから turn だけ回った向きの前方 ±15° の空き(回る前のスキャンで判定: 回転分をずらす)
                sel = np.abs(np.array([wrap(a - turn) for a in ang])) <= math.radians(15)
                if seg > 0 and (not sel.any() or rr[sel].min() < seg + 0.5):
                    return None
                if not (env.grid.is_free(nx, ny) and env.grid.clearance(nx, ny) > 0.3 and env.grid.line_free((x, y), (nx, ny))):
                    return None
            dur = abs(turn) / cfg.turn_rate + seg / cfg.move_speed
            n = max(1, int(round(dur / 0.5)))
            for _ in range(n):
                inner.advance(dur / n)
            new = (nx, ny, nyaw)
            inner.nav.pose = new
            inner._scan = None
            rel_s = compose(inverse((x, y, yaw)), new)
            k = 1.0 + self.rng.gauss(0, cfg.odom_scale_err)
            noisy = (rel_s[0] * k, rel_s[1] * k, wrap(rel_s[2] + math.radians(self.rng.gauss(0, cfg.odom_yaw_err_deg))))
            odom = compose(odom, noisy)
            moved += seg
            if seg > 0:
                sc = Scan.from_any(inner.scan())
                for i, h in enumerate(hyps):
                    sup[i].append(self.mc.score(compose(h, odom), sc))
        return odom, moved

    def _sign_read(self, odom, hyps, sup, st, cand):
        """今の位置で画像を 1 枚読み、各候補について「その候補なら見えるはずの標識の文字が読めたか」を返す。"""
        env = self.env
        t0 = time.time()
        texts = [t for t in (env.reader(env.image()) or []) if t]
        lat = time.time() - t0
        vis, ok, wrong = env.score_reads(texts)
        st["views"] += 1
        st["latency_s"] += lat
        st["n_vis_true"] += vis
        st["n_read_ok"] += ok
        st["n_read_wrong"] += wrong
        st["n_texts"] += len(texts)
        nt = set(self._nt(t) for t in texts)
        res = {}
        for j in cand:
            vs = self._visible_signs(compose(hyps[j], odom))
            res[j] = any(self._nt(g["text"]) in nt for g in vs)
        return res

    def _sign_stage(self, hyps, sup, odom, rec):
        """確信できなかったとき: LiDAR の支持が θc 以上の候補のうち、標識が意味地図にあるものを(支持の高い順に)最大 2 件、標識から d1 の位置まで低速で近づいて読み、d2 まで近づいて読み直す。
        2 回とも、ある 1 つの候補だけが「見えるはずの標識の文字」と一致し、その候補の支持が最良から band 以内なら、その候補を答えにする。戻り (候補番号か None, odom)。"""
        env, cfg = self.env, self.cfg
        st = rec.setdefault("sign", {"visits": 0, "views": 0, "latency_s": 0.0, "n_vis_true": 0, "n_read_ok": 0, "n_read_wrong": 0, "n_texts": 0, "move_m": 0.0, "aborted": 0, "matched": None})
        csup = lambda: [float(np.mean(s)) for s in sup]
        cs = csup()
        cand = [j for j in sorted(range(len(hyps)), key=lambda j: -cs[j]) if cs[j] >= cfg.sign_theta_c]
        visited = []
        for j in cand:
            if st["visits"] >= cfg.sign_max_visits or st["move_m"] >= cfg.sign_max_move_m:
                break
            cur = compose(hyps[j], odom)
            near = sorted([g for g in env.signdir if math.hypot(g["x"] - cur[0], g["y"] - cur[1]) <= cfg.sign_range_m], key=lambda g: math.hypot(g["x"] - cur[0], g["y"] - cur[1]))
            near = [g for g in near if (round(g["x"], 1), round(g["y"], 1)) not in visited]
            if not near:
                continue
            g = near[0]
            visited.append((round(g["x"], 1), round(g["y"], 1)))
            st["visits"] += 1
            reads = []
            ok_path = True
            for d in (cfg.sign_d1, cfg.sign_d2):
                cur = compose(hyps[j], odom)
                th = math.atan2(g["y"] - cur[1], g["x"] - cur[0])
                D = math.hypot(g["x"] - cur[0], g["y"] - cur[1])
                dd = min(d, D) if D > 0.3 else d
                tgt = (g["x"] - dd * math.cos(th), g["y"] - dd * math.sin(th), th)
                if not env.grid.line_free((cur[0], cur[1]), (tgt[0], tgt[1])):
                    ok_path = False
                    break
                mv = self._sign_move(odom, compose(inverse(cur), tgt), sup, hyps, st)
                if mv is None:
                    st["aborted"] += 1
                    ok_path = False
                    break
                odom, m = mv
                st["move_m"] += m
                reads.append(self._sign_read(odom, hyps, sup, st, cand))
            if not ok_path or len(reads) < 2:
                continue
            cs = csup()
            best = max(cs)
            conf = [l for l in cand if reads[0].get(l) and reads[1].get(l)]
            if len(conf) == 1 and cs[conf[0]] >= cfg.sign_theta_c and cs[conf[0]] >= best - cfg.sign_band:
                st["matched"] = conf[0]
                env.log["sign_move_m"] = env.log.get("sign_move_m", 0.0) + st["move_m"]
                return conf[0], odom
        env.log["sign_move_m"] = env.log.get("sign_move_m", 0.0) + st["move_m"]
        return None, odom

    def _conf(self, hyps, sup, n_cmp=None):
        cfg = self.cfg
        cs = [float(np.mean(s)) for s in sup]
        c0 = cs[0]
        others = [cs[j] for j in range(1, n_cmp if n_cmp is not None else len(hyps)) if math.hypot(hyps[j][0] - hyps[0][0], hyps[j][1] - hyps[0][1]) >= cfg.min_sep_m]
        # 近い別仮説(3 m 未満)は同じ場所とみなして曖昧さに数えない
        # 注: 3 m 以上離れた別仮説が無ければ、曖昧さは c0 − 0(他の場所の支持は 0 とみなす)
        m = c0 - (max(others) if others else 0.0)
        # keep1: 答えは 1 番のまま。他の仮説の支持が 1 番より大きければ m は負になり、確信しない
        return c0, m

    def _local_step(self, odom):
        """ロボットの前方に近い向きから、障害物までの空きが十分な向きを選び、step_m だけ低速で進む。戻り値 (新しいオドメトリ, 進んだ距離) か None。"""
        env, cfg, inner = self.env, self.cfg, self.env.inner
        sc = inner.scan()
        r = np.asarray(sc["ranges"], float)
        ang = sc["angle_min"] + sc["angle_increment"] * np.arange(len(r))
        rr = np.where(np.isfinite(r), r, sc["range_max"])
        w = max(1, int(round(math.radians(15) / sc["angle_increment"])))
        free = np.array([rr[max(0, i - w): i + w + 1].min() for i in range(len(rr))])
        order = np.argsort(-free)
        x, y, yaw = inner.nav.pose
        for i in order[:40]:
            if free[i] < cfg.step_m + 0.8:
                break
            a = yaw + float(ang[i])
            nx, ny = x + cfg.step_m * math.cos(a), y + cfg.step_m * math.sin(a)
            if not (env.grid.is_free(nx, ny) and env.grid.clearance(nx, ny) > 0.3 and env.grid.line_free((x, y), (nx, ny))):
                continue
            new = (nx, ny, wrap(a))
            dur = abs(wrap(a - yaw)) / cfg.turn_rate + cfg.step_m / cfg.move_speed
            n = max(1, int(round(dur / 0.5)))
            for _ in range(n):
                inner.advance(dur / n)                          # 時間を進める(人は動く。ロボットの移動は下で直接反映)
            inner.nav.pose = new
            inner._scan = None
            rel = compose(inverse((x, y, yaw)), new)
            k = 1.0 + self.rng.gauss(0, cfg.odom_scale_err)
            noisy = (rel[0] * k, rel[1] * k, wrap(rel[2] + math.radians(self.rng.gauss(0, cfg.odom_yaw_err_deg))))
            return compose(odom, noisy), cfg.step_m
        return None

    def _ask(self, why):
        env = self.env
        self.asked = True
        env.inner.nav.cancel()
        env.log["events"].append((round(env.inner.now(), 1), "ask", why))
        self._restore_speed()
        if env.agent is not None:
            env.agent.request_stop()
