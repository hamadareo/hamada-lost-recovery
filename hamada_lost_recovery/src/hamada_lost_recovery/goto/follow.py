"""人の追従(ローカル = ロボット側で毎周期動く。VLM・torch に依存しない)。

- 人の検出: 地図で説明できない LiDAR 点 → クラスタ(足/胴)→ 結合 → 多人数の追跡(最近傍 + α-β フィルタ)。
- 再同定: 服の色(粗い名前)の一時的な特徴。顔認識・個人特定はしない。画像はメモリ上で 1 周期だけ使い、保存しない。
- 追従: 人から追従距離だけ手前(ロボット側)の自由点を Nav2 のゴールとして更新する。cmd_vel は出さない。
- 安全: 最小距離を下回ったら必ずゴールを取り消して停止(HOLD)。見失い → OCCLUDED → LOST_GOTO_LAST → LOST_EXPLORE → STOPPED(報告)。
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from .geometry import CameraModel, Grid, scan_points, wrap
from .planner import CoverageExplorer, goal_for_target
from .types import PersonTrack

# ---------------------------------------------------------------- 服の色(粗い名前)
_PALETTE = {  # 名前: (H 度, S, V) の代表(HSV)。無彩色は S/V で判定
    "red": 0, "orange": 25, "yellow": 55, "green": 120, "blue": 225, "purple": 280, "pink": 330, "brown": 20,
}


def classify_rgb(rgb: np.ndarray) -> Tuple[Optional[str], float]:
    """(N, 3) uint8 の画素 → (最も多い色の名前, その割合)。"""
    a = np.asarray(rgb, float).reshape(-1, 3) / 255.0
    if len(a) == 0:
        return None, 0.0
    mx, mn = a.max(1), a.min(1)
    v, dlt = mx, mx - mn
    s = np.where(mx > 1e-6, dlt / np.maximum(mx, 1e-6), 0.0)
    h = np.zeros(len(a))
    nz = dlt > 1e-6
    r, g, b = a[:, 0], a[:, 1], a[:, 2]
    m = nz & (mx == r); h[m] = (60 * ((g[m] - b[m]) / dlt[m])) % 360
    m = nz & (mx == g); h[m] = 60 * ((b[m] - r[m]) / dlt[m]) + 120
    m = nz & (mx == b); h[m] = 60 * ((r[m] - g[m]) / dlt[m]) + 240
    names = np.empty(len(a), object)
    achro = s < 0.25
    names[achro & (v < 0.25)] = "black"
    names[achro & (v >= 0.25) & (v < 0.7)] = "gray"
    names[achro & (v >= 0.7)] = "white"
    chro = ~achro
    dark = chro & (v < 0.18)
    names[dark] = "black"
    chro &= ~dark
    hh = h
    names[chro & ((hh < 15) | (hh >= 345))] = "red"
    names[chro & (hh >= 15) & (hh < 40)] = np.where((v[chro & (hh >= 15) & (hh < 40)] < 0.6), "brown", "orange")
    names[chro & (hh >= 40) & (hh < 70)] = "yellow"
    names[chro & (hh >= 70) & (hh < 170)] = "green"
    names[chro & (hh >= 170) & (hh < 255)] = "blue"
    names[chro & (hh >= 255) & (hh < 315)] = "purple"
    names[chro & (hh >= 315) & (hh < 345)] = "pink"
    vals, cnt = np.unique(names[names != None].astype(str), return_counts=True)  # noqa: E711
    if len(vals) == 0:
        return None, 0.0
    k = int(cnt.argmax())
    return str(vals[k]), float(cnt[k]) / len(a)


_LIGHT = {"white", "gray", "grey"}


def same_color(a, b) -> bool:
    """白と灰色は照明で入れ替わるので同じ色とみなす(見た目の照合を緩める。別人の取り違えは他の手がかり=位置の連続性で防ぐ)。"""
    return a == b or (a in _LIGHT and b in _LIGHT)


def torso_color(image: np.ndarray, rel_xy: Tuple[float, float], cam: CameraModel, z_center: float = 1.15, half_w: float = 0.12, half_h: float = 0.18):
    """ロボット座標の人の位置 → 胴の画素を切り出して色の名前を返す。(名前, 割合) または (None, 0)。image は (H, W, 3) の numpy(メモリ上のみ)。"""
    X, Y = rel_xy
    d = math.hypot(X - cam.pos[0], Y - cam.pos[1])
    if d < 0.4 or d > 8.0:
        return None, 0.0
    c = cam.project(X, Y, z_center)
    if c is None:
        return None, 0.0
    u, v = c
    pw = cam.f * half_w / max(d, 0.3)
    ph = cam.f * half_h / max(d, 0.3)
    x0, x1 = int(u - pw), int(u + pw) + 1
    y0, y1 = int(v - ph), int(v + ph) + 1
    H, W = image.shape[:2]
    if x1 <= 0 or y1 <= 0 or x0 >= W or y0 >= H:
        return None, 0.0
    if x0 < 0 or y0 < 0 or x1 > W or y1 > H:
        # 一部が視野外: 切り出しが小さすぎれば不明
        if (min(x1, W) - max(x0, 0)) < 0.6 * (x1 - x0) or (min(y1, H) - max(y0, 0)) < 0.6 * (y1 - y0):
            return None, 0.0
    crop = image[max(y0, 0):min(y1, H), max(x0, 0):min(x1, W), :3]
    if crop.size == 0:
        return None, 0.0
    return classify_rgb(crop.reshape(-1, 3))


# ---------------------------------------------------------------- LiDAR クラスタ
def dynamic_clusters(scan: dict, pose, grid: Grid, static_dist: float = 0.22, max_gap: float = 0.3, merge_dist: float = 0.65,
                     min_pts: int = 2, max_width: float = 0.9, range_max: float = 9.0) -> List[dict]:
    """地図で説明できない点のクラスタ(人の候補)。戻り値 [{x, y, n, width}]。"""
    pts, idx = scan_points(scan["ranges"], scan["angle_min"], scan["angle_increment"], pose, range_max=range_max)
    if len(pts) == 0:
        return []
    jj = np.floor((pts[:, 1] - grid.origin[1]) / grid.res).astype(int)
    ii = np.floor((pts[:, 0] - grid.origin[0]) / grid.res).astype(int)
    inside = (jj >= 0) & (jj < grid.shape[0]) & (ii >= 0) & (ii < grid.shape[1])
    keep = np.zeros(len(pts), bool)
    keep[inside] = grid.dist[jj[inside], ii[inside]] > static_dist
    keep &= inside
    # 地図の外・壁の中の点は無視。前後のビームが連続するものを同じクラスタに
    pts, idx = pts[keep], idx[keep]
    if len(pts) == 0:
        return []
    clusters = []
    cur = [0]
    for k in range(1, len(pts)):
        if idx[k] - idx[k - 1] <= 3 and np.hypot(*(pts[k] - pts[k - 1])) <= max_gap:
            cur.append(k)
        else:
            clusters.append(cur); cur = [k]
    clusters.append(cur)
    cl = [pts[c] for c in clusters if len(c) >= min_pts]
    # 近いクラスタを結合(両足 → 1 人)
    merged = []
    for c in cl:
        cen = c.mean(0)
        for m in merged:
            if np.hypot(*(m["cen"] - cen)) <= merge_dist:
                m["pts"] = np.vstack([m["pts"], c]); m["cen"] = m["pts"].mean(0)
                break
        else:
            merged.append({"pts": c, "cen": cen})
    out = []
    for m in merged:
        p = m["pts"]
        w = float(max(np.ptp(p[:, 0]), np.ptp(p[:, 1])))
        if w <= max_width and len(p) >= min_pts:
            out.append({"x": float(m["cen"][0]), "y": float(m["cen"][1]), "n": int(len(p)), "width": w})
    return out


class MultiPersonTracker:
    """人の候補の多目標追跡(最近傍 + α-β)。tid は追従の間だけ有効(保存しない)。"""

    def __init__(self, gate: float = 1.0, alpha: float = 0.6, beta: float = 0.35, max_miss_s: float = 8.0, decay: float = 0.5, decay_after: int = 0):
        self.gate, self.alpha, self.beta, self.max_miss_s = gate, alpha, beta, max_miss_s
        self.decay, self.decay_after = decay, decay_after            # 見えない周期ごとの速度の減衰(旧版 0.5。decay_after 周期までは減衰しない)
        self.tracks: Dict[int, PersonTrack] = {}
        self._next = 1
        self.t_last: Optional[float] = None

    def predict(self, t: float) -> None:
        if self.t_last is None:
            self.t_last = t
            return
        dt = t - self.t_last
        for tr in self.tracks.values():
            tr.x += tr.vx * dt; tr.y += tr.vy * dt
        self.t_last = t

    def update(self, cands: List[dict], t: float, cand_colors: Optional[List[Optional[str]]] = None, color_penalty: float = 0.8) -> Dict[int, dict]:
        """cands を既存のトラックに割り当てる。戻り値: 割り当てられた {tid: cand}。"""
        self.predict(t)
        pairs = []
        for tid, tr in self.tracks.items():
            gate = self.gate + 0.4 * min(tr.misses, 6)
            for k, c in enumerate(cands):
                d = math.hypot(c["x"] - tr.x, c["y"] - tr.y)
                if d <= gate:
                    cc = cand_colors[k] if cand_colors else None
                    if cc and tr.color and not same_color(cc, tr.color):
                        d += color_penalty            # 交差で入れ替わらないよう、服の色が違う組み合わせは割り当てにくくする
                    pairs.append((d, tid, k))
        pairs.sort()
        used_t, used_c, assigned = set(), set(), {}
        for d, tid, k in pairs:
            if tid in used_t or k in used_c:
                continue
            used_t.add(tid); used_c.add(k); assigned[tid] = cands[k]
        dt_up = 0.5
        for tid, c in assigned.items():
            tr = self.tracks[tid]
            dt = max(t - tr.last_seen, 0.05)
            rx, ry = c["x"] - tr.x, c["y"] - tr.y
            tr.x += self.alpha * rx; tr.y += self.alpha * ry
            tr.vx += self.beta * rx / dt; tr.vy += self.beta * ry / dt
            sp = math.hypot(tr.vx, tr.vy)
            if sp > 2.5:
                tr.vx *= 2.5 / sp; tr.vy *= 2.5 / sp
            tr.last_seen, tr.misses, tr.age = t, 0, tr.age + 1
            tr.hist.append((t, tr.x, tr.y))
            while tr.hist and t - tr.hist[0][0] > 20.0:
                tr.hist.pop(0)
        for tid in list(self.tracks):
            if tid not in assigned:
                tr = self.tracks[tid]
                tr.misses += 1
                if tr.misses > self.decay_after:
                    tr.vx *= self.decay; tr.vy *= self.decay          # 見えないあいだは速度をすぐ落とす(止まった人を予測で遠くへ流さない)
                if t - tr.last_seen > self.max_miss_s:
                    del self.tracks[tid]
        for k, c in enumerate(cands):
            if k not in used_c:
                self.tracks[self._next] = PersonTrack(self._next, c["x"], c["y"], 0.0, 0.0, t, None, 1, 0)
                assigned[self._next] = c
                self._next += 1
        return assigned


# ---------------------------------------------------------------- 追従の状態機械
@dataclass
class FollowConfig:
    follow_distance: float = 1.5            # 既定 1.5 m 以上(ユーザー指定)
    min_distance: float = 1.0               # これ未満では必ず停止(保守的)
    max_speed: float = 0.6                  # Nav2 の速度制限(speed filter)に渡す値。cmd_vel は出さない
    goal_update_dist: float = 0.6
    goal_update_period_s: float = 2.0
    occluded_s: float = 4.0                 # これより長く見えなければ LOST
    lost_goto_timeout_s: float = 20.0
    explore_timeout_s: float = 40.0
    appearance_period_s: float = 1.0
    appearance_min_frac: float = 0.3
    require_appearance_for_reacq: bool = True
    robot_radius: float = 0.3
    # --- 2026-12-21 の追加(計画 2 §2)。既定 = 新しい挙動。旧版(12/19 夜時点)に戻すには FollowConfig.legacy()
    pred_decay: float = 0.85                # 見えないあいだの速度の減衰(周期ごと)
    pred_decay_after: int = 2              # この周期数までは減衰しない(短い遮蔽の外挿)
    app_hist: bool = True                   # A: 服の色を複数フレームで統合(色名の重み付き履歴)
    occl_pursuit: bool = True               # D: 遮蔽中は最後の位置・進行方向へ追う(その場で待たない)
    occluded_s_pursuit: float = 12.0        # D: 追跡しながら待つ時間
    retreat: bool = True                    # E: 人が近づいてきたら、停止ではなく人から離れる向きに後退する
    retreat_trigger: float = 1.5
    retreat_mode: str = "side"              # "away" = 人から遠ざかる / "side" = 人の進路から横へ避ける(進路が自分に重なるとき)
    side_trigger: float = 2.6               # side: この距離以内で人が近づき、進路が自分から 0.9 m 以内を通るとき
    occl_drop_s: float = 2.0               # >0: 遮蔽がこの秒数を超えたら、位置を主張しない(予測の位置は信用しない。追う動作は続ける)
    lost_drop: bool = True                  # 見失い(LOST)に入ったら、古い予測の位置を「対象の位置」として主張しない(target_tid を外す)
    swap_guard: bool = True                 # B: 近接した 2 人のあいだでは、色が決め手になるまで乗り換えない
    # --- 2026-12-22 の追加(計画 3 §3 フェーズ B の候補。既定 = 計画 2 の挙動と同じ)
    lead_s: float = 0.0                     # B1: 人の速度で lead_s 秒先を基準に追従の目標点を作る(最大 1.0 m 先)
    swap_pen: float = 1.6                   # B3: 色が違う組の割り当ての罰則(swap_guard が真のとき)
    ambig_hold: bool = False                # B3: 同じ色の人が近く(ambig_dist)にいる曖昧な状態が ambig_s 秒続いたら、距離を保って停止して待つ
    ambig_s: float = 2.0
    ambig_dist: float = 2.0
    pursue_assume_speed: float = 0.0        # B4': 止まっていた人が遮蔽中に歩き出す場合に備え、最後の速度が小さいとき、最後に歩いていた向きへこの速さで進むと仮定する(0 = 従来)
    pursue_s: float = 3.0                   # B4: 遮蔽中の追跡移動の先読み時間(最後の速度で進む秒数の上限)


_orig_init = FollowConfig.__init__


def _init_with_env(self, *args, **kw):
    _orig_init(self, *args, **kw)
    import os
    if os.environ.get("GOTO_FOLLOW_LEGACY") == "1":          # 評価スクリプトを変えずに旧版と比べるための環境変数(評価専用)
        for k in ("pred_decay", "pred_decay_after", "app_hist", "occl_pursuit", "occluded_s_pursuit", "retreat", "retreat_mode", "occl_drop_s", "lost_drop", "swap_guard"):
            setattr(self, k, getattr(_LEGACY, k))


def _legacy() -> "FollowConfig":
    return FollowConfig(pred_decay=0.5, pred_decay_after=0, app_hist=False, occl_pursuit=False, occluded_s_pursuit=8.0, retreat=False, retreat_mode="away",
                        occl_drop_s=0.0, lost_drop=False, swap_guard=False)


FollowConfig.legacy = staticmethod(_legacy)           # 旧版の挙動(A/B 比較用)
_LEGACY = _legacy()
FollowConfig.__init__ = _init_with_env

FOLLOW_STATES = ("IDLE", "SEARCH", "FOLLOW", "HOLD", "OCCLUDED", "LOST_GOTO_LAST", "LOST_EXPLORE", "STOPPED")


@dataclass
class FollowOutput:
    state: str
    goal: Optional[Tuple[float, float, float]] = None
    cancel: bool = False
    events: List[str] = field(default_factory=list)
    target_xy: Optional[Tuple[float, float]] = None
    report: Optional[str] = None


class FollowController:
    """1 周期ごとに step() を呼ぶ。ゴール(Nav2 に渡す)・取消・イベントを返す。"""

    def __init__(self, grid: Grid, cam: CameraModel, cfg: FollowConfig = FollowConfig(), keepout: Optional[np.ndarray] = None):
        self.grid, self.cam, self.cfg, self.keepout = grid, cam, cfg, keepout
        self.tracker = MultiPersonTracker(decay=cfg.pred_decay, decay_after=cfg.pred_decay_after)
        self._last_vel = (0.0, 0.0)
        self._last_heading = None
        self.state = "IDLE"
        self.target_tid: Optional[int] = None
        self.target_color: Optional[str] = None      # 追従の間だけ保持する一時データ
        self.locked_color: Optional[str] = None
        self.last_goal: Optional[Tuple[float, float, float]] = None
        self.last_goal_t = -1e9
        self.last_seen_xy: Optional[Tuple[float, float]] = None
        self.last_seen_t = 0.0
        self.state_t0 = 0.0
        self.explorer: Optional[CoverageExplorer] = None
        self._explore_goal = None
        self._last_app_t = -1e9
        self.min_dist_violations = 0
        self._ambig_t0 = None
        self.log: List[Tuple[float, str]] = []

    # ---- 開始・終了
    def begin_tracking(self, t: float) -> None:
        """指名の問い合わせ中も LiDAR の追跡だけは回しておく(人は問い合わせの間に動くため)。まだ対象は選ばない。"""
        self.state, self.state_t0 = "PRE", t
        self.log.append((t, "pre"))

    def start(self, t: float, target_color: Optional[str] = None, target_xy: Optional[Tuple[float, float]] = None, target_t: Optional[float] = None) -> None:
        """追従を開始。target_xy があれば、その位置に最も近いトラックを対象にする(設計: VLM で指名した人の位置)。"""
        self.state, self.state_t0 = "SEARCH", t
        self.target_color = target_color
        self.locked_color = target_color
        self._seed_xy = target_xy
        self._seed_t = target_t
        self.target_tid = None
        self.log.append((t, "start"))

    def stop(self, t: float, reason: str = "user") -> FollowOutput:
        self.state, self.state_t0 = "STOPPED", t
        self.target_tid = None
        self.log.append((t, "stop:" + reason))
        self.target_color = self.locked_color = None       # 見た目の一時データを捨てる
        return FollowOutput("STOPPED", cancel=True, events=["stopped:" + reason], report="追従を終了しました" if reason == "user" else None)

    # ---- 1 周期
    def step(self, t: float, pose, scan: dict, image: Optional[np.ndarray] = None) -> FollowOutput:
        if self.state in ("IDLE", "STOPPED"):
            return FollowOutput(self.state)
        cfg = self.cfg
        cands = dynamic_clusters(scan, pose, self.grid)
        cand_cols = None
        if image is not None and cands and t - self._last_app_t >= cfg.appearance_period_s - 1e-6:
            cand_cols = []
            for c in cands:
                col, frac = torso_color(image, self._to_robot(pose, c["x"], c["y"]), self.cam)
                cand_cols.append(col if (col is not None and frac >= cfg.appearance_min_frac) else None)
        assigned = self.tracker.update(cands, t, cand_cols, color_penalty=(cfg.swap_pen if cfg.swap_guard else 0.8))
        ev: List[str] = []
        rxy = (pose[0], pose[1])
        # 見た目(色)を各トラックに(画像があるとき)
        app: Dict[int, Tuple[Optional[str], float]] = {}
        if image is not None and t - self._last_app_t >= cfg.appearance_period_s - 1e-6:
            self._last_app_t = t
            for tid, tr in self.tracker.tracks.items():
                if tr.misses > 0:
                    continue
                rel = self._to_robot(pose, tr.x, tr.y)
                col, frac = torso_color(image, rel, self.cam)
                if col is not None and frac >= cfg.appearance_min_frac:
                    if cfg.app_hist:                                   # 複数フレームの統合: 色名の重み付き履歴(古い観測ほど軽く)
                        ch = tr.chist
                        for k_ in list(ch):
                            ch[k_] *= 0.85
                        ch[col] = ch.get(col, 0.0) + frac
                        tr.color = max(ch, key=ch.get)
                        app[tid] = (tr.color, ch[tr.color] / max(1e-6, sum(ch.values())))
                    else:
                        tr.color = col
                        app[tid] = (col, frac)
        if self.state == "PRE":
            return FollowOutput("PRE", events=ev)
        # --- 対象の決定
        if self.state == "SEARCH":
            tid = self._pick_initial(assigned, app, pose)
            if tid is None:
                if t - self.state_t0 > 10.0:
                    return self._to_stopped(t, "対象の人が見つかりません", ["search_failed"])
                return FollowOutput("SEARCH", events=ev)
            self.target_tid = tid
            self.state, self.state_t0 = "FOLLOW", t
            ev.append("locked")
            if self.locked_color is None:
                self.locked_color = self.tracker.tracks[tid].color
        tr = self.tracker.tracks.get(self.target_tid) if self.target_tid is not None else None
        visible = tr is not None and tr.misses == 0
        # 別人への乗り換え検査(色が違うと分かったとき)
        if visible and self.locked_color and self.target_tid in app and not same_color(app[self.target_tid][0], self.locked_color):
            alt = [k for k, (c, f) in app.items() if same_color(c, self.locked_color) and k != self.target_tid]
            if alt:
                ev.append("id_switch_fixed")
                self.target_tid = min(alt, key=lambda k: math.hypot(self.tracker.tracks[k].x - tr.x, self.tracker.tracks[k].y - tr.y))
                tr = self.tracker.tracks[self.target_tid]
        if visible and cfg.ambig_hold and self.state in ("FOLLOW", "HOLD"):
            tcol = tr.color or self.locked_color
            near = [o for k, o in self.tracker.tracks.items() if k != self.target_tid and o.misses == 0 and math.hypot(o.x - tr.x, o.y - tr.y) < cfg.ambig_dist
                    and (o.color is None or tcol is None or same_color(o.color, tcol))]
            if near:
                if self._ambig_t0 is None:
                    self._ambig_t0 = t
            else:
                self._ambig_t0 = None
            if self._ambig_t0 is not None and t - self._ambig_t0 > cfg.ambig_s:
                self.last_seen_xy, self.last_seen_t = (tr.x, tr.y), t
                self._last_vel = (tr.vx, tr.vy)
                ev.append("ambiguous_hold")
                self.state = "HOLD"
                self.last_goal = None
                return FollowOutput("HOLD", cancel=True, events=ev, target_xy=(tr.x, tr.y))
        if visible:
            self.last_seen_xy, self.last_seen_t = (tr.x, tr.y), t
            self._last_vel = (tr.vx, tr.vy)
            if tr.speed > 0.3:
                self._last_heading = (tr.vx / tr.speed, tr.vy / tr.speed)
            if self.state in ("OCCLUDED", "LOST_GOTO_LAST", "LOST_EXPLORE"):
                ev.append("reacquired")
                self.state, self.state_t0 = "FOLLOW", t
        else:
            if self.state in ("FOLLOW", "HOLD"):
                self.state, self.state_t0 = "OCCLUDED", t
                ev.append("occluded")
            # 再獲得(OCCLUDED / LOST)
            nt = self._reacquire(t, assigned, app, pose)
            if nt is not None:
                self.target_tid = nt
                tr = self.tracker.tracks[nt]
                self.last_seen_xy, self.last_seen_t = (tr.x, tr.y), t
                self.state, self.state_t0 = "FOLLOW", t
                ev.append("reacquired")
                visible = True
        # --- 状態ごとの出力
        if self.state in ("FOLLOW", "HOLD") and tr is not None:
            return self._follow_out(t, pose, tr, ev)
        if self.state == "OCCLUDED":
            if t - self.last_seen_t > (cfg.occluded_s_pursuit if cfg.occl_pursuit else cfg.occluded_s):
                self.state, self.state_t0 = "LOST_GOTO_LAST", t
                ev.append("lost")
                if cfg.lost_drop:
                    self.target_tid = None
                self._last_goal_cancel = True
                return self._goto_last(t, pose, ev, first=True)
            if cfg.occl_drop_s > 0 and t - self.last_seen_t > cfg.occl_drop_s:
                self.target_tid = None
            # 予測位置の方へ(追従距離を保って)進む。予測は α-β の外挿
            if cfg.occl_pursuit and self.last_seen_xy is not None:
                return self._pursue(t, pose, ev)
            if tr is not None:
                return self._follow_out(t, pose, tr, ev, predicted=True)
            return FollowOutput("OCCLUDED", events=ev)
        if self.state == "LOST_GOTO_LAST":
            return self._goto_last(t, pose, ev)
        if self.state == "LOST_EXPLORE":
            return self._explore(t, pose, ev)
        return FollowOutput(self.state, events=ev)

    # ---- 内部
    def _to_robot(self, pose, x, y) -> Tuple[float, float]:
        dx, dy = x - pose[0], y - pose[1]
        c, s = math.cos(pose[2]), math.sin(pose[2])
        return c * dx + s * dy, -s * dx + c * dy

    def _pick_initial(self, assigned, app, pose) -> Optional[int]:
        cfg = self.cfg
        cand = [(tid, self.tracker.tracks[tid]) for tid in assigned]
        if not cand:
            return None
        if self._seed_xy is not None:
            def at_seed_time(tr):                       # 指名の画像を撮った時刻の、そのトラックの位置
                if self._seed_t is not None and tr.hist:
                    h = min(tr.hist, key=lambda r: abs(r[0] - self._seed_t))
                    if abs(h[0] - self._seed_t) <= 1.5:
                        return h[1], h[2]
                return tr.x, tr.y
            def dist_seed(c):
                x, y = at_seed_time(c[1])
                return math.hypot(x - self._seed_xy[0], y - self._seed_xy[1])
            tid, tr = min(cand, key=dist_seed)
            if dist_seed((tid, tr)) <= 1.2:
                return tid
            return None
        if self.target_color:
            ok = [tid for tid, tr in cand if tid in app and same_color(app[tid][0], self.target_color)]
            if len(ok) == 1:
                return ok[0]
            if len(ok) > 1:
                return min(ok, key=lambda k: math.hypot(self.tracker.tracks[k].x - pose[0], self.tracker.tracks[k].y - pose[1]))
            return None
        # 色の指定なし: 最も近い人
        return min(cand, key=lambda c: math.hypot(c[1].x - pose[0], c[1].y - pose[1]))[0]

    def _reacquire(self, t, assigned, app, pose) -> Optional[int]:
        cfg = self.cfg
        pred = self.tracker.tracks.get(self.target_tid)
        px, py = (pred.x, pred.y) if pred is not None else (self.last_seen_xy or (pose[0], pose[1]))
        gap = t - self.last_seen_t
        reach = 1.0 + 1.2 * gap
        ok = []
        for tid in assigned:
            if tid == self.target_tid:
                continue
            tr = self.tracker.tracks[tid]
            d = math.hypot(tr.x - px, tr.y - py)
            col = app.get(tid, (tr.color, 0.0))[0]
            if self.locked_color and not same_color(col, self.locked_color):
                if cfg.require_appearance_for_reacq or col is not None:
                    continue
            elif self.locked_color is None and cfg.require_appearance_for_reacq:
                pass
            if d <= reach or self.state in ("LOST_GOTO_LAST", "LOST_EXPLORE"):
                ok.append((d, tid))
        if len(ok) == 1:
            return ok[0][1]
        if len(ok) > 1:
            ok.sort()
            if ok[1][0] - ok[0][0] > 0.8:
                return ok[0][1]
        return None

    def _pursue(self, t, pose, ev) -> FollowOutput:
        """遮蔽中: 最後に見た位置から、最後の速度で(最大 3 s)進んだ点へ向かう(その場で待たない)。角の向こうに消えた人は、角まで行けば見える。"""
        cfg = self.cfg
        rxy = (pose[0], pose[1])
        lx, ly = self.last_seen_xy
        vx, vy = self._last_vel
        sp = math.hypot(vx, vy)
        px, py = lx, ly
        if sp <= 0.2 and cfg.pursue_assume_speed > 0 and self._last_heading is not None:
            vx, vy = self._last_heading[0] * cfg.pursue_assume_speed, self._last_heading[1] * cfg.pursue_assume_speed
            sp = cfg.pursue_assume_speed
        if sp > 0.2:
            s = min(t - self.last_seen_t, cfg.pursue_s) * min(sp, 1.2)
            for f in (1.0, 0.75, 0.5, 0.25):
                qx, qy = lx + vx / sp * s * f, ly + vy / sp * s * f
                if self.grid.line_free((lx, ly), (qx, qy)):
                    px, py = qx, qy
                    break
        if t - self.last_goal_t < 1.0:
            return FollowOutput("OCCLUDED", events=ev, target_xy=(px, py))
        r = goal_for_target(self.grid, (px, py), rxy, 1.2, cfg.robot_radius, self.keepout)
        if r is None:
            return FollowOutput("OCCLUDED", events=ev, target_xy=(px, py))
        g = (r["x"], r["y"], r["yaw"])
        if self.last_goal is not None and math.hypot(g[0] - self.last_goal[0], g[1] - self.last_goal[1]) < 0.4:
            return FollowOutput("OCCLUDED", events=ev, target_xy=(px, py))
        self.last_goal, self.last_goal_t = g, t
        return FollowOutput("OCCLUDED", goal=g, events=ev + ["pursue"], target_xy=(px, py))

    def _retreat_goal(self, tr: PersonTrack, rxy, d: float):
        """人から離れる向きの点(いまより 0.8〜1.2 m 遠い自由点)。見つからなければ None。"""
        cfg = self.cfg
        px, py = tr.x, tr.y
        ux, uy = (rxy[0] - px) / max(d, 1e-6), (rxy[1] - py) / max(d, 1e-6)
        for dist in (max(cfg.follow_distance, d + 1.2), max(cfg.follow_distance, d + 0.8)):
            for ang in (0.0, 0.5, -0.5, 1.0, -1.0):
                c, s = math.cos(ang), math.sin(ang)
                dx, dy = c * ux - s * uy, s * ux + c * uy
                q = (px + dist * dx, py + dist * dy)
                j, i = self.grid.to_ij(*q)
                if (self.grid.inside(j, i) and not self.grid.occ[j, i] and not self.grid.unknown[j, i] and self.grid.clearance(*q) >= 0.35
                        and (self.keepout is None or not self.keepout[j, i]) and math.hypot(q[0] - px, q[1] - py) > d + 0.3 and self.grid.line_free(rxy, q)):
                    return (q[0], q[1], math.atan2(py - q[1], px - q[0]))
        return None

    def _sidestep_goal(self, tr: PersonTrack, rxy):
        """人の進路(現在の位置から進行方向へ 3.5 m)から最も離れる、ロボットの近くの自由点(横 1.2 / 1.8 m、斜め後ろ)。"""
        sp = tr.speed
        if sp < 0.2:
            return None
        hx, hy = tr.vx / sp, tr.vy / sp
        px, py = tr.x, tr.y
        def seg_dist(q):
            s_ = max(0.0, min(3.5, (q[0] - px) * hx + (q[1] - py) * hy))
            return math.hypot(q[0] - (px + s_ * hx), q[1] - (py + s_ * hy))
        cands = []
        for lat in (1.2, 1.8, -1.2, -1.8):
            for back in (0.0, 0.5):
                q = (rxy[0] - hy * lat + hx * back, rxy[1] + hx * lat + hy * back)     # 横(進行方向に直交)+ 人側から少し離れる
                j, i = self.grid.to_ij(*q)
                if (self.grid.inside(j, i) and not self.grid.occ[j, i] and not self.grid.unknown[j, i] and self.grid.clearance(*q) >= 0.35
                        and (self.keepout is None or not self.keepout[j, i]) and self.grid.line_free(rxy, q)):
                    cands.append((seg_dist(q), -math.hypot(q[0] - rxy[0], q[1] - rxy[1]), q))
        if not cands:
            return None
        cands.sort(reverse=True)
        q = cands[0][2]
        if cands[0][0] < 1.0:
            return None
        return (q[0], q[1], math.atan2(py - q[1], px - q[0]))

    def _follow_out(self, t, pose, tr: PersonTrack, ev, predicted: bool = False) -> FollowOutput:
        cfg = self.cfg
        rxy = (pose[0], pose[1])
        d = math.hypot(tr.x - rxy[0], tr.y - rxy[1])
        if cfg.retreat and not predicted and d > 1e-6:
            closing = -(tr.vx * (tr.x - rxy[0]) + tr.vy * (tr.y - rxy[1])) / d
            g = None
            side_hit = False
            if cfg.retreat_mode == "side" and d < cfg.side_trigger and closing > 0.25 and tr.speed >= 0.4:
                hx_, hy_ = tr.vx / tr.speed, tr.vy / tr.speed
                ahead = (rxy[0] - tr.x) * hx_ + (rxy[1] - tr.y) * hy_
                cross = abs(-(rxy[0] - tr.x) * hy_ + (rxy[1] - tr.y) * hx_)
                if ahead > 0 and cross < 0.9:
                    g = self._sidestep_goal(tr, rxy)
                    side_hit = g is not None
            if g is not None:
                if d < cfg.min_distance:
                    self.min_dist_violations += 1
                self.state = "FOLLOW"
                ev.append("sidestep")
                if self.last_goal is None or t - self.last_goal_t >= 0.5 and math.hypot(g[0] - self.last_goal[0], g[1] - self.last_goal[1]) > 0.3:
                    self.last_goal, self.last_goal_t = g, t
                    return FollowOutput("FOLLOW", goal=g, events=ev, target_xy=(tr.x, tr.y))
                return FollowOutput("FOLLOW", events=ev, target_xy=(tr.x, tr.y))
            # 人が近づいているときだけ後退する(止まっている人の近くで止まる従来の安全動作は変えない)
            if closing > 0.15 and ((cfg.retreat_mode != "side" and d < cfg.retreat_trigger) or d < cfg.min_distance):
                g = self._retreat_goal(tr, rxy, d)
                if g is not None:
                    if d < cfg.min_distance:
                        self.min_dist_violations += 1
                    self.state = "FOLLOW"
                    ev.append("retreat")
                    if self.last_goal is None or t - self.last_goal_t >= 0.5 and math.hypot(g[0] - self.last_goal[0], g[1] - self.last_goal[1]) > 0.3:
                        self.last_goal, self.last_goal_t = g, t
                        return FollowOutput("FOLLOW", goal=g, events=ev, target_xy=(tr.x, tr.y))
                    return FollowOutput("FOLLOW", events=ev, target_xy=(tr.x, tr.y))
        if d < cfg.min_distance:
            self.min_dist_violations += 1
            self.state = "HOLD" if not predicted else self.state
            ev.append("min_distance_hold")
            self.last_goal = None
            return FollowOutput("HOLD", cancel=True, events=ev, target_xy=(tr.x, tr.y))
        if d <= cfg.follow_distance + 0.3 and tr.speed < 0.3:
            if self.state == "FOLLOW":
                self.state = "HOLD"
            # 十分近くて人が止まっている: 動かない(進行中のゴールは取り消さない=到達させる)
            return FollowOutput("HOLD", events=ev, target_xy=(tr.x, tr.y))
        self.state = "FOLLOW" if not predicted else self.state
        if t - self.last_goal_t < 0.4:
            return FollowOutput(self.state, events=ev, target_xy=(tr.x, tr.y))
        g = self._goal_behind(tr, rxy)
        if g is None:
            ev.append("no_goal")
            return FollowOutput(self.state, events=ev, target_xy=(tr.x, tr.y))
        move = math.hypot(g[0] - self.last_goal[0], g[1] - self.last_goal[1]) if self.last_goal else 1e9
        if move >= cfg.goal_update_dist or (t - self.last_goal_t >= cfg.goal_update_period_s and move > 0.25):
            self.last_goal, self.last_goal_t = g, t
            return FollowOutput(self.state, goal=g, events=ev, target_xy=(tr.x, tr.y))
        return FollowOutput(self.state, events=ev, target_xy=(tr.x, tr.y))

    def _goal_behind(self, tr: PersonTrack, rxy):
        cfg = self.cfg
        D = cfg.follow_distance
        p = (tr.x, tr.y)
        d = math.hypot(p[0] - rxy[0], p[1] - rxy[1])
        ux, uy = (rxy[0] - p[0]) / max(d, 1e-6), (rxy[1] - p[1]) / max(d, 1e-6)
        if tr.speed > 0.3 and cfg.lead_s > 0:
            ld = min(1.0, tr.speed * cfg.lead_s)
            q0 = (p[0] + tr.vx / tr.speed * ld, p[1] + tr.vy / tr.speed * ld)
            if self.grid.line_free(p, q0):
                p = q0
                d = math.hypot(p[0] - rxy[0], p[1] - rxy[1])
                ux, uy = (rxy[0] - p[0]) / max(d, 1e-6), (rxy[1] - p[1]) / max(d, 1e-6)
        if tr.speed > 0.3:
            hx, hy = tr.vx / tr.speed, tr.vy / tr.speed
            # 人の進行方向の反対側(後ろ)。ロボットが人の前にいるときは、ロボット側の点
            if (-hx) * ux + (-hy) * uy > 0.2:
                ux, uy = -hx, -hy
        q = (p[0] + D * ux, p[1] + D * uy)
        j, i = self.grid.to_ij(*q)
        ok = (self.grid.inside(j, i) and not self.grid.occ[j, i] and not self.grid.unknown[j, i] and self.grid.clearance(*q) >= 0.35
              and (self.keepout is None or not self.keepout[j, i]) and self.grid.line_free(q, p))
        if ok:
            return (q[0], q[1], math.atan2(p[1] - q[1], p[0] - q[0]))
        r = goal_for_target(self.grid, p, rxy, D, self.cfg.robot_radius, self.keepout)
        return (r["x"], r["y"], r["yaw"]) if r else None

    def _goto_last(self, t, pose, ev, first: bool = False) -> FollowOutput:
        cfg = self.cfg
        if self.last_seen_xy is None:
            return self._start_explore(t, pose, ev)
        rxy = (pose[0], pose[1])
        if first:
            r = goal_for_target(self.grid, self.last_seen_xy, rxy, 1.0, cfg.robot_radius, self.keepout)
            if r is None:
                return self._start_explore(t, pose, ev)
            self._lost_goal = (r["x"], r["y"], r["yaw"])
            self.last_goal, self.last_goal_t = self._lost_goal, t
            return FollowOutput("LOST_GOTO_LAST", goal=self._lost_goal, cancel=False, events=ev + ["goto_last_seen"])
        d = math.hypot(self._lost_goal[0] - rxy[0], self._lost_goal[1] - rxy[1])
        if d < 0.6 or t - self.state_t0 > cfg.lost_goto_timeout_s:
            return self._start_explore(t, pose, ev)
        return FollowOutput("LOST_GOTO_LAST", events=ev)

    def _start_explore(self, t, pose, ev) -> FollowOutput:
        self.state, self.state_t0 = "LOST_EXPLORE", t
        if self.explorer is None:
            self.explorer = CoverageExplorer(self.grid, self.cam, spacing=2.0)
        self._explore_goal = None
        ev.append("explore_start")
        return self._explore(t, pose, ev)

    def _explore(self, t, pose, ev) -> FollowOutput:
        cfg = self.cfg
        if t - self.state_t0 > cfg.explore_timeout_s:
            return self._to_stopped(t, "追従する人を見失いました。最後に見た場所の周りも探しましたが見つかりません", ev + ["lost_giveup"])
        rxy = (pose[0], pose[1])
        self.explorer.mark_seen(pose[0], pose[1], pose[2])
        if self._explore_goal is not None and math.hypot(self._explore_goal[0] - rxy[0], self._explore_goal[1] - rxy[1]) > 0.7 and t - self._explore_t < 12.0:
            return FollowOutput("LOST_EXPLORE", events=ev)
        v = self.explorer.next_view(rxy, blocked=self.keepout)
        if v is None:
            return self._to_stopped(t, "追従する人を見失いました(探索できる場所がありません)", ev + ["lost_giveup"])
        self._explore_goal, self._explore_t = (v["x"], v["y"], v["yaw"]), t
        self.last_goal, self.last_goal_t = self._explore_goal, t
        return FollowOutput("LOST_EXPLORE", goal=self._explore_goal, events=ev)

    def _to_stopped(self, t, msg, ev) -> FollowOutput:
        self.state, self.state_t0 = "STOPPED", t
        self.target_color = self.locked_color = None
        self.log.append((t, "stopped:lost"))
        return FollowOutput("STOPPED", cancel=True, events=ev + ["stopped:lost"], report=msg)
