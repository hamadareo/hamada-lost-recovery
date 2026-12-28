# 由来: vlm_gloc/trigger/policy.py (sha256 a46a904687471c9df9ba0de13f793a274fa8e2669eb3d2034a05b8681aaf84d6) のコピー。末尾の tune_thresholds(datalock 依存の調整用入口)だけ除いた。
# 凍結ハッシュ対象の原本は改変していない。この複製は tests/test_parity.py で原本と同じ出力になることを確かめる。
"""不確かさの指標から「迷い」を判定し、VLM 呼び出しを要求する。
しきい値は暫定(configs/trigger.yaml)。調整は tune_thresholds() 経由で val だけを使う。"""
from dataclasses import dataclass, fields, replace

import yaml


@dataclass(frozen=True)
class TriggerConfig:
    # 迷い入り: スキャン一致度の低下が主条件。spread・向きの分散は補助(一致度が「明らかに良い」ときは無視)。
    # スキャン一致度が無いときだけ、spread・向きの分散が主条件になる。ess は AMCL では常に 1 で指標にならないので使わない。
    spread_hi: float = 1.5      # 位置の広がり(長軸の標準偏差 m)
    yaw_hi: float = 0.5         # 向きの円分散
    score_lo: float = 0.3       # スキャン一致度(あれば。下回ると悪い)
    # 復帰(迷い解除)のしきい値。入りより厳しくしてヒステリシスにする
    spread_ok: float = 0.5
    yaw_ok: float = 0.15
    score_ok: float = 0.6
    enter_n: int = 3            # 連続何回「悪い」で迷いと判定するか
    exit_n: int = 5             # 連続何回「良い」で解除するか
    min_interval_s: float = 10.0  # VLM 再呼び出しの最小間隔 [s]

    @classmethod
    def from_yaml(cls, path):
        d = yaml.safe_load(open(path)) or {}
        names = {f.name for f in fields(cls)}
        unk = set(d) - names
        if unk:
            raise ValueError(f"未知のキー: {sorted(unk)}")
        return cls(**d)

    def with_(self, **kw):
        return replace(self, **kw)


class TriggerPolicy:
    def __init__(self, cfg: TriggerConfig):
        self.cfg = cfg
        self.lost = False
        self._bad = 0
        self._good = 0
        self._last_call = None

    def _is_bad(self, m):
        c = self.cfg
        score = m.get("scan_score")
        spread_bad = m["spread_major"] > c.spread_hi or m["yaw_circ_var"] > c.yaw_hi
        if score is None:
            return spread_bad
        if score < c.score_lo:
            return True                       # 主条件: 一致度の低下(spread が小さくても迷い=誤収束を拾う)
        return spread_bad and score < c.score_ok   # 補助: 一致度が明らかに良い(score_ok 以上)間は、spread の一時的な広がりを無視する

    def _is_good(self, m):
        c = self.cfg
        score = m.get("scan_score")
        if m["spread_major"] > c.spread_ok or m["yaw_circ_var"] > c.yaw_ok:
            return False                      # 解除は、一致度の回復 かつ spread が小さいこと
        return score is None or score >= c.score_ok

    def update(self, t, m):
        """t: 時刻 [s]、m: compute_uncertainty の出力。戻り値 {lost, call_vlm, changed}。
        call_vlm は、迷い判定中で、前回の要求から min_interval_s 以上たったときだけ True。"""
        was = self.lost
        self._bad = self._bad + 1 if self._is_bad(m) else 0
        self._good = self._good + 1 if self._is_good(m) else 0
        if not self.lost and self._bad >= self.cfg.enter_n:
            self.lost = True
        elif self.lost and self._good >= self.cfg.exit_n:
            self.lost = False
            self._last_call = None
        call = False
        if self.lost and (self._last_call is None or t - self._last_call >= self.cfg.min_interval_s):
            call = True
            self._last_call = t
        return {"lost": self.lost, "call_vlm": call, "changed": self.lost != was}


