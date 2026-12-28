"""通信の健全性(サーキットブレーカー)。時計は差し替え可能(模擬では模擬時刻)。ロボット側(Jetson)で動く。"""
from __future__ import annotations

from typing import Callable, Optional


class LinkError(Exception):
    """サーバーに届かない/締め切り超過/ブレーカーが開いている。"""


class CircuitBreaker:
    """連続 fail_threshold 回失敗で open(reset_s のあいだ呼ばない)→ half-open(1 回だけ試す)→ 成功で closed。"""

    def __init__(self, clock: Callable[[], float], fail_threshold: int = 3, reset_s: float = 5.0):
        self.clock, self.fail_threshold, self.reset_s = clock, fail_threshold, reset_s
        self.fails = 0
        self.opened_at: Optional[float] = None
        self.half_open_inflight = False
        self.last_ok: Optional[float] = None

    @property
    def state(self) -> str:
        if self.opened_at is None:
            return "closed"
        if self.clock() - self.opened_at >= self.reset_s:
            return "half_open"
        return "open"

    def allow(self) -> bool:
        st = self.state
        if st == "closed":
            return True
        if st == "half_open" and not self.half_open_inflight:
            self.half_open_inflight = True
            return True
        return False

    def success(self) -> None:
        self.fails, self.opened_at, self.half_open_inflight = 0, None, False
        self.last_ok = self.clock()

    def failure(self) -> None:
        self.fails += 1
        self.half_open_inflight = False
        if self.fails >= self.fail_threshold or self.opened_at is not None:
            self.opened_at = self.clock()

    @property
    def up(self) -> bool:
        return self.state == "closed"
