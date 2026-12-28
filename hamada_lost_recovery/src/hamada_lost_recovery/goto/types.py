"""goto の型。座標は地図(map フレーム)、長さは m、角度は rad(ROS と同じ。反時計回りが正)。"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional, Tuple

INTENTS = ("goto", "where", "patrol", "return", "inspect", "follow", "stop", "wait_at", "set_home", "unknown")
POLICIES = ("ask", "nearest", "all", "most_recent", "best")
KINDS = ("object", "sign", "person", "place")


@dataclass
class TargetSpec:
    """1 つの目標の記述。label は正規化した英語名(box / fire_extinguisher / toilet / exit / ...)、kind = object|sign|person|place。"""
    label: str = ""
    kind: str = "object"
    color: Optional[str] = None                 # red / blue / ... (英語の正規名)
    texts: List[str] = field(default_factory=list)   # 標識の文字の候補(大文字小文字を区別しない。複数言語)
    attrs: Dict[str, str] = field(default_factory=dict)   # size / carrying / hat など
    relation: str = "at"                        # at / near / front
    memory_only: bool = False                   # 「さっきの」: 意味地図だけで解決し、探索しない
    raw: str = ""                               # 元の言い回し(ログ・確認の文に使う)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class GoalSpec:
    intent: str = "unknown"
    targets: List[TargetSpec] = field(default_factory=list)
    stop_distance: Optional[float] = None       # None なら既定(物体 1.0 m、標識 1.5 m)
    policy: str = "ask"
    follow_distance: Optional[float] = None
    min_distance: Optional[float] = None
    max_speed: Optional[float] = None
    wait_target: Optional[TargetSpec] = None    # wait_at: 人を追い越して待つ場所(targets[0] が「待つ場所」)
    language: str = "ja"
    source: str = "rule"                        # rule / llm / rule+llm
    confidence: float = 1.0
    notes: List[str] = field(default_factory=list)
    text: str = ""

    def to_dict(self) -> dict:
        return asdict(self)

    @property
    def target(self) -> Optional[TargetSpec]:
        return self.targets[0] if self.targets else None


@dataclass
class Detection:
    """画像内の検出 1 件。bbox は画素 (x1, y1, x2, y2)。"""
    label: str
    kind: str
    bbox: Tuple[float, float, float, float]
    color: Optional[str] = None
    text: Optional[str] = None
    conf: float = 0.5
    attrs: Dict[str, str] = field(default_factory=dict)
    raw_label: str = ""


@dataclass
class GroundedObject:
    """接地した 1 件(地図座標)。"""
    label: str
    kind: str
    x: float
    y: float
    conf: float
    color: Optional[str] = None
    text: Optional[str] = None
    attrs: Dict[str, str] = field(default_factory=dict)
    range_m: float = 0.0
    bearing: float = 0.0                        # 地図フレームでの方位(ロボット位置から)
    method: str = ""                            # lidar / ground / lidar+ground
    sigma: float = 0.3
    t: float = 0.0
    robot_pose: Optional[Tuple[float, float, float]] = None

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class PersonTrack:
    """追従中の人 1 人(メモリのみ。ディスクに書かない)。"""
    tid: int
    x: float
    y: float
    vx: float = 0.0
    vy: float = 0.0
    last_seen: float = 0.0
    color: Optional[str] = None                 # 服の色(粗い名前)。一時データ
    age: int = 0
    misses: int = 0
    hist: list = field(default_factory=list)      # (t, x, y) 直近 20 s(指名の位置合わせ用。メモリのみ)
    chist: dict = field(default_factory=dict)     # 服の色の履歴(色名 → 重み。複数フレームの統合用。メモリのみ)

    @property
    def speed(self) -> float:
        return (self.vx ** 2 + self.vy ** 2) ** 0.5


@dataclass
class GotoResult:
    """指示 1 件の結果。status: arrived / reported / not_found / ask / refused / aborted / following / lost / timeout / error。"""
    status: str
    message: str = ""
    goal_pose: Optional[Tuple[float, float, float]] = None
    candidates: List[Dict[str, Any]] = field(default_factory=list)
    evidence: List[Dict[str, Any]] = field(default_factory=list)    # 座標と画像根拠(画像そのものは入れない: 観測時刻・姿勢・bbox・文字・確信度だけ)
    question: Optional[str] = None
    spec: Optional[Dict[str, Any]] = None
    sim_time_s: float = 0.0
    info: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)
