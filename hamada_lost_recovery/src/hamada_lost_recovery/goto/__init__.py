"""hamada-goto: VLM で物体・標識・人を見つけ、指示を受けて Nav2 のゴールとして出す拡張(追加のみ。lost-recovery の既定・しきい値・_core は変えない)。

本機能は **目標点(NavigateToPose のゴール)を出すだけ**で、駆動(cmd_vel)は Nav2 側。cmd_vel を出すコードは無い(試験で静的検査)。
人は永続保存しない・顔認識をしない・画像をディスクに書かない(試験で確認)。
"""
from .types import (Detection, GoalSpec, GotoResult, GroundedObject, PersonTrack, TargetSpec)  # noqa: F401

__all__ = ["GoalSpec", "TargetSpec", "Detection", "GroundedObject", "PersonTrack", "GotoResult"]
