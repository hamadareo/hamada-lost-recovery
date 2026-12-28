"""hamada-lost-recovery: 迷ったときだけローカル VLM を呼ぶ大域的自己位置推定を、数行で組み込める「モデル」として包んだもの。"""
from ._compat import migrate_env as _migrate_env
_migrate_env()
from .model import MODES, HamadaLostRecovery
from .registry import Registry, list_models
from .types import Candidate, LocalizeResult, Scan, initialpose_dict

__version__ = "0.1.0"
__all__ = ["HamadaLostRecovery", "LocalizeResult", "Candidate", "Scan", "Registry", "list_models", "initialpose_dict", "MODES"]


def __getattr__(name):  # 非推奨の旧名
    from . import _compat
    if name == "HamadaGloc":
        _compat.warn_deprecated("HamadaGloc", "HamadaLostRecovery")
        return HamadaLostRecovery
    if name == "HamadaGlocClient":
        _compat.warn_deprecated("HamadaGlocClient", "HamadaLostRecoveryClient")
        from .client import HamadaLostRecoveryClient
        return HamadaLostRecoveryClient
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
