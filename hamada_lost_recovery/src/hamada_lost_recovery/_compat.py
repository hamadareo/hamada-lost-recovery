"""旧名(hamada-gloc)との後方互換。非推奨。使うと警告を出す。まだ配布していないので、残すのは最小限。

- 環境変数 HAMADA_GLOC_*  → HAMADA_LOST_RECOVERY_*(新しい名前が未設定のときだけ写す)
- モデル名 hamada-gloc-4b など → hamada-lost-recovery-4b
- クラス HamadaGloc / HamadaGlocClient、パッケージ hamada_gloc、コマンド hamada-gloc
"""
from __future__ import annotations

import os
import warnings

OLD_ENV_PREFIX = "HAMADA_GLOC_"
NEW_ENV_PREFIX = "HAMADA_LOST_RECOVERY_"
OLD_MODEL_PREFIX = "hamada-gloc-"
NEW_MODEL_PREFIX = "hamada-lost-recovery-"


def warn_deprecated(old: str, new: str, stacklevel: int = 3) -> None:
    warnings.warn(f"{old} は非推奨の旧名です。{new} を使ってください(旧名は次の版で消えることがあります)。", DeprecationWarning, stacklevel=stacklevel)


def migrate_env() -> list:
    """旧い環境変数を新しい名前に写す(新しい名前が既にあれば何もしない)。写した名前を返す。"""
    moved = []
    for k in list(os.environ):
        if k.startswith(OLD_ENV_PREFIX):
            new = NEW_ENV_PREFIX + k[len(OLD_ENV_PREFIX):]
            if new not in os.environ:
                os.environ[new] = os.environ[k]
                moved.append(k)
                warn_deprecated(k, new)
    return moved


def canonical_model_name(name: str) -> str:
    if isinstance(name, str) and name.startswith(OLD_MODEL_PREFIX):
        new = NEW_MODEL_PREFIX + name[len(OLD_MODEL_PREFIX):]
        warn_deprecated(name, new)
        return new
    return name
