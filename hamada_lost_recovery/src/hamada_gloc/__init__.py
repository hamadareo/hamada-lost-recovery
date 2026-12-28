"""非推奨の別名パッケージ。`import hamada_gloc` は `hamada_lost_recovery` と同じものを指す(警告つき)。"""
import sys
import warnings

warnings.warn("パッケージ hamada_gloc は非推奨の旧名です。hamada_lost_recovery を使ってください。", DeprecationWarning, stacklevel=2)
import hamada_lost_recovery as _new  # noqa: E402

sys.modules[__name__] = _new
