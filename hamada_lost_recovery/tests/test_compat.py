"""旧名(hamada-gloc)の後方互換。非推奨の別名として動き、警告を出すこと。"""
import importlib
import sys
import warnings

import pytest


def test_old_model_name_resolves_with_warning():
    from hamada_lost_recovery.registry import Registry
    with pytest.warns(DeprecationWarning):
        spec = Registry().get("hamada-gloc-4b")
    assert spec.name == "hamada-lost-recovery-4b"


def test_old_class_alias_warns():
    import hamada_lost_recovery as m
    with pytest.warns(DeprecationWarning):
        assert m.HamadaGloc is m.HamadaLostRecovery
    with pytest.warns(DeprecationWarning):
        from hamada_lost_recovery.client import HamadaLostRecoveryClient
        assert m.HamadaGlocClient is HamadaLostRecoveryClient


def test_old_env_vars_are_migrated(monkeypatch):
    from hamada_lost_recovery import _compat
    monkeypatch.delenv("HAMADA_LOST_RECOVERY_TOKEN", raising=False)
    monkeypatch.setenv("HAMADA_GLOC_TOKEN", "abc")
    with pytest.warns(DeprecationWarning):
        moved = _compat.migrate_env()
    assert "HAMADA_GLOC_TOKEN" in moved
    import os
    assert os.environ["HAMADA_LOST_RECOVERY_TOKEN"] == "abc"
    monkeypatch.delenv("HAMADA_LOST_RECOVERY_TOKEN", raising=False)


def test_new_env_wins_over_old(monkeypatch):
    from hamada_lost_recovery import _compat
    monkeypatch.setenv("HAMADA_LOST_RECOVERY_TOKEN", "new")
    monkeypatch.setenv("HAMADA_GLOC_TOKEN", "old")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert _compat.migrate_env() == []
    import os
    assert os.environ["HAMADA_LOST_RECOVERY_TOKEN"] == "new"


def test_old_package_name_is_alias():
    sys.modules.pop("hamada_gloc", None)
    with pytest.warns(DeprecationWarning):
        old = importlib.import_module("hamada_gloc")
    import hamada_lost_recovery
    assert old is hamada_lost_recovery
    sys.modules.pop("hamada_gloc", None)


def test_old_command_warns():
    from hamada_lost_recovery import cli
    with pytest.warns(DeprecationWarning):
        assert cli.main_deprecated(["models"]) == 0
