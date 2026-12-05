"""Tests for settings.py: committed constants must not be overridable from outside."""

import importlib

import settings

COMMITTED_MC_SEED = 32800


def test_mc_seed_is_the_committed_integer():
    assert isinstance(settings.MC_SEED, int)
    assert settings.MC_SEED == COMMITTED_MC_SEED


def test_mc_seed_cannot_be_overridden_by_the_environment(monkeypatch):
    """Two people with different .env files must get the same random draws."""
    monkeypatch.setenv("MC_SEED", "1")
    try:
        reloaded = importlib.reload(settings)
        assert reloaded.MC_SEED == COMMITTED_MC_SEED
        assert "MC_SEED" not in reloaded.defaults
    finally:
        monkeypatch.undo()
        importlib.reload(settings)
