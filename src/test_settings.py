"""Tests for settings.py: committed constants must not be overridable from outside."""

import importlib
import sys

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


def test_mc_seed_cannot_be_overridden_from_the_command_line(monkeypatch):
    """A flag such as --MC_SEED=1 must not change the seed either, in either spelling."""
    for argv in (["prog", "--MC_SEED=1"], ["prog", "--MC_SEED", "1"]):
        monkeypatch.setattr(sys, "argv", argv)
        try:
            reloaded = importlib.reload(settings)
            assert reloaded.MC_SEED == COMMITTED_MC_SEED
            assert "MC_SEED" not in reloaded.defaults
        finally:
            monkeypatch.undo()
            importlib.reload(settings)
