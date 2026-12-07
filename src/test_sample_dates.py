"""START_DATE and END_DATE are committed constants that nothing outside settings.py can change.

The rubric requires the sample dates to be committed in settings.py and never
read from .env, so that the same commit produces the same output on every
machine. config() returns the committed values and raises if someone tries to
override them, rather than silently using another sample.
"""

import pytest

import settings


@pytest.mark.parametrize("name", ["START_DATE", "END_DATE"])
def test_config_returns_the_committed_constant(name):
    assert settings.config(name) == getattr(settings, name)


def test_sample_runs_1947_through_2025():
    assert settings.START_DATE.strftime("%Y-%m-%d") == "1947-01-01"
    assert settings.END_DATE.strftime("%Y-%m-%d") == "2025-12-31"


@pytest.mark.parametrize("name", ["START_DATE", "END_DATE"])
def test_an_environment_variable_cannot_override_the_sample(name, monkeypatch):
    """A value in the environment (or .env, which decouple reads the same way) raises."""
    monkeypatch.setenv(name, "1990-01-01")
    with pytest.raises(ValueError, match="committed constant"):
        settings.config(name)


@pytest.mark.parametrize("name", ["START_DATE", "END_DATE"])
def test_a_command_line_value_cannot_override_the_sample(name):
    with pytest.raises(ValueError, match="committed constant"):
        settings.config(name, cli_vars={name: "1990-01-01"})


def test_other_variables_can_still_be_overridden(monkeypatch, tmp_path):
    """Only the sample dates are locked; DATA_DIR and the rest work as before."""
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    assert settings.config("DATA_DIR") == tmp_path
