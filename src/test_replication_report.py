"""Tests for replication_report.py: the five outcomes of a replication run stay distinct."""

import pytest

import replication_report as rr


def junit(tmp_path, tests, failures=0, errors=0, skipped=0, wrapped=True):
    """Write a JUnit XML like pytest's, with the given counts."""
    suite = (
        f'<testsuite name="pytest" errors="{errors}" failures="{failures}" '
        f'skipped="{skipped}" tests="{tests}"></testsuite>'
    )
    text = f"<testsuites>{suite}</testsuites>" if wrapped else suite
    path = tmp_path / "results.xml"
    path.write_text(text)
    return path


def test_counts_are_read_with_or_without_the_testsuites_wrapper(tmp_path):
    for wrapped in (True, False):
        path = junit(tmp_path, tests=10, failures=2, errors=1, skipped=3, wrapped=wrapped)
        assert rr.read_junit_counts(path) == (10, 2, 1, 3)


def test_everything_skipped_is_reported_as_not_checked_and_never_as_a_pass(tmp_path):
    message = rr.summarize_replication_run(0, junit(tmp_path, tests=34, skipped=34))
    assert "NOT CHECKED" in message
    assert "within" not in message


def test_partly_skipped_says_how_many_were_not_checked(tmp_path):
    message = rr.summarize_replication_run(0, junit(tmp_path, tests=34, skipped=17))
    assert "17 checks are within" in message
    assert "17 were NOT CHECKED" in message


def test_all_passed_is_the_only_run_that_says_every_cell_is_within(tmp_path):
    message = rr.summarize_replication_run(0, junit(tmp_path, tests=34))
    assert message == "Replication check: every cell is within its tolerance."


def test_failed_tests_are_reported_as_findings_not_raised(tmp_path):
    message = rr.summarize_replication_run(1, junit(tmp_path, tests=34, failures=2))
    assert "2 of 34 checks run found cells outside" in message
    assert "not an error" in message
    partly = rr.summarize_replication_run(1, junit(tmp_path, tests=34, failures=2, skipped=14))
    assert "2 of 20 checks run" in partly
    assert "14 were NOT CHECKED" in partly


def test_no_tests_collected_is_reported(tmp_path):
    assert "no replication tests" in rr.summarize_replication_run(5, tmp_path / "none.xml")


@pytest.mark.parametrize("returncode", [2, 3, 4, 137])
def test_other_exit_codes_raise_so_a_broken_run_cannot_pass(tmp_path, returncode):
    with pytest.raises(RuntimeError, match="did not run"):
        rr.summarize_replication_run(returncode, junit(tmp_path, tests=0))


def test_an_errored_test_raises_even_though_pytest_exits_with_one(tmp_path):
    """A fixture that raises counts as an error and exit code 1, but it is a bug."""
    with pytest.raises(RuntimeError, match="errored"):
        rr.summarize_replication_run(1, junit(tmp_path, tests=34, failures=1, errors=1))


def test_a_missing_xml_raises(tmp_path):
    with pytest.raises(RuntimeError, match="wrote no"):
        rr.summarize_replication_run(0, tmp_path / "missing.xml")


def test_the_replication_marker_is_registered(pytestconfig):
    """conftest.py registers it, so pytest does not warn about an unknown marker."""
    markers = pytestconfig.getini("markers")
    assert any(marker.startswith("replication:") for marker in markers)
