"""Turn the outcome of the replication tests into a message, or an error.

``doit replication_check`` runs the tests marked ``replication`` (our Monte Carlo
against Table 1 of the paper). A cell outside the tolerance is a finding, not a
bug, so the task reports it and does not fail. But three situations must not be
read as "every cell is within tolerance", and this module keeps them apart:

  - every test was skipped, because the Monte Carlo output does not exist yet:
    the cells were NOT CHECKED;
  - some tests were skipped and the rest passed: say how many were not checked;
  - pytest broke (a collection error, or a test that errored instead of failing):
    raise, so a broken test file cannot pass silently.

Only exit code 1 with failed tests means "cells outside the tolerance".
"""

import xml.etree.ElementTree as ET
from pathlib import Path

PYTEST_OK = 0
PYTEST_TESTS_FAILED = 1
PYTEST_NO_TESTS_COLLECTED = 5


def read_junit_counts(junit_path):
    """Return (tests, failures, errors, skipped) summed over a JUnit XML file."""
    root = ET.parse(Path(junit_path)).getroot()
    suites = [root] if root.tag == "testsuite" else root.findall("testsuite")
    totals = {"tests": 0, "failures": 0, "errors": 0, "skipped": 0}
    for suite in suites:
        for name in totals:
            totals[name] += int(suite.get(name, 0))
    return totals["tests"], totals["failures"], totals["errors"], totals["skipped"]


def summarize_replication_run(returncode, junit_path):
    """Message for a replication run, or RuntimeError if the run itself is broken."""
    if returncode == PYTEST_NO_TESTS_COLLECTED:
        return "Replication check: no replication tests were found."
    if returncode not in (PYTEST_OK, PYTEST_TESTS_FAILED):
        raise RuntimeError(
            f"pytest exited with code {returncode} (not a test failure): "
            "the replication tests did not run, fix this before reading any result"
        )
    if not Path(junit_path).exists():
        raise RuntimeError(f"pytest exited with code {returncode} but wrote no {junit_path}")

    tests, failures, errors, skipped = read_junit_counts(junit_path)
    if errors:
        raise RuntimeError(
            f"{errors} replication test(s) errored (an error is a bug in the tests or "
            f"the data, not a cell outside the tolerance). Details in {junit_path}"
        )
    if returncode == PYTEST_TESTS_FAILED:
        not_checked = f" ({skipped} were NOT CHECKED: output missing)" if skipped else ""
        return (
            f"Replication check: {failures} of {tests - skipped} checks run found cells "
            f"outside the tolerance fixed before the run{not_checked}. Details in "
            f"{junit_path}; they are reported, not an error."
        )
    if tests == 0:
        return "Replication check: no replication tests were found."
    if skipped == tests:
        return (
            f"Replication check: NOT CHECKED. All {tests} tests were skipped because "
            "the Monte Carlo output is missing; run the Monte Carlo first."
        )
    if skipped:
        return (
            f"Replication check: {tests - skipped} checks are within the tolerance; "
            f"{skipped} were NOT CHECKED because the Monte Carlo output is missing."
        )
    return "Replication check: every cell is within its tolerance."
