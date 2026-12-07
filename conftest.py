"""Pytest configuration shared by every test in the project."""


def pytest_configure(config):
    """Register the custom markers, so pytest does not warn about them."""
    config.addinivalue_line(
        "markers",
        "replication: compares our results with the paper's; run by "
        "`doit replication_check`, not `run_pytest`",
    )
