"""Test configuration.

With ``ERRORCALCULUS_REQUIRE_PARITY=1`` (the parity job of the continuous integration), a parity test that skips
because its library is missing fails instead: the job must compare, not skip.
"""

import os

import pytest


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    report = outcome.get_result()
    if (os.environ.get("ERRORCALCULUS_REQUIRE_PARITY") == "1" and report.skipped
            and item.get_closest_marker("parity") is not None):
        report.outcome = "failed"
        report.longrepr = f"parity test skipped although ERRORCALCULUS_REQUIRE_PARITY=1: {report.longrepr}"
