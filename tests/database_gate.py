"""Tests that need a database are NOT_MEASURED, by name and by count, never a silent skip.

D168: no database server is started for tests. A test that needs one skips; this plugin prints every
such test after the run and fails the run when one is missing from ``NOT_MEASURED_DATABASE.txt`` or
when that file names a test, or a test file, that no longer exists. It sees a skip, a skipped module and
an xfail whose reason names a database DSN, a database URL, "postgres" or "database"; another wording
passes unseen.
"""

from __future__ import annotations

import os
import re
from pathlib import Path

import pytest

LIST_PATH = Path(__file__).with_name("NOT_MEASURED_DATABASE.txt")

# The skip reasons of the database gates in this suite.
DATABASE_REASON = re.compile(r"_DSN\b|_DATABASE_URL\b|(?i:postgres|database)")


def listed_tests() -> set[str]:
    lines = (line.strip() for line in LIST_PATH.read_text(encoding="utf-8").splitlines())
    return {line for line in lines if line and not line.startswith("#")}


class DatabaseGate:
    def __init__(self) -> None:
        self.skipped: set[str] = set()
        self.collected: set[str] = set()
        self.problems: list[str] = []

    def pytest_itemcollected(self, item: pytest.Item) -> None:
        self.collected.add(item.nodeid)

    def pytest_runtest_logreport(self, report: pytest.TestReport) -> None:
        if not report.skipped:
            return
        # An xfail that does not run is a skipped report with its reason in ``wasxfail``.
        reason = getattr(report, "wasxfail", None)
        if reason is None:
            reason = report.longrepr[2] if isinstance(report.longrepr, tuple) else ""
        if DATABASE_REASON.search(reason):
            self.skipped.add(report.nodeid)

    # A module skipped as a whole has no test reports, only this one; its node id is the file.
    pytest_collectreport = pytest_runtest_logreport

    def pytest_sessionfinish(self, session: pytest.Session) -> None:
        listed = listed_tests()
        self.problems = [f"not listed: {name}" for name in sorted(self.skipped - listed)]
        root = session.config.rootpath
        stale = {name for name in listed if not (root / name.split("::", 1)[0]).is_file()}
        # A node id on the command line collects only part of a file: do not call the rest stale.
        if not any("::" in arg for arg in session.config.args):
            files = {name.split("::", 1)[0] for name in self.collected}
            stale |= {name for name in listed - self.collected - self.skipped if name.split("::", 1)[0] in files}
        self.problems += [f"listed but not found: {name}" for name in sorted(stale)]
        # A run that holds only a skipped module ends with NO_TESTS_COLLECTED, not OK.
        if self.problems and session.exitstatus in (pytest.ExitCode.OK, pytest.ExitCode.NO_TESTS_COLLECTED):
            session.exitstatus = pytest.ExitCode.TESTS_FAILED

    def pytest_terminal_summary(self, terminalreporter) -> None:
        for problem in self.problems:
            terminalreporter.write_line(f"DATABASE LIST ERROR {problem}")
        if not self.skipped:
            return
        count = len(self.skipped)
        headline = f"NOT_MEASURED (no database): {count} tests"
        terminalreporter.write_sep("=", headline)
        for name in sorted(self.skipped):
            terminalreporter.write_line(f"NOT_MEASURED {name}")
        if os.environ.get("GITHUB_ACTIONS") == "true":
            terminalreporter.write_line(f"::warning title=NOT_MEASURED::{headline}; they are not passed (D168)")
            summary = os.environ.get("GITHUB_STEP_SUMMARY")
            if summary:
                with open(summary, "a", encoding="utf-8") as out:
                    out.write(f"### {headline}\n\nNot run, not passed. Names: tests/NOT_MEASURED_DATABASE.txt\n")
