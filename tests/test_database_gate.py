"""Four ways a database test could stay unseen in a green run (DEVIL-Arcana 22799), each planted in a throwaway tree."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

GATE = Path(__file__).with_name("database_gate.py")


def planted_run(root: Path, test_source: str, listed: str = "", beside: str = "") -> subprocess.CompletedProcess[str]:
    (root / "database_gate.py").write_text(GATE.read_text(encoding="utf-8"), encoding="utf-8")
    (root / "conftest.py").write_text(
        "from database_gate import DatabaseGate\n\n\n"
        "def pytest_configure(config):\n"
        '    config.pluginmanager.register(DatabaseGate(), "database-gate")\n',
        encoding="utf-8",
    )
    (root / "pytest.ini").write_text("[pytest]\n", encoding="utf-8")
    (root / "NOT_MEASURED_DATABASE.txt").write_text(listed, encoding="utf-8")
    (root / "test_planted.py").write_text(test_source, encoding="utf-8")
    if beside:
        (root / "test_beside.py").write_text(beside, encoding="utf-8")
    # The inner run must not write into the job summary of the outer one.
    env = {k: v for k, v in os.environ.items() if not k.startswith(("GITHUB_", "PYTEST_"))}
    command = [sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "-q"]
    return subprocess.run(command, cwd=root, env=env, capture_output=True, text=True, timeout=60)


PASSING = "def test_ok():\n    pass\n"
PLANTS = {
    "other wording": (
        'import pytest\n\n\ndef test_x():\n    pytest.skip("needs a database (postgres)")\n',
        "",
        "not listed: test_planted.py::test_x",
    ),
    "whole module skipped": (
        'import pytest\n\npytest.skip("needs PostgreSQL", allow_module_level=True)\n',
        "",
        "not listed: test_planted.py",
    ),
    "listed file is gone": (PASSING, "test_gone.py::test_x\n", "listed but not found: test_gone.py::test_x"),
    "xfail that does not run": (
        'import pytest\n\n\n@pytest.mark.xfail(reason="needs PostgreSQL", run=False)\ndef test_x():\n    pass\n',
        "",
        "not listed: test_planted.py::test_x",
    ),
}


@pytest.mark.parametrize("plant", PLANTS)
def test_the_gate_fails_the_run(tmp_path: Path, plant: str) -> None:
    source, listed, message = PLANTS[plant]
    # A passing test in another file: without the gate's answer the run would be green.
    result = planted_run(tmp_path, source, listed, beside=PASSING)
    assert result.returncode == 1, result.stdout
    assert f"DATABASE LIST ERROR {message}" in result.stdout


def test_a_lone_skipped_module_is_counted_and_fails_only_when_unlisted(tmp_path: Path) -> None:
    source = PLANTS["whole module skipped"][0]
    for name in ("listed", "unlisted"):
        (tmp_path / name).mkdir()
    listed = planted_run(tmp_path / "listed", source, "test_planted.py\n")
    assert "DATABASE LIST ERROR" not in listed.stdout
    assert "NOT_MEASURED (no database): 1 tests" in listed.stdout
    assert listed.returncode == 5, listed.stdout  # pytest's "no tests collected"
    unlisted = planted_run(tmp_path / "unlisted", source)
    assert unlisted.returncode == 1, unlisted.stdout
