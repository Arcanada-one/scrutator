"""Test deployed proof rules without GitHub, credentials, or a moving ref."""

from __future__ import annotations

import copy
import importlib.util
import subprocess
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location("deploy_proof", ROOT / "deploy/scrutator_deploy_proof.py")
PROOF = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(PROOF)
HEAD, TARGET, BASE, OTHER, TREE = tuple(digit * 40 for digit in "12345")
REPO = {"full_name": PROOF.REPOSITORY}
PR = "/pulls/17"
CHECKS = f"/commits/{HEAD}/check-runs?filter=latest&per_page=100"
APPROVAL = "2026-11-28T12:01:00Z"
MERGED = "2026-11-28T12:02:00Z"
REQUIRED = {("lint-and-test", 15368), ("network-exposure / network-exposure-lint", 15368)}


@pytest.fixture
def proof_fixture():
    pr = {
        "number": 17,
        "merged": True,
        "merged_at": MERGED,
        "merge_commit_sha": TARGET,
        "base": {"ref": "main", "repo": REPO},
        "head": {"sha": HEAD, "repo": REPO},
        "user": {"id": 23},
    }
    api = {
        f"/commits/{TARGET}/pulls?per_page=100": [copy.deepcopy(pr)],
        PR: pr,
        f"{PR}/reviews?per_page=100": [
            {"id": 1, "state": "APPROVED", "commit_id": HEAD, "submitted_at": APPROVAL, "user": {"id": 29}},
        ],
        CHECKS: {
            "total_count": 2,
            "check_runs": [
                {
                    "name": name,
                    "head_sha": HEAD,
                    "app": {"id": app},
                    "status": "completed",
                    "conclusion": "success",
                    "completed_at": APPROVAL,
                }
                for name, app in REQUIRED
            ],
        },
    }
    git = {
        ("show", "-s", "--format=%P", TARGET): f"{BASE} {HEAD}",
        ("rev-parse", f"{HEAD}^{{tree}}"): TREE,
        ("rev-parse", f"{TARGET}^{{tree}}"): TREE,
    }
    return api, git


def verify(api, git):
    return PROOF.verify_subject(TARGET, REQUIRED, {29}, api.__getitem__, lambda *args: git[args])


def test_protected_merge_proof_accepts_matching_tree_review_and_required_checks(proof_fixture):
    assert verify(*proof_fixture) == 17


@pytest.mark.parametrize(
    "failure",
    [
        "missing_pr",
        "unmerged",
        "tree",
        "untrusted_reviewer",
        "stale_review",
        "post_merge_review",
        "dismissed",
        "check_app",
        "check_sha",
        "check_failure",
        "post_merge_check",
        "no_check",
    ],
)
def test_protected_merge_refuses_invalid_or_incomplete_proof(proof_fixture, failure):
    api, git = proof_fixture
    reviews = api[f"{PR}/reviews?per_page=100"]
    first_check = api[CHECKS]["check_runs"][0]
    if failure == "missing_pr":
        api[f"/commits/{TARGET}/pulls?per_page=100"] = []
    elif failure == "unmerged":
        api[PR]["merged"] = False
    elif failure == "tree":
        git[("rev-parse", f"{TARGET}^{{tree}}")] = OTHER
    elif failure == "untrusted_reviewer":
        reviews[0]["user"]["id"] = 81
    elif failure == "stale_review":
        reviews[0]["commit_id"] = OTHER
    elif failure == "post_merge_review":
        reviews[0]["submitted_at"] = "2026-11-28T12:03:00Z"
    elif failure == "dismissed":
        reviews[0]["state"] = "DISMISSED"
    elif failure == "check_app":
        first_check["app"]["id"] = 81
    elif failure == "check_sha":
        first_check["head_sha"] = OTHER
    elif failure == "check_failure":
        first_check["conclusion"] = "failure"
    elif failure == "post_merge_check":
        first_check["completed_at"] = "2026-11-28T12:03:00Z"
    elif failure == "no_check":
        api[CHECKS]["check_runs"].clear()
    with pytest.raises(PROOF.Refusal):
        verify(api, git)


def test_requires_checks_from_both_active_policy_sources():
    branch = {
        "protected": True,
        "protection": {
            "enabled": True,
            "required_status_checks": {
                "enforcement_level": "everyone",
                "contexts": ["lint-and-test"],
                "checks": [{"context": "lint-and-test", "app_id": 15368}],
            },
        },
    }
    rules = [
        {
            "type": "required_status_checks",
            "parameters": {
                "required_status_checks": [
                    {"context": "network-exposure / network-exposure-lint", "integration_id": 15368}
                ],
            },
        },
    ]
    assert PROOF.required_checks(branch, rules) == REQUIRED
    branch["protection"]["required_status_checks"]["checks"][0]["app_id"] = None
    with pytest.raises(PROOF.Refusal):
        PROOF.required_checks(branch, rules)


def test_includes_earlier_protected_merge_even_when_latest_merge_is_application_only(monkeypatch):
    paths = ["deploy"]
    results = {
        ("rev-list", "--max-count=65", "--first-parent", "--reverse", f"{BASE}..{TARGET}"): f"{OTHER}\n{TARGET}",
        ("rev-parse", f"{OTHER}^1"): BASE,
        ("diff", "--name-only", "--no-renames", f"{OTHER}^1", OTHER, "--", "deploy"): "deploy/example",
        ("diff", "--name-only", "--no-renames", f"{TARGET}^1", TARGET, "--", "deploy"): "",
    }
    monkeypatch.setattr(PROOF, "git", lambda *args: results[args])
    assert PROOF.protected_subjects(BASE, TARGET, paths) == [OTHER, TARGET]


@pytest.mark.parametrize("flag", [None, "false", "TRUE", " true", "true ", "true"])
def test_workflow_push_requires_exact_enable_flag(tmp_path, flag):
    workflow = yaml.safe_load((ROOT / ".github/workflows/deploy.yml").read_text())
    jobs = workflow["jobs"]["deploy"]["steps"]
    freshness = next(step for step in jobs if step.get("id") == "freshness")
    deploy = next(step for step in jobs if step.get("id") == "deploy")
    assert freshness["if"] == "github.event_name == 'push'"
    assert freshness["env"]["SCRUTATOR_PUSH_DEPLOY_ENABLED"] == "${{ vars.SCRUTATOR_PUSH_DEPLOY_ENABLED }}"
    assert "github.event_name == 'workflow_dispatch' || steps.freshness.outputs.result == 'current'" in deploy["if"]
    output = tmp_path / "output"
    marker = tmp_path / "called"
    command = tmp_path / "bash"
    command.write_text('#!/bin/bash\n: >"$CALLS"\nprintf "%s\\n" "$GITHUB_SHA"\n')
    command.chmod(0o755)
    env = {
        "PATH": f"{tmp_path}:/usr/bin:/bin",
        "GITHUB_SHA": TARGET,
        "GITHUB_OUTPUT": str(output),
        "CALLS": str(marker),
    }
    if flag is not None:
        env["SCRUTATOR_PUSH_DEPLOY_ENABLED"] = flag
    subprocess.run(["/bin/bash", "-c", freshness["run"]], env=env, check=True)
    assert output.read_text() == ("result=current\n" if flag == "true" else "result=disabled\n")
    assert marker.exists() == (flag == "true")


@pytest.mark.parametrize(
    ("live_result", "manual", "installed", "expected", "status"),
    [
        (OTHER, False, True, "superseded", 0),
        (OTHER, True, True, "", 1),
        (TARGET, False, False, "awaiting_install", 0),
        (TARGET, False, True, "deployed", 0),
        ("", False, True, "", 1),
    ],
)
def test_workflow_immediate_tip_check_and_inert_install(tmp_path, live_result, manual, installed, expected, status):
    workflow = yaml.safe_load((ROOT / ".github/workflows/deploy.yml").read_text())
    commands = next(step["run"] for step in workflow["jobs"]["deploy"]["steps"] if step.get("id") == "deploy")
    path = tmp_path / "bin"
    path.mkdir()
    entry = tmp_path / "broker"
    if installed:
        entry.write_text("")
        entry.chmod(0o555)
    for name, body in {
        "bash": '[[ -n "$LIVE_TIP" ]] || exit 1\nprintf "%s\\n" "$LIVE_TIP"',
        "stat": "echo 0:0:755",
        "sudo": 'printf "%s\\n" "$*" >"$CALLS"',
    }.items():
        command = path / name
        command.write_text("#!/bin/bash\n" + body + "\n")
        command.chmod(0o755)
    output = tmp_path / "output"
    output.touch()
    calls = tmp_path / "calls"
    result = subprocess.run(
        ["/bin/bash", "-c", commands.replace("/usr/local/sbin/scrutator-deploy-push", str(entry))],
        env={
            "PATH": f"{path}:/usr/bin:/bin",
            "LIVE_TIP": live_result,
            "GITHUB_SHA": TARGET,
            "GITHUB_EVENT_NAME": "workflow_dispatch" if manual else "push",
            "GITHUB_OUTPUT": str(output),
            "CALLS": str(calls),
        },
        check=False,
        capture_output=True,
    )
    assert result.returncode == status
    assert output.read_text() == (f"result={expected}\n" if expected else "")
    assert calls.exists() == (expected == "deployed")


@pytest.mark.parametrize("superseded", [False, True])
def test_resident_proof_unavailable_fails_and_stale_target_skips(monkeypatch, superseded):
    def fetch(_path):
        if superseded:
            return {"commit": {"sha": OTHER}}
        raise OSError("fixture GitHub outage")

    monkeypatch.setattr(PROOF, "get", fetch)
    monkeypatch.setattr(PROOF, "protected_subjects", lambda *_args: [TARGET])
    monkeypatch.setattr(PROOF.sys, "argv", ["proof", BASE, TARGET, "deploy"])
    assert PROOF.main() == (75 if superseded else 1)


def test_reverted_protected_deltas_still_require_proof(monkeypatch):
    subjects = []
    monkeypatch.setattr(PROOF, "protected_subjects", lambda *_args: [OTHER, TARGET])
    branch = {"commit": {"sha": TARGET}}
    monkeypatch.setattr(PROOF, "get", lambda path: branch if path == "/branches/main" else [])
    monkeypatch.setattr(PROOF, "required_checks", lambda *_args: REQUIRED)
    monkeypatch.setattr(PROOF, "reviewer_ids", lambda: {29})
    monkeypatch.setattr(PROOF, "verify_subject", lambda sha, *_args: subjects.append(sha) or 17)
    monkeypatch.setattr(PROOF.sys, "argv", ["proof", BASE, TARGET, "deploy"])
    assert PROOF.main() == 0
    assert subjects == [OTHER, TARGET]


@pytest.mark.parametrize(
    ("mode", "grant_matches", "expected"), [("push", False, 0), ("manual", False, 2), ("manual", True, 0)]
)
def test_installed_entry_ignores_caller_review_and_event(tmp_path, mode, grant_matches, expected):
    release = tmp_path / "release"
    release.mkdir()
    state = tmp_path / "state"
    state.mkdir()
    fake = tmp_path / "stat"
    fake.write_text("""#!/bin/bash
case "$*" in
    *manual-sha*) echo 0:0:600:1:41 ;;
    *) echo 0:0:700 ;;
esac
""")
    fake.chmod(0o755)
    if grant_matches:
        (release / "manual-sha").write_text(TARGET + "\n")
    transaction = release / "scrutator-deploy-transaction.sh"
    transaction.write_text("""#!/bin/bash
printf '%s\n' "$*" "${GITHUB_EVENT_NAME:-}" "${SCRUTATOR_REVIEWED_DEPLOY_SURFACE_SHA:-}"
""")
    transaction.chmod(0o755)
    wrapper = (ROOT / "deploy/scrutator-deploy-push").read_text()
    assert '[[ "$EUID" == 0' in wrapper
    script = wrapper.replace('[[ "$EUID" == 0 && ', "[[ ")
    script = script.replace("/usr/local/libexec/scrutator-deploy-v2", str(release))
    script = script.replace("/var/lib/scrutator/deploy-state", str(state))
    result = subprocess.run(
        ["/bin/bash", "-c", script, "fixture", mode, TARGET],
        env={
            "PATH": f"{tmp_path}:/usr/bin:/bin",
            "GITHUB_EVENT_NAME": "untrusted-event",
            "SCRUTATOR_REVIEWED_DEPLOY_SURFACE_SHA": OTHER,
        },
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode == expected, result.stderr
    if mode == "push":
        assert result.stdout.splitlines() == [f"--target-sha {TARGET} --verified-push", "", ""]
    elif grant_matches:
        assert result.stdout.splitlines() == [f"--target-sha {TARGET}", "workflow_dispatch", TARGET]
    else:
        assert not result.stdout
