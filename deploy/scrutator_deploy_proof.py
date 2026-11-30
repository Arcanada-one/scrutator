#!/usr/bin/env python3
"""Validate public GitHub evidence from an independently installed deployment helper."""

from __future__ import annotations

import json
import re
import stat
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

REPOSITORY = "Arcanada-one/scrutator"
API = f"https://api.github.com/repos/{REPOSITORY}"
SHA = re.compile(r"[0-9a-f]{40}")
MAX_BYTES = 4 * 1024 * 1024
# Independently confirmed on protected main before the verifier was reviewed.
REQUIRED_FLOOR = {("lint-and-test", 15368), ("network-exposure / network-exposure-lint", 15368)}


class Refusal(Exception):
    pass


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *_args, **_kwargs):
        return None


def require(condition, message):
    if not condition:
        raise Refusal(message)


def get(path):
    request = Request(
        API + path,
        headers={
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
            "User-Agent": "scrutator-deploy-proof",
            "Cache-Control": "no-cache",
        },
    )
    with build_opener(ProxyHandler({}), NoRedirect()).open(request, timeout=8) as response:
        require(response.status == 200, "unexpected GitHub response")
        require('rel="next"' not in response.headers.get("Link", ""), "GitHub result exceeds one page")
        body = response.read(MAX_BYTES + 1)
    require(len(body) <= MAX_BYTES, "GitHub result exceeds size limit")
    return json.loads(body)


def timestamp(value):
    require(isinstance(value, str), "missing GitHub timestamp")
    value = datetime.fromisoformat(value)
    require(value.utcoffset() is not None, "unqualified GitHub timestamp")
    return value


def main_tip(branch):
    tip = branch["commit"]["sha"]
    require(isinstance(tip, str) and SHA.fullmatch(tip), "invalid main tip")
    return tip


def required_checks(branch, rules):
    protection = branch["protection"]
    require(branch["protected"] is True and protection["enabled"] is True, "main protection is absent")
    require(isinstance(rules, list), "invalid main rules")
    legacy = protection["required_status_checks"]
    checks = {(row["context"], row["app_id"]) for row in legacy["checks"]}
    require({name for name, _ in checks} == set(legacy["contexts"]), "legacy check sources are incomplete")
    require(legacy["enforcement_level"] == "everyone", "legacy status checks are not enforced for everyone")
    for rule in rules:
        if rule["type"] == "required_status_checks":
            checks.update(
                (row["context"], row["integration_id"]) for row in rule["parameters"]["required_status_checks"]
            )
    require(
        checks and all(isinstance(name, str) and name and type(app) is int and app > 0 for name, app in checks),
        "required status checks must be nonempty and pinned to an app",
    )
    require(checks >= REQUIRED_FLOOR, "installed minimum check policy is missing from main")
    return checks


def git(*args):
    return subprocess.check_output(["/usr/bin/git", *args], text=True, timeout=10).strip()


def protected_subjects(previous, target, paths):
    # Every protected first-parent delta must have its own proof. A newer application
    # merge cannot implicitly authorize a protected change skipped by an older run.
    if previous == target:
        return []
    commits = git("rev-list", "--max-count=65", "--first-parent", "--reverse", f"{previous}..{target}").splitlines()
    require(0 < len(commits) <= 64, "protected deployment range is empty or too large")
    require(git("rev-parse", f"{commits[0]}^1") == previous, "resident is not on the first-parent chain")
    subjects = [sha for sha in commits if git("diff", "--name-only", "--no-renames", f"{sha}^1", sha, "--", *paths)]
    if subjects and target not in subjects:
        subjects.append(target)
    require(len(subjects) <= 8, "too many unqualified protected targets")
    return subjects


def approved(reviews, reviewers, head, merged, author):
    latest = {}
    for review in reviews:
        user = review["user"]["id"]
        state = review["state"]
        # A later decision on this PR supersedes an earlier approval, including
        # one from before a change of head. Plain comments are not decisions.
        if user in reviewers and user != author and state in {"APPROVED", "CHANGES_REQUESTED", "DISMISSED"}:
            key = (timestamp(review["submitted_at"]), review["id"])
            if user not in latest or key > latest[user][0]:
                latest[user] = (key, state, review["commit_id"])
    return not any(state == "CHANGES_REQUESTED" for _, state, _ in latest.values()) and any(
        state == "APPROVED" and commit == head and key[0] <= merged for key, state, commit in latest.values()
    )


def verify_subject(sha, required, reviewers, fetch=get, git_query=git):
    prs = fetch(f"/commits/{sha}/pulls?per_page=100")
    matches = [
        pr
        for pr in prs
        if pr["merge_commit_sha"] == sha
        and pr["base"]["ref"] == "main"
        and pr["base"]["repo"]["full_name"] == REPOSITORY
    ]
    require(len(matches) == 1, "no unambiguous merged pull request for the target")
    number = matches[0]["number"]
    require(type(number) is int and number > 0, "invalid pull request identity")
    pr = fetch(f"/pulls/{number}")
    require(
        pr["number"] == number
        and pr["merged"] is True
        and pr["merge_commit_sha"] == sha
        and pr["base"]["ref"] == "main"
        and pr["base"]["repo"]["full_name"] == REPOSITORY,
        "pull request is not the recorded main merge",
    )
    head = pr["head"]["sha"]
    require(
        isinstance(head, str) and SHA.fullmatch(head) and pr["head"]["repo"]["full_name"] == REPOSITORY,
        "unqualified pull request head",
    )
    parents = git_query("show", "-s", "--format=%P", sha).split()
    require(len(parents) == 2 and parents[1] == head, "target is not a two-parent merge of the reviewed head")
    require(
        git_query("rev-parse", f"{sha}^{{tree}}") == git_query("rev-parse", f"{head}^{{tree}}"),
        "merged tree differs from the reviewed head",
    )
    merged = timestamp(pr["merged_at"])
    reviews = fetch(f"/pulls/{number}/reviews?per_page=100")
    require(approved(reviews, reviewers, head, merged, pr["user"]["id"]), "no current pre-merge approval of the head")
    checks = fetch(f"/commits/{head}/check-runs?filter=latest&per_page=100")
    runs = checks["check_runs"]
    require(checks["total_count"] == len(runs), "incomplete check run evidence")
    for name, app in required:
        matching = [run for run in runs if run["name"] == name and run["app"]["id"] == app]
        require(
            len(matching) == 1
            and matching[0]["head_sha"] == head
            and matching[0]["status"] == "completed"
            and matching[0]["conclusion"] == "success"
            and timestamp(matching[0]["completed_at"]) <= merged,
            "required check did not succeed for the reviewed head before merge",
        )
    return number


def reviewer_ids():
    policy = Path(__file__).with_name("reviewers")
    info = policy.lstat()
    require(
        stat.S_ISREG(info.st_mode)
        and info.st_uid == info.st_gid == 0
        and stat.S_IMODE(info.st_mode) == 0o600
        and info.st_nlink == 1
        and info.st_size <= 4096,
        "invalid installed reviewer policy",
    )
    rows = policy.read_text(encoding="ascii").splitlines()
    require(rows and all(re.fullmatch(r"[1-9][0-9]{0,15}", row) for row in rows), "invalid reviewer IDs")
    return {int(row) for row in rows}


def main():
    try:
        previous, target, *paths = sys.argv[1:]
        require(SHA.fullmatch(previous) and SHA.fullmatch(target) and paths, "invalid deployment range")
        subjects = protected_subjects(previous, target, paths)
        if not subjects:
            return 0
        branch = get("/branches/main")
        if main_tip(branch) != target:
            return 75
        required = required_checks(branch, get("/rules/branches/main"))
        reviewers = reviewer_ids()
        for subject in subjects:
            number = verify_subject(subject, required, reviewers)
            print(f"scrutator-deploy-proof: {subject} verified with PR #{number}")
        current = get("/branches/main")
        if main_tip(current) != target:
            return 75
        require(required_checks(current, get("/rules/branches/main")) == required, "main check policy changed")
    except Refusal as exc:
        print(f"scrutator-deploy-proof: {exc}", file=sys.stderr)
        return 1
    except (OSError, ValueError, TypeError, AttributeError, KeyError, IndexError, subprocess.SubprocessError):
        print("scrutator-deploy-proof: GitHub or Git evidence unavailable or malformed", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
