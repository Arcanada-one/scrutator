"""The post-deploy canary is wired into deploy.yml, and its verdict logic is executed, not read.

A workflow step is code nobody runs locally, which is how a gate quietly stops gating. So the
Python embedded in the "fail the deploy on a failed canary entity" step is EXTRACTED FROM THE
WORKFLOW FILE and run here against three results: one with a failed row, one all green, one
not_measured. If someone weakens that step, these go red.
"""

from __future__ import annotations

import base64
import importlib.util
import json
import re
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.error import HTTPError

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
WORKFLOW = ROOT / ".github" / "workflows" / "deploy.yml"
PLAN = ROOT / "deploy" / "canary" / "scrutator-production.plan.json"
MINT = ROOT / "deploy" / "canary" / "mint_reader_token.py"


def _deploy_steps():
    document = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
    return document["jobs"]["deploy"]["steps"]


def _check_script() -> str:
    step = next(s for s in _deploy_steps() if "PYCHECK" in (s.get("run") or ""))
    return re.search(r"<<'PYCHECK'\n(.*?)\nPYCHECK", step["run"], re.S).group(1)


def _run_check(rows, tmp_path, plans=2) -> subprocess.CompletedProcess:
    """Run the workflow's own verdict script over a directory of results, as the step does."""
    results = tmp_path / "canary"
    results.mkdir()
    for index in range(plans):
        (results / f"plan{index}-post.json").write_text(
            json.dumps({"entity_verdicts": rows if index == 0 else []}), encoding="utf-8"
        )
    script = tmp_path / "check.py"
    script.write_text(_check_script(), encoding="utf-8")
    return subprocess.run([sys.executable, str(script), str(results)], capture_output=True, text=True)


def test_the_deploy_job_runs_the_committed_plan_after_the_deploy():
    steps = _deploy_steps()
    names = [s.get("name") for s in steps]
    canary = next(s for s in steps if s.get("id") == "canary")
    assert names.index("Deploy") < names.index(canary["name"]), "the canary must observe the deployed version"
    run = canary["run"]
    assert "tools/canary_probe.py" in run
    assert "scrutator-production" in run and "scrutator-route-presence" in run
    assert "--phase post" in run
    # The step owns the secret, while its child receives the token over stdin.
    assert "SCRUTATOR_CANARY_TOKEN" in json.dumps(canary.get("env", {}))
    assert "--token-stdin" in run and '<"$token_input"' in run


def test_the_plan_the_workflow_names_exists_and_carries_the_a2_308_probe():
    plan = json.loads(PLAN.read_text(encoding="utf-8"))
    assert plan["schema"] == "CanaryPlan/v1"
    negative = next(p for p in plan["probes"] if p["path"] == "/v1/edges" and p["method"] == "POST")
    # 401 and 403 are BOTH the A2-308 fix — which one answers depends on the grace-window flag,
    # measured on the real application in A2-311 §4. A 2xx is the hole, and no 2xx is accepted.
    assert negative["expect"]["status_in"] == [401, 403]
    assert not any(200 <= code < 300 for code in negative["expect"]["status_in"])
    assert negative["body"] == []
    assert negative.get("auth") == "none"
    assert negative["mutating"] is True and plan["owner"], "rule C4: a non-safe method needs an owner"
    assert "route:POST /v1/edges" in negative["entities"]
    reads = [p for p in plan["probes"] if p.get("method", "GET").upper() == "GET"]
    assert reads, "the plan must exercise a read route as well as the refusal"


def test_a_failed_entity_fails_the_deploy_step(tmp_path):
    done = _run_check(
        [{"entity": "route:POST /v1/edges", "verdict": "failed", "reason": "status 200 not in [403]"}], tmp_path
    )
    assert done.returncode == 1, done.stdout
    assert "::error" in done.stdout


def test_all_green_passes(tmp_path):
    done = _run_check([{"entity": "route:GET /health", "verdict": "verified", "reason": "status 200"}], tmp_path)
    assert done.returncode == 0, done.stdout + done.stderr


def test_a_missing_plan_result_fails_the_step(tmp_path):
    """Rule C5: a canary that did not run is not a pass. One result where two were planned is red."""
    done = _run_check([{"entity": "route:GET /health", "verdict": "verified", "reason": "ok"}], tmp_path, plans=1)
    assert done.returncode == 1, done.stdout
    assert "expected one per plan" in done.stdout


def test_not_measured_is_reported_but_does_not_fail_the_deploy(tmp_path):
    """Rule C3: absence of measurement is not a regression — and it is never silent either."""
    done = _run_check(
        [{"entity": "route:GET /v1/namespaces", "verdict": "not_measured", "reason": "no credential"}], tmp_path
    )
    assert done.returncode == 0, done.stdout + done.stderr
    assert "::warning" in done.stdout and "not_measured" in done.stdout


# A2-329. A red canary fails the run AFTER the target is live; from outside the run that red looked
# the same as a deploy that never happened. The outcome step says which red it is. Its shell is
# extracted from the workflow and run here, so a rewording that loses the distinction goes red.
def _outcome_step():
    return next(s for s in _deploy_steps() if s.get("name") == "Deploy outcome (deployed vs canary)")


def _run_outcome(tmp_path, deployed, canary, preflight="pass"):
    summary = tmp_path / "summary.md"
    env = {
        "PATH": "/usr/bin:/bin",
        "GITHUB_SHA": "a" * 40,
        "GITHUB_STEP_SUMMARY": str(summary),
        "PREFLIGHT": preflight,
        "DEPLOYED": deployed,
        "CANARY": canary,
    }
    done = subprocess.run(["bash", "-c", _outcome_step()["run"]], env=env, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    return done.stdout, summary.read_text()


def test_the_outcome_step_always_runs_and_reads_the_real_step_ids():
    step, ids = _outcome_step(), {s.get("id") for s in _deploy_steps()}
    assert step["if"] == "always()"
    for ref in ("steps.deploy.outcome", "steps.canary_verdict.outputs.verdict", "steps.preflight.outputs.status"):
        assert ref in json.dumps(step["env"])
        assert ref.split(".")[1] in ids, f"{ref} names a step id that does not exist"


@pytest.mark.parametrize(
    ("deployed", "canary", "annotation"),
    [
        ("success", "failed", "::error title=deploy: DEPLOYED, canary RED::"),
        ("success", "passed", "::notice title=deploy: DEPLOYED, canary green::"),
        ("success", "not_measured", "::warning title=deploy: DEPLOYED, canary partly not_measured::"),
        ("success", "", "::error title=deploy: DEPLOYED, canary produced no verdict::"),
        ("failure", "", "::error title=transaction failed; resident target not inferred::"),
        ("cancelled", "", "::error title=deploy: INTERRUPTED"),
        ("skipped", "", "::error title=deploy: NOT DEPLOYED (transaction did not run; preflight=fail)"),
    ],
)
def test_deployed_and_canary_red_is_distinguishable_from_not_deployed(tmp_path, deployed, canary, annotation):
    out, summary = _run_outcome(tmp_path, deployed, canary, preflight="fail" if deployed == "skipped" else "pass")
    assert out.startswith(annotation), out
    assert f"transaction={deployed}" in out and "a" * 40 in summary


def test_the_verdict_script_hands_its_verdict_to_the_outcome_step(tmp_path, monkeypatch):
    """The value the outcome step reads is what the REAL verdict script writes, not a fixture of it."""
    for rows, expected in (
        ([{"entity": "route:POST /v1/edges", "verdict": "failed", "reason": "200"}], "failed"),
        ([{"entity": "route:GET /health", "verdict": "verified", "reason": "200"}], "passed"),
        ([{"entity": "route:GET /x", "verdict": "not_measured", "reason": "no token"}], "not_measured"),
    ):
        case = tmp_path / expected
        case.mkdir()
        output = case / "github_output"
        output.write_text("")
        monkeypatch.setenv("GITHUB_OUTPUT", str(output))
        _run_check(rows, case)
        assert output.read_text() == f"verdict={expected}\n"


def test_the_canary_mints_a_short_lived_reader_token_without_leaking_it():
    # Rule C3's credential: no dedicated canary secret exists, so the step mints a short-lived
    # kb-observer reader token (the benchmark workflow's existing pattern) — and must never log it.
    canary = next(s for s in _deploy_steps() if s.get("id") == "canary")
    env, run = canary.get("env", {}), canary["run"]
    assert env.get("KB_OBSERVER_CLIENT_SECRET") == "${{ secrets.KB_OBSERVER_CLIENT_SECRET }}"
    source = MINT.read_text(encoding="utf-8")
    assert '"grant_type": "client_credentials"' in source
    assert '"scope": "kb:ltm.read"' in source and '"resource": "urn:arcanada:scrutator:ltm"' in source
    assert "https://auth.arcanada.ai/oidc/token" in source
    assert '[[ -n "$canary_token" ]]' in run
    assert "umask 077" in run and "(set -C; printf" in run
    assert """trap 'rm -f "$token_file"; rmdir "$token_dir"' EXIT""" in run
    assert run.splitlines()[0] == "set +x"


def test_deploy_run_sections_do_not_render_credential_expressions():
    document = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
    for job in document["jobs"].values():
        for step in job.get("steps", []):
            assert "${{" not in step.get("run", ""), step["name"]


@pytest.mark.parametrize("explicit", [True, False])
@pytest.mark.parametrize("allexport", [False, True])
def test_post_deploy_children_receive_credentials_only_on_stdin(tmp_path, explicit, allexport):
    step = next(s for s in _deploy_steps() if s.get("id") == "canary")
    for name in ("mkdir", "mktemp", "python3"):
        fake = tmp_path / name
        fake.write_text("""#!/bin/bash
set -euo pipefail
[[ ! -v SCRUTATOR_CANARY_TOKEN && ! -v KB_OBSERVER_CLIENT_SECRET ]]
if [[ -v canary_token || -v reader_client_secret ]]; then
  printf 'copied credential reached child %s\n' "${0##*/}" >&2
  exit 1
fi
[[ "$*" != *inert-* ]]
case "${0##*/}" in
  mkdir|mktemp) exec "/usr/bin/${0##*/}" "$@" ;;
esac
token=$(cat)
if [[ "$*" == *mint_reader_token.py* ]]; then
  [[ "$token" == inert-client ]]
  printf 'mint-ok\n' >&2
  printf inert-token
  exit 0
fi
[[ "$*" == *--token-stdin* ]]
[[ "$token" == inert-token ]]
printf 'probe-ok\n'
""")
        fake.chmod(0o755)
    result = subprocess.run(
        ["/bin/bash", "-ex", *(["-a"] if allexport else []), "-c", step["run"]],
        env={
            "PATH": f"{tmp_path}:/usr/bin:/bin",
            "RUNNER_TEMP": str(tmp_path),
            "SCRUTATOR_CANARY_TOKEN": "inert-token" if explicit else "",
            "KB_OBSERVER_CLIENT_SECRET": "inert-client",
            "canary_token": "overwritten-exported-value",
            "reader_client_secret": "overwritten-exported-value",
        },
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout == "probe-ok\nprobe-ok\n"
    assert ("mint-ok" in result.stderr) is not explicit
    assert "inert-" not in result.stderr
    assert list(tmp_path.glob("scrutator-reader.*")) == []


@pytest.mark.parametrize("client", ["mint", "probe"])
def test_credential_clients_refuse_cross_origin_302(monkeypatch, client):
    starts, destinations = [], []

    class Destination(BaseHTTPRequestHandler):
        def do_GET(self):
            destinations.append(self.headers.get("Authorization"))
            self.send_response(200)
            self.end_headers()

        def log_message(self, *_args):
            pass

    with HTTPServer(("127.0.0.1", 0), Destination) as destination:

        class Redirect(BaseHTTPRequestHandler):
            def do_GET(self):
                starts.append(self.headers.get("Authorization"))
                self.send_response(302)
                self.send_header("Location", f"http://127.0.0.1:{destination.server_port}/target")
                self.end_headers()

            do_POST = do_GET

            def log_message(self, *_args):
                pass

        with HTTPServer(("127.0.0.1", 0), Redirect) as source:
            threads = [threading.Thread(target=server.serve_forever) for server in (source, destination)]
            for thread in threads:
                thread.start()
            try:
                url = f"http://127.0.0.1:{source.server_port}"
                path = MINT if client == "mint" else ROOT / "tools" / "canary_probe.py"
                module_spec = importlib.util.spec_from_file_location(path.stem, path)
                module = importlib.util.module_from_spec(module_spec)
                module_spec.loader.exec_module(module)
                if client == "mint":
                    monkeypatch.setattr(module, "TOKEN_URL", url)
                    with pytest.raises(HTTPError) as caught:
                        module.mint("inert-client")
                    assert caught.value.code == 302
                    assert starts == ["Basic " + base64.b64encode(b"kb-observer:inert-client").decode()]
                else:
                    probe = {
                        "id": "credentialed",
                        "path": "/",
                        "auth": "bearer",
                        "expect": {"status_in": [200], "json_has": ["id"]},
                    }
                    result = module.probe(url, probe, "inert-token", 2)
                    assert result["status"] == 302 and result["outcome"] == "failed"
                    assert starts == ["Bearer inert-token"]
                assert destinations == []
            finally:
                for server, thread in zip((source, destination), threads, strict=True):
                    server.shutdown()
                    thread.join()
