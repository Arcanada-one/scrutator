from __future__ import annotations

import hashlib
import json
import subprocess
import uuid
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest

from tools.muneral_sync.cli import (
    FULL_BACKFILL_GO,
    RunMode,
    _run,
    main,
    parse_args,
    read_cursor,
    write_cursor_atomic,
)
from tools.muneral_sync.cli import execute as run_with_list
from tools.muneral_sync.client import LtmClient, ProtocolError
from tools.muneral_sync.graph import build_ingest_payload, canonical_hash
from tools.muneral_sync.leftout import LeftOut
from tools.muneral_sync.secretscan import (
    VERDICT_CLEAN,
    VERDICT_CRITICAL,
    VERDICT_INFO,
    Finding,
    ScanError,
    ScanResult,
    scan_serialized,
    scan_text,
)
from tools.muneral_sync.source import ChangeRow, MuneralSource

CLOSED_PROJECT = "7d2c0e8a-4b7e-4c01-8d33-0000000000aa"
LEFT_OUT = LeftOut(projects=frozenset({CLOSED_PROJECT}), title_words=None)


async def execute(args, *, source, client):
    """The run with a left-out list that names none of the tasks."""
    source.list_task_heads = AsyncMock(return_value=[])
    return await run_with_list(args, source=source, client=client, left_out=LEFT_OUT)


FIXTURE = Path(__file__).parent / "fixtures/muneral_task_aggregate.json"
INGEST_RESPONSE_FIXTURE = Path(__file__).parent / "fixtures/scrutator_structured_ingest_response.testclient.json"


@pytest.fixture
def aggregate() -> dict:
    return json.loads(FIXTURE.read_text())


def test_canonical_hash_is_sorted_stable_and_excludes_runtime_fields(aggregate):
    reordered = {key: aggregate[key] for key in reversed(aggregate)}
    reordered["task"]["captured_at"] = "2000-01-01T00:00:00Z"
    reordered["task"]["run_id"] = "other-run"
    assert canonical_hash(reordered) == canonical_hash(aggregate)
    assert len(canonical_hash(aggregate)) == 64


def test_graph_contract_has_stable_nodes_properties_and_relation_direction(aggregate):
    payload = build_ingest_payload(aggregate)
    graph = payload["structured_graph"]
    task_id = aggregate["task"]["id"]
    project_id = aggregate["project"]["id"]
    names = {entity["name"]: entity for entity in graph["entities"]}
    assert payload["source_path"] == f"muneral://task/{task_id}"
    assert payload["namespace"] == "muneral"
    assert names[f"MUN:{task_id}"]["entity_type"] == "task"
    assert names[f"MUN:{task_id}"]["description"] == "LTM-0025 Muneral to KB graph-merge pilot"
    assert names[f"MUN-PROJECT:{project_id}"]["entity_type"] == "project"
    assert names[f"MUN-PROJECT:{project_id}"]["description"] == "Long Term Memory"
    assert "MUN-TAG:graph-merge" in names
    assert "MUN-TAG:pilot" in names
    assert "MUN-ACTOR:agent:44444444-4444-4444-8444-444444444444" in names
    assert "MUN-ACTOR:agent:aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa" in names
    edges = {(edge["source"], edge["target"], edge["relation"], edge["weight"]) for edge in graph["edges"]}
    task = f"MUN:{task_id}"
    assert (task, f"MUN:{aggregate['task']['parent_id']}", "subtask-of", 1.0) in edges
    assert (task, f"MUN-PROJECT:{project_id}", "belongs-to-project", 1.0) in edges
    assert (task, "MUN-TAG:graph-merge", "tagged", 1.0) in edges
    assert (task, "MUN-ACTOR:agent:44444444-4444-4444-8444-444444444444", "performed-by", 1.0) in edges
    assert (task, "MUN-ACTOR:agent:aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa", "assigned-implementer", 1.0) in edges
    assert (task, "MUN:55555555-5555-4555-8555-555555555555", "depends-on", 1.0) in edges
    assert ("MUN:66666666-6666-4666-8666-666666666666", task, "blocks", 1.0) in edges
    assert all(edge[3] == 1.0 for edge in edges)


def test_searchable_content_is_deterministic_and_contains_contract_fields(aggregate):
    first = build_ingest_payload(aggregate)["content"]
    second = build_ingest_payload(deepcopy(aggregate))["content"]
    assert first == second
    for expected in (
        "LTM-0025 Muneral to KB graph-merge pilot",
        "11111111-1111-4111-8111-111111111111",
        "in_progress",
        "Long Term Memory",
        "graph-merge, pilot",
        "Project the pilot task into the knowledge graph.",
    ):
        assert expected in first
    assert "captured_at" not in first and "run_id" not in first


def test_tag_normalization_preserves_non_ascii_identity(aggregate):
    aggregate["tags"] = ["  Граф Знаний  "]
    entity_names = {entity["name"] for entity in build_ingest_payload(aggregate)["structured_graph"]["entities"]}
    assert "MUN-TAG:граф-знаний" in entity_names


def test_nullable_checklist_position_is_preserved_and_sorted_last(aggregate):
    aggregate["checklists"][0]["position"] = None
    snapshot = build_ingest_payload(aggregate)["content"]
    assert snapshot.index("Scan payload") < snapshot.index("Prove recall")


def test_shared_entities_are_task_order_independent_and_stubs_do_not_clobber_owned_task(aggregate):
    other = deepcopy(aggregate)
    owner_id = aggregate["task"]["id"]
    other_id = "cccccccc-cccc-4ccc-8ccc-cccccccccccc"
    other["task"]["id"] = other_id
    other["task"]["title"] = "Other task"
    other["task"]["created_by_id"] = aggregate["task"]["created_by_id"]
    other["task"]["parent_id"] = owner_id
    other["dependencies"] = []
    first = build_ingest_payload(aggregate)["structured_graph"]["entities"]
    second = build_ingest_payload(other)["structured_graph"]["entities"]
    shared_names = {
        f"MUN-PROJECT:{aggregate['project']['id']}",
        "MUN-TAG:graph-merge",
        f"MUN-ACTOR:agent:{aggregate['task']['created_by_id']}",
    }
    by_name_first = {entity["name"]: entity for entity in first}
    by_name_second = {entity["name"]: entity for entity in second}
    assert {name: by_name_first[name] for name in shared_names} == {name: by_name_second[name] for name in shared_names}
    owner = by_name_first[f"MUN:{owner_id}"]
    stub = by_name_second[f"MUN:{owner_id}"]
    merged_owner_then_stub = {**owner["properties"], **stub["properties"]}
    merged_stub_then_owner = {**stub["properties"], **owner["properties"]}
    assert "source_ref" not in stub["properties"] and "content_hash" not in stub["properties"]
    assert merged_owner_then_stub["source_ref"] == merged_stub_then_owner["source_ref"] == f"muneral://task/{owner_id}"
    assert merged_owner_then_stub["content_hash"] == merged_stub_then_owner["content_hash"]


class _Transaction:
    def __init__(self):
        self.entered = False

    async def __aenter__(self):
        self.entered = True

    async def __aexit__(self, *_args):
        return False


@pytest.mark.asyncio
async def test_source_reads_plural_live_tables_in_read_only_repeatable_read_order():
    conn = AsyncMock()
    transaction = _Transaction()
    conn.transaction = MagicMock(return_value=transaction)
    conn.fetchrow.return_value = {
        "id": "task-1",
        "project_id": "project-1",
        "title": "Pilot",
        "project_identity": "project-1",
        "project_name": "Long Term Memory",
        "project_slug": "ltm",
    }
    conn.fetch.side_effect = [[], [], [], [], []]
    source = MuneralSource("postgresql://redacted", activity_limit=25, connect=AsyncMock(return_value=conn))
    aggregate = await source.fetch_task("task-1")
    conn.transaction.assert_called_once_with(isolation="repeatable_read", readonly=True)
    sql = "\n".join(call.args[0] for call in [*conn.fetchrow.await_args_list, *conn.fetch.await_args_list])
    for table in (
        "tasks",
        "projects",
        "task_tags",
        "task_dependencies",
        "task_checklists",
        "task_agents",
        "activity_log",
    ):
        assert table in sql
    assert sql.count("ORDER BY") >= 5
    activity_call = next(call for call in conn.fetch.await_args_list if "activity_log" in call.args[0])
    assert activity_call.args[-1] == 25
    assert aggregate["task"]["project_id"] == "project-1"
    assert aggregate["project"] == {"id": "project-1", "name": "Long Term Memory", "slug": "ltm"}
    await source.close()


@pytest.mark.asyncio
async def test_incremental_source_reads_revision_registry_deterministically_and_filters_mismatches():
    conn = AsyncMock()
    transaction = _Transaction()
    conn.transaction = MagicMock(return_value=transaction)
    conn.fetch.return_value = [
        {"task_id": "task-1", "revision": 2, "changed_at": "later", "deleted": False},
        {"task_id": "task-2", "revision": 7, "changed_at": "later", "deleted": True},
    ]
    source = MuneralSource("postgresql://redacted", connect=AsyncMock(return_value=conn))
    changes = await source.list_incremental_changes({"task-1": 2, "task-2": 6})
    assert changes == [ChangeRow(task_id="task-2", revision=7, changed_at="later", deleted=True)]
    sql = conn.fetch.await_args.args[0]
    assert "muneral_kb_task_changes" in sql and "ORDER BY task_id" in sql


def test_scanner_clean_info_critical_and_never_exposes_matched_text():
    assert scan_text('{"title":"pilot"}').verdict == VERDICT_CLEAN
    info = scan_text("service at 100.70.137.104", info_patterns=[r"\b100\.(?:\d{1,3}\.){2}\d{1,3}\b"])
    assert info.verdict == VERDICT_INFO
    critical = scan_text("PGPASSWORD=do-not-return-this")
    assert critical.verdict == VERDICT_CRITICAL
    serialized = json.dumps(critical.as_dict())
    assert "do-not-return-this" not in serialized
    assert set(critical.as_dict()["findings"][0]) == {"rule", "severity", "line", "span_hash"}


def test_scanner_detects_high_entropy_assignment_in_exact_compact_json():
    result = scan_text('{"api_key":"V7cH2rQ9xN4mK8pL5sT1wZ6yB3dF0gJ2"}')
    assert result.verdict == VERDICT_CRITICAL
    assert result.findings[0].rule == "generic-entropy"


def test_additive_gitleaks_scans_exact_body_and_redacts_secret(monkeypatch):
    body = '{"description":"safe"}'
    seen = []

    def fake_run(command, **_kwargs):
        source = Path(command[command.index("--source") + 1])
        seen.append(source.read_text())
        report = json.dumps([{"RuleID": "generic-api-key", "Secret": "never-return-this", "StartLine": 1}])
        # Real gitleaks writes the report to --report-path, not to stdout. A
        # fixture that hands it back on stdout cannot reproduce the 8.30
        # outage (report path unwritable -> exit 1, no report), which is why
        # these tests stayed green while every live scan failed closed.
        Path(command[command.index("--report-path") + 1]).write_text(report, encoding="utf-8")
        return SimpleNamespace(stdout="", returncode=1)

    monkeypatch.setattr("tools.muneral_sync.secretscan.shutil.which", lambda _name: "/usr/bin/gitleaks")
    monkeypatch.setattr("tools.muneral_sync.secretscan.subprocess.run", fake_run)
    result = scan_serialized(body)
    assert seen == [body] and result.verdict == VERDICT_CRITICAL
    assert "never-return-this" not in json.dumps(result.as_dict())
    assert result.findings[-1].rule == "gitleaks:generic-api-key"


def test_gitleaks_absent_keeps_python_fallback(monkeypatch):
    monkeypatch.setattr("tools.muneral_sync.secretscan.shutil.which", lambda _name: None)
    assert scan_serialized("PGPASSWORD=still-blocked").verdict == VERDICT_CRITICAL


def _writes_report(content: str, returncode: int):
    """A gitleaks stand-in that delivers its report the way the real one does."""

    def run(command, **_kwargs):
        Path(command[command.index("--report-path") + 1]).write_text(content, encoding="utf-8")
        return SimpleNamespace(stdout="", stderr="", returncode=returncode)

    return run


@pytest.mark.parametrize(
    "runner",
    [
        lambda *_args, **_kwargs: (_ for _ in ()).throw(subprocess.TimeoutExpired("gitleaks", 60)),
        _writes_report("not-json-with-secret-output", 0),
        _writes_report("[]", 2),
        # The 8.30 outage itself: gitleaks cannot write the report, exits 1
        # ("leaks found") and leaves no file behind. Read through the exit code
        # alone that is indistinguishable from a real finding, so it must fail
        # closed — and it must be REPRESENTABLE, which it was not while the
        # fixtures handed the report back on stdout.
        lambda *_args, **_kwargs: SimpleNamespace(stdout="", stderr="", returncode=1),
    ],
    ids=["timeout", "malformed-report", "operational-nonzero", "report-never-written"],
)
def test_installed_gitleaks_operational_failures_block_without_output(monkeypatch, runner):
    monkeypatch.setattr("tools.muneral_sync.secretscan.shutil.which", lambda _name: "/usr/bin/gitleaks")
    monkeypatch.setattr("tools.muneral_sync.secretscan.subprocess.run", runner)
    with pytest.raises(ScanError) as raised:
        scan_serialized('{"description":"safe"}')
    assert str(raised.value) == "gitleaks scan failed closed"
    assert "secret" not in str(raised.value).lower()


@pytest.mark.asyncio
async def test_client_scans_exact_serialized_bytes_immediately_before_post(tmp_path):
    credential = tmp_path / "writer"
    credential.write_text("writer-token\n")
    payload = {"namespace": "muneral", "content": "safe", "structured_graph": {"entities": [], "edges": []}}
    response = MagicMock()
    response.raise_for_status.return_value = None
    recorded = json.loads(INGEST_RESPONSE_FIXTURE.read_text())
    assert recorded["fixture_metadata"]["live_deploy_confirmed"] is False
    response.json.return_value = recorded["response"]
    http = AsyncMock()
    http.post.return_value = response
    seen: list[bytes] = []

    def scanner(body: str):
        seen.append(body.encode())
        return SimpleNamespace(verdict=VERDICT_CLEAN, is_critical=False, findings=[])

    client = LtmClient("https://kb.example/v1/ltm/ingest", credential, http=http, scanner=scanner)
    await client.ingest(payload)
    sent = http.post.await_args.kwargs["content"]
    assert seen == [sent]
    assert http.post.await_args.kwargs["headers"]["X-LTM-Writer-Token"] == "writer-token"


@pytest.mark.parametrize(
    "body",
    [
        {"edges_upserted": 0, "idempotent_noop": False},
        {
            "job_id": "job-1",
            "status": "done",
            "entities_upserted": True,
            "edges_upserted": 0,
            "idempotent_noop": False,
        },
        {
            "job_id": "job-1",
            "status": "done",
            "entities_upserted": -1,
            "edges_upserted": 0,
            "idempotent_noop": False,
        },
        {
            "job_id": "job-1",
            "status": "done",
            "entities_upserted": 0,
            "edges_upserted": "1",
            "idempotent_noop": False,
        },
        {
            "job_id": "job-1",
            "status": "done",
            "entities_upserted": 0,
            "edges_upserted": 1,
            "idempotent_noop": 0,
        },
        {
            "job_id": "",
            "status": "done",
            "entities_upserted": 0,
            "edges_upserted": 0,
            "idempotent_noop": False,
        },
        {
            "job_id": "job-1",
            "status": "failed",
            "entities_upserted": 0,
            "edges_upserted": 0,
            "idempotent_noop": False,
        },
        {
            "job_id": "job-1",
            "status": "partial",
            "entities_upserted": 0,
            "edges_upserted": 0,
            "idempotent_noop": False,
        },
        {
            "job_id": "job-1",
            "entities_upserted": 0,
            "edges_upserted": 0,
            "idempotent_noop": False,
        },
    ],
)
@pytest.mark.asyncio
async def test_client_rejects_malformed_ingest_success_without_echoing_body(tmp_path, body):
    credential = tmp_path / "writer"
    credential.write_text("writer-token")
    response = MagicMock()
    response.raise_for_status.return_value = None
    response.json.return_value = body
    http = AsyncMock()
    http.post.return_value = response
    with pytest.raises(ProtocolError) as raised:
        await LtmClient("https://kb.example/v1/ltm/ingest", credential, http=http).ingest({"content": "safe"})
    assert str(raised.value) == "invalid LTM success response"


@pytest.mark.asyncio
async def test_client_fails_closed_on_critical_or_scanner_exception(tmp_path):
    credential = tmp_path / "writer"
    credential.write_text("secret")
    http = AsyncMock()

    def critical(_body):
        return SimpleNamespace(verdict=VERDICT_CRITICAL, is_critical=True, findings=[])

    with pytest.raises(ScanError):
        await LtmClient("https://kb.example", credential, http=http, scanner=critical).ingest({"content": "x"})
    with pytest.raises(ScanError):
        await LtmClient(
            "https://kb.example", credential, http=http, scanner=lambda _body: (_ for _ in ()).throw(RuntimeError())
        ).ingest({"content": "x"})
    http.post.assert_not_awaited()


@pytest.mark.asyncio
async def test_client_tombstone_uses_writer_credential_and_source_path(tmp_path):
    credential = tmp_path / "writer"
    credential.write_text("writer-token")
    response = MagicMock()
    response.raise_for_status.return_value = None
    response.json.return_value = {
        "chunks_deleted": 3,
        "entity_sources_deleted": 2,
        "edge_sources_deleted": 1,
        "edges_deleted": 1,
        "entities_deleted": 0,
        "idempotent_noop": False,
    }
    http = AsyncMock()
    http.request.return_value = response
    scanned = []

    def scanner(body):
        scanned.append(body)
        return SimpleNamespace(verdict=VERDICT_CLEAN, is_critical=False, findings=[])

    client = LtmClient("https://kb.example/v1/ltm/ingest", credential, http=http, scanner=scanner)
    result = await client.tombstone("muneral", "muneral://task/task-2")
    assert result == response.json.return_value
    request = http.request.await_args
    assert request.args[:2] == ("DELETE", "https://kb.example/v1/ltm/source")
    assert json.loads(request.kwargs["content"]) == {
        "namespace": "muneral",
        "source_path": "muneral://task/task-2",
    }
    assert scanned == [request.kwargs["content"].decode()]
    assert request.kwargs["headers"]["X-LTM-Writer-Token"] == "writer-token"


@pytest.mark.parametrize(
    "body",
    [
        {"chunks_deleted": 0, "idempotent_noop": True},
        {
            "chunks_deleted": False,
            "entity_sources_deleted": 0,
            "edge_sources_deleted": 0,
            "edges_deleted": 0,
            "entities_deleted": 0,
            "idempotent_noop": True,
        },
        {
            "chunks_deleted": 0,
            "entity_sources_deleted": -1,
            "edge_sources_deleted": 0,
            "edges_deleted": 0,
            "entities_deleted": 0,
            "idempotent_noop": True,
        },
    ],
)
@pytest.mark.asyncio
async def test_client_rejects_malformed_tombstone_success(tmp_path, body):
    credential = tmp_path / "writer"
    credential.write_text("writer-token")
    response = MagicMock()
    response.raise_for_status.return_value = None
    response.json.return_value = body
    http = AsyncMock()
    http.request.return_value = response
    with pytest.raises(ProtocolError, match="^invalid LTM success response$"):
        await LtmClient("https://kb.example/v1/ltm/ingest", credential, http=http).tombstone(
            "muneral", "muneral://task/task-2"
        )


def test_cli_modes_and_full_backfill_gate():
    assert parse_args(["--task-id", "11111111-1111-4111-8111-111111111111"]).mode is RunMode.TASK
    assert parse_args(["--incremental"]).mode is RunMode.INCREMENTAL
    assert parse_args(["--all", "--dry-run"]).mode is RunMode.ALL
    with pytest.raises(SystemExit):
        parse_args(["--all"])
    assert parse_args(["--all", "--operator-go", FULL_BACKFILL_GO]).mode is RunMode.ALL
    with pytest.raises(SystemExit):
        parse_args(["--timer", "--task-id", "11111111-1111-4111-8111-111111111111"])


@pytest.mark.asyncio
async def test_dry_run_never_posts_and_reports_counts_hashes_only(aggregate, tmp_path):
    args = parse_args(["--all", "--dry-run", "--dsn-credential", str(tmp_path / "dsn")])
    source = AsyncMock()
    other = deepcopy(aggregate)
    other["task"]["id"] = "cccccccc-cccc-4ccc-8ccc-cccccccccccc"
    source.list_all_task_ids.return_value = [aggregate["task"]["id"], other["task"]["id"]]
    source.fetch_task.side_effect = [aggregate, other]
    client = AsyncMock()
    report = await execute(args, source=source, client=client)
    client.ingest.assert_not_awaited()
    graphs = [build_ingest_payload(item)["structured_graph"] for item in (aggregate, other)]
    expected_entities = len({(e["name"], e["entity_type"]) for graph in graphs for e in graph["entities"]})
    expected_edges = len({(e["source"], e["target"], e["relation"]) for graph in graphs for e in graph["edges"]})
    assert report["tasks"] == 2 and report["projects"] == 1
    assert report["entities"] == expected_entities and report["edges"] == expected_edges
    assert report["hashes"] == [canonical_hash(aggregate), canonical_hash(other)]
    assert "content" not in json.dumps(report)


@pytest.mark.asyncio
async def test_incremental_cursor_keeps_every_finished_task_when_a_later_one_fails(aggregate, tmp_path):
    cursor = tmp_path / "cursor.json"
    args = parse_args(["--incremental", "--cursor-file", str(cursor), "--dsn-credential", str(tmp_path / "dsn")])
    source = AsyncMock()
    changes = [
        ChangeRow(task_id="task-1", revision=2, changed_at="now", deleted=False),
        ChangeRow(task_id="task-2", revision=9, changed_at="now", deleted=False),
    ]
    source.list_incremental_changes.return_value = changes
    source.fetch_task.return_value = aggregate
    client = AsyncMock()
    client.ingest.side_effect = [{"entities_upserted": 2, "edges_upserted": 1}, RuntimeError("network")]
    with pytest.raises(RuntimeError):
        await execute(args, source=source, client=client)
    assert read_cursor(cursor) == {"task-1": 2}
    client.ingest.side_effect = [{"entities_upserted": 2, "edges_upserted": 1}] * 2
    await execute(args, source=source, client=client)
    assert read_cursor(cursor) == {"task-1": 2, "task-2": 9}


@pytest.mark.asyncio
@pytest.mark.parametrize("status", ["failed", "partial"])
async def test_malformed_http_success_does_not_advance_incremental_cursor(aggregate, tmp_path, status):
    cursor = tmp_path / "cursor.json"
    credential = tmp_path / "writer"
    credential.write_text("writer-token")
    args = parse_args(["--incremental", "--cursor-file", str(cursor), "--dsn-credential", str(tmp_path / "dsn")])
    source = AsyncMock()
    source.list_incremental_changes.return_value = [
        ChangeRow(task_id=aggregate["task"]["id"], revision=8, changed_at="now", deleted=False)
    ]
    source.fetch_task.return_value = aggregate
    response = MagicMock()
    response.raise_for_status.return_value = None
    response.json.return_value = {
        "job_id": f"job-{status}",
        "status": status,
        "entities_upserted": 1,
        "edges_upserted": 1,
        "idempotent_noop": False,
    }
    http = AsyncMock()
    http.post.return_value = response
    client = LtmClient("https://kb.example/v1/ltm/ingest", credential, http=http)
    with pytest.raises(ProtocolError):
        await execute(args, source=source, client=client)
    assert not cursor.exists()


@pytest.mark.asyncio
async def test_malformed_tombstone_success_does_not_advance_incremental_cursor(tmp_path):
    cursor = tmp_path / "cursor.json"
    credential = tmp_path / "writer"
    credential.write_text("writer-token")
    args = parse_args(["--incremental", "--cursor-file", str(cursor), "--dsn-credential", str(tmp_path / "dsn")])
    source = AsyncMock()
    source.list_incremental_changes.return_value = [
        ChangeRow(task_id="task-deleted", revision=9, changed_at="now", deleted=True)
    ]
    response = MagicMock()
    response.raise_for_status.return_value = None
    response.json.return_value = {"chunks_deleted": 1, "idempotent_noop": False}
    http = AsyncMock()
    http.request.return_value = response
    client = LtmClient("https://kb.example/v1/ltm/ingest", credential, http=http)
    with pytest.raises(ProtocolError):
        await execute(args, source=source, client=client)
    assert not cursor.exists()


@pytest.mark.asyncio
async def test_incremental_deleted_row_tombstones_without_fetching(aggregate, tmp_path):
    cursor = tmp_path / "cursor.json"
    args = parse_args(["--incremental", "--cursor-file", str(cursor), "--dsn-credential", str(tmp_path / "dsn")])
    source = AsyncMock()
    source.list_incremental_changes.return_value = [
        ChangeRow(task_id="task-deleted", revision=4, changed_at="now", deleted=True)
    ]
    client = AsyncMock()
    client.tombstone.return_value = {"chunks_deleted": 1}
    report = await execute(args, source=source, client=client)
    source.fetch_task.assert_not_awaited()
    client.tombstone.assert_awaited_once_with("muneral", "muneral://task/task-deleted")
    assert report["tombstones"] == 1 and read_cursor(cursor) == {"task-deleted": 4}


@pytest.mark.asyncio
async def test_incremental_dry_run_does_not_advance_cursor(aggregate, tmp_path):
    cursor = tmp_path / "cursor.json"
    args = parse_args(
        [
            "--incremental",
            "--dry-run",
            "--cursor-file",
            str(cursor),
            "--dsn-credential",
            str(tmp_path / "dsn"),
        ]
    )
    source = AsyncMock()
    source.list_incremental_changes.return_value = [
        ChangeRow(task_id=aggregate["task"]["id"], revision=1, changed_at="now", deleted=False)
    ]
    source.fetch_task.return_value = aggregate
    await execute(args, source=source, client=None)
    assert not cursor.exists()


def test_cursor_write_is_atomic_rename(tmp_path):
    target = tmp_path / "state" / "cursor.json"
    with patch("tools.muneral_sync.cli.os.replace") as replace:
        write_cursor_atomic(target, {"task-1": 3})
    replace.assert_called_once()
    assert replace.call_args.args[1] == target


# --- KBSYNC-0: blocked payloads are named (hashed findings only), skipped, and bound the run ---

_FAKE_VAULT_TOKEN = "hvs." + "A" * 24  # matches vault-token-hvs; never a real credential


@pytest.mark.asyncio
async def test_blocked_scan_error_carries_hashed_findings_and_never_cleartext(tmp_path):
    credential = tmp_path / "writer"
    credential.write_text("writer-token")
    http = AsyncMock()
    # The span recurs (title, rendered content, properties): it is reported once, not three times.
    payload = {"content": f"token {_FAKE_VAULT_TOKEN}", "title": _FAKE_VAULT_TOKEN, "namespace": "muneral"}
    client = LtmClient("https://kb.example/v1/ltm/ingest", credential, http=http, scanner=scan_text)
    with pytest.raises(ScanError) as caught:
        await client.ingest(payload)
    error = caught.value
    assert error.blocked is True
    assert error.scan["verdict"] == VERDICT_CRITICAL
    assert [finding["rule"] for finding in error.findings] == ["vault-token-hvs"]
    assert set(error.findings[0]) == {"rule", "severity", "line", "span_hash"}
    assert error.findings[0]["span_hash"] == hashlib.sha256(_FAKE_VAULT_TOKEN.encode()).hexdigest()
    assert "vault-token-hvs" in str(error) and "1 finding" in str(error)
    assert _FAKE_VAULT_TOKEN not in str(error) and _FAKE_VAULT_TOKEN not in json.dumps(error.scan)
    http.post.assert_not_awaited()


def test_scanner_failure_is_not_a_blocked_payload():
    error = ScanError("secret scanner failed closed")
    assert error.blocked is False and error.findings == []


def _blocked_error(rule: str = "pem-private-key") -> ScanError:
    return ScanError(
        "secret scanner blocked outbound payload",
        scan={
            "verdict": VERDICT_CRITICAL,
            "findings": [{"rule": rule, "severity": "CRITICAL", "line": 1, "span_hash": "ab" * 32}],
        },
    )


@pytest.mark.asyncio
async def test_incremental_blocked_task_is_named_skipped_and_never_advances_cursor(aggregate, tmp_path):
    cursor = tmp_path / "cursor.json"
    args = parse_args(["--incremental", "--cursor-file", str(cursor), "--dsn-credential", str(tmp_path / "dsn")])
    source = AsyncMock()
    source.list_incremental_changes.return_value = [
        ChangeRow(task_id="task-1", revision=2, changed_at="now", deleted=False),
        ChangeRow(task_id="task-2", revision=9, changed_at="now", deleted=False),
        ChangeRow(task_id="task-3", revision=4, changed_at="now", deleted=False),
    ]
    source.fetch_task.return_value = aggregate
    client = AsyncMock()
    ok = {"entities_upserted": 2, "edges_upserted": 1}
    client.ingest.side_effect = [ok, _blocked_error(), ok]
    report = await execute(args, source=source, client=client)
    assert report["tasks"] == 3 and report["entities_upserted"] == 4
    assert report["blocked"] == [
        {
            "task_id": "task-2",
            "revision": 9,
            "findings": [{"rule": "pem-private-key", "severity": "CRITICAL", "line": 1, "span_hash": "ab" * 32}],
        }
    ]
    assert len(report["hashes"]) == 2
    assert read_cursor(cursor) == {"task-1": 2, "task-3": 4}
    assert "content" not in json.dumps(report)


@pytest.mark.asyncio
async def test_scanner_operational_failure_still_aborts_the_batch_and_names_the_task(aggregate, tmp_path):
    cursor = tmp_path / "cursor.json"
    args = parse_args(["--incremental", "--cursor-file", str(cursor), "--dsn-credential", str(tmp_path / "dsn")])
    source = AsyncMock()
    source.list_incremental_changes.return_value = [
        ChangeRow(task_id="task-1", revision=2, changed_at="now", deleted=False),
        ChangeRow(task_id="task-2", revision=9, changed_at="now", deleted=False),
    ]
    source.fetch_task.return_value = aggregate
    client = AsyncMock()
    client.ingest.side_effect = [
        {"entities_upserted": 1, "edges_upserted": 1},
        ScanError("secret scanner failed closed"),
    ]
    with pytest.raises(ScanError) as caught:
        await execute(args, source=source, client=client)
    assert caught.value.__notes__ == ["muneral-kb-sync: while syncing Muneral task task-2"]
    assert read_cursor(cursor) == {"task-1": 2}


@pytest.mark.asyncio
async def test_error_path_names_the_task_without_changing_the_exception(aggregate, tmp_path):
    args = parse_args(
        ["--incremental", "--cursor-file", str(tmp_path / "c"), "--dsn-credential", str(tmp_path / "dsn")]
    )
    source = AsyncMock()
    source.list_incremental_changes.return_value = [
        ChangeRow(task_id="task-missing", revision=1, changed_at="now", deleted=False)
    ]
    source.fetch_task.side_effect = LookupError("Muneral task not found: task-missing")
    with pytest.raises(LookupError) as caught:
        await execute(args, source=source, client=AsyncMock())
    assert str(caught.value) == "Muneral task not found: task-missing"
    assert caught.value.__notes__ == ["muneral-kb-sync: while syncing Muneral task task-missing"]


@pytest.mark.asyncio
async def test_max_tasks_bounds_a_run_in_task_order_and_the_next_run_continues(aggregate, tmp_path):
    cursor = tmp_path / "cursor.json"
    argv = [
        "--incremental",
        "--max-tasks",
        "2",
        "--cursor-file",
        str(cursor),
        "--dsn-credential",
        str(tmp_path / "dsn"),
    ]
    args = parse_args(argv)
    changes = [
        ChangeRow(task_id=f"task-{index}", revision=index, changed_at="now", deleted=False) for index in range(1, 6)
    ]
    source = AsyncMock()
    source.fetch_task.return_value = aggregate
    client = AsyncMock()
    client.ingest.return_value = {"entities_upserted": 1, "edges_upserted": 1}

    source.list_incremental_changes.return_value = changes
    report = await execute(args, source=source, client=client)
    assert report["tasks"] == 2 and report["remaining"] == 3
    assert read_cursor(cursor) == {"task-1": 1, "task-2": 2}

    source.list_incremental_changes.return_value = changes[2:]
    report = await execute(args, source=source, client=client)
    assert report["tasks"] == 2 and report["remaining"] == 1
    assert read_cursor(cursor) == {"task-1": 1, "task-2": 2, "task-3": 3, "task-4": 4}

    source.list_incremental_changes.return_value = changes[4:]
    report = await execute(args, source=source, client=client)
    assert report["tasks"] == 1 and "remaining" not in report
    assert client.ingest.await_count == 5


def test_max_tasks_must_be_positive():
    with pytest.raises(SystemExit):
        parse_args(["--incremental", "--max-tasks", "0"])
    assert parse_args(["--incremental"]).max_tasks is None
    assert parse_args(["--incremental", "--timer", "--max-tasks", "200"]).max_tasks == 200


def test_main_does_not_fail_a_run_for_a_refused_task(capsys):
    clean = {**_report_stub(), "blocked": []}
    blocked = {**_report_stub(), "blocked": [{"task_id": "task-2", "revision": 9, "findings": []}]}
    with patch("tools.muneral_sync.cli._run", new=AsyncMock(return_value=clean)):
        assert main(["--incremental"]) == 0
    with patch("tools.muneral_sync.cli._run", new=AsyncMock(return_value=blocked)):
        assert main(["--incremental"]) == 0
    printed = capsys.readouterr().out.strip().splitlines()
    assert json.loads(printed[-1])["blocked"][0]["task_id"] == "task-2"


def _report_stub() -> dict:
    return {"mode": "incremental", "dry_run": False, "tasks": 0, "hashes": []}


def _three_tasks(aggregate, tmp_path, *extra):
    cursor = tmp_path / "cursor.json"
    args = parse_args(
        ["--incremental", "--cursor-file", str(cursor), "--dsn-credential", str(tmp_path / "dsn"), *extra]
    )
    source = AsyncMock()
    source.list_incremental_changes.return_value = [
        ChangeRow(task_id=f"task-{index}", revision=index, changed_at="now", deleted=False) for index in (1, 2, 3)
    ]
    source.fetch_task.side_effect = lambda task_id: {**aggregate}
    return args, source, cursor


_OK = {"entities_upserted": 1, "edges_upserted": 1}


@pytest.mark.asyncio
async def test_timed_out_task_is_reported_and_tried_again_next_run(aggregate, tmp_path, capsys, monkeypatch):
    args, source, cursor = _three_tasks(aggregate, tmp_path)
    client = AsyncMock()
    client.ingest.side_effect = [_OK, httpx.ReadTimeout("timed out"), _OK]
    pause = AsyncMock()
    monkeypatch.setattr("asyncio.sleep", pause)

    report = await execute(args, source=source, client=client)
    assert report["timed_out"] == ["task-2"] and "remaining" not in report
    pause.assert_awaited_once_with(60)
    assert read_cursor(cursor) == {"task-1": 1, "task-3": 3}
    assert "task-2" in capsys.readouterr().err
    assert json.loads((tmp_path / "cursor.timed_out.json").read_text())["counts"] == {"task-2": 1}

    source.list_incremental_changes.return_value = source.list_incremental_changes.return_value[1:2]
    client.ingest.reset_mock(side_effect=True)
    client.ingest.return_value = _OK
    report = await execute(args, source=source, client=client)
    assert report["retried_last"] == ["task-2"] and report["timed_out"] == []
    assert read_cursor(cursor) == {"task-1": 1, "task-2": 2, "task-3": 3}
    assert json.loads((tmp_path / "cursor.timed_out.json").read_text())["counts"] == {}


@pytest.mark.asyncio
async def test_tasks_that_always_time_out_do_not_hold_back_the_ones_behind_them(aggregate, tmp_path, monkeypatch):
    args, source, cursor = _three_tasks(aggregate, tmp_path)
    source.list_incremental_changes.return_value = [
        ChangeRow(task_id=f"task-{index}", revision=index, changed_at="now", deleted=False) for index in (1, 2, 3, 4)
    ]
    current = []
    source.fetch_task.side_effect = lambda task_id: current.append(task_id) or {**aggregate}

    async def ingest(payload):
        if current[-1] != "task-4":
            raise httpx.ReadTimeout("timed out")
        return _OK

    monkeypatch.setattr("asyncio.sleep", AsyncMock())
    client = AsyncMock()
    client.ingest.side_effect = ingest
    now = [1_000_000.0]
    monkeypatch.setattr("time.time", lambda: now[0])

    first = await execute(args, source=source, client=client)
    assert first["timed_out"] == ["task-1", "task-2", "task-3"] and first["remaining"] == 1
    now[0] += 86_400  # the next night
    second = await execute(args, source=source, client=client)
    assert read_cursor(cursor) == {"task-4": 4}
    assert second["timed_out"] == ["task-1", "task-2", "task-3"]


@pytest.mark.asyncio
async def test_cursor_is_on_disk_before_the_next_task_is_sent(aggregate, tmp_path):
    args, source, cursor = _three_tasks(aggregate, tmp_path)
    seen = []

    async def ingest(payload):
        seen.append(read_cursor(cursor))
        return _OK

    client = AsyncMock()
    client.ingest.side_effect = ingest
    await execute(args, source=source, client=client)
    assert seen == [{}, {"task-1": 1}, {"task-1": 1, "task-2": 2}]


@pytest.mark.asyncio
async def test_no_task_is_started_after_the_run_budget(aggregate, tmp_path, monkeypatch):
    args, source, cursor = _three_tasks(aggregate, tmp_path)
    clock = [0.0]
    monkeypatch.setattr("time.monotonic", lambda: clock[0])

    async def ingest(payload):
        clock[0] += 6001
        return _OK

    client = AsyncMock()
    client.ingest.side_effect = ingest
    report = await execute(args, source=source, client=client)
    assert report["tasks"] == 1 and report["remaining"] == 2
    assert read_cursor(cursor) == {"task-1": 1}


@pytest.mark.asyncio
async def test_client_waits_for_ingest_longer_than_a_loaded_scrutator_needs(tmp_path):
    client = LtmClient("http://127.0.0.1:9/v1/ltm/ingest", tmp_path / "token")
    try:
        assert client._http.timeout.read == 300.0
        assert client._http.timeout.connect == 10.0
    finally:
        await client.close()


def test_main_exits_non_zero_for_the_run_that_timed_out(capsys):
    timed_out = {**_report_stub(), "blocked": [], "timed_out": ["task-2"]}
    with patch("tools.muneral_sync.cli._run", new=AsyncMock(return_value=timed_out)):
        assert main(["--incremental"]) == 1


@pytest.mark.asyncio
async def test_three_timeouts_in_a_row_end_the_run(aggregate, tmp_path, monkeypatch):
    args, source, cursor = _three_tasks(aggregate, tmp_path)
    source.list_incremental_changes.return_value = [
        ChangeRow(task_id=f"task-{index}", revision=index, changed_at="now", deleted=False) for index in (1, 2, 3, 4)
    ]
    monkeypatch.setattr("asyncio.sleep", AsyncMock())
    client = AsyncMock()
    client.ingest.side_effect = httpx.ReadTimeout("timed out")
    report = await execute(args, source=source, client=client)
    assert report["timed_out"] == ["task-1", "task-2", "task-3"] and report["remaining"] == 1
    assert client.ingest.await_count == 3 and read_cursor(cursor) == {}


@pytest.mark.asyncio
async def test_refused_task_is_not_sent_again_until_it_changes(aggregate, tmp_path, capsys, monkeypatch):
    args, source, cursor = _three_tasks(aggregate, tmp_path)
    client = AsyncMock()
    client.ingest.side_effect = [_OK, _blocked_error(), _OK]
    await execute(args, source=source, client=client)
    assert "task-2" in capsys.readouterr().err
    only = [ChangeRow(task_id="task-2", revision=2, changed_at="now", deleted=False)]
    source.list_incremental_changes.return_value = only
    client.ingest.reset_mock(side_effect=True)
    client.ingest.return_value = _OK

    report = await execute(args, source=source, client=client)
    assert client.ingest.await_count == 0 and report["tasks"] == 0
    assert [(b["task_id"], b["held"], b["findings"][0]["rule"]) for b in report["blocked"]] == [
        ("task-2", True, "pem-private-key")
    ]

    monkeypatch.setattr("tools.muneral_sync.cli.scanner_fingerprint", lambda: "new rules")
    report = await execute(args, source=source, client=client)
    assert client.ingest.await_count == 1 and report["blocked"] == []
    assert read_cursor(cursor)["task-2"] == 2


@pytest.mark.asyncio
async def test_refused_task_is_sent_again_after_a_new_revision(aggregate, tmp_path):
    args, source, cursor = _three_tasks(aggregate, tmp_path)
    client = AsyncMock()
    client.ingest.side_effect = [_OK, _blocked_error(), _OK]
    await execute(args, source=source, client=client)
    source.list_incremental_changes.return_value = [
        ChangeRow(task_id="task-2", revision=7, changed_at="now", deleted=False)
    ]
    client.ingest.reset_mock(side_effect=True)
    client.ingest.return_value = _OK
    report = await execute(args, source=source, client=client)
    assert client.ingest.await_count == 1 and report["blocked"] == []
    assert json.loads((tmp_path / "cursor.blocked.json").read_text())["tasks"] == {}


_CARD = "0a1b2c3d-4e5f-4a6b-8c7d-9e0f1a2b3c4d"
_NOT_A_CARD = "5f6e7d8c-9b0a-4f1e-a2d3-c4b5a6978877"


class _TasksConnection:
    """Stands for the task table: refuses what asyncpg and the read-only transaction would refuse."""

    def __init__(self, ids: set[str], error: Exception | None = None):
        self.ids, self.error, self.open, self.queries = ids, error, False, 0

    def transaction(self, *, isolation, readonly):
        assert isolation == "repeatable_read" and readonly is True
        connection = self

        class Transaction:
            async def __aenter__(self):
                connection.open = True

            async def __aexit__(self, *_args):
                connection.open = False
                return False

        return Transaction()

    async def fetch(self, sql, *args):
        assert self.open, "read outside the read-only transaction"
        assert sql == "SELECT id FROM tasks WHERE id = ANY($1::uuid[])"
        (wanted,) = args
        assert isinstance(wanted, list)
        parsed = {uuid.UUID(value) for value in wanted}  # ValueError on what is not a UUID
        self.queries += 1
        if self.error:
            raise self.error
        return [{"id": value} for value in parsed if str(value) in self.ids]

    async def close(self):
        return None


def _finding(span: str) -> Finding:
    return Finding("gitleaks:generic-api-key", "CRITICAL", 1, hashlib.sha256(span.encode()).hexdigest())


def _card_client(tmp_path, spans, connection):
    credential = tmp_path / "token"
    credential.write_text("writer")
    http = AsyncMock()
    response = MagicMock()
    response.json.return_value = {
        "job_id": "j",
        "status": "done",
        "entities_upserted": 1,
        "edges_upserted": 0,
        "idempotent_noop": False,
    }
    http.post.return_value = response
    source = MuneralSource("postgresql://redacted", connect=AsyncMock(return_value=connection))
    client = LtmClient(
        "http://127.0.0.1:9/v1/ltm/ingest",
        credential,
        http=http,
        scanner=lambda text: ScanResult([_finding(span) for span in spans], VERDICT_CRITICAL),
        existing_task_ids=source.existing_task_ids,
    )
    return client, http


@pytest.mark.asyncio
@pytest.mark.parametrize("card", [_CARD, _CARD.upper()], ids=["lowercase", "uppercase"])
async def test_the_id_of_an_existing_task_is_no_finding(tmp_path, card):
    connection = _TasksConnection({_CARD})
    client, http = _card_client(tmp_path, [card], connection)
    await client.ingest({"description": f"see\n{card}"})
    assert http.post.await_count == 1 and connection.queries == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "spans",
    [
        [_NOT_A_CARD],
        [f"secret_id: {_CARD}"],
        [f"{_CARD}-more"],
        [_CARD, "something else"],
        [_CARD, _NOT_A_CARD],
    ],
    ids=["not-a-task", "longer-span", "uuid-inside-token", "second-finding", "second-uuid"],
)
async def test_every_other_finding_still_refuses_the_task(tmp_path, spans):
    client, http = _card_client(tmp_path, spans, _TasksConnection({_CARD}))
    with pytest.raises(ScanError) as refused:
        await client.ingest({"description": " ".join(spans)})
    assert refused.value.blocked and http.post.await_count == 0


@pytest.mark.asyncio
async def test_a_failed_task_lookup_sends_nothing(tmp_path):
    client, http = _card_client(tmp_path, [_CARD], _TasksConnection({_CARD}, error=OSError("connection lost")))
    with pytest.raises(OSError):
        await client.ingest({"description": _CARD})
    assert http.post.await_count == 0


@pytest.mark.asyncio
async def test_the_run_gives_the_client_the_task_lookup(tmp_path):
    (tmp_path / "dsn").write_text("postgresql://redacted")
    (tmp_path / "list").write_text(json.dumps({"schema_version": 1, "projects": [CLOSED_PROJECT], "title_words": []}))
    args = parse_args(
        ["--incremental", "--dsn-credential", str(tmp_path / "dsn"), "--left-out-file", str(tmp_path / "list")]
    )
    with (
        patch("tools.muneral_sync.cli.execute", new=AsyncMock(return_value={})),
        patch("tools.muneral_sync.cli.LtmClient") as client_class,
    ):
        client_class.return_value.close = AsyncMock()
        await _run(args)
    lookup = client_class.call_args.kwargs["existing_task_ids"]
    assert lookup.__func__ is MuneralSource.existing_task_ids


def _refusing_client(tmp_path, refused: set[str], status: int) -> tuple[LtmClient, list[str]]:
    """The real client against a server that answers DELETE /v1/ltm/source as Scrutator refuses it."""
    credential = tmp_path / "token"
    credential.write_text("writer")
    asked: list[str] = []

    def answer(request: httpx.Request) -> httpx.Response:
        assert request.method == "DELETE" and request.url.path == "/v1/ltm/source"
        task_id = json.loads(request.content)["source_path"].removeprefix("muneral://task/")
        asked.append(task_id)
        if task_id in refused:
            return httpx.Response(status, json={"detail": "source path outside LTM writer scope"})
        counts = ("chunks_deleted", "entity_sources_deleted", "edge_sources_deleted", "edges_deleted")
        return httpx.Response(200, json={**dict.fromkeys((*counts, "entities_deleted"), 0), "idempotent_noop": False})

    http = httpx.AsyncClient(transport=httpx.MockTransport(answer))
    return LtmClient("http://127.0.0.1:9/v1/ltm/ingest", credential, http=http), asked


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [401, 403, 503])
async def test_a_refused_delete_is_counted_and_the_rest_is_done(tmp_path, capsys, status):
    cursor = tmp_path / "cursor.json"
    args = parse_args(["--incremental", "--cursor-file", str(cursor), "--dsn-credential", str(tmp_path / "dsn")])
    source = AsyncMock()
    source.list_incremental_changes.return_value = [
        ChangeRow(task_id=f"task-{index}", revision=index, changed_at="now", deleted=True) for index in (1, 2, 3)
    ]
    client, asked = _refusing_client(tmp_path, {"task-1", "task-2"}, status)
    report = await execute(args, source=source, client=client)
    assert asked == ["task-1", "task-2", "task-3"]
    assert report["tombstones_refused"] == 2 and report["tombstones"] == 1
    assert read_cursor(cursor) == {"task-3": 3}
    said = capsys.readouterr().err
    assert "2 deleted tasks could not be removed" in said
    assert "task-1" not in json.dumps(report)


def test_main_exits_non_zero_when_a_delete_was_refused(capsys):
    refused = {**_report_stub(), "blocked": [], "timed_out": [], "tombstones_refused": 1}
    with patch("tools.muneral_sync.cli._run", new=AsyncMock(return_value=refused)):
        assert main(["--incremental"]) == 1
