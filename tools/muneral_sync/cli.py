"""Command line runner for bounded, deterministic Muneral graph sync."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import shutil
import sys
import tempfile
import time
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any

import httpx

from .client import LtmClient
from .graph import build_ingest_payload
from .leftout import LeftOut, read_left_out
from .secretscan import ScanError
from .source import ChangeRow, MuneralSource

FULL_BACKFILL_GO = "FULL-MUNERAL-BACKFILL"
CURSOR_SCHEMA_VERSION = 1
# No new task is started after this long. 6000 s + one ingest wait (300 s) + one secret scan (60 s) stays
# under the unit's TimeoutStartSec=2h, so systemd does not end a run with a request in flight.
RUN_START_BUDGET_SECONDS = 6000
# After a timeout the run waits, then goes on with the next task; this many in a row end it.
TIMEOUT_PAUSE_SECONDS = 60
MAX_TIMEOUTS_IN_A_ROW = 3
# Cursor value of a task that the left-out list took out of the search. No real revision is negative, so the
# task is copied again as soon as the list no longer names it.
TAKEN_OUT = -1
_SEND_TIMEOUTS = (httpx.ReadTimeout, httpx.WriteTimeout)


class RunMode(StrEnum):
    TASK = "task"
    INCREMENTAL = "incremental"
    ALL = "all"


@dataclass
class Arguments:
    mode: RunMode
    task_id: str | None
    dry_run: bool
    timer: bool
    dsn_credential: Path
    writer_credential: Path
    cursor_file: Path
    endpoint: str
    max_tasks: int | None = None
    left_out_file: Path = Path("/run/credentials/left-out.json")


def parse_args(argv: list[str] | None = None) -> Arguments:
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--task-id")
    modes.add_argument("--incremental", action="store_true")
    modes.add_argument("--all", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--operator-go")
    parser.add_argument("--timer", action="store_true")
    parser.add_argument("--dsn-credential", type=Path, default=Path("/run/credentials/muneral-db-dsn"))
    parser.add_argument("--writer-credential", type=Path, default=Path("/run/credentials/ltm-writer-token"))
    parser.add_argument("--left-out-file", type=Path, default=Path("/run/credentials/left-out.json"))
    parser.add_argument("--cursor-file", type=Path, default=Path("/var/lib/muneral-kb-sync/cursor.json"))
    parser.add_argument("--endpoint", default="https://kb.arcanada.ai/v1/ltm/ingest")
    parser.add_argument(
        "--max-tasks",
        type=int,
        help="bound one run to the first N pending changes (task-id order); the rest wait for the next run",
    )
    parsed = parser.parse_args(argv)
    if parsed.max_tasks is not None and parsed.max_tasks < 1:
        parser.error("--max-tasks must be a positive integer")
    mode = RunMode.TASK if parsed.task_id else RunMode.INCREMENTAL if parsed.incremental else RunMode.ALL
    if mode is RunMode.ALL and not parsed.dry_run and parsed.operator_go != FULL_BACKFILL_GO:
        parser.error(f"live --all requires --operator-go {FULL_BACKFILL_GO}")
    if parsed.operator_go and mode is not RunMode.ALL:
        parser.error("--operator-go is valid only with --all")
    if parsed.timer and mode is not RunMode.INCREMENTAL:
        parser.error("--timer requires --incremental")
    return Arguments(
        mode=mode,
        task_id=parsed.task_id,
        dry_run=parsed.dry_run,
        timer=parsed.timer,
        dsn_credential=parsed.dsn_credential,
        writer_credential=parsed.writer_credential,
        cursor_file=parsed.cursor_file,
        endpoint=parsed.endpoint,
        max_tasks=parsed.max_tasks,
        left_out_file=parsed.left_out_file,
    )


def read_cursor(path: Path) -> dict[str, int]:
    if not path.exists():
        return {}
    value = json.loads(path.read_text())
    if value.get("schema_version") != CURSOR_SCHEMA_VERSION or not isinstance(value.get("revisions"), dict):
        raise ValueError("cursor file has unsupported schema")
    revisions = value["revisions"]
    if any(not isinstance(task_id, str) or not isinstance(revision, int) for task_id, revision in revisions.items()):
        raise ValueError("cursor revisions must map task IDs to integers")
    return revisions


def timed_out_path(cursor_file: Path) -> Path:
    return cursor_file.with_name(f"{cursor_file.stem}.timed_out.json")


def read_timed_out(path: Path) -> dict[str, int]:
    """Task id -> how often it has timed out since it last went through."""
    if not path.exists():
        return {}
    value = json.loads(path.read_text())
    if value.get("schema_version") != CURSOR_SCHEMA_VERSION or not isinstance(value.get("counts"), dict):
        raise ValueError("timed-out file has unsupported schema")
    return value["counts"]


def blocked_path(cursor_file: Path) -> Path:
    return cursor_file.with_name(f"{cursor_file.stem}.blocked.json")


def scanner_fingerprint() -> str:
    """Changes when the rules, the reviewed exceptions or the gitleaks binary change."""
    digest = hashlib.sha256()
    for name in ("secretscan.py", "secret_allowlist.json"):
        digest.update(Path(__file__).with_name(name).read_bytes())
    gitleaks = shutil.which("gitleaks")
    if gitleaks:
        found = os.stat(gitleaks)
        digest.update(f"{gitleaks}:{found.st_size}:{found.st_mtime_ns}".encode())
    return digest.hexdigest()


def read_blocked(path: Path, fingerprint: str) -> dict[str, dict[str, Any]]:
    """Task id -> revision and hashed findings of a refused task; empty when the scanner has changed."""
    if not path.exists():
        return {}
    value = json.loads(path.read_text())
    if value.get("schema_version") != CURSOR_SCHEMA_VERSION or not isinstance(value.get("tasks"), dict):
        raise ValueError("blocked file has unsupported schema")
    return value["tasks"] if value.get("scanner") == fingerprint else {}


def write_blocked_atomic(path: Path, fingerprint: str, tasks: dict[str, dict[str, Any]]) -> None:
    _write_json_atomic(path, {"schema_version": CURSOR_SCHEMA_VERSION, "scanner": fingerprint, "tasks": tasks})


def write_cursor_atomic(path: Path, revisions: dict[str, int]) -> None:
    _write_json_atomic(path, {"schema_version": CURSOR_SCHEMA_VERSION, "revisions": revisions})


def write_timed_out_atomic(path: Path, counts: dict[str, int]) -> None:
    _write_json_atomic(path, {"schema_version": CURSOR_SCHEMA_VERSION, "counts": counts})


def _write_json_atomic(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    body = json.dumps(value, sort_keys=True, separators=(",", ":")) + "\n"
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent, text=True)
    try:
        with os.fdopen(descriptor, "w") as handle:
            handle.write(body)
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(temporary_name, 0o600)
        os.replace(temporary_name, path)
    finally:
        if os.path.exists(temporary_name):
            os.unlink(temporary_name)


async def _work_items(args: Arguments, source: Any) -> tuple[list[ChangeRow], dict[str, int]]:
    if args.mode is RunMode.TASK:
        return [ChangeRow(str(args.task_id), 0, None, False)], {}
    if args.mode is RunMode.ALL:
        task_ids = await source.list_all_task_ids()
        return [ChangeRow(task_id, 0, None, False) for task_id in task_ids], {}
    revisions = read_cursor(args.cursor_file)
    return await source.list_incremental_changes(revisions), revisions


async def _leave_out(
    args: Arguments, source: Any, left_out: LeftOut, changes: list[ChangeRow], revisions: dict[str, int]
) -> tuple[list[ChangeRow], int]:
    """Drop the changes of left-out tasks; a left-out task that was copied earlier becomes a delete."""
    named = {head.task_id for head in await source.list_task_heads() if left_out.matches(head)}
    if args.mode is RunMode.TASK and args.task_id in named:
        raise ValueError("this task is on the left-out list")
    kept = [change for change in changes if change.task_id not in named]
    removals = [
        ChangeRow(task_id, TAKEN_OUT, None, True)
        for task_id in sorted(named)
        if revisions.get(task_id, TAKEN_OUT) != TAKEN_OUT
    ]
    return removals + kept, len(named)


def _empty_report(args: Arguments) -> dict[str, Any]:
    return {
        "mode": args.mode.value,
        "dry_run": args.dry_run,
        "tasks": 0,
        "projects": 0,
        "entities": 0,
        "edges": 0,
        "tombstones": 0,
        "tombstones_refused": 0,
        "left_out": 0,
        "taken_out": 0,
        "hashes": [],
        "entities_upserted": 0,
        "edges_upserted": 0,
        "idempotent_noops": 0,
        "blocked": [],
        "timed_out": [],
        "retried_last": [],
    }


def _log(message: str) -> None:
    print(f"muneral-kb-sync: {message}", file=sys.stderr, flush=True)


def _name_task(exc: BaseException, task_id: str) -> BaseException:
    """Attach the Muneral task being processed to an error without changing its type or message."""
    exc.add_note(f"muneral-kb-sync: while syncing Muneral task {task_id}")
    return exc


async def execute(args: Arguments, *, source: Any, client: Any | None, left_out: LeftOut) -> dict[str, Any]:
    started = time.monotonic()
    changes, revisions = await _work_items(args, source)
    changes, left_out_count = await _leave_out(args, source, left_out, changes, revisions)
    # Cursor, timeouts and refusals are state of the live incremental run only.
    keeps_state = args.mode is RunMode.INCREMENTAL and not args.dry_run
    timeouts: dict[str, int] = {}
    blocked: dict[str, dict[str, Any]] = {}
    fingerprint = scanner_fingerprint() if keeps_state else ""
    timeouts_in_a_row = 0
    next_revisions = dict(revisions)
    entity_keys: set[tuple[str, str]] = set()
    edge_keys: set[tuple[str, str, str]] = set()
    project_ids: set[str] = set()
    report = _empty_report(args)
    report["left_out"] = left_out_count
    if keeps_state:
        timeouts = read_timed_out(timed_out_path(args.cursor_file))
        # A task that has timed out is tried again, behind all the others and the rarest first: three of them
        # in a row end a run, so in task-id order they would keep every task behind them from being copied.
        # A tombstone costs no embedding and keeps its place.
        changes = sorted(changes, key=lambda change: 0 if change.deleted else timeouts.get(change.task_id, 0))
        # A refused task is not sent or scanned again until its revision or the scanner changes.
        known = read_blocked(blocked_path(args.cursor_file), fingerprint)
        for change in changes:
            entry = known.get(change.task_id)
            if entry is not None and not change.deleted and entry["revision"] == change.revision:
                blocked[change.task_id] = entry
        if blocked_path(args.cursor_file).exists() or blocked:
            write_blocked_atomic(blocked_path(args.cursor_file), fingerprint, blocked)
        report["blocked"] = [{"task_id": task, **blocked[task], "held": True} for task in sorted(blocked)]
        changes = [change for change in changes if change.task_id not in blocked]

    def finished(change: ChangeRow) -> None:
        next_revisions[change.task_id] = change.revision
        if keeps_state:
            write_cursor_atomic(args.cursor_file, next_revisions)
            if timeouts.pop(change.task_id, None) is not None:
                write_timed_out_atomic(timed_out_path(args.cursor_file), timeouts)

    if args.max_tasks is not None and len(changes) > args.max_tasks:
        report["remaining"] = len(changes) - args.max_tasks
        changes = changes[: args.max_tasks]
    for position, change in enumerate(changes):
        if keeps_state and time.monotonic() - started >= RUN_START_BUDGET_SECONDS:
            report["remaining"] = report.get("remaining", 0) + len(changes) - position
            break
        report["tasks"] += 1
        if change.task_id in timeouts and not change.deleted:
            report["retried_last"].append(change.task_id)
        try:
            if change.deleted:
                if not args.dry_run:
                    if client is None:
                        raise RuntimeError("live sync requires an LTM client")
                    try:
                        await client.tombstone("muneral", f"muneral://task/{change.task_id}")
                    except httpx.HTTPStatusError as exc:
                        # The task is still found by search: the cursor stays, the next run asks again,
                        # and the run ends as failed after the others are done.
                        report["tombstones_refused"] += 1
                        _log(f"Muneral task {change.task_id}: delete refused with HTTP {exc.response.status_code}")
                        continue
                report["tombstones"] += 1
                report["taken_out"] += int(change.revision == TAKEN_OUT)
                finished(change)
                continue
            aggregate = await source.fetch_task(change.task_id)
            payload = build_ingest_payload(aggregate)
            if not args.dry_run:
                if client is None:
                    raise RuntimeError("live sync requires an LTM client")
                try:
                    result = await client.ingest(payload)
                except ScanError as exc:
                    if not exc.blocked:
                        raise
                    # A blocked payload is recorded and skipped: the cursor never advances past it.
                    report["blocked"].append(
                        {"task_id": change.task_id, "revision": change.revision, "findings": exc.findings}
                    )
                    if keeps_state:
                        blocked[change.task_id] = {"revision": change.revision, "findings": exc.findings}
                        write_blocked_atomic(blocked_path(args.cursor_file), fingerprint, blocked)
                        found = ", ".join(f"{f.get('rule')} {f.get('span_hash')}" for f in exc.findings)
                        _log(f"Muneral task {change.task_id} refused by the secret scanner: {found}")
                    continue
                except _SEND_TIMEOUTS as exc:
                    if not keeps_state:
                        raise
                    timeouts[change.task_id] = timeouts.get(change.task_id, 0) + 1
                    write_timed_out_atomic(timed_out_path(args.cursor_file), timeouts)
                    _log(
                        f"Muneral task {change.task_id}: {type(exc).__name__}, {timeouts[change.task_id]} time(s); "
                        "tried again next run, behind the others"
                    )
                    report["timed_out"].append(change.task_id)
                    timeouts_in_a_row += 1
                    if timeouts_in_a_row >= MAX_TIMEOUTS_IN_A_ROW:
                        _log(f"{timeouts_in_a_row} timeouts in a row; run ends here")
                        report["remaining"] = report.get("remaining", 0) + len(changes) - position - 1
                        break
                    # Scrutator may still be computing the abandoned request.
                    await asyncio.sleep(TIMEOUT_PAUSE_SECONDS)
                    continue
                timeouts_in_a_row = 0
                report["entities_upserted"] += result["entities_upserted"]
                report["edges_upserted"] += result["edges_upserted"]
                report["idempotent_noops"] += int(result.get("idempotent_noop", False))
        except Exception as exc:
            _name_task(exc, change.task_id)
            raise
        graph = payload["structured_graph"]
        entity_keys.update((entity["name"], entity["entity_type"]) for entity in graph["entities"])
        edge_keys.update((edge["source"], edge["target"], edge["relation"]) for edge in graph["edges"])
        if payload.get("project"):
            project_ids.add(str(payload["project"]))
        report["hashes"].append(graph["content_hash"])
        finished(change)
    if report["tombstones_refused"]:
        _log(f"{report['tombstones_refused']} deleted tasks could not be removed from the search index")
    report["projects"] = len(project_ids)
    report["entities"] = len(entity_keys)
    report["edges"] = len(edge_keys)
    if keeps_state:
        write_cursor_atomic(args.cursor_file, next_revisions)
    return report


async def _run(args: Arguments) -> dict[str, Any]:
    dsn = args.dsn_credential.read_text().strip()
    if not dsn:
        raise ValueError("Muneral DSN credential is empty")
    left_out = read_left_out(args.left_out_file)
    source = MuneralSource(dsn)
    client = (
        None
        if args.dry_run
        else LtmClient(args.endpoint, args.writer_credential, existing_task_ids=source.existing_task_ids)
    )
    try:
        return await execute(args, source=source, client=client, left_out=left_out)
    finally:
        await source.close()
        if client is not None:
            await client.close()


def main(argv: list[str] | None = None) -> int:
    report = asyncio.run(_run(parse_args(argv)))
    print(json.dumps(report, sort_keys=True, separators=(",", ":")))
    # A refused task is listed in the report and left to its owner: it does not fail the run.
    # A run in which a task timed out or a delete was refused is reported as failed.
    return 1 if report.get("timed_out") or report.get("tombstones_refused") else 0


if __name__ == "__main__":
    raise SystemExit(main())
