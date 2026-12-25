"""The left-out list of the card sync, and the masking of e-mail addresses."""

from __future__ import annotations

import json
from unittest.mock import AsyncMock

import pytest

from tools.muneral_sync.cli import execute, parse_args, read_cursor
from tools.muneral_sync.graph import build_ingest_payload, mask_emails
from tools.muneral_sync.leftout import TaskHead, read_left_out
from tools.muneral_sync.source import ChangeRow

CLOSED = "7d2c0e8a-4b7e-4c01-8d33-0000000000aa"
OPEN = "7d2c0e8a-4b7e-4c01-8d33-0000000000bb"


def _list(tmp_path, **change):
    path = tmp_path / "left-out.json"
    path.write_text(json.dumps({"schema_version": 1, "projects": [CLOSED], "title_words": ["Red Barn"], **change}))
    return path


def _args(tmp_path, *mode):
    return parse_args([*(mode or ("--incremental",)), "--cursor-file", str(tmp_path / "cursor.json")])


def _source(heads, changes=()):
    source = AsyncMock()
    source.list_task_heads.return_value = heads
    source.list_incremental_changes.return_value = list(changes)
    source.list_all_task_ids.return_value = [head.task_id for head in heads]
    source.fetch_task.side_effect = lambda task_id: {
        "task": {"id": task_id, "title": "t", "description": "write to a.b@example.org", "status": "todo"},
        "project": {"id": OPEN, "name": "Open", "slug": "open"},
    }
    return source


def _client():
    client = AsyncMock()
    client.ingest.return_value = {"entities_upserted": 1, "edges_upserted": 0}
    return client


@pytest.mark.parametrize(
    ("title", "named"),
    [("RED-BARN: door", True), ("the redbarn", True), ("red_barn.x", True), ("Red Barns", False), ("barn, red", False)],
)
def test_a_title_word_is_found_as_a_word(tmp_path, title, named):
    left_out = read_left_out(_list(tmp_path))
    assert left_out.matches(TaskHead("t", OPEN, title)) is named
    assert left_out.matches(TaskHead("t", CLOSED, "anything"))
    assert not left_out.matches(TaskHead("t", None, "anything"))


@pytest.mark.parametrize(
    "change", [{"schema_version": 2}, {"projects": []}, {"projects": ["x"]}, {"title_words": ["a"]}, {"title_words": 1}]
)
def test_a_wrong_list_is_refused(tmp_path, change):
    with pytest.raises(ValueError):
        read_left_out(_list(tmp_path, **change))


async def test_a_missing_list_ends_the_run(tmp_path):
    with pytest.raises(FileNotFoundError):
        read_left_out(tmp_path / "none")


async def test_left_out_tasks_are_taken_out_once_and_never_sent(tmp_path):
    left_out, args = read_left_out(_list(tmp_path)), _args(tmp_path)
    args.cursor_file.write_text(json.dumps({"schema_version": 1, "revisions": {"copied": 3, "open": 1}}))
    heads = [
        TaskHead("copied", CLOSED, "x"),
        TaskHead("never", CLOSED, "x"),
        TaskHead("titled", OPEN, "Red Barn door"),
        TaskHead("open", OPEN, "x"),
    ]
    changes = [ChangeRow(task, 5, None, False) for task in ("copied", "never", "titled", "open")]
    client = _client()
    report = await execute(args, source=_source(heads, changes), client=client, left_out=left_out)
    client.tombstone.assert_awaited_once_with("muneral", "muneral://task/copied")
    assert [call.args[0]["source_path"] for call in client.ingest.await_args_list] == ["muneral://task/open"]
    assert (report["left_out"], report["taken_out"], report["tasks"]) == (3, 1, 2)
    assert read_cursor(args.cursor_file) == {"copied": -1, "open": 5}

    client = _client()
    await execute(args, source=_source(heads, changes[:3]), client=client, left_out=left_out)
    client.tombstone.assert_not_awaited()
    client.ingest.assert_not_awaited()


async def test_a_task_that_leaves_the_list_is_copied_again(tmp_path):
    left_out, args = read_left_out(_list(tmp_path)), _args(tmp_path)
    args.cursor_file.write_text(json.dumps({"schema_version": 1, "revisions": {"copied": -1}}))
    client = _client()
    source = _source([TaskHead("copied", OPEN, "x")], [ChangeRow("copied", 3, None, False)])
    await execute(args, source=source, client=client, left_out=left_out)
    client.ingest.assert_awaited_once()
    assert read_cursor(args.cursor_file) == {"copied": 3}


async def test_the_other_modes_do_not_send_a_left_out_task(tmp_path):
    left_out, client = read_left_out(_list(tmp_path)), _client()
    source = _source([TaskHead("copied", CLOSED, "x")])
    with pytest.raises(ValueError, match="left-out"):
        await execute(_args(tmp_path, "--task-id", "copied"), source=source, client=client, left_out=left_out)
    args = _args(tmp_path, "--all", "--operator-go", "FULL-MUNERAL-BACKFILL")
    report = await execute(args, source=source, client=client, left_out=left_out)
    assert report["tasks"] == 0
    client.ingest.assert_not_awaited()


@pytest.mark.parametrize(
    ("text", "masked"),
    [
        ("to a.b+c@mail.example.org, now", "to <e-mail>, now"),
        ("<x_1@example.com>", "<<e-mail>>"),
        ("почта: иван@пример.рф.", "почта: <e-mail>."),
        ("git@github.com:o/r.git", "git@github.com:o/r.git"),
        ("npm @scope/pkg@1.2.3 and user@host", "npm @scope/pkg@1.2.3 and user@host"),
    ],
)
def test_addresses_are_masked(text, masked):
    assert mask_emails(text) == masked


def test_no_address_leaves_in_any_field():
    address = "a.b@example.org"
    payload = build_ingest_payload(
        {
            "task": {"id": "t", "title": address, "description": f"x {address}", "status": "todo"},
            "project": {"id": OPEN, "name": address, "slug": "open"},
            "checklists": [{"id": "c", "text": address, "checked": False}],
            "tags": [],
        }
    )
    assert "@" not in json.dumps(payload) and "<e-mail>" in payload["content"]
