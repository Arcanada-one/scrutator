"""Unit tests for startup backfill of missing chunk section provenance (doc_id / doc_content_hash)."""

from __future__ import annotations

import hashlib
import json

import pytest

from scrutator.chunker.splitters import compute_doc_id
from scrutator.db.connection import _backfill_missing_section_provenance


class _FakeConn:
    def __init__(self, rows: list[dict], *, exact_hash: str | None = None):
        self.rows = rows
        self.exact_hash = exact_hash
        self.updates: list[tuple[str, str]] = []

    async def fetch(self, query: str, *args):
        if "SELECT DISTINCT" in query:
            seen: set[tuple[int, str, str]] = set()
            out = []
            for r in self.rows:
                sec = r["metadata"].get("section")
                if not isinstance(sec, dict) or not sec.get("doc_id") or not sec.get("doc_content_hash"):
                    key = (r["namespace_id"], r["namespace"], r["source_path"])
                    if key not in seen:
                        seen.add(key)
                        out.append({"namespace_id": key[0], "namespace": key[1], "source_path": key[2]})
            return out
        if "FROM chunks" in query:
            ns_id, source_path = args
            return [
                {
                    "id": r["id"],
                    "chunk_index": r["chunk_index"],
                    "content": r["content"],
                    "metadata": json.dumps(r["metadata"]),
                }
                for r in sorted(self.rows, key=lambda x: x["chunk_index"])
                if r["namespace_id"] == ns_id and r["source_path"] == source_path
            ]
        return []

    async def fetchrow(self, query: str, *args):
        if self.exact_hash is not None:
            return {"content_hash": self.exact_hash}
        return None

    async def execute(self, query: str, meta_json: str, chunk_id: str):
        self.updates.append((chunk_id, meta_json))
        for r in self.rows:
            if r["id"] == chunk_id:
                r["metadata"] = json.loads(meta_json)


@pytest.mark.asyncio
async def test_backfill_headingless_markdown_doc_and_idempotency():
    source_path = "Projects/Talomnia/code/talomnia-knowledge/site-content/roadmap/P1.md"
    part0 = "---\nstage_id: P1\n"
    part1 = "revision: 5\n---\n"
    expected_hash = "sha256:" + hashlib.sha256((part0 + part1).encode()).hexdigest()
    expected_doc_id = compute_doc_id("talomnia", source_path)

    conn = _FakeConn(
        [
            {
                "id": "c0",
                "namespace_id": 7,
                "namespace": "talomnia",
                "source_path": source_path,
                "chunk_index": 0,
                "content": part0,
                "metadata": {"section": None, "heading_hierarchy": []},
            },
            {
                "id": "c1",
                "namespace_id": 7,
                "namespace": "talomnia",
                "source_path": source_path,
                "chunk_index": 1,
                "content": part1,
                "metadata": {"section": None, "heading_hierarchy": []},
            },
        ]
    )

    updated = await _backfill_missing_section_provenance(conn)
    assert updated == 2
    for row in conn.rows:
        assert row["metadata"]["section"] == {
            "doc_id": expected_doc_id,
            "doc_content_hash": expected_hash,
        }

    # Second pass is a complete no-op.
    assert await _backfill_missing_section_provenance(conn) == 0


@pytest.mark.asyncio
async def test_backfill_reuses_sibling_stamp_for_null_preamble():
    source_path = "Projects/Talomnia/docs/guide.md"
    expected_doc_id = compute_doc_id("talomnia", source_path)
    sibling_hash = "sha256:" + "a" * 64

    conn = _FakeConn(
        [
            {
                "id": "c0",
                "namespace_id": 7,
                "namespace": "talomnia",
                "source_path": source_path,
                "chunk_index": 0,
                "content": "preamble text",
                "metadata": {"section": None, "heading_hierarchy": []},
            },
            {
                "id": "c1",
                "namespace_id": 7,
                "namespace": "talomnia",
                "source_path": source_path,
                "chunk_index": 1,
                "content": "# Heading\n\nbody",
                "metadata": {
                    "section": {
                        "doc_id": expected_doc_id,
                        "doc_content_hash": sibling_hash,
                        "section_key": "heading",
                    }
                },
            },
        ]
    )

    updated = await _backfill_missing_section_provenance(conn)
    assert updated == 1
    assert conn.rows[0]["metadata"]["section"] == {
        "doc_id": expected_doc_id,
        "doc_content_hash": sibling_hash,
    }
    assert conn.rows[1]["metadata"]["section"]["section_key"] == "heading"
