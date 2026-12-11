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
        if "GROUP BY" in query:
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


def _chunk(cid, idx, content, section, path="Projects/Talomnia/code/x/P1.md"):
    return {
        "id": cid,
        "namespace_id": 7,
        "namespace": "talomnia",
        "source_path": path,
        "chunk_index": idx,
        "content": content,
        "metadata": {"section": section, "heading_hierarchy": []},
    }


@pytest.mark.asyncio
async def test_backfill_lossy_overlap_without_source_witness_leaves_hash_unknown():
    source_path = "Projects/Talomnia/code/x/P1.md"
    # Overlapping chunks: the reassembly differs from any source that produced them.
    conn = _FakeConn([_chunk("c0", 0, "alpha beta gamma", None), _chunk("c1", 1, "gamma delta", None)])
    reconstruction = "sha256:" + hashlib.sha256(b"alpha beta gammagamma delta").hexdigest()

    assert await _backfill_missing_section_provenance(conn) == 2
    for row in conn.rows:
        assert row["metadata"]["section"] == {"doc_id": compute_doc_id("talomnia", source_path)}
        assert "doc_content_hash" not in row["metadata"]["section"]
        assert reconstruction not in json.dumps(row["metadata"])

    # Second pass is a complete no-op (identity-only rows are not rewritten).
    assert await _backfill_missing_section_provenance(conn) == 0
    assert len(conn.updates) == 2


@pytest.mark.asyncio
async def test_backfill_uses_exact_source_witness_when_present():
    exact = "sha256:" + "b" * 64
    conn = _FakeConn([_chunk("c0", 0, "alpha", None), _chunk("c1", 1, "beta", None)], exact_hash=exact)

    assert await _backfill_missing_section_provenance(conn) == 2
    for row in conn.rows:
        assert row["metadata"]["section"]["doc_content_hash"] == exact
    assert await _backfill_missing_section_provenance(conn) == 0


@pytest.mark.asyncio
async def test_backfill_does_not_rewrite_existing_complete_stamps():
    # Rows that already carry doc_id and doc_content_hash are left as they are, including any value the
    # retired reconstruction fallback wrote: such values cannot be told apart from a correct ingest stamp
    # of a losslessly chunked document whose exact-source row is absent, so they are reconciled separately.
    path = "Projects/Talomnia/code/x/P1.md"
    h = "sha256:" + hashlib.sha256(b"alphabeta").hexdigest()
    sec = {"doc_id": compute_doc_id("talomnia", path), "doc_content_hash": h}
    conn = _FakeConn([_chunk("c0", 0, "alpha", dict(sec)), _chunk("c1", 1, "beta", dict(sec))])

    assert await _backfill_missing_section_provenance(conn) == 0
    assert conn.updates == []
    assert [r["metadata"]["section"] for r in conn.rows] == [sec, sec]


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
