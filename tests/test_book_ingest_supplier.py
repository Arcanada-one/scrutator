"""The supplier statement and the call key are stored with the book; objects cannot set reserved names."""

from __future__ import annotations

from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from scrutator import health
from scrutator.db.models import BookPackageIngestRequest
from scrutator.search import book_ingest

FORGED = {"verified_caller": "x", "ingest_call_key": "x", "supplier_stated_by_sender": "x", "kept": "yes"}


@pytest.fixture
def stored(monkeypatch):
    """Metadata of every chunk that would be written."""
    seen: list[dict] = []

    async def replace(chunks, *args):
        seen.extend(c["metadata"] for c in chunks)
        return len(chunks)

    monkeypatch.setattr(book_ingest, "upsert_namespace", AsyncMock(return_value=1))
    monkeypatch.setattr(book_ingest, "upsert_project", AsyncMock(return_value=1))
    monkeypatch.setattr(book_ingest, "replace_source_chunks_atomic", replace)
    monkeypatch.setattr(
        book_ingest,
        "_embed_single_document",
        AsyncMock(side_effect=lambda texts: ([[0.0]] * len(texts), [{}] * len(texts))),
    )
    return seen


def _body(**fields) -> dict:
    return {
        "namespace": "arcanada-books-kb",
        "package_id": "pkg-1",
        "manifest": {"schema_version": "book-package/2", "book_id": "b", "title": "t", "content_sha256": "sha256:0"},
        "document_slices": [{"source_path": "books/pkg-1/document.md", "content": "# A\n\ntext"}],
        "objects": [{"object_id": "o1", "object_type": "claim", "content": "claim", "metadata": dict(FORGED)}],
        **fields,
    }


async def test_supplier_is_stored_as_the_senders_statement(stored):
    await book_ingest.ingest_book_package(BookPackageIngestRequest(**_body(supplier="Example Supplier")), "inv:0:0")
    assert len(stored) >= 2
    for meta in stored:
        assert meta["supplier_stated_by_sender"] == "Example Supplier"
        assert meta["ingest_call_key"] == "inv:0:0"
        assert "supplier" not in meta and "verified_caller" not in meta


async def test_object_metadata_cannot_carry_reserved_names(stored):
    await book_ingest.ingest_book_package(BookPackageIngestRequest(**_body()))
    assert any(meta.get("kept") == "yes" for meta in stored)
    for meta in stored:
        assert not {"verified_caller", "ingest_call_key", "supplier_stated_by_sender"} & set(meta)


@pytest.mark.parametrize("supplier", ["", "x" * 129, "x\n", "x\u0085y", "x\u0000"])
def test_supplier_is_bounded_and_has_no_control_characters(supplier):
    with pytest.raises(ValidationError):
        BookPackageIngestRequest(**_body(supplier=supplier))


@pytest.mark.parametrize(("header", "expected"), [("inv:0:0", "inv:0:0"), ("x" * 257, None), (None, None)])
def test_the_endpoint_takes_the_call_key_from_the_header_only(stored, monkeypatch, header, expected):
    scope = type("Scope", (), {"namespaces": {"arcanada-books-kb"}})()
    monkeypatch.setitem(health.app.dependency_overrides, health.require_feeder_capability, lambda: scope)
    headers = {"X-Idempotency-Key": header} if header else {}
    body = _body(ingest_call_key="from-the-body", verified_caller="from-the-body")
    response = TestClient(health.app).post("/v1/book-package/ingest", json=body, headers=headers)
    assert response.status_code == 200, response.text
    assert stored and all(meta.get("ingest_call_key") == expected for meta in stored)
    assert all("verified_caller" not in meta for meta in stored)


async def test_front_matter_of_a_text_part_cannot_set_the_reserved_names(stored):
    front_matter = "---\ningest_call_key: forged\nverified_caller: forged\n---\n# A\n\ntext"
    body = _body(objects=[])
    body["document_slices"][0]["content"] = front_matter
    await book_ingest.ingest_book_package(BookPackageIngestRequest(**body))
    assert stored
    for meta in stored:
        assert "ingest_call_key" not in meta and "verified_caller" not in meta


async def test_relation_properties_cannot_carry_reserved_names(stored, monkeypatch):
    edges: list[dict] = []

    async def upsert(**kwargs):
        edges.extend(kwargs["relations"])
        return len(kwargs["relations"])

    monkeypatch.setattr(book_ingest, "upsert_book_relations", upsert)
    relation = {"source_object_id": "o1", "target_object_id": "o1", "relation": "supports", "properties": dict(FORGED)}
    await book_ingest.ingest_book_package(BookPackageIngestRequest(**_body(relations=[relation])))
    assert [edge["properties"] for edge in edges] == [{"kept": "yes"}]
