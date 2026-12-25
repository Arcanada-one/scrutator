"""A sender that counted the chunks names the chunker and the count; a difference refuses before any write."""

from __future__ import annotations

from unittest.mock import AsyncMock

import pytest

from scrutator.chunker import model_limit
from scrutator.db.models import BookPackageIngestRequest
from scrutator.search import book_ingest
from scrutator.search.indexer import BatchIndexLimitError


@pytest.fixture
def writes(monkeypatch):
    """Every way ingest_book_package writes, recorded."""
    mocks = {
        "upsert_namespace": AsyncMock(return_value=1),
        "upsert_project": AsyncMock(return_value=1),
        "replace_source_chunks_atomic": AsyncMock(side_effect=lambda chunks, *a: len(chunks)),
        "_embed_single_document": AsyncMock(side_effect=lambda texts: ([[0.0]] * len(texts), [{}] * len(texts))),
    }
    for name, mock in mocks.items():
        monkeypatch.setattr(book_ingest, name, mock)
    monkeypatch.setattr(model_limit, "enabled", lambda: True)
    monkeypatch.setattr(model_limit, "model_tokens", lambda text: 3)
    monkeypatch.setattr(model_limit, "chunker_id", lambda: "model512:stand-in")
    monkeypatch.setattr(book_ingest, "split_to_model_limit", lambda text: text.split("|"))
    return mocks


def _request(**fields) -> BookPackageIngestRequest:
    return BookPackageIngestRequest(
        namespace="arcanada-books-kb",
        package_id="pkg-1",
        manifest={"book_id": "b", "title": "t", "content_sha256": "sha256:0"},
        objects=[{"object_id": "o1", "object_type": "claim", "content": "a|b|c"}],
        **fields,
    )


@pytest.mark.parametrize(
    "fields",
    [{"chunker": "book-count1:another"}, {"expected_chunks": 1}, {"chunker": "SAME", "expected_chunks": 4}],
)
async def test_a_difference_is_refused_before_any_write(writes, fields):
    if fields.get("chunker") == "SAME":
        fields = {**fields, "chunker": model_limit.count_identity()}
    with pytest.raises(BatchIndexLimitError, match="nothing was written"):
        await book_ingest.ingest_book_package(_request(**fields))
    assert not any(mock.await_count for mock in writes.values())


@pytest.mark.parametrize("counted", [True, False])
async def test_the_same_count_or_none_is_accepted(writes, counted):
    fields = {"chunker": model_limit.count_identity(), "expected_chunks": 3} if counted else {}
    response = await book_ingest.ingest_book_package(_request(**fields))
    assert response.chunks_indexed == 3


def test_the_identity_changes_with_the_limit(monkeypatch):
    before = model_limit.count_identity()
    monkeypatch.setattr(model_limit.settings, "embedding_model_max_tokens", 256)
    assert model_limit.count_identity() != before


def test_the_identity_changes_with_the_tokenizer(monkeypatch):
    before = model_limit.count_identity()
    monkeypatch.setattr(model_limit.settings, "model_tokenizer_sha256", "0" * 64)
    assert model_limit.count_identity() != before
