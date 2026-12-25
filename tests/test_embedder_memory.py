"""Ingest texts that were embedded a short time ago are answered without the embedding service."""

from __future__ import annotations

import asyncio
import json
import logging
from unittest.mock import AsyncMock

import httpx
import pytest

from scrutator.config import settings
from scrutator.db.models import BookPackageIngestRequest
from scrutator.search import book_ingest, embedder
from scrutator.search.embedder import EmbeddingError, embed_dense_sparse, tally_cuts


def _value(text: str) -> float:
    return (sum(text.encode()) + 1) / 7  # not exact in float32


class Service:
    """Stand-in for the embedding service, behind the real client."""

    def __init__(self) -> None:
        self.asked: list[list[str]] = []
        self.fail_on: str | None = None
        self.truncated: dict[str, object] = {}

    async def handle(self, request: httpx.Request) -> httpx.Response:
        texts = json.loads(request.content)["input"]
        self.asked.append(texts)
        if self.fail_on in texts:
            await asyncio.sleep(0.02)  # the other page is answered first
            self.fail_on = None
            return httpx.Response(503)
        data = []
        for index, text in enumerate(texts):
            item = {"index": index, "dense": [_value(text), 0, -0.0] + [1e-17] * 1021, "sparse_weights": {text: 0.1}}
            said = self.truncated.get(text, False)
            if said is not None:
                item["truncated"] = said
            data.append(item)
        return httpx.Response(200, json={"data": data})

    @property
    def texts(self) -> list[str]:
        return [text for page in self.asked for text in page]


@pytest.fixture
async def service(monkeypatch):
    stand_in = Service()
    client = httpx.AsyncClient(transport=httpx.MockTransport(stand_in.handle))
    monkeypatch.setattr(embedder, "get_client", AsyncMock(return_value=client))
    yield stand_in
    await client.aclose()


@pytest.fixture
def clock(monkeypatch):
    now = [1000.0]
    memory = getattr(embedder, "_document_vectors", None)  # absent in the code before the memory
    if memory is not None:
        monkeypatch.setattr(memory, "_clock", lambda: now[0])
    return now


async def test_the_second_call_makes_no_request_and_returns_the_same_values(service, clock):
    first = await embed_dense_sparse(["a", "b"])
    second = await embed_dense_sparse(["a", "b"])
    assert service.asked == [["a", "b"]]
    assert [[v.hex() for v in row] for row in second[0]] == [[float(v).hex() for v in row] for row in first[0]]
    assert second[1] == first[1]


async def test_only_unknown_texts_are_sent_in_their_order(service, clock):
    await embed_dense_sparse(["b", "d"])
    dense, sparse = await embed_dense_sparse(["a", "b", "c", "a", "d"])
    assert service.asked == [["b", "d"], ["a", "c"]]
    assert [row[0] for row in dense] == [_value(t) for t in "abcad"]
    assert [list(row) for row in sparse] == [["a"], ["b"], ["c"], ["a"], ["d"]]
    assert dense[0] is not dense[3] and sparse[0] is not sparse[3]


async def test_after_a_failed_second_page_only_that_page_is_sent_again(service, clock):
    texts = [f"t{number:03}" for number in range(128)]
    service.fail_on = "t064"
    with pytest.raises(EmbeddingError):
        await embed_dense_sparse(texts)
    service.asked.clear()
    dense, _ = await embed_dense_sparse(texts)
    assert service.asked == [texts[64:]]
    assert [row[0] for row in dense] == [_value(t) for t in texts]


async def test_a_text_is_sent_again_after_the_time_limit(service, clock):
    await embed_dense_sparse(["a"])
    clock[0] += settings.dense_sparse_memory_ttl_s - 1
    await embed_dense_sparse(["a"])
    assert service.asked == [["a"]]
    clock[0] += 1
    await embed_dense_sparse(["a"])
    assert service.asked == [["a"], ["a"]]


async def test_the_oldest_text_leaves_first(service, clock, monkeypatch):
    monkeypatch.setattr(settings, "dense_sparse_memory_max_texts", 2, raising=False)
    await embed_dense_sparse(["a", "b"])
    await embed_dense_sparse(["a"])  # reading does not make it younger
    await embed_dense_sparse(["c"])
    service.asked.clear()
    await embed_dense_sparse(["b", "c"])
    assert service.asked == []
    await embed_dense_sparse(["a"])
    assert service.asked == [["a"]] and len(embedder._document_vectors) == 2


@pytest.mark.parametrize("setting", ["dense_sparse_memory_max_texts", "dense_sparse_memory_ttl_s"])
async def test_zero_switches_it_off(service, clock, monkeypatch, setting):
    monkeypatch.setattr(settings, setting, 0, raising=False)
    await embed_dense_sparse(["a", "a"])
    await embed_dense_sparse(["a"])
    assert service.asked == [["a", "a"], ["a"]]
    memory = getattr(embedder, "_document_vectors", None)
    assert memory is None or len(memory) == 0


async def test_another_model_or_address_does_not_share_vectors(service, clock, monkeypatch):
    await embed_dense_sparse(["a"])
    monkeypatch.setattr(settings, "embedding_model_id", "another-model")
    await embed_dense_sparse(["a"])
    monkeypatch.setattr(settings, "embedding_api_url", "http://another.invalid")
    await embed_dense_sparse(["a"])
    assert len(service.asked) == 3


async def test_a_changed_result_does_not_change_the_memory(service, clock):
    for _ in range(2):  # the embedded result, then the remembered one
        dense, sparse = await embed_dense_sparse(["a"])
        dense[0][0] = 9.0
        sparse[0]["x"] = 9.0
    dense, sparse = await embed_dense_sparse(["a"])
    assert dense[0][0] == _value("a") and sparse[0] == {"a": 0.1} and service.asked == [["a"]]


@pytest.mark.parametrize(
    ("truncated", "expected"),
    [({"b": True}, (1, 0)), ({"b": None}, (0, 1)), ({"a": True, "b": None}, (1, 1)), ({}, (0, 0))],
)
async def test_the_cut_tally_says_the_same_from_memory(service, clock, truncated, expected):
    service.truncated = truncated
    seen = []
    for _ in range(2):
        with tally_cuts() as tally:
            await embed_dense_sparse(["a", "b"])
        seen.append((tally.cut, tally.unknown))
    assert seen == [expected, expected] and len(service.asked) == 1


async def test_the_log_has_counts_only(service, clock, caplog):
    await embed_dense_sparse(["secretive"])
    with caplog.at_level(logging.INFO, logger=embedder.__name__):
        await embed_dense_sparse(["secretive", "other"])
    assert "2 texts asked, 1 from memory, 1 embedded" in caplog.text and "secretive" not in caplog.text


async def test_a_search_query_is_always_sent(service, clock):
    await embed_dense_sparse(["q"])
    await embedder.embed_query_dense_sparse("q")
    await embedder.embed_query_dense_sparse("q")
    assert service.asked == [["q"], ["q"], ["q"]]


async def test_a_whole_book_ingest_sent_again_has_the_same_answer(service, clock, monkeypatch):
    monkeypatch.setattr(settings, "embedding_dense_sparse_enabled", True)
    monkeypatch.setattr(book_ingest, "upsert_namespace", AsyncMock(return_value=1))
    written = AsyncMock(side_effect=lambda chunks, *args: len(chunks))
    monkeypatch.setattr(book_ingest, "replace_source_chunks_atomic", written)
    request = BookPackageIngestRequest(
        namespace="arcanada-books-kb",
        package_id="pkg-1",
        manifest={"book_id": "b", "title": "t", "content_sha256": "sha256:0"},
        document_slices=[{"source_path": "books/pkg-1/document.md", "content": "# A\n\ntext\n\n# B\n\nmore"}],
        objects=[{"object_id": "o1", "object_type": "claim", "content": "claim"}],
    )
    first = await book_ingest.ingest_book_package(request, "inv:0:0")
    requests = len(service.asked)
    first_vectors = [call.args[1:3] for call in written.await_args_list]
    written.reset_mock()
    second = await book_ingest.ingest_book_package(request, "inv:0:0")
    assert len(service.asked) == requests
    assert second.model_dump(exclude={"ingest_ms"}) == first.model_dump(exclude={"ingest_ms"})
    assert [call.args[1:3] for call in written.await_args_list] == first_vectors
