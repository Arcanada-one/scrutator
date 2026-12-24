"""A search asks the embedding service once, with one call for both vectors."""

from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest

from scrutator.config import settings
from scrutator.metrics import metrics
from scrutator.search import embedder, searcher


def _response(data, status=200):
    response = MagicMock(status_code=status)
    response.json.return_value = {"data": data}
    return response


def _service(calls, failure=None, broken_pair_route=False):
    async def post(url, *, json, **_kwargs):
        route = url.split("/v1/")[1]
        calls.append(route)
        if failure is not None:
            raise failure
        if route == "embeddings/dense-sparse":
            if broken_pair_route:
                return _response([], status=404)
            return _response([{"index": 0, "dense": [0.5] * 1024, "sparse_weights": {"7": 2.0}}])
        if route == "embeddings/sparse":
            return _response([{"index": 0, "sparse_weights": {"7": 2.0}}])
        return _response([{"index": 0, "embedding": [0.5] * 1024}])

    client = AsyncMock()
    client.post.side_effect = post
    return client


async def _search(client, query):
    database = AsyncMock(return_value=[])
    with (
        patch.object(embedder, "get_client", return_value=client),
        patch.object(searcher, "hybrid_search", database),
    ):
        await searcher.search(query=query, namespace_id=1)
    return database.await_args.kwargs


@pytest.fixture(autouse=True)
def pair_route(monkeypatch):
    monkeypatch.setattr(settings, "embedding_dense_sparse_enabled", True)
    monkeypatch.setattr(settings, "embedding_max_retries", 3)


@pytest.mark.asyncio
async def test_a_search_makes_one_embedding_call_for_both_vectors():
    calls = []
    kwargs = await _search(_service(calls), "one call for both vectors")
    assert calls == ["embeddings/dense-sparse"]
    assert kwargs["query_embedding"] == [0.5] * 1024
    assert kwargs["query_sparse"] == {"7": 2.0}


@pytest.mark.asyncio
async def test_without_the_pair_route_each_vector_is_asked_for_as_before():
    calls = []
    kwargs = await _search(_service(calls, broken_pair_route=True), "fallback to two calls")
    assert calls[-2:] == ["embeddings", "embeddings/sparse"]
    assert kwargs["query_sparse"] == {"7": 2.0}


def _pair_route_fails(calls, failure):
    client = _service(calls)
    answer = client.post.side_effect

    async def post(url, **kwargs):
        if url.endswith("/dense-sparse"):
            calls.append("embeddings/dense-sparse")
            raise failure
        return await answer(url, **kwargs)

    client.post.side_effect = post
    return client


@pytest.mark.asyncio
async def test_the_fallback_after_an_unusable_answer_is_said_and_counted(caplog):
    before = metrics._query_pair_fallbacks
    await _search(_service([], broken_pair_route=True), "said and counted")
    assert metrics._query_pair_fallbacks == before + 1
    said = [r.getMessage() for r in caplog.records if "query dense-sparse fallback" in r.getMessage()]
    assert len(said) == 1 and "404" in said[0]


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", [httpx.ConnectError("refused"), httpx.RemoteProtocolError("dropped")])
async def test_a_transport_error_on_the_pair_route_keeps_the_dense_search(failure, monkeypatch, caplog):
    monkeypatch.setattr("asyncio.sleep", AsyncMock())
    calls = []
    client = _pair_route_fails(calls, failure)
    before = metrics._query_pair_fallbacks
    kwargs = await _search(client, f"dense survives {type(failure).__name__}")
    assert kwargs["query_embedding"] == [0.5] * 1024 and kwargs["query_sparse"] is None
    assert calls[-1] == "embeddings" and "embeddings/sparse" not in calls
    assert any(type(failure).__name__ in r.getMessage() for r in caplog.records if "dense only" in r.getMessage())
    assert metrics._query_pair_fallbacks == before + 1
    # not cached as complete: the next search asks again
    again = []
    kwargs = await _search(_service(again), f"dense survives {type(failure).__name__}")
    assert again == ["embeddings/dense-sparse"] and kwargs["query_sparse"] == {"7": 2.0}
