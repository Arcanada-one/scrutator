"""Regression coverage for total ordering at every retrieval LIMIT boundary."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from tests.conftest import search_fetchval


def _pool(connection, matching: int = 10**6):
    transaction = AsyncMock()
    transaction.__aenter__ = AsyncMock(return_value=None)
    transaction.__aexit__ = AsyncMock(return_value=False)
    connection.transaction = MagicMock(return_value=transaction)
    connection.fetchval = AsyncMock(side_effect=search_fetchval(matching))
    pool = MagicMock()
    context = AsyncMock()
    context.__aenter__ = AsyncMock(return_value=connection)
    context.__aexit__ = AsyncMock(return_value=False)
    pool.acquire.return_value = context
    return pool


async def _hybrid_sql(*, sparse: bool, **filters) -> str:
    from scrutator.db.repository import hybrid_search

    connection = AsyncMock()
    connection.fetch.return_value = []
    with patch("scrutator.db.repository.get_pool", new_callable=AsyncMock, return_value=_pool(connection)):
        await hybrid_search(
            query_embedding=[0.1] * 1024,
            query_text="tied query",
            namespace_id=5,
            query_sparse={"token": 1.0} if sparse else None,
            **filters,
        )
    return connection.fetch.call_args_list[0][0][0]


def _assert_dense_and_fts_total_order(sql: str) -> None:
    normalized = " ".join(sql.split())
    assert normalized.count("ORDER BY c.embedding_dense <=> $1, c.id ASC LIMIT $3") == 1
    assert normalized.count("ORDER BY n.distance + 0, n.id ASC") == 1
    assert normalized.count("plainto_tsquery('english', $4)) DESC, c.id ASC") == 2
    assert "ORDER BY rrf_score DESC, chunk_id ASC" in normalized


@pytest.mark.asyncio
async def test_three_way_hybrid_has_total_order_at_every_limit() -> None:
    sql = await _hybrid_sql(sparse=True)
    normalized = " ".join(sql.split())

    _assert_dense_and_fts_total_order(sql)
    assert "ORDER BY r.rrf_score DESC, r.chunk_id ASC" in normalized
    assert normalized.count("FROM sparse_postings sp") == 1
    assert normalized.count("FROM unnest($6::text[], $7::real[]) AS q(token, q_weight)") == 1
    assert normalized.count("ORDER BY s.sparse_score DESC, s.id ASC") == 1
    assert normalized.count("ORDER BY o.sparse_score DESC, o.id ASC") == 1
    assert normalized.count("ORDER BY kept.sparse_score DESC, kept.id ASC") == 1


@pytest.mark.asyncio
async def test_narrow_three_way_hybrid_has_total_order_at_every_limit() -> None:
    sql = await _hybrid_sql(sparse=True, package_id="p")
    normalized = " ".join(sql.split())

    _assert_dense_and_fts_total_order(sql)
    assert normalized.count("FROM sparse_postings sp") == 1
    assert normalized.count("ORDER BY scored.sparse_score DESC, scored.id ASC") == 2


@pytest.mark.asyncio
async def test_two_way_hybrid_has_total_order_at_every_limit() -> None:
    sql = await _hybrid_sql(sparse=False)
    _assert_dense_and_fts_total_order(sql)
    assert "ORDER BY r.rrf_score DESC, r.chunk_id ASC" in " ".join(sql.split())


@pytest.mark.asyncio
async def test_filtered_hybrid_has_total_order_at_every_limit() -> None:
    from scrutator.db.repository import search_with_filters

    connection = AsyncMock()
    connection.fetch.return_value = []
    with (
        patch("scrutator.db.repository.get_pool", new_callable=AsyncMock, return_value=_pool(connection)),
        patch("scrutator.search.embedder.embed_single", new_callable=AsyncMock, return_value=[0.1] * 1024),
    ):
        await search_with_filters(query_text="tied query", namespace_id=5)

    sql = connection.fetch.call_args_list[0][0][0]
    _assert_dense_and_fts_total_order(sql)
    assert "ORDER BY score DESC, r.chunk_id ASC" in " ".join(sql.split())


@pytest.mark.asyncio
async def test_meta_fact_vector_search_has_total_order() -> None:
    from scrutator.db.repository import search_meta_facts

    connection = AsyncMock()
    connection.fetch.return_value = []
    with patch("scrutator.db.repository.get_pool", new_callable=AsyncMock, return_value=_pool(connection)):
        await search_meta_facts(namespace_id=5, query_embedding=[0.1] * 1024, limit=5)

    sql = " ".join(connection.fetch.call_args_list[0][0][0].split())
    assert "ORDER BY embedding_dense <=> $2, id ASC" in sql
    assert "ORDER BY distance + 0, near.id ASC" in sql
