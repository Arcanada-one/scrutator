"""The meaning arm must not be starved by rows that the filters drop after the HNSW index.

Mock-based: the SQL and the settings sent to PostgreSQL. The behaviour against a real index is in
tests/test_dense_starvation_integration.py and needs a database.
"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from scrutator.config import settings
from scrutator.db import connection, repository

EXACT = "ORDER BY (c.embedding_dense <=> $1) + 0, c.id ASC"
INDEXED = "ORDER BY c.embedding_dense <=> $1, c.id ASC LIMIT $3"


def _context(value):
    context = AsyncMock()
    context.__aenter__ = AsyncMock(return_value=value)
    context.__aexit__ = AsyncMock(return_value=False)
    return context


def _pool(*, matching_rows: int, fetched: list[list[dict]] | None = None, version: str = "0.8.2"):
    conn = AsyncMock()

    async def fetchval(sql, *params):
        if "plan_cache_mode" in sql:
            return "force_custom_plan"
        if "pg_extension" in sql:
            return version
        return matching_rows

    conn.fetchval = AsyncMock(side_effect=fetchval)
    conn.fetch = AsyncMock(side_effect=fetched) if fetched else AsyncMock(return_value=[])
    conn.transaction = MagicMock(return_value=_context(None))
    pool = MagicMock()
    pool.acquire.return_value = _context(conn)
    return pool, conn


def _sql(call) -> str:
    return " ".join(call.args[0].split())


def _hnsw_settings(conn) -> tuple:
    [call] = [c for c in conn.execute.call_args_list if "hnsw." in c.args[0]]
    assert call.args[0].count(", true)") == 4, "every HNSW setting is local to the search transaction"
    return call.args[1:]


def _row(dense_rows: int) -> dict:
    return {
        "chunk_id": "00000000-0000-0000-0000-000000000001",
        "rrf_score": 0.1,
        "content": "text",
        "source_path": "a.md",
        "source_type": "markdown",
        "chunk_index": 0,
        "metadata": {},
        "namespace_name": "ns",
        "project_name": None,
        "dense_rows": dense_rows,
    }


async def _search(pool, **kwargs):
    with patch.object(repository, "get_pool", new_callable=AsyncMock, return_value=pool):
        return await repository.hybrid_search([0.1] * 4, "query", 1, limit=50, **kwargs)


@pytest.mark.asyncio
@pytest.mark.parametrize("sparse", [None, {"1": 0.5}])
async def test_small_filtered_set_is_ranked_without_the_index(sparse):
    pool, conn = _pool(matching_rows=200)
    await _search(pool, query_sparse=sparse, book_id="b-1", page_min=3, maturity="draft")

    assert EXACT in _sql(conn.fetch.call_args)
    count_sql = _sql(conn.fetchval.call_args_list[-1])
    assert "c.metadata->>'book_id' = $" in count_sql and "c.metadata->>'maturity' = ANY($" in count_sql
    assert conn.fetch.await_count == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("sparse", [None, {"1": 0.5}])
async def test_large_set_uses_the_iterative_index_scan(sparse):
    pool, conn = _pool(matching_rows=settings.search_dense_exact_max_rows + 1, fetched=[[_row(150)]])
    results = await _search(pool, query_sparse=sparse)

    assert len(results) == 1
    sql = _sql(conn.fetch.call_args)
    assert INDEXED in sql and "AS MATERIALIZED" in sql and "ORDER BY n.distance + 0, n.id ASC" in sql
    assert _hnsw_settings(conn) == ("relaxed_order", "200", "20000", "1")


@pytest.mark.asyncio
async def test_candidate_list_is_never_shorter_than_the_rows_asked_for():
    pool, conn = _pool(matching_rows=5)
    await _search(pool, fetch_multiplier=8)
    assert _hnsw_settings(conn)[1] == "400"

    pool, conn = _pool(matching_rows=5)
    await _search(pool, fetch_multiplier=40)
    assert _hnsw_settings(conn)[1] == "1000"


@pytest.mark.asyncio
async def test_short_index_scan_is_repeated_exactly_and_logged(caplog):
    pool, conn = _pool(matching_rows=10**6, fetched=[[_row(12)], [_row(150)]])
    await _search(pool)

    assert conn.fetch.await_count == 2
    first, second = conn.fetch.call_args_list
    assert INDEXED in _sql(first) and EXACT in _sql(second)
    assert "index scan gave 12 of 150 rows" in caplog.text


@pytest.mark.asyncio
async def test_server_without_iterative_scans_refuses_to_search(monkeypatch, caplog):
    monkeypatch.setattr(connection, "_iterative_scan_verified", False)
    pool, conn = _pool(matching_rows=5, version="0.7.4")
    with pytest.raises(RuntimeError, match="pgvector 0.8.0 or later"):
        await _search(pool)
    conn.fetch.assert_not_awaited()

    with patch.object(connection, "get_pool", new_callable=AsyncMock, return_value=pool):
        await connection.check_search_capability()
    assert "search is unavailable" in caplog.text


@pytest.mark.asyncio
async def test_meta_facts_follow_the_same_rule():
    for matching, exact_form in ((3, True), (10**6, False)):
        pool, conn = _pool(matching_rows=matching, fetched=[[]] * 2)
        with patch.object(repository, "get_pool", new_callable=AsyncMock, return_value=pool):
            await repository.search_meta_facts(1, [0.1] * 4, 10)
        sql = _sql(conn.fetch.call_args_list[0])
        assert ("ORDER BY (embedding_dense <=> $2) + 0, id ASC" in sql) is exact_form
        # A short index scan is repeated exactly; an exact scan is never repeated.
        assert conn.fetch.await_count == (1 if exact_form else 2)


@pytest.mark.asyncio
@pytest.mark.parametrize("sparse", [None, {"1": 0.5}])
async def test_search_inside_one_book_keeps_its_filter_and_ranks_all_its_chunks(sparse):
    pool, conn = _pool(matching_rows=366, fetched=[[_row(150)]])
    results = await _search(pool, query_sparse=sparse, package_id="book-one")

    assert len(results) == 1 and conn.fetch.await_count == 1
    count, search = conn.fetchval.call_args_list[-1], conn.fetch.call_args
    assert "c.metadata->>'package_id' = $" in _sql(count) and "book-one" in [
        a for a in count.args if isinstance(a, str)
    ]
    assert "c.metadata->>'package_id' = $" in _sql(search) and "book-one" in [
        a for a in search.args if isinstance(a, str)
    ]
    assert EXACT in _sql(search)


@pytest.mark.asyncio
async def test_search_with_filters_follows_the_same_rule():
    for matching, expected, not_expected in ((3, EXACT, INDEXED), (10**6, INDEXED, EXACT)):
        row = {**_row(30), "score": 0.1, "created_at": "2026-12-25"}
        pool, conn = _pool(matching_rows=matching, fetched=[[row]])
        with (
            patch.object(repository, "get_pool", new_callable=AsyncMock, return_value=pool),
            patch("scrutator.search.embedder.embed_single", new_callable=AsyncMock, return_value=[0.1] * 4),
        ):
            await repository.search_with_filters("query", 1, actor="someone")

        sql = _sql(conn.fetch.call_args_list[0])
        assert expected in sql and not_expected not in sql
        assert "c.metadata->>'actor' = $" in _sql(conn.fetchval.call_args_list[-1])
