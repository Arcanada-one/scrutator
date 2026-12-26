"""The wide form of the word-vector arm and the count that runs beside a search of a large set.

Mock-based: the SQL sent to PostgreSQL. No database is started for tests; the two forms were compared read only on
the live data.
"""

from __future__ import annotations

import pytest

from scrutator.config import settings
from scrutator.db import repository
from tests.test_dense_starvation import EXACT, INDEXED, _pool, _row, _search, _sql

CAP = settings.search_dense_exact_max_rows
SPARSE = {"1": 0.5}
WIDE = "sparse_scored AS MATERIALIZED"
NARROW = "JOIN chunks c ON c.id = sp.chunk_id"
LOOKUP = "CROSS JOIN LATERAL (SELECT x.* FROM chunks x WHERE x.id = o.id OFFSET 0) c"


def _counts(conn) -> int:
    return sum("count(*)" in _sql(call) for call in conn.fetchval.call_args_list)


def _between(sql: str, start: str, end: str) -> str:
    return sql[sql.index(start) : sql.index(end, sql.index(start))]


@pytest.mark.asyncio
async def test_wide_form_orders_as_before_and_cuts_nothing_before_the_filters():
    pool, conn = _pool(matching_rows=CAP + 1, fetched=[[_row(150)]])
    await _search(pool, query_sparse=SPARSE)

    sql = _sql(conn.fetch.call_args)
    assert WIDE in sql and NARROW not in sql and INDEXED in sql
    scored = _between(sql, WIDE, "sparse_match AS (")
    assert "LIMIT" not in scored, "every posting of the question is summed"
    assert "WHERE sp.namespace_id = $2" in scored
    walk = _between(sql, "sparse_match AS (", "ranked AS (")
    assert "ORDER BY kept.sparse_score DESC, kept.id ASC" in walk
    assert "ORDER BY o.sparse_score DESC, o.id ASC LIMIT $3" in walk
    assert walk.count("LIMIT") == 1, "the one limit stands after the filters"
    assert LOOKUP in walk, "the lookup sees the chunk id alone, so no index of a filter can be taken once per chunk"
    after = walk[walk.index(LOOKUP) :]
    assert "WHERE c.namespace_id = $2" in after and "!= 'DAMAGED'" in after


@pytest.mark.asyncio
async def test_a_page_range_alone_is_wide_and_filtered_after_the_lookup():
    pool, conn = _pool(matching_rows=200)
    await _search(pool, query_sparse=SPARSE, page_min=1, page_max=3)

    sql = _sql(conn.fetch.call_args)
    assert WIDE in sql and EXACT in sql
    after = _between(sql, LOOKUP, "ranked AS (")
    assert "int4range($8::int, $9::int, '[]')" in after and "c.namespace_id = $2" in after


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "filters",
    [
        {"book_id": "b"},
        {"package_id": "p"},
        {"book_id": "b", "page_min": 1},
        {"source_type": "markdown"},
        {"project": "x", "page_min": 1},
    ],
)
async def test_narrow_search_keeps_the_former_form(filters):
    pool, conn = _pool(matching_rows=200)
    await _search(pool, query_sparse=SPARSE, **filters)

    sql = _sql(conn.fetch.call_args)
    assert NARROW in sql and WIDE not in sql


@pytest.mark.asyncio
@pytest.mark.parametrize("key", ["book_id", "package_id"])
async def test_a_book_or_package_is_never_wide(key):
    pool, conn = _pool(matching_rows=CAP + 1, fetched=[[_row(150)]])
    await _search(pool, query_sparse=SPARSE, **{key: "x"})

    assert NARROW in _sql(conn.fetch.call_args)


@pytest.mark.asyncio
async def test_a_question_without_word_vectors_has_no_word_vector_arm():
    pool, conn = _pool(matching_rows=CAP + 1, fetched=[[_row(150)]])
    await _search(pool, query_sparse={})

    assert "sparse_postings" not in _sql(conn.fetch.call_args)


@pytest.mark.asyncio
async def test_a_large_set_is_still_counted_for_every_search():
    pool, conn = _pool(matching_rows=CAP + 1, fetched=[[_row(150)], [_row(150)]])
    await _search(pool, query_sparse=SPARSE)
    await _search(pool, query_sparse=SPARSE)

    assert _counts(conn) == 2
    assert all(INDEXED in _sql(call) for call in conn.fetch.call_args_list)


@pytest.mark.asyncio
@pytest.mark.parametrize("sparse", [None, SPARSE])
async def test_a_set_that_fell_under_the_cap_gives_the_exact_result_at_once(sparse):
    large, conn = _pool(matching_rows=CAP + 1, fetched=[[_row(150)]])
    await _search(large, query_sparse=sparse)

    approximate, exact = _row(150), _row(150) | {"chunk_id": "00000000-0000-0000-0000-000000000002"}
    small, conn = _pool(matching_rows=CAP, fetched=[[approximate], [exact]])
    results = await _search(small, query_sparse=sparse)

    assert [r.chunk_id for r in results] == [exact["chunk_id"]], "the answer of the index scan is not returned"
    final = _sql(conn.fetch.call_args)
    assert EXACT in final and WIDE not in final
    if sparse:
        assert NARROW in final, "the same SQL as for a set that was never large"
    assert not repository._counted_many


@pytest.mark.asyncio
async def test_a_small_set_that_grows_is_seen_by_the_next_search():
    small, conn = _pool(matching_rows=CAP)
    await _search(small, query_sparse=SPARSE)
    assert EXACT in _sql(conn.fetch.call_args) and not repository._counted_many

    grown, conn = _pool(matching_rows=CAP + 1, fetched=[[_row(150)]])
    await _search(grown, query_sparse=SPARSE)
    assert INDEXED in _sql(conn.fetch.call_args)


@pytest.mark.asyncio
async def test_what_is_remembered_holds_the_namespace_and_no_value_or_search_text():
    pool, conn = _pool(matching_rows=CAP + 1, fetched=[[_row(150)], [_row(150)]])
    await _search(pool, source_type="markdown")
    assert not repository._counted_many, "a set narrowed by a value is not remembered"

    await _search(pool)
    [(namespace_id, condition)] = repository._counted_many
    assert namespace_id == 1 and condition == "AND COALESCE(c.metadata->>'quality_status', '') != 'DAMAGED'"
