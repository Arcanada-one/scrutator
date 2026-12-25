"""Many near neighbours in another namespace must not starve the meaning arm (needs a database)."""

import pytest

from scrutator.config import settings
from scrutator.db.repository import hybrid_search

pytest_plugins = ("tests.test_evidence_documents_integration",)

_INSERT = """
    INSERT INTO chunks (namespace_id, source_path, source_type, chunk_index, content, content_hash, embedding_dense)
    SELECT $1, $2, 'markdown', i, 'filler', md5($2 || i::text),
           (SELECT ('[' || string_agg(CASE WHEN d = 1 THEN '1' WHEN d = 2 THEN ($3::float8 + i * 1e-6)::text
                                           ELSE '0' END, ',' ORDER BY d) || ']')::vector
            FROM generate_series(1, 1024) d)
    FROM generate_series(1, $4::int) i
"""


@pytest.mark.asyncio
@pytest.mark.parametrize("exact_max_rows", [30000, 10])
async def test_neighbours_in_another_namespace_do_not_starve_the_arm(evidence_db, monkeypatch, exact_max_rows):
    pool, _namespace, namespace_id, _ = evidence_db
    other = await pool.fetchval("INSERT INTO namespaces (name) VALUES ('starvation-other') RETURNING id")
    await pool.execute(_INSERT, other, "near.md", 0.0, 2000)  # all nearer to the query
    await pool.execute(_INSERT, namespace_id, "far.md", 5.0, 100)
    monkeypatch.setattr(settings, "search_dense_exact_max_rows", exact_max_rows)

    query = [1.0] + [0.0] * 1023
    results = await hybrid_search(query, "zqxvkwj", namespace_id, limit=50, fetch_multiplier=1)

    assert len(results) == 50
    assert {result.source_path for result in results} == {"far.md"}
