"""Asyncpg connection pool with pgvector support."""

from __future__ import annotations

import json
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

import asyncpg
from pgvector.asyncpg import register_vector

from scrutator.chunker.splitters import compute_doc_id
from scrutator.config import settings

logger = logging.getLogger(__name__)
_pool: asyncpg.Pool | None = None
_SCHEMA_PATH = Path(__file__).parent / "schema.sql"


async def _init_connection(conn: asyncpg.Connection) -> None:
    """Register pgvector type on each new connection."""
    await register_vector(conn)


async def get_pool() -> asyncpg.Pool:
    """Get or create the connection pool (singleton)."""
    global _pool  # noqa: PLW0603
    if _pool is None:
        _pool = await asyncpg.create_pool(
            dsn=settings.database_url,
            min_size=settings.database_pool_min,
            max_size=settings.database_pool_max,
            init=_init_connection,
        )
    return _pool


async def close_pool() -> None:
    """Close the connection pool."""
    global _pool  # noqa: PLW0603
    if _pool is not None:
        await _pool.close()
        _pool = None


_EXACT_SOURCE_WITNESS_SQL = """
    SELECT content_hash FROM evidence_documents
    WHERE namespace_id = $1 AND source_path = $2
    UNION ALL
    SELECT content_hash FROM source_documents
    WHERE namespace_id = $1 AND source_path = $2
    LIMIT 1
"""


def _load_meta(raw_meta: object) -> dict:
    return json.loads(raw_meta) if isinstance(raw_meta, str) else dict(raw_meta or {})


async def _backfill_missing_section_provenance(conn: asyncpg.Connection) -> int:
    """Idempotently stamp minimal section provenance on legacy chunks whose `metadata.section`
    is null or lacks `doc_id`/`doc_content_hash`.

    `doc_id` (stable namespace/source-path identity) is always stamped. `doc_content_hash` is the digest
    of the original source bytes and is stamped only from a trustworthy witness: a sibling chunk that already
    carries the ingest-bound value, or an exact-source row. Otherwise it stays unknown (absent); a digest of
    reassembled chunk text is never written, because chunk overlap and whitespace loss make it differ from
    the source digest. Unknown hashes are restored through the authorized reindex route.
    Rows already stamped by the retired reconstruction fallback are not rewritten here: they cannot be told
    apart from correct ingest stamps of losslessly chunked documents without an exact-source row, so their
    reconciliation is a separate, measured step. Most recently indexed first.
    """
    missing_docs = await conn.fetch(
        """
        SELECT c.namespace_id, n.name AS namespace, c.source_path, MAX(c.indexed_at) AS latest_indexed_at
        FROM chunks c
        JOIN namespaces n ON n.id = c.namespace_id
        WHERE c.metadata->'section' IS NULL
           OR c.metadata->'section' = 'null'::jsonb
           OR COALESCE(c.metadata->'section'->>'doc_id', '') = ''
           OR COALESCE(c.metadata->'section'->>'doc_content_hash', '') = ''
        GROUP BY c.namespace_id, n.name, c.source_path
        ORDER BY latest_indexed_at DESC NULLS LAST
        """
    )

    updated = 0
    for doc in missing_docs:
        namespace_id = doc["namespace_id"]
        namespace = doc["namespace"]
        source_path = doc["source_path"]
        rows = await conn.fetch(
            """
            SELECT id, chunk_index, content, metadata
            FROM chunks
            WHERE namespace_id = $1 AND source_path = $2
            ORDER BY chunk_index
            """,
            namespace_id,
            source_path,
        )
        if not rows:
            continue

        parsed: list[tuple[object, dict]] = []
        existing_hash = ""
        for row in rows:
            meta = _load_meta(row["metadata"])
            sec = meta.get("section")
            if isinstance(sec, dict) and not existing_hash:
                existing_hash = sec.get("doc_content_hash") or ""
            parsed.append((row["id"], meta))

        doc_id = compute_doc_id(namespace, source_path)
        doc_content_hash = existing_hash
        if not doc_content_hash:
            exact_row = await conn.fetchrow(_EXACT_SOURCE_WITNESS_SQL, namespace_id, source_path)
            if exact_row and exact_row["content_hash"]:
                doc_content_hash = exact_row["content_hash"]
            # else: no trustworthy original-source witness; leave doc_content_hash unknown.

        for chunk_id, meta in parsed:
            sec = meta.get("section")
            new_sec = dict(sec) if isinstance(sec, dict) else {}
            if not new_sec.get("doc_id"):
                new_sec["doc_id"] = doc_id
            if not new_sec.get("doc_content_hash") and doc_content_hash:
                new_sec["doc_content_hash"] = doc_content_hash
            if new_sec == sec:
                continue
            meta["section"] = new_sec
            await conn.execute(
                "UPDATE chunks SET metadata = $1::jsonb WHERE id = $2",
                json.dumps(meta),
                chunk_id,
            )
            updated += 1
    return updated


async def backfill_missing_section_provenance() -> int:
    """Run section provenance backfill on a pooled connection without blocking app startup."""
    try:
        pool = await get_pool()
        async with pool.acquire() as conn:
            return await _backfill_missing_section_provenance(conn)
    except Exception:
        logger.warning("background section provenance backfill skipped", exc_info=True)
        return 0


async def backfill_sparse_postings() -> int:
    """Idempotently populate sparse_postings from legacy sparse_vectors rows."""
    try:
        pool = await get_pool()
        async with pool.acquire() as conn:
            status = await conn.execute(
                """
                INSERT INTO sparse_postings (namespace_id, token, chunk_id, weight)
                SELECT c.namespace_id, kv.key, sv.chunk_id, kv.value::real
                FROM sparse_vectors sv
                JOIN chunks c ON c.id = sv.chunk_id
                CROSS JOIN LATERAL jsonb_each_text(sv.token_weights) AS kv(key, value)
                WHERE NOT EXISTS (
                    SELECT 1 FROM sparse_postings sp WHERE sp.chunk_id = sv.chunk_id
                )
                ON CONFLICT (namespace_id, token, chunk_id) DO NOTHING
                """
            )
            return int(status.rsplit(" ", 1)[-1]) if status else 0
    except Exception:
        logger.warning("background sparse_postings backfill skipped", exc_info=True)
        return 0


async def apply_schema() -> None:
    """Apply database schema (idempotent — uses IF NOT EXISTS)."""
    pool = await get_pool()
    sql = _SCHEMA_PATH.read_text()
    async with pool.acquire() as conn:
        await conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        await conn.execute(sql)


_MIN_PGVECTOR = (0, 8, 0)
_HNSW_MAX_EF_SEARCH = 1000
_iterative_scan_verified = False


async def require_iterative_scan(conn: asyncpg.Connection) -> None:
    """Refuse a pgvector without iterative index scans.

    The installed extension version is the witness: PostgreSQL accepts `SET` of an unknown `hnsw.*`
    name as a placeholder while the vector library is not yet loaded in the session, so reading the
    setting back proves nothing and an old server would silently return too few results.
    """
    global _iterative_scan_verified  # noqa: PLW0603
    if _iterative_scan_verified:
        return
    version = await conn.fetchval("SELECT extversion FROM pg_extension WHERE extname = 'vector'")
    parts = tuple(int(part) for part in str(version).split(".") if part.isdigit())
    if parts < _MIN_PGVECTOR:
        raise RuntimeError(f"meaning search requires pgvector 0.8.0 or later (hnsw.iterative_scan); found {version}")
    _iterative_scan_verified = True


async def check_search_capability() -> None:
    """Say at startup, in the log, when this server cannot serve meaning search."""
    try:
        pool = await get_pool()
        async with pool.acquire() as conn:
            await require_iterative_scan(conn)
    except RuntimeError as error:
        logger.critical("search is unavailable: %s", error)


@asynccontextmanager
async def acquire_search_connection(pool: asyncpg.Pool, *, dense_wanted: int = 0) -> AsyncIterator[asyncpg.Connection]:
    """Acquire a read-only connection that always uses parameter-aware search plans.

    PostgreSQL's automatic prepared-statement policy may switch from custom to generic
    plans after five executions. On the production corpus that changed the candidate
    set for identical hybrid-search inputs. Keep the override transaction-local so it
    cannot affect ingestion, graph, provenance, or maintenance queries using the pool.

    The HNSW settings are transaction-local for the same reason. `dense_wanted` is the row count the
    meaning arm asks for: a candidate list (`ef_search`) shorter than that is raised to it.
    """
    async with pool.acquire() as conn, conn.transaction(readonly=True):
        await conn.execute("SET LOCAL plan_cache_mode = force_custom_plan")
        if await conn.fetchval("SHOW plan_cache_mode") != "force_custom_plan":
            raise RuntimeError("hybrid retrieval requires PostgreSQL custom query plans")
        await require_iterative_scan(conn)
        ef_search = min(_HNSW_MAX_EF_SEARCH, max(settings.search_hnsw_ef_search, dense_wanted))
        await conn.execute(
            "SELECT set_config('hnsw.iterative_scan', $1, true), set_config('hnsw.ef_search', $2, true), "
            "set_config('hnsw.max_scan_tuples', $3, true), set_config('hnsw.scan_mem_multiplier', $4, true)",
            settings.search_hnsw_iterative_scan,
            str(ef_search),
            str(settings.search_hnsw_max_scan_tuples),
            str(settings.search_hnsw_scan_mem_multiplier),
        )
        yield conn


@asynccontextmanager
async def acquire_scoped(namespace_id: int) -> AsyncIterator[asyncpg.Connection]:
    """Acquire a pooled connection scoped to one tenant for the RLS (SRCH-0023 B2) GUC.

    `SET LOCAL` — set here via the parameterized `set_config(..., true)` form — is
    transaction-scoped by Postgres semantics: it automatically reverts when the transaction
    ends. Wrapping the entire borrow in one explicit transaction is what prevents a pooled
    connection from leaking one tenant's `app.tenant_id` into the next borrower (V-AC-8) —
    `SET LOCAL` executed outside a transaction behaves like session-wide `SET`, which
    asyncpg's pool does not reset on release.
    """
    pool = await get_pool()
    async with pool.acquire() as conn, conn.transaction():
        await conn.execute("SELECT set_config('app.tenant_id', $1, true)", str(namespace_id))
        yield conn
