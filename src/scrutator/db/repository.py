"""Database repository — CRUD and search queries using asyncpg."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING, Any
from uuid import UUID

import numpy as np

from scrutator.config import settings
from scrutator.db.connection import acquire_search_connection, get_pool
from scrutator.db.exact_generation import matches_generation
from scrutator.db.kc_generations import GenerationEligibility, eligibility_cte
from scrutator.db.models import (
    ChunkLookupResult,
    NamespaceInfo,
    NamespaceStats,
    SearchResult,
    doc_fields_from_metadata,
)

if TYPE_CHECKING:
    import asyncpg

    from scrutator.memory.models import MemoryStats

logger = logging.getLogger(__name__)


async def upsert_namespace(name: str, description: str | None = None) -> int:
    """Create namespace if not exists, return its id."""
    pool = await get_pool()
    async with pool.acquire() as conn:
        row = await conn.fetchrow(
            """
            INSERT INTO namespaces (name, description)
            VALUES ($1, $2)
            ON CONFLICT (name) DO UPDATE SET description = COALESCE($2, namespaces.description)
            RETURNING id
            """,
            name,
            description,
        )
        return row["id"]


async def get_namespace_id(name: str) -> int | None:
    """Resolve an existing namespace without mutating it."""
    pool = await get_pool()
    async with pool.acquire() as conn:
        return await conn.fetchval("SELECT id FROM namespaces WHERE name = $1", name)


async def upsert_project(namespace_id: int, name: str, description: str | None = None) -> int:
    """Create project if not exists, return its id."""
    pool = await get_pool()
    async with pool.acquire() as conn:
        row = await conn.fetchrow(
            """
            INSERT INTO projects (namespace_id, name, description)
            VALUES ($1, $2, $3)
            ON CONFLICT (namespace_id, name) DO UPDATE SET description = COALESCE($3, projects.description)
            RETURNING id
            """,
            namespace_id,
            name,
            description,
        )
        return row["id"]


async def insert_chunks(
    chunks: list[dict[str, Any]],
    embeddings: list[list[float]],
    namespace_id: int,
    project_id: int | None = None,
) -> int:
    """Insert chunks with embeddings. Returns count of inserted rows."""
    if not chunks:
        return 0
    pool = await get_pool()
    inserted = 0
    async with pool.acquire() as conn:
        for chunk, embedding in zip(chunks, embeddings, strict=True):
            vector = np.array(embedding, dtype=np.float32)
            metadata_json = json.dumps(chunk.get("metadata", {}))
            await conn.execute(
                """
                INSERT INTO chunks (
                    namespace_id, project_id, source_path, source_type,
                    chunk_index, parent_id, content, content_hash,
                    embedding_dense, metadata, token_count, indexed_at
                ) VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10::jsonb, $11, NOW())
                ON CONFLICT (namespace_id, source_path, chunk_index)
                DO UPDATE SET
                    content = EXCLUDED.content,
                    content_hash = EXCLUDED.content_hash,
                    embedding_dense = EXCLUDED.embedding_dense,
                    metadata = EXCLUDED.metadata,
                    token_count = EXCLUDED.token_count,
                    updated_at = NOW(),
                    indexed_at = NOW()
                """,
                namespace_id,
                project_id,
                chunk["source_path"],
                chunk["source_type"],
                chunk["chunk_index"],
                chunk.get("parent_id"),
                chunk["content"],
                chunk["content_hash"],
                vector,
                metadata_json,
                chunk.get("token_count", 0),
            )
            inserted += 1
    return inserted


async def _sync_sparse_postings(
    conn: Any,
    namespace_id: int,
    chunk_id: Any,
    weights: dict[str, float],
) -> None:
    """Keep indexed sparse_postings in sync with sparse_vectors for one chunk."""
    await conn.execute("DELETE FROM sparse_postings WHERE chunk_id = $1::uuid", chunk_id)
    if weights:
        tokens = list(weights.keys())
        vals = [float(v) for v in weights.values()]
        await conn.execute(
            """
            INSERT INTO sparse_postings (namespace_id, token, chunk_id, weight)
            SELECT $1, t.token, $2::uuid, t.weight
            FROM unnest($3::text[], $4::real[]) AS t(token, weight)
            ON CONFLICT (namespace_id, token, chunk_id)
            DO UPDATE SET weight = EXCLUDED.weight
            """,
            namespace_id,
            chunk_id,
            tokens,
            vals,
        )


async def insert_sparse_vectors(chunk_ids: list[str], sparse_weights: list[dict[str, float]]) -> int:
    """Insert sparse vectors and indexed sparse_postings for chunks. Returns count."""
    if not chunk_ids:
        return 0
    pool = await get_pool()
    inserted = 0
    async with pool.acquire() as conn:
        for chunk_id, weights in zip(chunk_ids, sparse_weights, strict=True):
            await conn.execute(
                """
                INSERT INTO sparse_vectors (chunk_id, token_weights)
                VALUES ($1::uuid, $2::jsonb)
                ON CONFLICT (chunk_id)
                DO UPDATE SET token_weights = EXCLUDED.token_weights
                """,
                chunk_id,
                json.dumps(weights),
            )
            await conn.execute("DELETE FROM sparse_postings WHERE chunk_id = $1::uuid", chunk_id)
            if weights:
                tokens = list(weights.keys())
                vals = [float(v) for v in weights.values()]
                await conn.execute(
                    """
                    INSERT INTO sparse_postings (namespace_id, token, chunk_id, weight)
                    SELECT c.namespace_id, t.token, c.id, t.weight
                    FROM chunks c, unnest($2::text[], $3::real[]) AS t(token, weight)
                    WHERE c.id = $1::uuid
                    ON CONFLICT (namespace_id, token, chunk_id)
                    DO UPDATE SET weight = EXCLUDED.weight
                    """,
                    chunk_id,
                    tokens,
                    vals,
                )
            inserted += 1
    return inserted


_ATOMIC_CHUNK_UPSERT_SQL = """
    INSERT INTO chunks (
        id, namespace_id, project_id, source_path, source_type,
        chunk_index, parent_id, content, content_hash,
        embedding_dense, metadata, token_count, indexed_at
    ) VALUES ($1::uuid, $2, $3, $4, $5, $6, $7::uuid, $8, $9, $10, $11::jsonb, $12, NOW())
    ON CONFLICT (namespace_id, source_path, chunk_index)
    DO UPDATE SET
        project_id = EXCLUDED.project_id,
        source_type = EXCLUDED.source_type,
        parent_id = EXCLUDED.parent_id,
        content = EXCLUDED.content,
        content_hash = EXCLUDED.content_hash,
        embedding_dense = EXCLUDED.embedding_dense,
        metadata = EXCLUDED.metadata,
        token_count = EXCLUDED.token_count,
        updated_at = NOW(),
        indexed_at = NOW()
    RETURNING id
"""

_ATOMIC_SPARSE_UPSERT_SQL = """
    INSERT INTO sparse_vectors (chunk_id, token_weights)
    VALUES ($1::uuid, $2::jsonb)
    ON CONFLICT (chunk_id)
    DO UPDATE SET token_weights = EXCLUDED.token_weights
"""

_ATOMIC_DELETE_SOURCE_SQL = """
    DELETE FROM chunks
    WHERE namespace_id = $1 AND source_path = $2
"""

# SRCH-0038 1b: exact whole-document bytes for the skills namespace, upserted INSIDE the same
# `replace_source_chunks_atomic` transaction (crash-consistent with the chunk generation). The
# blob lives here, OUT of the GIN-indexed `chunks.metadata`, so the ~2704-byte jsonb_ops entry
# ceiling never applies. `raw_content` is byte-identical to the content `content_hash` hashes.
_ATOMIC_SOURCE_DOCUMENT_UPSERT_SQL = """
    INSERT INTO source_documents (namespace_id, source_path, doc_id, content_hash, raw_content, updated_at)
    VALUES ($1, $2, $3, $4, $5, NOW())
    ON CONFLICT (namespace_id, source_path)
    DO UPDATE SET
        doc_id = EXCLUDED.doc_id,
        content_hash = EXCLUDED.content_hash,
        raw_content = EXCLUDED.raw_content,
        updated_at = NOW()
"""

# SRCH-0039 (Mechanism C): exact whole-document bytes for the LARGE evidence corpus, upserted INSIDE
# the same `replace_source_chunks_atomic` transaction (crash-consistent with the chunk generation).
# A SEPARATE table from `source_documents` so evidence's flag-gated / larger / gracefully-degrading
# policy stays isolated from skills' always-exact / 256 KB-cap / fail-closed policy. `raw_content` is
# byte-identical to the content `content_hash` hashes, so `sha256(raw_content) == content_hash`.
_ATOMIC_EVIDENCE_DOCUMENT_UPSERT_SQL = """
    INSERT INTO evidence_documents (namespace_id, source_path, doc_id, content_hash, raw_content, updated_at)
    VALUES ($1, $2, $3, $4, $5, NOW())
    ON CONFLICT (namespace_id, source_path)
    DO UPDATE SET
        doc_id = EXCLUDED.doc_id,
        content_hash = EXCLUDED.content_hash,
        raw_content = EXCLUDED.raw_content,
        updated_at = NOW()
"""

# SRCH-0039 pre-merge review (write-side invalidation): when a chunk replacement re-stamps the
# chunks' `doc_content_hash` but the evidence upsert is SKIPPED (flag OFF, or a skills doc), any
# pre-existing evidence_documents row would go STALE (its raw_content no longer hashes to the new
# stamp). Delete it in the SAME transaction so a replacement can never leave a stale exact-bytes row.
_ATOMIC_EVIDENCE_DOCUMENT_DELETE_SQL = """
    DELETE FROM evidence_documents WHERE namespace_id = $1 AND source_path = $2
"""


def _validate_atomic_replacement(
    chunks: list[dict[str, Any]], embeddings: list[list[float]], sparse_weights: list[dict[str, float]]
) -> str:
    if len(chunks) != len(embeddings) or len(chunks) != len(sparse_weights):
        raise ValueError("chunk and embedding cardinalities must match")
    source_path = chunks[0]["source_path"]
    if any(chunk["source_path"] != source_path for chunk in chunks):
        raise ValueError("atomic source replacement accepts one source_path")
    emitted_ids: set[str] = set()
    for chunk in chunks:
        chunk_id = chunk.get("id")
        if not isinstance(chunk_id, str):
            raise ValueError("each atomic replacement chunk requires a UUID id")
        try:
            UUID(chunk_id)
        except ValueError as exc:
            raise ValueError("each atomic replacement chunk requires a UUID id") from exc
        if chunk_id in emitted_ids:
            raise ValueError("duplicate chunk id in atomic replacement")
        parent_id = chunk.get("parent_id")
        if parent_id is not None and parent_id not in emitted_ids:
            raise ValueError("parent_id must reference an earlier chunk in the same replacement")
        emitted_ids.add(chunk_id)
    return source_path


async def replace_source_chunks_atomic(
    chunks: list[dict[str, Any]],
    embeddings: list[list[float]],
    sparse_weights: list[dict[str, float]],
    namespace_id: int,
    project_id: int | None = None,
    source_document: dict[str, Any] | None = None,
    evidence_document: dict[str, Any] | None = None,
    expected_namespace_name: str | None = None,
    authorized_project_name: str | None = None,
) -> int:
    """Replace one source generation under an advisory lock and one transaction.

    ``source_document`` (SRCH-0038 1b, skills namespace only) carries the exact whole-document
    bytes ``{doc_id, source_path, content_hash, raw_content}``. When present it is upserted into
    ``source_documents`` INSIDE this same transaction, so the exact-source blob is crash-consistent
    with the chunk generation it belongs to. It is deliberately NOT written to ``chunks.metadata``
    (that GIN-indexed column hit the ~2704-byte jsonb_ops entry ceiling on real multi-KB skills).

    ``evidence_document`` (SRCH-0039 Mechanism C, non-skills namespaces, only when
    ``evidence_exact_bytes`` is ON) carries the same shape for the evidence corpus and is upserted
    into the SEPARATE ``evidence_documents`` table inside this same transaction — crash-consistent
    by construction. The two are mutually exclusive per document (a doc is skills XOR evidence)."""
    if not chunks:
        return 0
    source_path = _validate_atomic_replacement(chunks, embeddings, sparse_weights)

    pool = await get_pool()
    async with pool.acquire() as conn, conn.transaction():
        if expected_namespace_name is not None:
            # Hold the checked row through replacement. A concurrent rename or
            # deletion must finish before this check or wait until commit.
            actual_name = await conn.fetchval("SELECT name FROM namespaces WHERE id = $1 FOR SHARE", namespace_id)
            if actual_name != expected_namespace_name:
                raise ValueError("authorized namespace changed before source replacement")
            if authorized_project_name is not None:
                project_id = await conn.fetchval(
                    """INSERT INTO projects (namespace_id, name)
                    VALUES ($1, $2)
                    ON CONFLICT (namespace_id, name) DO UPDATE SET name = EXCLUDED.name
                    RETURNING id""",
                    namespace_id,
                    authorized_project_name,
                )
        await conn.execute(
            "SELECT pg_advisory_xact_lock(hashtextextended($1::int::text || ':' || $2, 0))",
            namespace_id,
            source_path,
        )
        # Preserve legacy delete/reinsert FK-cascade semantics inside the
        # transactionally locked source replacement.
        await conn.execute(_ATOMIC_DELETE_SOURCE_SQL, namespace_id, source_path)
        if source_document is not None:
            await conn.execute(
                _ATOMIC_SOURCE_DOCUMENT_UPSERT_SQL,
                namespace_id,
                source_path,
                source_document["doc_id"],
                source_document["content_hash"],
                source_document["raw_content"],
            )
        if evidence_document is not None:
            await conn.execute(
                _ATOMIC_EVIDENCE_DOCUMENT_UPSERT_SQL,
                namespace_id,
                source_path,
                evidence_document["doc_id"],
                evidence_document["content_hash"],
                evidence_document["raw_content"],
            )
        else:
            # Write-side invalidation: no fresh exact bytes for this generation (flag OFF, or skills)
            # → drop any stale evidence row so fetch degrades gracefully to reassembly afterward.
            # No-op for skills source_paths (they have no evidence_documents row).
            await conn.execute(_ATOMIC_EVIDENCE_DOCUMENT_DELETE_SQL, namespace_id, source_path)
        for chunk, embedding, weights in zip(chunks, embeddings, sparse_weights, strict=True):
            chunk_index = chunk["chunk_index"]
            chunk_id = await conn.fetchval(
                _ATOMIC_CHUNK_UPSERT_SQL,
                chunk["id"],
                namespace_id,
                project_id,
                source_path,
                chunk["source_type"],
                chunk_index,
                chunk.get("parent_id"),
                chunk["content"],
                chunk["content_hash"],
                np.asarray(embedding, dtype=np.float32),
                json.dumps(chunk.get("metadata", {})),
                chunk.get("token_count", 0),
            )
            await conn.execute(
                _ATOMIC_SPARSE_UPSERT_SQL,
                chunk_id,
                json.dumps(weights),
            )
            await _sync_sparse_postings(conn, namespace_id, chunk_id, weights)
    return len(chunks)


async def get_chunk_ids_by_source(source_path: str, namespace_id: int | None = None) -> list[str]:
    """Get chunk IDs for a source path, ordered by chunk_index."""
    pool = await get_pool()
    async with pool.acquire() as conn:
        if namespace_id is None:
            rows = await conn.fetch(
                "SELECT id::text AS chunk_id FROM chunks WHERE source_path = $1 ORDER BY chunk_index",
                source_path,
            )
        else:
            rows = await conn.fetch(
                "SELECT id::text AS chunk_id FROM chunks WHERE namespace_id=$1 AND source_path=$2 ORDER BY chunk_index",
                namespace_id,
                source_path,
            )
    return [row["chunk_id"] for row in rows]


async def get_structured_graph_hash(namespace_id: int, source_path: str) -> str | None:
    """Return the last committed structured graph hash for one namespace/source."""
    pool = await get_pool()
    async with pool.acquire() as conn:
        return await conn.fetchval(
            "SELECT content_hash FROM structured_graph_sources WHERE namespace_id = $1 AND source_path = $2",
            namespace_id,
            source_path,
        )


async def get_source_graph_provenance(namespace_id: int, source_path: str) -> dict[str, list]:
    """Snapshot legacy graph IDs before reindexing removes their source chunks."""
    pool = await get_pool()
    async with pool.acquire() as conn:
        row = await conn.fetchrow(
            """
            WITH source_chunks AS (
                SELECT id
                FROM chunks c
                WHERE c.namespace_id = $1 AND c.source_path = $2
            )
            SELECT
                COALESCE((
                    SELECT array_agg(e.id::text ORDER BY e.id::text)
                    FROM entities e
                    WHERE e.namespace_id = $1 AND e.source_chunk_id IN (SELECT id FROM source_chunks)
                ), ARRAY[]::text[]) AS entity_ids,
                COALESCE((
                    SELECT array_agg(ee.id ORDER BY ee.id)
                    FROM entity_edges ee
                    JOIN entities source_entity ON source_entity.id = ee.source_entity_id
                    WHERE source_entity.namespace_id = $1
                      AND ee.source_chunk_id IN (SELECT id FROM source_chunks)
                ), ARRAY[]::int[]) AS edge_ids
            """,
            namespace_id,
            source_path,
        )
    return {"entity_ids": list(row["entity_ids"]), "edge_ids": list(row["edge_ids"])}


async def apply_structured_graph(
    namespace_id: int,
    source_path: str,
    content_hash: str,
    entities: list[dict[str, Any]],
    edges: list[dict[str, Any]],
    source_chunk_id: str | None = None,
    prior_entity_ids: list[str] | None = None,
    prior_edge_ids: list[int] | None = None,
    append: bool = False,
) -> dict[str, int | bool]:
    """Atomically upsert and converge a deterministic graph for one source."""
    pool = await get_pool()
    async with pool.acquire() as conn, conn.transaction():
        await conn.execute(
            "SELECT pg_advisory_xact_lock(hashtextextended($1::int::text || ':' || $2, 0))",
            namespace_id,
            source_path,
        )
        current_hash = await conn.fetchval(
            "SELECT content_hash FROM structured_graph_sources WHERE namespace_id = $1 AND source_path = $2",
            namespace_id,
            source_path,
        )
        if not append and current_hash == content_hash:
            return {"entities_upserted": 0, "edges_upserted": 0, "idempotent_noop": True}

        # Seed provenance captured before chunk replacement, including legacy rows
        # that predate the source-association tables.
        if prior_entity_ids:
            await conn.execute(
                """
                INSERT INTO entity_sources (
                    entity_id, namespace_id, source_path, content_hash, source_chunk_id, updated_at
                )
                SELECT id, $1, $2, $3, NULL, NOW()
                FROM entities
                WHERE namespace_id = $1 AND id = ANY($4::uuid[])
                ON CONFLICT (entity_id, source_path) DO NOTHING
                """,
                namespace_id,
                source_path,
                current_hash or content_hash,
                prior_entity_ids,
            )
        if prior_edge_ids:
            await conn.execute(
                """
                INSERT INTO entity_edge_sources (
                    edge_id, namespace_id, source_path, content_hash, source_chunk_id, updated_at
                )
                SELECT ee.id, $1, $2, $3, NULL, NOW()
                FROM entity_edges ee
                JOIN entities source_entity ON source_entity.id = ee.source_entity_id
                WHERE source_entity.namespace_id = $1 AND ee.id = ANY($4::int[])
                ON CONFLICT (edge_id, source_path) DO NOTHING
                """,
                namespace_id,
                source_path,
                current_hash or content_hash,
                prior_edge_ids,
            )

        entity_ids_by_name: dict[str, str] = {}
        for entity in entities:
            entity_chunk_id = entity.get("source_chunk_id") or source_chunk_id
            entity_props = dict(entity.get("properties") or {})
            if entity.get("object_id") is not None:
                entity_props.setdefault("object_id", entity["object_id"])
            if entity.get("page_number") is not None:
                entity_props.setdefault("page_number", entity["page_number"])
            row = await conn.fetchrow(
                """
                INSERT INTO entities (
                    namespace_id, name, entity_type, description, properties, source_chunk_id
                )
                VALUES ($1, $2, $3, $4, $5::jsonb, $6::uuid)
                ON CONFLICT (namespace_id, name, entity_type)
                DO UPDATE SET
                    description = COALESCE(EXCLUDED.description, entities.description),
                    properties = COALESCE(entities.properties, '{}'::jsonb) || EXCLUDED.properties,
                    source_chunk_id = COALESCE(EXCLUDED.source_chunk_id, entities.source_chunk_id),
                    updated_at = NOW()
                RETURNING id::text AS id
                """,
                namespace_id,
                entity["name"],
                entity["entity_type"],
                entity.get("description"),
                json.dumps(entity_props),
                entity_chunk_id,
            )
            entity_id = row["id"]
            entity_ids_by_name[entity["name"]] = entity_id
            await conn.execute(
                """
                INSERT INTO entity_sources (
                    entity_id, namespace_id, source_path, content_hash, source_chunk_id, updated_at
                ) VALUES ($1::uuid, $2, $3, $4, $5::uuid, NOW())
                ON CONFLICT (entity_id, source_path) DO UPDATE SET
                    namespace_id = EXCLUDED.namespace_id,
                    content_hash = EXCLUDED.content_hash,
                    source_chunk_id = EXCLUDED.source_chunk_id,
                    updated_at = NOW()
                """,
                entity_id,
                namespace_id,
                source_path,
                content_hash,
                entity_chunk_id,
            )

        # In append mode (paginated batches beyond 5,000 edges), resolve any entity
        # names persisted by earlier batches in the same namespace.
        if append and edges:
            missing_names = sorted(
                {name for edge in edges for name in (edge["source"], edge["target"]) if name not in entity_ids_by_name}
            )
            if missing_names:
                existing_rows = await conn.fetch(
                    """
                    SELECT name, id::text AS id
                    FROM entities
                    WHERE namespace_id = $1 AND name = ANY($2::text[])
                    """,
                    namespace_id,
                    missing_names,
                )
                for r in existing_rows:
                    entity_ids_by_name[r["name"]] = r["id"]

        edge_ids: list[int] = []
        for edge in edges:
            src_eid = entity_ids_by_name.get(edge["source"])
            tgt_eid = entity_ids_by_name.get(edge["target"])
            if not src_eid or not tgt_eid:
                continue
            edge_chunk_id = edge.get("source_chunk_id") or source_chunk_id
            edge_weight = float(edge.get("weight", 1.0))
            edge_props: dict[str, Any] = dict(edge.get("properties") or {})
            if edge.get("evidence") is not None:
                edge_props["evidence"] = edge["evidence"]
            if edge.get("object_id") is not None:
                edge_props.setdefault("object_id", edge["object_id"])
            if edge.get("page_number") is not None:
                edge_props.setdefault("page_number", edge["page_number"])
            row = await conn.fetchrow(
                """
                INSERT INTO entity_edges (
                    source_entity_id, target_entity_id, relation, weight, properties, source_chunk_id
                ) VALUES ($1::uuid, $2::uuid, $3, $4, $5::jsonb, $6::uuid)
                ON CONFLICT (source_entity_id, target_entity_id, relation)
                DO UPDATE SET
                    weight = EXCLUDED.weight,
                    properties = COALESCE(entity_edges.properties, '{}'::jsonb) || EXCLUDED.properties,
                    source_chunk_id = COALESCE(EXCLUDED.source_chunk_id, entity_edges.source_chunk_id)
                RETURNING id
                """,
                src_eid,
                tgt_eid,
                edge["relation"],
                edge_weight,
                json.dumps(edge_props),
                edge_chunk_id,
            )
            edge_id = row["id"]
            edge_ids.append(edge_id)
            await conn.execute(
                """
                INSERT INTO entity_edge_sources (
                    edge_id, namespace_id, source_path, content_hash, source_chunk_id, updated_at
                ) VALUES ($1, $2, $3, $4, $5::uuid, NOW())
                ON CONFLICT (edge_id, source_path) DO UPDATE SET
                    namespace_id = EXCLUDED.namespace_id,
                    content_hash = EXCLUDED.content_hash,
                    source_chunk_id = EXCLUDED.source_chunk_id,
                    updated_at = NOW()
                """,
                edge_id,
                namespace_id,
                source_path,
                content_hash,
                edge_chunk_id,
            )

        if not append:
            current_entity_ids = list(entity_ids_by_name.values())
            await conn.execute(
                """
                DELETE FROM entity_sources
                WHERE namespace_id = $1 AND source_path = $2
                  AND NOT (entity_id = ANY($3::uuid[]))
                """,
                namespace_id,
                source_path,
                current_entity_ids,
            )
            removed_edge_rows = await conn.fetch(
                """
                DELETE FROM entity_edge_sources
                WHERE namespace_id = $1 AND source_path = $2
                  AND NOT (edge_id = ANY($3::int[]))
                RETURNING edge_id
                """,
                namespace_id,
                source_path,
                edge_ids,
            )
            removed_edge_ids = [row["edge_id"] for row in removed_edge_rows]
            if removed_edge_ids:
                await conn.execute(
                    """
                    DELETE FROM entity_edges ee
                    WHERE ee.id = ANY($1::int[])
                      AND NOT EXISTS (
                          SELECT 1 FROM entity_edge_sources ees WHERE ees.edge_id = ee.id
                      )
                    """,
                    removed_edge_ids,
                )

        # Publish the hash only after every graph mutation succeeds.
        await conn.execute(
            """
            INSERT INTO structured_graph_sources (namespace_id, source_path, content_hash, updated_at)
            VALUES ($1, $2, $3, NOW())
            ON CONFLICT (namespace_id, source_path) DO UPDATE SET
                content_hash = EXCLUDED.content_hash,
                updated_at = NOW()
            """,
            namespace_id,
            source_path,
            content_hash,
        )
        return {
            "entities_upserted": len(entities),
            "edges_upserted": len(edge_ids),
            "idempotent_noop": False,
        }


def _command_count(status: str) -> int:
    """Extract asyncpg's affected-row count from a command status."""
    return int(status.rsplit(" ", 1)[-1])


async def delete_ltm_source(namespace_id: int, source_path: str) -> dict[str, int | bool]:
    """Atomically remove one source while preserving shared graph ownership."""
    pool = await get_pool()
    async with pool.acquire() as conn, conn.transaction():
        await conn.execute(
            "SELECT pg_advisory_xact_lock(hashtextextended($1::int::text || ':' || $2, 0))",
            namespace_id,
            source_path,
        )
        entity_rows = await conn.fetch(
            """
            SELECT candidate.entity_id::text AS entity_id
            FROM (
                SELECT es.entity_id
                FROM entity_sources es
                WHERE es.namespace_id = $1 AND es.source_path = $2
                UNION
                SELECT e.id
                FROM entities e
                JOIN chunks c ON c.id = e.source_chunk_id
                WHERE c.namespace_id = $1 AND c.source_path = $2
            ) candidate
            """,
            namespace_id,
            source_path,
        )
        edge_rows = await conn.fetch(
            """
            SELECT candidate.edge_id
            FROM (
                SELECT ees.edge_id
                FROM entity_edge_sources ees
                WHERE ees.namespace_id = $1 AND ees.source_path = $2
                UNION
                SELECT ee.id
                FROM entity_edges ee
                JOIN chunks c ON c.id = ee.source_chunk_id
                WHERE c.namespace_id = $1 AND c.source_path = $2
            ) candidate
            """,
            namespace_id,
            source_path,
        )
        candidate_entity_ids = [row["entity_id"] for row in entity_rows]
        candidate_edge_ids = [row["edge_id"] for row in edge_rows]

        edge_sources_deleted = _command_count(
            await conn.execute(
                "DELETE FROM entity_edge_sources WHERE namespace_id = $1 AND source_path = $2",
                namespace_id,
                source_path,
            )
        )
        entity_sources_deleted = _command_count(
            await conn.execute(
                "DELETE FROM entity_sources WHERE namespace_id = $1 AND source_path = $2",
                namespace_id,
                source_path,
            )
        )
        chunks_deleted = _command_count(
            await conn.execute(
                "DELETE FROM chunks WHERE namespace_id = $1 AND source_path = $2",
                namespace_id,
                source_path,
            )
        )
        # SRCH-0039 pre-merge review (NOTE A): remove the exact-bytes row too, so deleting a source
        # cannot orphan or later resurrect a stale evidence_documents row. Same transaction.
        await conn.execute(_ATOMIC_EVIDENCE_DOCUMENT_DELETE_SQL, namespace_id, source_path)
        edges_deleted = _command_count(
            await conn.execute(
                """
                DELETE FROM entity_edges ee
                WHERE ee.id = ANY($1::int[])
                  AND ee.source_chunk_id IS NULL
                  AND NOT EXISTS (
                      SELECT 1 FROM entity_edge_sources ees WHERE ees.edge_id = ee.id
                  )
                """,
                candidate_edge_ids,
            )
        )
        entities_deleted = _command_count(
            await conn.execute(
                """
                DELETE FROM entities e
                WHERE e.id = ANY($1::uuid[])
                  AND NOT EXISTS (
                      SELECT 1 FROM entity_sources es WHERE es.entity_id = e.id
                  )
                  AND e.source_chunk_id IS NULL
                  AND NOT EXISTS (
                      SELECT 1 FROM entity_edges ee
                      WHERE ee.source_entity_id = e.id OR ee.target_entity_id = e.id
                  )
                """,
                candidate_entity_ids,
            )
        )
        # A node that another source still names stays, but only as the bare reference that source wrote:
        # title, status and people came from the source deleted here.
        await conn.execute(
            """
            UPDATE entities e
            SET description = NULL,
                properties = jsonb_build_object('muneral_id', e.properties->'muneral_id'),
                updated_at = NOW()
            WHERE e.id = ANY($1::uuid[])
              AND e.namespace_id = $2
              AND e.properties ? 'muneral_id'
              AND e.properties->>'source_ref' = $3
            """,
            candidate_entity_ids,
            namespace_id,
            source_path,
        )
        # The structured hash is the committed source marker. Remove it only
        # after every associated graph/chunk mutation has succeeded.
        hashes_deleted = _command_count(
            await conn.execute(
                "DELETE FROM structured_graph_sources WHERE namespace_id = $1 AND source_path = $2",
                namespace_id,
                source_path,
            )
        )
        counts = {
            "chunks_deleted": chunks_deleted,
            "entity_sources_deleted": entity_sources_deleted,
            "edge_sources_deleted": edge_sources_deleted,
            "edges_deleted": edges_deleted,
            "entities_deleted": entities_deleted,
        }
        return {**counts, "idempotent_noop": not any((*counts.values(), hashes_deleted))}


async def delete_by_source(source_path: str, namespace_id: int) -> int:
    """Delete one source under the replacement lock; return the deleted count.

    This serializes deletion with source replacement. It does not identify an
    earlier generation or restore the source state that preceded a replacement.
    """
    pool = await get_pool()
    async with pool.acquire() as conn, conn.transaction():
        await conn.execute(
            "SELECT pg_advisory_xact_lock(hashtextextended($1::int::text || ':' || $2, 0))",
            namespace_id,
            source_path,
        )
        result = await conn.execute(
            "DELETE FROM chunks WHERE namespace_id=$1 AND source_path=$2",
            namespace_id,
            source_path,
        )
        # SRCH-0039 pre-merge review (NOTE A): drop the exact-bytes row in the same transaction so a
        # source delete/re-create can't leave a stale evidence_documents row behind.
        await conn.execute(_ATOMIC_EVIDENCE_DOCUMENT_DELETE_SQL, namespace_id, source_path)
        return int(result.split()[-1])


# ARAS-0057: ordered maturity floors for pre-ranking filtering.
# The floor is inclusive — draft admits draft, validated, production;
# validated admits validated, production; production admits only production.
_MATURITY_FLOOR_MAP: dict[str, list[str]] = {
    "draft": ["draft", "validated", "production"],
    "validated": ["validated", "production"],
    "production": ["production"],
}


def _maturity_values_for_floor(floor: str) -> list[str]:
    """Return the permitted maturity values for a floor.
    Never rely on lexical string comparison."""
    if floor not in _MATURITY_FLOOR_MAP:
        raise ValueError(f"Unknown maturity floor: {floor!r}")
    return _MATURITY_FLOOR_MAP[floor]


def _maturity_clause_and_param(maturity: str | None, param_idx: int) -> tuple[str, list[str] | None]:
    """Build a parameterized ``metadata->>'maturity' = ANY($N::text[])``
    clause and its bound values, or empty-string/None when no floor is set."""
    if maturity is None:
        return "", None
    return (
        f"AND c.metadata->>'maturity' = ANY(${param_idx}::text[])",
        _maturity_values_for_floor(maturity),
    )


def _generation_cte(generation: GenerationEligibility | None, start_index: int) -> tuple[str, list[Any]]:
    """KB-CONS-01-N: ``("", [])`` for ordinary namespaces, else the ``eligible`` CTE fragment + its params."""
    if generation is None:
        return "", []
    return eligibility_cte(generation, start_index)


# First to last page of a chunk; a last page before the first one counts as one page.
PAGE_RANGE_SQL = (
    "int4range((metadata->>'page_start')::int, "
    "GREATEST((metadata->>'page_start')::int, (metadata->>'page_end')::int), '[]')"
)


def _build_hybrid_filter_clauses(
    *,
    start_idx: int,
    maturity: str | None = None,
    project: str | None = None,
    source_type: str | None = None,
    package_id: str | None = None,
    book_id: str | None = None,
    object_types: list[str] | None = None,
    page_min: int | None = None,
    page_max: int | None = None,
    include_damaged: bool = False,
) -> tuple[str, list[Any]]:
    """Build parameterized WHERE clauses applied identically across every candidate CTE.

    `metadata ? '<key>'` repeats the condition of the partial index on that key (migration 008): PostgreSQL does not
    conclude it from the comparison and would read every chunk of the namespace.
    """
    clauses: list[str] = []
    params: list[Any] = []
    idx = start_idx

    if not include_damaged:
        clauses.append("AND COALESCE(c.metadata->>'quality_status', '') != 'DAMAGED'")

    if maturity is not None:
        clauses.append(f"AND c.metadata->>'maturity' = ANY(${idx}::text[])")
        params.append(_maturity_values_for_floor(maturity))
        idx += 1

    if project is not None:
        clauses.append(
            f"AND c.project_id = (SELECT p.id FROM projects p WHERE p.namespace_id = $2 AND p.name = ${idx})"
        )
        params.append(project)
        idx += 1

    if source_type is not None:
        clauses.append(f"AND c.source_type = ${idx}")
        params.append(source_type)
        idx += 1

    if package_id is not None:
        clauses.append(f"AND c.metadata ? 'package_id' AND c.metadata->>'package_id' = ${idx}")
        params.append(package_id)
        idx += 1

    if book_id is not None:
        clauses.append(f"AND c.metadata ? 'book_id' AND c.metadata->>'book_id' = ${idx}")
        params.append(book_id)
        idx += 1

    if object_types:
        clauses.append(f"AND c.metadata ? 'object_type' AND c.metadata->>'object_type' = ANY(${idx}::text[])")
        params.append(list(object_types))
        idx += 1

    if page_min is not None or page_max is not None:
        # The expression and the condition are those of idx_chunks_meta_pages, else PostgreSQL cannot use it.
        clauses.append(
            "AND c.metadata->>'page_start' IS NOT NULL AND "
            + PAGE_RANGE_SQL.replace("metadata", "c.metadata")
            + f" && int4range(${idx}::int, ${idx + 1}::int, '[]')"
        )
        params.extend([page_min, page_max])
        idx += 2

    return ("\n                      ".join(clauses), params)


def _dense_arm_cte(arm_rel: str, where_sql: str, *, exact: bool) -> str:
    """The meaning arm: `semantic_near` picks the nearest chunks, `semantic` ranks them.

    `+ 0` on the distance takes the HNSW index out of the plan, so the filtered rows are ranked exactly.
    The ranking sorts the materialized rows again: a relaxed iterative scan may return them slightly out
    of order, and PostgreSQL 17+ would otherwise trust the order of the materialized rows.
    """
    distance = "(c.embedding_dense <=> $1) + 0" if exact else "c.embedding_dense <=> $1"
    return f"""semantic_near AS MATERIALIZED (
                    SELECT c.id, c.embedding_dense <=> $1 AS distance
                    FROM {arm_rel} c
                    WHERE c.namespace_id = $2
                      AND c.embedding_dense IS NOT NULL
                      {where_sql}
                    ORDER BY {distance}, c.id ASC
                    LIMIT $3
                ),
                semantic AS (
                    SELECT n.id, ROW_NUMBER() OVER (ORDER BY n.distance + 0, n.id ASC) AS rank
                    FROM semantic_near n
                )"""


async def _few_rows(conn: asyncpg.Connection, namespace_id: int, where_sql: str, filter_params: list[Any]) -> bool:
    """True when the filtered set is small enough to rank exactly. The count stops one past the limit.

    `where_sql` must number its parameters from $3; $2 is the namespace, as in the search queries.
    """
    cap = settings.search_dense_exact_max_rows
    count = await conn.fetchval(
        f"""
        SELECT count(*) FROM (
            SELECT 1 FROM chunks c
            WHERE c.namespace_id = $2
              AND c.embedding_dense IS NOT NULL
              {where_sql}
            LIMIT $1
        ) AS capped
        """,
        cap + 1,
        namespace_id,
        *filter_params,
    )
    return count <= cap


async def _fetch_complete(
    conn: asyncpg.Connection,
    build_sql: Callable[[bool], str],
    params: list[Any],
    *,
    exact: bool,
    wanted: int,
) -> list[Any]:
    """Run a search; if the index scan stopped before the meaning arm was full, rank exactly instead.

    The index path is taken only when more than `search_dense_exact_max_rows` rows match, so a short arm
    means the scan hit `hnsw.max_scan_tuples` or its memory bound, never that the rows do not exist.
    """
    rows = await conn.fetch(build_sql(exact), *params)
    if exact:
        return rows
    found = rows[0]["dense_rows"] if rows else 0
    if found >= min(wanted, settings.search_dense_exact_max_rows):
        return rows
    logger.warning("meaning search: index scan gave %d of %d rows, ranking exactly instead", found, wanted)
    return await conn.fetch(build_sql(True), *params)


def _wide_sparse_cte(arm_rel: str, where_sql: str) -> str:
    """The word-vector arm for a search that keeps a large part of the namespace.

    Scores are summed from the postings alone; chunks are then read from the best score down until `$3` of them
    pass, however far that is: no limit stands before the filters. The other form reads one chunk per posting.
    Same order (score, then chunk id). Both forms add `real` values in an order that PostgreSQL chooses, so
    chunks whose sums are one float step (1.5e-8) apart can change places between the two.
    The lookup sees the chunk id alone and the filters stand outside it, so PostgreSQL can only take the primary
    key there, never an index of a filter once per chunk.
    """
    return f"""sparse_scored AS MATERIALIZED (
                    SELECT sp.chunk_id AS id, SUM(sp.weight * sq.q_weight) AS sparse_score
                    FROM sparse_postings sp
                    JOIN sparse_query sq ON sq.token = sp.token
                    WHERE sp.namespace_id = $2
                    GROUP BY sp.chunk_id
                ),
                sparse_match AS (
                    SELECT kept.id, ROW_NUMBER() OVER (
                        ORDER BY kept.sparse_score DESC, kept.id ASC
                    ) AS rank
                    FROM (
                        SELECT o.id, o.sparse_score
                        FROM (SELECT s.id, s.sparse_score FROM sparse_scored s ORDER BY s.sparse_score DESC, s.id ASC) o
                        CROSS JOIN LATERAL (SELECT x.* FROM {arm_rel} x WHERE x.id = o.id OFFSET 0) c
                        WHERE c.namespace_id = $2
                          {where_sql}
                        ORDER BY o.sparse_score DESC, o.id ASC
                        LIMIT $3
                    ) AS kept
                ),"""


def _narrow_sparse_cte(arm_rel: str, where_sql: str) -> str:
    """The word-vector arm for a narrow set: PostgreSQL may start from the few chunks that pass the filters."""
    return f"""sparse_match AS (
                    SELECT scored.id, ROW_NUMBER() OVER (
                        ORDER BY scored.sparse_score DESC, scored.id ASC
                    ) AS rank
                    FROM (
                        SELECT sp.chunk_id AS id, SUM(sp.weight * sq.q_weight) AS sparse_score
                        FROM sparse_postings sp
                        JOIN sparse_query sq ON sq.token = sp.token
                        JOIN {arm_rel} c ON c.id = sp.chunk_id
                        WHERE sp.namespace_id = $2
                          AND c.namespace_id = $2
                          {where_sql}
                        GROUP BY sp.chunk_id
                    ) AS scored
                    ORDER BY scored.sparse_score DESC, scored.id ASC
                    LIMIT $3
                ),"""


# Unfiltered sets (namespace and condition, never a value or a search text) that had more than
# `search_dense_exact_max_rows` rows when last counted. It only moves the next count from before the search to
# beside it: the count is still made for every search and still decides what is returned.
_counted_many: set[tuple[int, str]] = set()


async def _count_beside(pool: asyncpg.Pool, namespace_id: int, where_sql: str) -> bool:
    async with pool.acquire() as conn:
        return await _few_rows(conn, namespace_id, where_sql, [])


async def _search_rows(
    pool: asyncpg.Pool,
    namespace_id: int,
    where_sql: str,
    filter_params: list[Any],
    make_sql: Callable[[bool], Callable[[bool], str]],
    params: list[Any],
    *,
    generation: GenerationEligibility | None,
    wanted: int,
) -> list[Any]:
    """Count the filtered set and search it. `make_sql(counted_few)` gives the `build_sql(exact)` to use.

    A set that was large at the last count is searched and counted at the same time, on two connections of which
    neither waits while holding the other. If the count now says small, the search is made again, exactly.
    """
    key = None if filter_params or generation is not None else (namespace_id, where_sql)
    if key in _counted_many:
        counting = asyncio.create_task(_count_beside(pool, namespace_id, where_sql))
        build_sql = make_sql(False)
        try:
            async with acquire_search_connection(pool, dense_wanted=wanted) as conn:
                rows = await _fetch_complete(conn, build_sql, params, exact=False, wanted=wanted)
            few = await counting
        finally:
            counting.cancel()  # no effect on a finished count
        if few:
            _counted_many.discard(key)
            async with acquire_search_connection(pool, dense_wanted=wanted) as conn:
                rows = await conn.fetch(make_sql(True)(True), *params)  # the SQL a small set gets
        return rows
    async with acquire_search_connection(pool, dense_wanted=wanted) as conn:
        # An eligible generation is a materialized relation: no index, always exact.
        exact = generation is not None or await _few_rows(conn, namespace_id, where_sql, filter_params)
        if key is not None and not exact:
            _counted_many.add(key)
        return await _fetch_complete(conn, make_sql(exact), params, exact=exact, wanted=wanted)


async def hybrid_search(
    query_embedding: list[float],
    query_text: str,
    namespace_id: int,
    limit: int = 10,
    query_sparse: dict[str, float] | None = None,
    fetch_multiplier: int = 3,
    return_pool: bool = False,
    maturity: str | None = None,
    generation: GenerationEligibility | None = None,
    project: str | None = None,
    source_type: str | None = None,
    package_id: str | None = None,
    book_id: str | None = None,
    object_types: list[str] | None = None,
    page_min: int | None = None,
    page_max: int | None = None,
    include_damaged: bool = False,
) -> list[SearchResult]:
    """Hybrid search: dense cosine + indexed sparse lexical + FTS with RRF ranking.

    When query_sparse is provided, uses 3-way RRF (dense + indexed sparse_postings + FTS).
    Otherwise falls back to 2-way RRF (dense + FTS).

    S2.1: sparse lookup scans only `sparse_postings` entries matching query tokens via
    `idx_sparse_postings_lookup(namespace_id, token, weight DESC)` instead of an O(N)
    full scan over `sparse_vectors`.

    S2.2: `project`, `source_type`, `package_id`, `book_id`, `object_types`, `page_min`,
    `page_max`, and `maturity` are applied uniformly inside every candidate CTE before LIMIT.
    """
    arm_rel = "chunks" if generation is None else "eligible"
    pool = await get_pool()
    vector = np.array(query_embedding, dtype=np.float32)
    fetch_limit = limit * fetch_multiplier
    build_filters = partial(
        _build_hybrid_filter_clauses,
        maturity=maturity,
        project=project,
        source_type=source_type,
        package_id=package_id,
        book_id=book_id,
        object_types=object_types,
        page_min=page_min,
        page_max=page_max,
        include_damaged=include_damaged,
    )
    # SQL $5 target: full pool for reranker, or final limit otherwise
    sql_final_limit = fetch_limit if return_pool else limit

    if query_sparse:
        # 3-way RRF: dense + indexed sparse_postings + FTS
        sparse_tokens = list(query_sparse.keys())
        sparse_vals = [float(v) for v in query_sparse.values()]
        count_sql, count_params = build_filters(start_idx=3)
        filter_sql, filter_params = build_filters(start_idx=8)
        params: list[Any] = [
            vector,
            namespace_id,
            fetch_limit,
            query_text,
            sql_final_limit,
            sparse_tokens,
            sparse_vals,
            *filter_params,
        ]
        gen_cte, gen_params = _generation_cte(generation, len(params) + 1)
        params.extend(gen_params)

        def make_sql(counted_few: bool) -> Callable[[bool], str]:
            # Wide: the filters keep a large part of the namespace. A package or a book never counts as wide;
            # a page range on its own does, even when it holds fewer rows than the cap.
            pages_only = (page_min is not None or page_max is not None) and not (
                maturity or project or source_type or object_types
            )
            wide = generation is None and package_id is None and book_id is None and (pages_only or not counted_few)
            sparse_cte = _wide_sparse_cte if wide else _narrow_sparse_cte

            def build_sql(exact: bool) -> str:
                return f"""
                WITH {gen_cte}{_dense_arm_cte(arm_rel, filter_sql, exact=exact)},
                fulltext AS (
                    SELECT c.id, ROW_NUMBER() OVER (
                        ORDER BY ts_rank_cd(c.textsearch_ru, plainto_tsquery('russian', $4))
                               + ts_rank_cd(c.textsearch_en, plainto_tsquery('english', $4)) DESC,
                                 c.id ASC
                    ) AS rank
                    FROM {arm_rel} c
                    WHERE c.namespace_id = $2
                      AND (c.textsearch_ru @@ plainto_tsquery('russian', $4)
                           OR c.textsearch_en @@ plainto_tsquery('english', $4))
                      {filter_sql}
                    ORDER BY ts_rank_cd(c.textsearch_ru, plainto_tsquery('russian', $4))
                             + ts_rank_cd(c.textsearch_en, plainto_tsquery('english', $4)) DESC,
                               c.id ASC
                    LIMIT $3
                ),
                sparse_query AS (
                    SELECT q.token, q.q_weight
                    FROM unnest($6::text[], $7::real[]) AS q(token, q_weight)
                ),
                {sparse_cte(arm_rel, filter_sql)}
                ranked AS (
                    SELECT
                        COALESCE(s.id, COALESCE(f.id, sp.id)) AS chunk_id,
                        COALESCE(1.0 / (60 + s.rank), 0.0)
                            + COALESCE(1.0 / (60 + f.rank), 0.0)
                            + COALESCE(1.0 / (60 + sp.rank), 0.0) AS rrf_score
                    FROM semantic s
                    FULL OUTER JOIN fulltext f ON s.id = f.id
                    FULL OUTER JOIN sparse_match sp ON COALESCE(s.id, f.id) = sp.id
                    ORDER BY rrf_score DESC, chunk_id ASC
                    LIMIT $5
                )
                SELECT
                    r.chunk_id, r.rrf_score,
                    c.content, c.source_path, c.source_type, c.chunk_index,
                    c.metadata, n.name AS namespace_name,
                    p.name AS project_name,
                    (SELECT count(*) FROM semantic) AS dense_rows
                FROM ranked r
                JOIN chunks c ON c.id = r.chunk_id
                JOIN namespaces n ON n.id = c.namespace_id
                LEFT JOIN projects p ON p.id = c.project_id
                ORDER BY r.rrf_score DESC, r.chunk_id ASC
                """

            return build_sql

        rows = await _search_rows(
            pool, namespace_id, count_sql, count_params, make_sql, params, generation=generation, wanted=fetch_limit
        )
    else:
        # 2-way RRF: dense + FTS (backward-compatible)
        count_sql, count_params = build_filters(start_idx=3)
        filter_sql, filter_params = build_filters(start_idx=6)
        params = [
            vector,
            namespace_id,
            fetch_limit,
            query_text,
            sql_final_limit,
            *filter_params,
        ]
        gen_cte, gen_params = _generation_cte(generation, len(params) + 1)
        params.extend(gen_params)

        def make_sql(counted_few: bool) -> Callable[[bool], str]:
            def build_sql(exact: bool) -> str:
                return f"""
                WITH {gen_cte}{_dense_arm_cte(arm_rel, filter_sql, exact=exact)},
                fulltext AS (
                    SELECT c.id, ROW_NUMBER() OVER (
                        ORDER BY ts_rank_cd(c.textsearch_ru, plainto_tsquery('russian', $4))
                               + ts_rank_cd(c.textsearch_en, plainto_tsquery('english', $4)) DESC,
                                 c.id ASC
                    ) AS rank
                    FROM {arm_rel} c
                    WHERE c.namespace_id = $2
                      AND (c.textsearch_ru @@ plainto_tsquery('russian', $4)
                           OR c.textsearch_en @@ plainto_tsquery('english', $4))
                      {filter_sql}
                    ORDER BY ts_rank_cd(c.textsearch_ru, plainto_tsquery('russian', $4))
                             + ts_rank_cd(c.textsearch_en, plainto_tsquery('english', $4)) DESC,
                               c.id ASC
                    LIMIT $3
                ),
                ranked AS (
                    SELECT
                        COALESCE(s.id, f.id) AS chunk_id,
                        COALESCE(1.0 / (60 + s.rank), 0.0)
                            + COALESCE(1.0 / (60 + f.rank), 0.0) AS rrf_score
                    FROM semantic s
                    FULL OUTER JOIN fulltext f ON s.id = f.id
                    ORDER BY rrf_score DESC, chunk_id ASC
                    LIMIT $5
                )
                SELECT
                    r.chunk_id, r.rrf_score,
                    c.content, c.source_path, c.source_type, c.chunk_index,
                    c.metadata, n.name AS namespace_name,
                    p.name AS project_name,
                    (SELECT count(*) FROM semantic) AS dense_rows
                FROM ranked r
                JOIN chunks c ON c.id = r.chunk_id
                JOIN namespaces n ON n.id = c.namespace_id
                LEFT JOIN projects p ON p.id = c.project_id
                ORDER BY r.rrf_score DESC, r.chunk_id ASC
                """

            return build_sql

        rows = await _search_rows(
            pool, namespace_id, count_sql, count_params, make_sql, params, generation=generation, wanted=fetch_limit
        )

    results = []
    for row in rows:
        meta = json.loads(row["metadata"]) if isinstance(row["metadata"], str) else dict(row["metadata"] or {})
        source_id, content_hash = doc_fields_from_metadata(meta)
        results.append(
            SearchResult(
                chunk_id=str(row["chunk_id"]),
                content=row["content"],
                source_path=row["source_path"],
                source_type=row["source_type"],
                chunk_index=row["chunk_index"],
                score=float(row["rrf_score"]),
                namespace=row["namespace_name"],
                project=row["project_name"],
                metadata=meta,
                heading_hierarchy=meta.get("heading_hierarchy", []),
                source_id=source_id,
                content_hash=content_hash,
            )
        )
    return results


@dataclass(frozen=True)
class EdgeWriteResult:
    """What an `insert_edges` call actually did to the table (A2-308).

    `created` used to be the number of edges the caller handed in that survived the
    namespace filter — it was incremented after the statement ran, so an upsert that
    changed nothing still counted. A run that inserted zero rows reported `created: 5`,
    which made idempotence unprovable from the API response.
    """

    created: int = 0
    updated: int = 0
    out_of_scope: int = 0
    conflicts: tuple[str, ...] = ()

    @property
    def written(self) -> int:
        return self.created + self.updated


async def insert_edges(
    edges: list[dict[str, Any]], allowed_namespace_ids: frozenset[int] | None = None
) -> EdgeWriteResult:
    """Batch upsert graph edges, reporting exactly what happened to each row.

    Ownership: `created_by` is the tag `delete_edges_by_creator` retires edges by, so an
    upsert from a DIFFERENT creator is refused rather than resolved silently. Overwriting
    would make the row unreachable by its real writer's retirement pass; ignoring the
    difference would leave the previous owner's tag on a weight somebody else wrote. Both
    are silent; the refusal is reported in `conflicts`.
    """
    if not edges:
        return EdgeWriteResult()
    pool = await get_pool()
    created = 0
    updated = 0
    out_of_scope = 0
    conflicts: list[str] = []
    async with pool.acquire() as conn:
        for edge in edges:
            if allowed_namespace_ids is not None:
                permitted = await conn.fetchval(
                    """
                    SELECT NOT EXISTS (
                        SELECT 1
                        FROM unnest($1::uuid[]) requested(id)
                        LEFT JOIN chunks c
                          ON c.id = requested.id
                         AND c.namespace_id = ANY($2::int[])
                        WHERE c.id IS NULL
                    )
                    """,
                    [edge["source_chunk_id"], edge["target_chunk_id"]],
                    sorted(allowed_namespace_ids),
                )
                if not permitted:
                    out_of_scope += 1
                    continue
            # `xmax = 0` distinguishes a genuine INSERT from the UPDATE branch of the
            # upsert — the only way to tell them apart in one round trip.
            row = await conn.fetchrow(
                """
                INSERT INTO graph_edges (source_chunk_id, target_chunk_id, edge_type, weight, created_by)
                VALUES ($1::uuid, $2::uuid, $3, $4, $5)
                ON CONFLICT (source_chunk_id, target_chunk_id, edge_type)
                DO UPDATE SET weight = EXCLUDED.weight
                WHERE graph_edges.created_by = EXCLUDED.created_by
                RETURNING (xmax = 0) AS was_insert
                """,
                edge["source_chunk_id"],
                edge["target_chunk_id"],
                edge["edge_type"],
                edge.get("weight", 1.0),
                edge.get("created_by", "dreamer"),
            )
            if row is None:
                # The DO UPDATE ... WHERE was false: the row exists under another creator.
                conflicts.append(f"{edge['source_chunk_id']}->{edge['target_chunk_id']}:{edge['edge_type']}")
            elif row["was_insert"]:
                created += 1
            else:
                updated += 1
    return EdgeWriteResult(created=created, updated=updated, out_of_scope=out_of_scope, conflicts=tuple(conflicts))


async def get_edges_for_chunk(
    chunk_id: str, allowed_namespace_ids: frozenset[int] | None = None
) -> list[dict[str, Any]]:
    """Get all edges (inbound + outbound) for a chunk."""
    pool = await get_pool()
    async with pool.acquire() as conn:
        if allowed_namespace_ids is None:
            rows = await conn.fetch(
                """
            SELECT id, source_chunk_id::text, target_chunk_id::text,
                   edge_type, weight, created_by, created_at::text
            FROM graph_edges
            WHERE source_chunk_id = $1::uuid OR target_chunk_id = $1::uuid
            ORDER BY created_at DESC
                """,
                chunk_id,
            )
        else:
            rows = await conn.fetch(
                """
                SELECT g.id, g.source_chunk_id::text, g.target_chunk_id::text,
                       g.edge_type, g.weight, g.created_by, g.created_at::text
                FROM graph_edges g
                JOIN chunks requested
                  ON requested.id = $1::uuid
                 AND requested.namespace_id = ANY($2::int[])
                JOIN chunks source ON source.id = g.source_chunk_id
                JOIN chunks target ON target.id = g.target_chunk_id
                WHERE (g.source_chunk_id = requested.id OR g.target_chunk_id = requested.id)
                  AND source.namespace_id = ANY($2::int[])
                  AND target.namespace_id = ANY($2::int[])
                ORDER BY g.created_at DESC
                """,
                chunk_id,
                sorted(allowed_namespace_ids),
            )
    return [dict(r) for r in rows]


async def delete_edges_by_creator(created_by: str, namespace_id: int | None = None) -> int:
    """Delete edges created by a specific agent. Optional namespace filter."""
    pool = await get_pool()
    async with pool.acquire() as conn:
        if namespace_id is not None:
            result = await conn.execute(
                """
                DELETE FROM graph_edges g
                USING chunks source, chunks target
                WHERE g.source_chunk_id = source.id
                  AND g.target_chunk_id = target.id
                  AND g.created_by = $1
                  AND source.namespace_id = $2
                  AND target.namespace_id = $2
                """,
                created_by,
                namespace_id,
            )
        else:
            result = await conn.execute(
                "DELETE FROM graph_edges WHERE created_by = $1",
                created_by,
            )
        return int(result.split()[-1])


async def find_similar_pairs(namespace_id: int, threshold: float = 0.92, limit: int = 50) -> list[dict[str, Any]]:
    """Find chunk pairs with cosine similarity > threshold within a namespace."""
    pool = await get_pool()
    async with pool.acquire() as conn:
        rows = await conn.fetch(
            """
            SELECT
                a.id::text AS chunk_id_a,
                b.id::text AS chunk_id_b,
                1 - (a.embedding_dense <=> b.embedding_dense) AS similarity,
                a.source_path AS source_path_a,
                b.source_path AS source_path_b,
                LEFT(a.content, 200) AS content_a,
                LEFT(b.content, 200) AS content_b
            FROM chunks a
            JOIN chunks b ON a.id < b.id
                AND a.namespace_id = b.namespace_id
                AND a.source_path != b.source_path
            WHERE a.namespace_id = $1
              AND a.embedding_dense IS NOT NULL
              AND b.embedding_dense IS NOT NULL
              AND 1 - (a.embedding_dense <=> b.embedding_dense) > $2
            ORDER BY similarity DESC
            LIMIT $3
            """,
            namespace_id,
            threshold,
            limit,
        )
    return [dict(r) for r in rows]


async def get_orphan_chunks(namespace_id: int, limit: int = 50) -> list[dict[str, Any]]:
    """Find chunks with zero graph edges."""
    pool = await get_pool()
    async with pool.acquire() as conn:
        rows = await conn.fetch(
            """
            SELECT
                c.id::text AS chunk_id,
                c.source_path,
                0 AS edge_count,
                c.created_at::text
            FROM chunks c
            LEFT JOIN graph_edges g_out ON g_out.source_chunk_id = c.id
            LEFT JOIN graph_edges g_in ON g_in.target_chunk_id = c.id
            WHERE c.namespace_id = $1
              AND g_out.id IS NULL
              AND g_in.id IS NULL
            ORDER BY c.created_at ASC
            LIMIT $2
            """,
            namespace_id,
            limit,
        )
    return [dict(r) for r in rows]


async def find_stale_chunks(namespace_id: int, stale_days: int = 90, limit: int = 50) -> list[dict[str, Any]]:
    """Find chunks not updated in stale_days days."""
    pool = await get_pool()
    async with pool.acquire() as conn:
        rows = await conn.fetch(
            """
            SELECT
                c.id::text AS chunk_id,
                c.source_path,
                EXTRACT(DAY FROM NOW() - c.updated_at)::int AS days_since_update,
                COUNT(g.id)::int AS edge_count
            FROM chunks c
            LEFT JOIN graph_edges g ON g.source_chunk_id = c.id OR g.target_chunk_id = c.id
            WHERE c.namespace_id = $1
              AND c.updated_at < NOW() - MAKE_INTERVAL(days => $2)
            GROUP BY c.id, c.source_path, c.updated_at
            ORDER BY c.updated_at ASC
            LIMIT $3
            """,
            namespace_id,
            stale_days,
            limit,
        )
    return [dict(r) for r in rows]


async def get_edge_stats(namespace_id: int | None = None) -> dict[str, Any]:
    """Edge statistics: total count, breakdown by type."""
    pool = await get_pool()
    async with pool.acquire() as conn:
        if namespace_id is not None:
            total = await conn.fetchval(
                """
                SELECT COUNT(*)::int FROM graph_edges g
                JOIN chunks c ON g.source_chunk_id = c.id
                WHERE c.namespace_id = $1
                """,
                namespace_id,
            )
            by_type = await conn.fetch(
                """
                SELECT g.edge_type, COUNT(*)::int AS count,
                       AVG(g.weight)::real AS avg_weight
                FROM graph_edges g
                JOIN chunks c ON g.source_chunk_id = c.id
                WHERE c.namespace_id = $1
                GROUP BY g.edge_type ORDER BY count DESC
                """,
                namespace_id,
            )
        else:
            total = await conn.fetchval("SELECT COUNT(*)::int FROM graph_edges")
            by_type = await conn.fetch(
                """
                SELECT edge_type, COUNT(*)::int AS count,
                       AVG(weight)::real AS avg_weight
                FROM graph_edges GROUP BY edge_type ORDER BY count DESC
                """
            )
    return {
        "total_edges": total or 0,
        "by_type": [dict(r) for r in by_type],
    }


async def get_namespaces(namespace_ids: frozenset[int]) -> list[NamespaceInfo]:
    """List namespaces within namespace_ids, with chunk counts. Empty set -> empty result
    (SRCH-0023 V-AC-6 — never enumerate outside the caller's allowed-set)."""
    pool = await get_pool()
    async with pool.acquire() as conn:
        rows = await conn.fetch(
            """
            SELECT n.id, n.name, n.description,
                   COUNT(c.id)::int AS chunk_count
            FROM namespaces n
            LEFT JOIN chunks c ON c.namespace_id = n.id
            WHERE n.id = ANY($1::int[])
            GROUP BY n.id, n.name, n.description
            ORDER BY n.name
            """,
            list(namespace_ids),
        )
    return [
        NamespaceInfo(id=r["id"], name=r["name"], description=r["description"], chunk_count=r["chunk_count"])
        for r in rows
    ]


async def get_stats(namespace_ids: frozenset[int]) -> dict[str, Any]:
    """Get index statistics scoped to namespace_ids. Empty set -> zeroed stats
    (SRCH-0023 V-AC-6 — never enumerate outside the caller's allowed-set)."""
    pool = await get_pool()
    ns_id_list = list(namespace_ids)
    async with pool.acquire() as conn:
        total_chunks = await conn.fetchval(
            "SELECT COUNT(*)::int FROM chunks WHERE namespace_id = ANY($1::int[])", ns_id_list
        )
        total_namespaces = await conn.fetchval(
            "SELECT COUNT(*)::int FROM namespaces WHERE id = ANY($1::int[])", ns_id_list
        )
        total_projects = await conn.fetchval(
            "SELECT COUNT(*)::int FROM projects WHERE namespace_id = ANY($1::int[])", ns_id_list
        )
        ns_rows = await conn.fetch(
            """
            SELECT n.name,
                   COUNT(c.id)::int AS chunk_count,
                   COUNT(DISTINCT c.project_id)::int AS project_count
            FROM namespaces n
            LEFT JOIN chunks c ON c.namespace_id = n.id
            WHERE n.id = ANY($1::int[])
            GROUP BY n.name
            ORDER BY n.name
            """,
            ns_id_list,
        )
    return {
        "total_chunks": total_chunks or 0,
        "total_namespaces": total_namespaces or 0,
        "total_projects": total_projects or 0,
        "namespaces": [
            NamespaceStats(name=r["name"], chunk_count=r["chunk_count"], project_count=r["project_count"])
            for r in ns_rows
        ],
    }


async def get_chunks_by_source_path(
    source_path: str,
    namespace_id: int | None = None,
    include_content: bool = True,
    include_metadata: bool = True,
    limit: int | None = None,
    offset: int = 0,
) -> list[ChunkLookupResult]:
    """Lookup chunks by source_path. Returns chunk info ordered by source_path, chunk_index."""
    preview_expr = "LEFT(content, 200) AS content_preview" if include_content else "'' AS content_preview"
    if include_metadata:
        hash_expr = "content_hash"
        meta_expr = "metadata"
    else:
        hash_expr = (
            "COALESCE("
            "NULLIF(metadata->'section'->>'doc_content_hash', ''), "
            "NULLIF(metadata->>'content_hash', ''), "
            "content_hash"
            ") AS content_hash"
        )
        meta_expr = "'{}'::jsonb AS metadata"
    conditions = ["source_path = $1"]
    params: list[Any] = [source_path]
    if namespace_id is not None:
        params.append(namespace_id)
        conditions.append(f"namespace_id = ${len(params)}")
    where_clause = " AND ".join(conditions)
    pagination = ""
    if limit is not None:
        params.append(limit)
        pagination += f"\n            LIMIT ${len(params)}"
    if offset > 0:
        params.append(offset)
        pagination += f"\n            OFFSET ${len(params)}"
    pool = await get_pool()
    async with pool.acquire() as conn:
        rows = await conn.fetch(
            f"""
            SELECT id::text AS chunk_id, chunk_index, source_type, source_path,
                   {preview_expr}, {hash_expr}, {meta_expr}
            FROM chunks
            WHERE {where_clause}
            ORDER BY source_path, chunk_index{pagination}
            """,
            *params,
        )
    return [
        _row_to_chunk_lookup(row, include_content=include_content, include_metadata=include_metadata) for row in rows
    ]


async def get_chunks_by_package_id(
    package_id: str,
    namespace_id: int | None = None,
    source_path: str | None = None,
    include_content: bool = True,
    include_metadata: bool = True,
    limit: int | None = None,
    offset: int = 0,
) -> list[ChunkLookupResult]:
    """Lookup chunks by metadata->>'package_id' (and optional namespace_id / source_path)."""
    preview_expr = "LEFT(content, 200) AS content_preview" if include_content else "'' AS content_preview"
    if include_metadata:
        hash_expr = "content_hash"
        meta_expr = "metadata"
    else:
        hash_expr = (
            "COALESCE("
            "NULLIF(metadata->'section'->>'doc_content_hash', ''), "
            "NULLIF(metadata->>'content_hash', ''), "
            "content_hash"
            ") AS content_hash"
        )
        meta_expr = "'{}'::jsonb AS metadata"
    conditions = ["metadata->>'package_id' = $1"]
    params: list[Any] = [package_id]
    if namespace_id is not None:
        params.append(namespace_id)
        conditions.append(f"namespace_id = ${len(params)}")
    if source_path is not None:
        params.append(source_path)
        conditions.append(f"source_path = ${len(params)}")
    where_clause = " AND ".join(conditions)
    pagination = ""
    if limit is not None:
        params.append(limit)
        pagination += f"\n            LIMIT ${len(params)}"
    if offset > 0:
        params.append(offset)
        pagination += f"\n            OFFSET ${len(params)}"
    pool = await get_pool()
    async with pool.acquire() as conn:
        rows = await conn.fetch(
            f"""
            SELECT id::text AS chunk_id, chunk_index, source_type, source_path,
                   {preview_expr}, {hash_expr}, {meta_expr}
            FROM chunks
            WHERE {where_clause}
            ORDER BY source_path, chunk_index{pagination}
            """,
            *params,
        )
    return [
        _row_to_chunk_lookup(row, include_content=include_content, include_metadata=include_metadata) for row in rows
    ]


def _resolve_chunk_content_hash(row: Any, meta: dict[str, Any]) -> str | None:
    """Resolve the document/chunk content_hash for readback verification.

    Prefers ``metadata.section.doc_content_hash`` (the whole-document sha256 stamped at
    ingest and returned by ``BookPackageIngestResponse.content_hashes`` / ``/v1/search`` /
    ``/v1/fetch``), then ``metadata.content_hash``, then the ``chunks.content_hash`` column.
    """
    _, doc_hash = doc_fields_from_metadata(meta)
    if isinstance(doc_hash, str) and doc_hash:
        return doc_hash
    meta_hash = meta.get("content_hash")
    if isinstance(meta_hash, str) and meta_hash:
        return meta_hash
    row_hash = row.get("content_hash")
    if isinstance(row_hash, str) and row_hash:
        return row_hash
    return None


def _row_to_chunk_lookup(
    row: Any,
    *,
    include_content: bool = True,
    include_metadata: bool = True,
) -> ChunkLookupResult:
    meta = json.loads(row["metadata"]) if isinstance(row["metadata"], str) else dict(row["metadata"] or {})
    preview = (row["content_preview"] or "") if include_content else ""
    return ChunkLookupResult(
        chunk_id=row["chunk_id"],
        chunk_index=row["chunk_index"],
        source_path=row["source_path"],
        source_type=row["source_type"],
        content_preview=preview,
        content_hash=_resolve_chunk_content_hash(row, meta),
        metadata=meta if include_metadata else {},
    )


async def get_section_siblings_children(chunk_id: str, allowed_namespace_ids: frozenset[int]) -> dict[str, Any] | None:
    """Fetch the target chunk's document-scoped row set for section-context assembly.

    SRCH-0021 (V-AC-4): looks up the target chunk, then all chunks sharing its
    `metadata.section.doc_id`; navigator.build_section_context derives
    ancestors/self/siblings/children from the returned rows in-memory.
    Falls back to grouping by `(namespace_id, source_path)` when the target
    chunk has no `section` key yet (un-backfilled document — PRD Risk table).
    Returns None if chunk_id does not exist. Parameterized throughout — no
    f-string/`%`-format SQL (V-AC-8).
    """
    pool = await get_pool()
    async with pool.acquire() as conn:
        self_row = await conn.fetchrow(
            """
            SELECT id::text AS chunk_id, chunk_index, source_type, source_path,
                   namespace_id, LEFT(content, 200) AS content_preview, metadata
            FROM chunks
            WHERE id = $1::uuid AND namespace_id = ANY($2::int[])
            """,
            chunk_id,
            list(allowed_namespace_ids),
        )
        if self_row is None:
            return None

        namespace_id = self_row["namespace_id"]
        meta = (
            json.loads(self_row["metadata"])
            if isinstance(self_row["metadata"], str)
            else dict(self_row["metadata"] or {})
        )
        doc_id = (meta.get("section") or {}).get("doc_id") or None

        if doc_id:
            rows = await conn.fetch(
                """
                SELECT id::text AS chunk_id, chunk_index, source_type, source_path,
                       LEFT(content, 200) AS content_preview, metadata
                FROM chunks
                WHERE namespace_id = $1 AND metadata->'section'->>'doc_id' = $2
                ORDER BY chunk_index
                """,
                namespace_id,
                doc_id,
            )
        else:
            rows = await conn.fetch(
                """
                SELECT id::text AS chunk_id, chunk_index, source_type, source_path,
                       LEFT(content, 200) AS content_preview, metadata
                FROM chunks
                WHERE namespace_id = $1 AND source_path = $2
                ORDER BY chunk_index
                """,
                namespace_id,
                self_row["source_path"],
            )

    return {"doc_rows": [_row_to_chunk_lookup(row) for row in rows]}


# ── SRCH-0038: exact whole-document fetch-by-id (namespace-scoped, S2/S3) ─────────────

_FETCH_CHUNK_COLUMNS = """
    c.id::text AS chunk_id, c.parent_id::text AS parent_id, c.chunk_index, c.content, c.content_hash,
    c.source_path, c.source_type, c.token_count,
    c.metadata, c.indexed_at::text AS indexed_at, n.name AS namespace
"""


def _fetch_row_to_dict(row: Any) -> dict[str, Any]:
    meta = json.loads(row["metadata"]) if isinstance(row["metadata"], str) else dict(row["metadata"] or {})
    return {
        "chunk_id": row["chunk_id"],
        "chunk_index": row["chunk_index"],
        "parent_id": row.get("parent_id"),
        "content": row["content"],
        "content_hash": row["content_hash"],
        "source_path": row["source_path"],
        "source_type": row["source_type"],
        "token_count": row["token_count"] or 0,
        "metadata": meta,
        "indexed_at": row["indexed_at"],
        "namespace": row["namespace"],
    }


async def fetch_source_raw_content(doc_id: str, allowed_namespace_ids: frozenset[int]) -> str | None:
    """Return the exact whole-document bytes for a skills doc (SRCH-0038 1b), namespace-scoped.

    Parameterized equality on the opaque namespace-scoped ``doc_id`` (S3, no path join) filtered to
    the caller's allowed namespaces (S2). An empty allowed-set or an unknown / cross-namespace
    ``doc_id`` returns ``None`` → the fetcher fails closed (409) rather than returning a hash-failing
    reassembly. Reads from ``source_documents`` (NOT the GIN-indexed ``chunks.metadata``)."""
    if not allowed_namespace_ids or not doc_id:
        return None
    pool = await get_pool()
    async with pool.acquire() as conn:
        return await conn.fetchval(
            "SELECT raw_content FROM source_documents WHERE doc_id = $1 AND namespace_id = ANY($2::int[])",
            doc_id,
            list(allowed_namespace_ids),
        )


async def fetch_evidence_raw_content(
    doc_id: str, allowed_namespace_ids: frozenset[int], *, expected_rows: list[dict] | None = None
) -> tuple[str, str] | None:
    """Return ``(raw_content, content_hash)`` for an evidence doc (SRCH-0039), namespace-scoped, or
    ``None`` when absent.

    Mirrors ``fetch_source_raw_content`` — the SAME fail-closed, namespace-gated predicate
    ``WHERE doc_id = $1 AND namespace_id = ANY($2::int[])`` so the byte-fetch and the authz check
    are one read (authorize-before-bytes: ``content_hash`` is never a request field, only resolved
    internally). Reads from the isolated ``evidence_documents`` table (NOT the GIN-indexed
    ``chunks.metadata``).

    The row's ``content_hash`` is returned ALONGSIDE the bytes so the fetcher can compare it to the
    current chunk stamp and reject a STALE row (the orchestrator independently checks the whole raw body
    without replacing the original ingest stamp) — defense-in-depth against a stale exact-bytes row (SRCH-0039
    pre-merge review). An empty allowed-set, an unknown / cross-namespace ``doc_id``, or a not-yet-
    backfilled doc returns ``None`` → the fetcher GRACEFULLY DEGRADES to reassembly
    (``content_exact=False``), deliberately NOT the skills fail-closed 409 (evidence row-absence is
    an expected pre-backfill state on the huge existing corpus)."""
    if not allowed_namespace_ids or not doc_id:
        return None
    pool = await get_pool()
    # Bind the raw row and current chunk generation in one read-only snapshot.
    async with pool.acquire() as conn, conn.transaction(isolation="repeatable_read", readonly=True):
        if expected_rows is not None:
            if not expected_rows:
                return None
            first = expected_rows[0]
            namespace, path = first["namespace"], first["source_path"]
            current = await conn.fetch(
                f"""SELECT {_FETCH_CHUNK_COLUMNS}
                FROM chunks c JOIN namespaces n ON n.id = c.namespace_id
                WHERE c.namespace_id = ANY($2::int[])
                  AND n.name = $3 AND c.source_path = $4
                  AND $1::text IS NOT NULL ORDER BY c.chunk_index""",
                doc_id,
                list(allowed_namespace_ids),
                namespace,
                path,
            )

            def identity(item):
                return (
                    item["chunk_id"],
                    item.get("parent_id"),
                    item["chunk_index"],
                    item["indexed_at"],
                    item["namespace"],
                    item["source_path"],
                    item["content"],
                    item["content_hash"],
                    item["source_type"],
                    item["token_count"],
                    item["metadata"],
                )

            if [identity(_fetch_row_to_dict(item)) for item in current] != [identity(item) for item in expected_rows]:
                return None
            if any(item["namespace"] != namespace or item["source_path"] != path for item in expected_rows):
                return None
            row = await conn.fetchrow(
                "SELECT e.raw_content, e.content_hash FROM evidence_documents e "
                "JOIN namespaces n ON n.id = e.namespace_id "
                "WHERE e.doc_id = $1 AND e.namespace_id = ANY($2::int[]) "
                "AND n.name = $3 AND e.source_path = $4",
                doc_id,
                list(allowed_namespace_ids),
                namespace,
                path,
            )
            if row is not None and not matches_generation(
                [_fetch_row_to_dict(item) for item in current],
                namespace,
                path,
                doc_id,
                row["content_hash"],
                row["raw_content"],
            ):
                return None
        else:
            # Preserve the legacy repository helper interface; exact receiving always
            # supplies expected_rows and takes the generation-bound branch above.
            row = await conn.fetchrow(
                "SELECT raw_content, content_hash FROM evidence_documents "
                "WHERE doc_id = $1 AND namespace_id = ANY($2::int[])",
                doc_id,
                list(allowed_namespace_ids),
            )
    if row is None:
        return None
    return row["raw_content"], row["content_hash"]


async def _complete_evidence_rows(conn: Any, rows: list, allowed_namespace_ids: frozenset[int]) -> list:
    """Preserve legacy/skills lookups; enabled evidence includes all authorized path rows."""
    from scrutator.config import settings

    if not rows or not settings.evidence_exact_enabled_for(rows[0]["namespace"]):
        return rows
    paths = {(row["namespace"], row["source_path"]) for row in rows}
    if len(paths) != 1:
        return []
    namespace, path = next(iter(paths))
    return await conn.fetch(
        f"SELECT {_FETCH_CHUNK_COLUMNS} FROM chunks c JOIN namespaces n ON n.id=c.namespace_id "
        "WHERE c.namespace_id=ANY($1::int[]) AND n.name=$2 AND c.source_path=$3 ORDER BY c.chunk_index",
        list(allowed_namespace_ids),
        namespace,
        path,
    )


async def fetch_chunks_by_doc_id(doc_id: str, allowed_namespace_ids: frozenset[int]) -> list[dict[str, Any]]:
    """Return every chunk of a document, ordered by chunk_index, scoped to the caller's
    allowed namespaces (SRCH-0038 S2). Lookup is a parameterized equality on the opaque
    ``metadata->'section'->>'doc_id'`` — never a filesystem-path join (S3). An empty
    allowed-set (grace-window / zero-grant principal) fetches nothing (fail-closed); an
    unknown or cross-namespace ``doc_id`` returns ``[]`` → the endpoint answers 404 (no
    existence oracle)."""
    if not allowed_namespace_ids:
        return []
    pool = await get_pool()
    async with pool.acquire() as conn:
        rows = await conn.fetch(
            f"""
            SELECT {_FETCH_CHUNK_COLUMNS}
            FROM chunks c
            JOIN namespaces n ON n.id = c.namespace_id
            WHERE c.metadata->'section'->>'doc_id' = $1
              AND c.namespace_id = ANY($2::int[])
            ORDER BY c.chunk_index
            """,
            doc_id,
            list(allowed_namespace_ids),
        )
        rows = await _complete_evidence_rows(conn, rows, allowed_namespace_ids)
    return [_fetch_row_to_dict(row) for row in rows]


async def fetch_chunks_by_chunk_id(chunk_id: str, allowed_namespace_ids: frozenset[int]) -> list[dict[str, Any]]:
    """Resolve a chunk UUID to its parent document, then return the whole document's chunks
    ordered by chunk_index (SRCH-0038, mirrors ``get_section_siblings_children`` scoping).
    Namespace-scoped throughout (S2); parameterized equality only (S3). Falls back to
    ``(namespace_id, source_path)`` grouping when the target chunk has no ``section`` key
    (un-backfilled). Returns ``[]`` when the chunk is unknown or outside the allowed-set."""
    if not allowed_namespace_ids:
        return []
    pool = await get_pool()
    async with pool.acquire() as conn:
        self_row = await conn.fetchrow(
            """
            SELECT namespace_id, source_path, metadata
            FROM chunks
            WHERE id = $1::uuid AND namespace_id = ANY($2::int[])
            """,
            chunk_id,
            list(allowed_namespace_ids),
        )
        if self_row is None:
            return []
        meta = (
            json.loads(self_row["metadata"])
            if isinstance(self_row["metadata"], str)
            else dict(self_row["metadata"] or {})
        )
        namespace_id = self_row["namespace_id"]
        doc_id = (meta.get("section") or {}).get("doc_id") or None
        if doc_id:
            rows = await conn.fetch(
                f"""
                SELECT {_FETCH_CHUNK_COLUMNS}
                FROM chunks c
                JOIN namespaces n ON n.id = c.namespace_id
                WHERE c.namespace_id = $1 AND c.metadata->'section'->>'doc_id' = $2
                ORDER BY c.chunk_index
                """,
                namespace_id,
                doc_id,
            )
        else:
            rows = await conn.fetch(
                f"""
                SELECT {_FETCH_CHUNK_COLUMNS}
                FROM chunks c
                JOIN namespaces n ON n.id = c.namespace_id
                WHERE c.namespace_id = $1 AND c.source_path = $2
                ORDER BY c.chunk_index
                """,
                namespace_id,
                self_row["source_path"],
            )
        rows = await _complete_evidence_rows(conn, rows, allowed_namespace_ids)
    return [_fetch_row_to_dict(row) for row in rows]


def _memory_filter_conditions(
    *,
    start_idx: int,
    source_type: str | None,
    actor: str | None,
    memory_type: str | None,
    include_expired: bool,
    maturity: str | None,
) -> tuple[list[str], list[Any]]:
    """WHERE conditions of memory recall, parameters numbered from `start_idx`."""
    conditions: list[str] = []
    params: list[Any] = []
    for expression, value in (
        ("c.source_type", source_type or None),
        ("c.metadata->>'actor'", actor or None),
        ("c.metadata->>'memory_type'", memory_type or None),
    ):
        if value is not None:
            conditions.append(f"{expression} = ${start_idx + len(params)}")
            params.append(value)

    if not include_expired:
        conditions.append("(c.metadata->>'valid_until' IS NULL OR c.metadata->>'valid_until' > NOW()::text)")

    # ARAS-0057: pre-ranking maturity floor — bound text[] parameter
    if maturity is not None:
        conditions.append(f"c.metadata->>'maturity' = ANY(${start_idx + len(params)}::text[])")
        params.append(_maturity_values_for_floor(maturity))
    return conditions, params


async def search_with_filters(
    query_text: str,
    namespace_id: int,
    source_type: str | None = None,
    actor: str | None = None,
    memory_type: str | None = None,
    include_expired: bool = False,
    importance_boost: bool = False,
    limit: int = 10,
    maturity: str | None = None,
    generation: GenerationEligibility | None = None,
) -> list[dict[str, Any]]:
    """Hybrid search with additional metadata filters for memory recall.

    KB-CONS-01-N: ``generation`` routes both arms through the materialized ``eligible`` relation."""
    from scrutator.search.embedder import embed_single

    query_embedding = await embed_single(query_text)
    vector = np.array(query_embedding, dtype=np.float32)
    fetch_limit = limit * 3

    params: list[Any] = [vector, namespace_id, fetch_limit, query_text, limit]
    build_conditions = partial(
        _memory_filter_conditions,
        source_type=source_type,
        actor=actor,
        memory_type=memory_type,
        include_expired=include_expired,
        maturity=maturity,
    )
    conditions, filter_params = build_conditions(start_idx=6)
    params.extend(filter_params)

    gen_cte, gen_params = _generation_cte(generation, len(params) + 1)
    params.extend(gen_params)
    arm_rel = "chunks" if generation is None else "eligible"
    extra_where = ""
    if conditions:
        extra_where = " AND " + " AND ".join(conditions)

    boost_expr = "r.rrf_score"
    if importance_boost:
        boost_expr = "r.rrf_score * COALESCE((c.metadata->>'importance')::real, 0.5)"

    pool = await get_pool()
    count_conditions, count_params = build_conditions(start_idx=3)
    count_sql = "".join(f" AND {condition}" for condition in count_conditions)
    async with acquire_search_connection(pool, dense_wanted=fetch_limit) as conn:
        exact = generation is not None or await _few_rows(conn, namespace_id, count_sql, count_params)

        def build_sql(exact: bool) -> str:
            return f"""
            WITH {gen_cte}{_dense_arm_cte(arm_rel, extra_where, exact=exact)},
            fulltext AS (
                SELECT c.id, ROW_NUMBER() OVER (
                    ORDER BY ts_rank_cd(c.textsearch_ru, plainto_tsquery('russian', $4))
                           + ts_rank_cd(c.textsearch_en, plainto_tsquery('english', $4)) DESC,
                             c.id ASC
                ) AS rank
                FROM {arm_rel} c
                WHERE c.namespace_id = $2
                  AND (c.textsearch_ru @@ plainto_tsquery('russian', $4)
                       OR c.textsearch_en @@ plainto_tsquery('english', $4))
                  {extra_where}
                ORDER BY ts_rank_cd(c.textsearch_ru, plainto_tsquery('russian', $4))
                         + ts_rank_cd(c.textsearch_en, plainto_tsquery('english', $4)) DESC,
                           c.id ASC
                LIMIT $3
            ),
            ranked AS (
                SELECT
                    COALESCE(s.id, f.id) AS chunk_id,
                    COALESCE(1.0 / (60 + s.rank), 0.0)
                        + COALESCE(1.0 / (60 + f.rank), 0.0) AS rrf_score
                FROM semantic s
                FULL OUTER JOIN fulltext f ON s.id = f.id
                ORDER BY rrf_score DESC, chunk_id ASC
                LIMIT $5
            )
            SELECT
                r.chunk_id, {boost_expr} AS score,
                c.content, c.source_path, c.source_type, c.chunk_index,
                c.metadata, c.created_at::text,
                n.name AS namespace_name,
                p.name AS project_name,
                (SELECT count(*) FROM semantic) AS dense_rows
            FROM ranked r
            JOIN chunks c ON c.id = r.chunk_id
            JOIN namespaces n ON n.id = c.namespace_id
            LEFT JOIN projects p ON p.id = c.project_id
            ORDER BY score DESC, r.chunk_id ASC
            """

        rows = await _fetch_complete(conn, build_sql, params, exact=exact, wanted=fetch_limit)

    results = []
    for row in rows:
        meta = json.loads(row["metadata"]) if isinstance(row["metadata"], str) else dict(row["metadata"] or {})
        results.append(
            {
                "chunk_id": str(row["chunk_id"]),
                "content": row["content"],
                "source_path": row["source_path"],
                "source_type": row["source_type"],
                "chunk_index": row["chunk_index"],
                "score": float(row["score"]),
                "namespace": row["namespace_name"],
                "project": row["project_name"],
                "metadata": meta,
                "created_at": row["created_at"],
            }
        )
    return results


async def delete_memories_by_actor(actor: str, namespace_id: int | None = None) -> int:
    """Delete memory chunks by actor. Optional namespace filter."""
    pool = await get_pool()
    async with pool.acquire() as conn:
        if namespace_id is not None:
            result = await conn.execute(
                """
                DELETE FROM chunks
                WHERE source_type = 'memory'
                  AND metadata->>'actor' = $1
                  AND namespace_id = $2
                """,
                actor,
                namespace_id,
            )
        else:
            result = await conn.execute(
                """
                DELETE FROM chunks
                WHERE source_type = 'memory'
                  AND metadata->>'actor' = $1
                """,
                actor,
            )
        return int(result.split()[-1])


async def upsert_entity(
    namespace_id: int,
    name: str,
    entity_type: str,
    description: str | None = None,
    properties: dict | None = None,
    source_chunk_id: str | None = None,
) -> str:
    """Upsert a named entity. Returns entity UUID."""
    pool = await get_pool()
    props_json = json.dumps(properties or {})
    async with pool.acquire() as conn:
        row = await conn.fetchrow(
            """
            INSERT INTO entities (namespace_id, name, entity_type, description, properties, source_chunk_id)
            VALUES ($1, $2, $3, $4, $5::jsonb, $6::uuid)
            ON CONFLICT (namespace_id, name, entity_type)
            DO UPDATE SET
                description = COALESCE(EXCLUDED.description, entities.description),
                properties = entities.properties || EXCLUDED.properties,
                source_chunk_id = COALESCE(EXCLUDED.source_chunk_id, entities.source_chunk_id),
                updated_at = NOW()
            RETURNING id::text
            """,
            namespace_id,
            name,
            entity_type,
            description,
            props_json,
            source_chunk_id,
        )
        return row["id"]


async def upsert_entity_edge(
    source_entity_id: str,
    target_entity_id: str,
    relation: str,
    weight: float = 1.0,
    source_chunk_id: str | None = None,
) -> int:
    """Upsert an entity-to-entity edge. Returns edge id."""
    pool = await get_pool()
    async with pool.acquire() as conn:
        row = await conn.fetchrow(
            """
            INSERT INTO entity_edges (source_entity_id, target_entity_id, relation, weight, source_chunk_id)
            VALUES ($1::uuid, $2::uuid, $3, $4, $5::uuid)
            ON CONFLICT (source_entity_id, target_entity_id, relation)
            DO UPDATE SET
                weight = EXCLUDED.weight,
                source_chunk_id = COALESCE(EXCLUDED.source_chunk_id, entity_edges.source_chunk_id)
            RETURNING id
            """,
            source_entity_id,
            target_entity_id,
            relation,
            weight,
            source_chunk_id,
        )
        return row["id"]


async def get_entities_for_chunks(chunk_ids: list[str]) -> dict[str, list[dict]]:
    """Get entities linked to given chunks. Returns {chunk_id: [entity_dict, ...]}."""
    if not chunk_ids:
        return {}
    pool = await get_pool()
    async with pool.acquire() as conn:
        rows = await conn.fetch(
            """
            SELECT e.source_chunk_id::text AS chunk_id,
                   e.name, e.entity_type, e.description,
                   e.properties
            FROM entities e
            WHERE e.source_chunk_id = ANY($1::uuid[])
            ORDER BY e.name
            """,
            chunk_ids,
        )
    result: dict[str, list[dict]] = {}
    for row in rows:
        cid = row["chunk_id"]
        props = json.loads(row["properties"]) if isinstance(row["properties"], str) else dict(row["properties"] or {})
        entry = {
            "name": row["name"],
            "entity_type": row["entity_type"],
            "description": row["description"],
            "properties": props,
        }
        result.setdefault(cid, []).append(entry)
    return result


async def get_entity_edges_for_chunks(chunk_ids: list[str]) -> dict[str, list[dict]]:
    """Get entity edges linked to given chunks. Returns {chunk_id: [edge_dict, ...]}."""
    if not chunk_ids:
        return {}
    pool = await get_pool()
    async with pool.acquire() as conn:
        rows = await conn.fetch(
            """
            SELECT ee.source_chunk_id::text AS chunk_id,
                   src.name AS source_name,
                   tgt.name AS target_name,
                   ee.relation, ee.weight
            FROM entity_edges ee
            JOIN entities src ON src.id = ee.source_entity_id
            JOIN entities tgt ON tgt.id = ee.target_entity_id
            WHERE ee.source_chunk_id = ANY($1::uuid[])
            ORDER BY ee.created_at
            """,
            chunk_ids,
        )
    result: dict[str, list[dict]] = {}
    for row in rows:
        cid = row["chunk_id"]
        entry = {
            "source_name": row["source_name"],
            "target_name": row["target_name"],
            "relation": row["relation"],
            "weight": float(row["weight"]),
        }
        result.setdefault(cid, []).append(entry)
    return result


async def get_entity_by_name(namespace_id: int, name: str, entity_type: str) -> str | None:
    """Look up entity UUID by name+type. Returns None if not found."""
    pool = await get_pool()
    async with pool.acquire() as conn:
        row = await conn.fetchrow(
            "SELECT id::text FROM entities WHERE namespace_id = $1 AND name = $2 AND entity_type = $3",
            namespace_id,
            name,
            entity_type,
        )
    return row["id"] if row else None


async def create_ltm_job(namespace_id: int, source_path: str) -> str:
    """Create a new LTM ingest job. Returns job UUID."""
    pool = await get_pool()
    async with pool.acquire() as conn:
        row = await conn.fetchrow(
            """
            INSERT INTO ltm_jobs (namespace_id, source_path, status)
            VALUES ($1, $2, 'pending')
            RETURNING id::text
            """,
            namespace_id,
            source_path,
        )
        return row["id"]


async def update_ltm_job(
    job_id: str,
    status: str | None = None,
    current_step: str | None = None,
    total_chunks: int | None = None,
    processed_chunks: int | None = None,
    error: str | None = None,
) -> None:
    """Update LTM job state."""
    pool = await get_pool()
    sets: list[str] = ["updated_at = NOW()"]
    params: list[Any] = []
    idx = 2  # $1 is job_id

    if status is not None:
        sets.append(f"status = ${idx}")
        params.append(status)
        idx += 1
    if current_step is not None:
        sets.append(f"current_step = ${idx}")
        params.append(current_step)
        idx += 1
    if total_chunks is not None:
        sets.append(f"total_chunks = ${idx}")
        params.append(total_chunks)
        idx += 1
    if processed_chunks is not None:
        sets.append(f"processed_chunks = ${idx}")
        params.append(processed_chunks)
        idx += 1
    if error is not None:
        sets.append(f"error = ${idx}")
        params.append(error)
        idx += 1

    async with pool.acquire() as conn:
        await conn.execute(
            f"UPDATE ltm_jobs SET {', '.join(sets)} WHERE id = $1::uuid",
            job_id,
            *params,
        )


async def get_ltm_job(job_id: str) -> dict[str, Any] | None:
    """Get LTM job by id."""
    pool = await get_pool()
    async with pool.acquire() as conn:
        row = await conn.fetchrow(
            """
            SELECT id::text, namespace_id, source_path, status, current_step,
                   total_chunks, processed_chunks, error,
                   created_at::text, updated_at::text
            FROM ltm_jobs WHERE id = $1::uuid
            """,
            job_id,
        )
    return dict(row) if row else None


async def list_entities(namespace_id: int, limit: int = 100) -> list[dict[str, Any]]:
    """List entities in a namespace with edge counts."""
    pool = await get_pool()
    async with pool.acquire() as conn:
        rows = await conn.fetch(
            """
            SELECT e.id::text, e.name, e.entity_type, e.description,
                   e.properties, e.created_at::text,
                   (SELECT COUNT(*)::int FROM entity_edges ee
                    WHERE ee.source_entity_id = e.id OR ee.target_entity_id = e.id) AS edge_count
            FROM entities e
            WHERE e.namespace_id = $1
            ORDER BY e.name
            LIMIT $2
            """,
            namespace_id,
            limit,
        )
    results = []
    for r in rows:
        props = json.loads(r["properties"]) if isinstance(r["properties"], str) else dict(r["properties"] or {})
        results.append(
            {
                "id": r["id"],
                "name": r["name"],
                "entity_type": r["entity_type"],
                "description": r["description"],
                "properties": props,
                "edge_count": r["edge_count"],
                "created_at": r["created_at"],
            }
        )
    return results


async def get_entity_graph(namespace_id: int, entity_name: str | None = None) -> tuple[list[dict], list[dict]]:
    """Get entity graph as (nodes, edges). If entity_name given, return 1-hop neighborhood."""
    pool = await get_pool()
    async with pool.acquire() as conn:
        if entity_name:
            # 1-hop: the entity + its direct neighbors
            rows_edges = await conn.fetch(
                """
                SELECT src.name AS source_name, src.entity_type AS source_type,
                       tgt.name AS target_name, tgt.entity_type AS target_type,
                       ee.relation, ee.weight
                FROM entity_edges ee
                JOIN entities src ON src.id = ee.source_entity_id
                JOIN entities tgt ON tgt.id = ee.target_entity_id
                WHERE src.namespace_id = $1
                  AND (src.name = $2 OR tgt.name = $2)
                ORDER BY ee.created_at
                LIMIT 200
                """,
                namespace_id,
                entity_name,
            )
        else:
            rows_edges = await conn.fetch(
                """
                SELECT src.name AS source_name, src.entity_type AS source_type,
                       tgt.name AS target_name, tgt.entity_type AS target_type,
                       ee.relation, ee.weight
                FROM entity_edges ee
                JOIN entities src ON src.id = ee.source_entity_id
                JOIN entities tgt ON tgt.id = ee.target_entity_id
                WHERE src.namespace_id = $1
                ORDER BY ee.created_at
                LIMIT 500
                """,
                namespace_id,
            )

    # Build unique nodes from edges
    node_set: dict[str, dict] = {}
    edges: list[dict] = []
    for r in rows_edges:
        node_set[r["source_name"]] = {"name": r["source_name"], "type": r["source_type"]}
        node_set[r["target_name"]] = {"name": r["target_name"], "type": r["target_type"]}
        edges.append(
            {
                "source": r["source_name"],
                "target": r["target_name"],
                "relation": r["relation"],
                "weight": float(r["weight"]),
            }
        )

    return list(node_set.values()), edges


async def get_entity_names_for_namespace(namespace_id: int) -> list[str]:
    """Get all unique entity names in a namespace."""
    pool = await get_pool()
    async with pool.acquire() as conn:
        rows = await conn.fetch(
            "SELECT DISTINCT name FROM entities WHERE namespace_id = $1 ORDER BY name",
            namespace_id,
        )
    return [row["name"] for row in rows]


async def _repoint_and_delete_alias(conn: Any, canonical_id: str, alias_id: str) -> None:
    """Repoint edges from alias to canonical, then delete alias entity."""
    # Repoint source edges (skip if would create duplicate)
    await conn.execute(
        """
        UPDATE entity_edges SET source_entity_id = $1::uuid
        WHERE source_entity_id = $2::uuid
        AND NOT EXISTS (
            SELECT 1 FROM entity_edges e2
            WHERE e2.source_entity_id = $1::uuid
              AND e2.target_entity_id = entity_edges.target_entity_id
              AND e2.relation = entity_edges.relation
        )
        """,
        canonical_id,
        alias_id,
    )
    # Repoint target edges
    await conn.execute(
        """
        UPDATE entity_edges SET target_entity_id = $1::uuid
        WHERE target_entity_id = $2::uuid
        AND NOT EXISTS (
            SELECT 1 FROM entity_edges e2
            WHERE e2.target_entity_id = $1::uuid
              AND e2.source_entity_id = entity_edges.source_entity_id
              AND e2.relation = entity_edges.relation
        )
        """,
        canonical_id,
        alias_id,
    )
    # Delete orphaned edges + alias entity
    await conn.execute(
        "DELETE FROM entity_edges WHERE source_entity_id = $1::uuid OR target_entity_id = $1::uuid",
        alias_id,
    )
    await conn.execute("DELETE FROM entities WHERE id = $1::uuid", alias_id)


async def merge_entity_aliases(namespace_id: int, canonical: str, aliases: list[str]) -> int:
    """Merge alias entities into canonical. Returns merged count."""
    if not aliases:
        return 0
    pool = await get_pool()
    merged = 0
    async with pool.acquire() as conn:
        canonical_row = await conn.fetchrow(
            "SELECT id::text FROM entities WHERE namespace_id = $1 AND name = $2 LIMIT 1",
            namespace_id,
            canonical,
        )
        if not canonical_row:
            return 0
        canonical_id = canonical_row["id"]

        for alias in aliases:
            if alias == canonical:
                continue
            alias_rows = await conn.fetch(
                "SELECT id::text FROM entities WHERE namespace_id = $1 AND name = $2",
                namespace_id,
                alias,
            )
            for alias_row in alias_rows:
                await _repoint_and_delete_alias(conn, canonical_id, alias_row["id"])
                merged += 1

    return merged


async def upsert_entity_event(
    namespace_id: int,
    entity_id: str,
    event_type: str,
    when_t: Any | None = None,
    valid_from: Any | None = None,
    valid_to: Any | None = None,
    description: str | None = None,
    properties: dict | None = None,
    source_chunk_id: str | None = None,
) -> str:
    """Upsert a temporal event. ON CONFLICT (namespace,entity,type,when_t) → update.
    Returns event UUID."""
    pool = await get_pool()
    props_json = json.dumps(properties or {})
    async with pool.acquire() as conn:
        row = await conn.fetchrow(
            """
            INSERT INTO entity_events
                (namespace_id, entity_id, event_type, when_t, valid_from, valid_to,
                 description, properties, source_chunk_id)
            VALUES ($1, $2::uuid, $3, $4, $5, $6, $7, $8::jsonb, $9::uuid)
            ON CONFLICT (namespace_id, entity_id, event_type, when_t)
            DO UPDATE SET
                valid_from = COALESCE(EXCLUDED.valid_from, entity_events.valid_from),
                valid_to = COALESCE(EXCLUDED.valid_to, entity_events.valid_to),
                description = COALESCE(EXCLUDED.description, entity_events.description),
                properties = entity_events.properties || EXCLUDED.properties,
                source_chunk_id = COALESCE(EXCLUDED.source_chunk_id, entity_events.source_chunk_id)
            RETURNING id::text
            """,
            namespace_id,
            entity_id,
            event_type,
            when_t,
            valid_from,
            valid_to,
            description,
            props_json,
            source_chunk_id,
        )
        return row["id"]


async def find_overlapping_events(
    namespace_id: int,
    entity_id: str,
    event_type: str,
    valid_from: Any,
    exclude_id: str | None = None,
) -> list[dict[str, Any]]:
    """Return prior open events for (entity,type) whose interval overlaps the new
    valid_from. Used by auto-invalidate logic."""
    pool = await get_pool()
    async with pool.acquire() as conn:
        rows = await conn.fetch(
            """
            SELECT id::text, valid_from, valid_to, when_t
            FROM entity_events
            WHERE namespace_id = $1
              AND entity_id = $2::uuid
              AND event_type = $3
              AND ($5::uuid IS NULL OR id <> $5::uuid)
              AND valid_from IS NOT NULL
              AND valid_from < $4
              AND (valid_to IS NULL OR valid_to > $4)
            ORDER BY valid_from ASC
            """,
            namespace_id,
            entity_id,
            event_type,
            valid_from,
            exclude_id,
        )
    return [dict(r) for r in rows]


async def supersede_event(event_id: str, valid_to: Any, superseded_by: str) -> None:
    """Close an event's validity period and mark it superseded."""
    pool = await get_pool()
    async with pool.acquire() as conn:
        await conn.execute(
            """
            UPDATE entity_events
            SET valid_to = $2, superseded_by = $3::uuid
            WHERE id = $1::uuid AND valid_to IS NULL
            """,
            event_id,
            valid_to,
            superseded_by,
        )


async def get_events_for_entity(
    namespace_id: int,
    entity_name: str,
    include_superseded: bool = False,
) -> list[dict[str, Any]]:
    """List events for an entity (by name) within a namespace."""
    pool = await get_pool()
    async with pool.acquire() as conn:
        rows = await conn.fetch(
            """
            SELECT ee.id::text, ee.event_type,
                   ee.when_t::text AS when_t, ee.valid_from::text AS valid_from,
                   ee.valid_to::text AS valid_to,
                   ee.description, ee.properties,
                   ee.source_chunk_id::text AS source_chunk_id,
                   ee.superseded_by::text AS superseded_by
            FROM entity_events ee
            JOIN entities e ON e.id = ee.entity_id
            WHERE e.namespace_id = $1
              AND e.name = $2
              AND ($3::bool OR ee.superseded_by IS NULL)
            ORDER BY ee.when_t NULLS LAST, ee.valid_from NULLS LAST
            """,
            namespace_id,
            entity_name,
            include_superseded,
        )
    out: list[dict[str, Any]] = []
    for r in rows:
        props = json.loads(r["properties"]) if isinstance(r["properties"], str) else dict(r["properties"] or {})
        out.append(
            {
                "id": r["id"],
                "event_type": r["event_type"],
                "when_t": r["when_t"],
                "valid_from": r["valid_from"],
                "valid_to": r["valid_to"],
                "description": r["description"],
                "properties": props,
                "source_chunk_id": r["source_chunk_id"],
                "superseded_by": r["superseded_by"],
            }
        )
    return out


async def get_chunk_events_summary(chunk_ids: list[str]) -> dict[str, list[dict]]:
    """Return events linked to each chunk_id (used for recall enrichment)."""
    if not chunk_ids:
        return {}
    pool = await get_pool()
    async with pool.acquire() as conn:
        rows = await conn.fetch(
            """
            SELECT ee.source_chunk_id::text AS chunk_id,
                   ee.event_type,
                   ee.when_t,
                   ee.valid_from,
                   ee.valid_to,
                   e.name AS entity_name
            FROM entity_events ee
            JOIN entities e ON e.id = ee.entity_id
            WHERE ee.source_chunk_id = ANY($1::uuid[])
              AND ee.superseded_by IS NULL
            """,
            chunk_ids,
        )
    out: dict[str, list[dict]] = {}
    for r in rows:
        out.setdefault(r["chunk_id"], []).append(
            {
                "entity_name": r["entity_name"],
                "event_type": r["event_type"],
                "when_t": r["when_t"],
                "valid_from": r["valid_from"],
                "valid_to": r["valid_to"],
            }
        )
    return out


async def filter_chunks_by_temporal(
    chunk_ids: list[str],
    as_of: Any | None = None,
    time_range: tuple[Any, Any] | None = None,
) -> list[str]:
    """Apply temporal filter — return subset of chunk_ids whose events match.
    Chunks with NO events pass through (treated as timeless / always valid)."""
    if not chunk_ids:
        return []
    if as_of is None and time_range is None:
        return chunk_ids
    pool = await get_pool()
    async with pool.acquire() as conn:
        if as_of is not None:
            rows = await conn.fetch(
                """
                WITH input(chunk_id) AS (SELECT unnest($1::uuid[]))
                SELECT input.chunk_id::text AS cid
                FROM input
                LEFT JOIN entity_events ee ON ee.source_chunk_id = input.chunk_id
                GROUP BY input.chunk_id
                HAVING COUNT(ee.id) = 0
                    OR BOOL_OR(
                        ee.valid_from IS NOT NULL
                        AND ee.valid_from <= $2
                        AND (ee.valid_to IS NULL OR ee.valid_to > $2)
                    )
                """,
                chunk_ids,
                as_of,
            )
        else:
            t1, t2 = time_range
            rows = await conn.fetch(
                """
                WITH input(chunk_id) AS (SELECT unnest($1::uuid[]))
                SELECT input.chunk_id::text AS cid
                FROM input
                LEFT JOIN entity_events ee ON ee.source_chunk_id = input.chunk_id
                GROUP BY input.chunk_id
                HAVING COUNT(ee.id) = 0
                    OR BOOL_OR(
                        ee.valid_from IS NOT NULL
                        AND tstzrange(ee.valid_from, ee.valid_to, '[)')
                            && tstzrange($2::timestamptz, $3::timestamptz, '[)')
                    )
                """,
                chunk_ids,
                t1,
                t2,
            )
    return [r["cid"] for r in rows]


# ---- LTM-0013: Reflect layer --------------------------------------------------


async def create_reflect_run(namespace_id: int, model_used: str) -> str:
    """Open a new reflect_runs row in 'running' state. Returns run UUID."""
    pool = await get_pool()
    async with pool.acquire() as conn:
        row = await conn.fetchrow(
            """
            INSERT INTO reflect_runs (namespace_id, model_used, status)
            VALUES ($1, $2, 'running')
            RETURNING id::text
            """,
            namespace_id,
            model_used,
        )
        return row["id"]


async def finalize_reflect_run(
    run_id: str,
    status: str,
    chunks_scanned: int,
    meta_facts_created: int,
    cost_usd: float,
    req_count: int,
    abort_reason: str | None,
) -> None:
    """Close the run with final counters."""
    pool = await get_pool()
    async with pool.acquire() as conn:
        await conn.execute(
            """
            UPDATE reflect_runs
            SET status = $2,
                chunks_scanned = $3,
                meta_facts_created = $4,
                cost_usd = $5,
                req_count = $6,
                abort_reason = $7,
                finished_at = NOW()
            WHERE id = $1::uuid
            """,
            run_id,
            status,
            chunks_scanned,
            meta_facts_created,
            cost_usd,
            req_count,
            abort_reason,
        )


async def fetch_chunks_for_reflect(
    namespace_id: int,
    since: Any | None,
    limit: int,
) -> dict[str, list[dict]]:
    """Return chunks grouped by primary linked entity name.

    Skips chunks without any linked entity (silent skip — see Fork A condition).
    Each group: [{chunk_id, content, entity_id}, ...].
    """
    pool = await get_pool()
    async with pool.acquire() as conn:
        rows = await conn.fetch(
            """
            SELECT c.id::text AS chunk_id,
                   c.content,
                   e.id::text AS entity_id,
                   e.name AS entity_name,
                   c.indexed_at
            FROM chunks c
            JOIN entities e
              ON e.source_chunk_id = c.id
             AND e.namespace_id = c.namespace_id
            WHERE c.namespace_id = $1
              AND ($2::timestamptz IS NULL OR c.indexed_at >= $2)
            ORDER BY c.indexed_at DESC, c.id
            LIMIT $3
            """,
            namespace_id,
            since,
            limit,
        )
    grouped: dict[str, list[dict]] = {}
    seen_chunk_per_entity: dict[str, set[str]] = {}
    for r in rows:
        ename = r["entity_name"]
        cid = r["chunk_id"]
        seen = seen_chunk_per_entity.setdefault(ename, set())
        if cid in seen:
            continue
        seen.add(cid)
        grouped.setdefault(ename, []).append({"chunk_id": cid, "content": r["content"], "entity_id": r["entity_id"]})
    return grouped


def dense_to_float32(value: Any) -> np.ndarray:
    """Convert an ``embedding_dense`` column value to a float32 ndarray.

    The pgvector asyncpg codec returns ``pgvector.Vector``, which is not
    iterable and which ``np.asarray`` wraps as a 0-d object scalar.
    """
    to_numpy = getattr(value, "to_numpy", None)
    if to_numpy is not None:
        return np.asarray(to_numpy(), dtype=np.float32)
    return np.asarray(value, dtype=np.float32)


async def fetch_chunks_for_reflect_cosine(
    namespace_id: int,
    since: Any | None,
    limit: int,
    threshold: float,
) -> dict[str, list[dict]]:
    """Return chunks clustered by dense-embedding cosine similarity (LTM-0018).

    Skips chunks where ``embedding_dense IS NULL``. Cluster keys are stable
    string tags ``"cluster_<root_index>"``; ``entity_id`` is ``None`` for every
    member (cosine path produces ``MetaFact.entity_ids=[]``).
    """
    pool = await get_pool()
    async with pool.acquire() as conn:
        rows = await conn.fetch(
            """
            SELECT c.id::text AS chunk_id,
                   c.content,
                   c.embedding_dense
            FROM chunks c
            WHERE c.namespace_id = $1
              AND c.embedding_dense IS NOT NULL
              AND ($2::timestamptz IS NULL OR c.indexed_at >= $2)
            ORDER BY c.id
            LIMIT $3
            """,
            namespace_id,
            since,
            limit,
        )
    if len(rows) < 2:
        return {}
    from scrutator.ltm.grouping import cluster_by_cosine

    vectors = np.asarray([dense_to_float32(r["embedding_dense"]) for r in rows], dtype=np.float32)
    index_groups = cluster_by_cosine(vectors, threshold)
    return {
        f"cluster_{root}": [
            {
                "chunk_id": rows[i]["chunk_id"],
                "content": rows[i]["content"],
                "entity_id": None,
            }
            for i in indices
        ]
        for root, indices in index_groups.items()
    }


async def insert_meta_fact(
    namespace_id: int,
    fact: Any,
    embedding: list[float] | None,
) -> str:
    """Insert a meta_facts row. Returns its UUID."""
    pool = await get_pool()
    vector = np.array(embedding, dtype=np.float32) if embedding else None
    props_json = json.dumps(fact.properties or {})
    async with pool.acquire() as conn:
        row = await conn.fetchrow(
            """
            INSERT INTO meta_facts (
                namespace_id, fact_type, content, source_chunk_ids, entity_ids,
                depth, model_used, reflect_run_id, embedding_dense, properties
            )
            VALUES ($1, $2, $3, $4::uuid[], $5::uuid[], $6, $7, $8::uuid, $9, $10::jsonb)
            RETURNING id::text
            """,
            namespace_id,
            str(fact.fact_type),
            fact.content,
            list(fact.source_chunk_ids),
            list(fact.entity_ids),
            fact.depth,
            fact.model_used,
            fact.reflect_run_id,
            vector,
            props_json,
        )
        return row["id"]


async def list_meta_facts_by_namespace(
    namespace_id: int,
    fact_type: str | None,
    limit: int,
) -> list[dict[str, Any]]:
    """List meta-facts in a namespace, optionally filtered by fact_type."""
    pool = await get_pool()
    async with pool.acquire() as conn:
        rows = await conn.fetch(
            """
            SELECT id::text, fact_type, content,
                   ARRAY(SELECT x::text FROM unnest(source_chunk_ids) AS x) AS source_chunk_ids,
                   ARRAY(SELECT x::text FROM unnest(entity_ids) AS x) AS entity_ids,
                   depth, derived_at::text, model_used,
                   reflect_run_id::text, properties
            FROM meta_facts
            WHERE namespace_id = $1
              AND ($2::text IS NULL OR fact_type = $2)
            ORDER BY derived_at DESC
            LIMIT $3
            """,
            namespace_id,
            fact_type,
            limit,
        )
    out: list[dict[str, Any]] = []
    for r in rows:
        props = json.loads(r["properties"]) if isinstance(r["properties"], str) else dict(r["properties"] or {})
        out.append(
            {
                "id": r["id"],
                "fact_type": r["fact_type"],
                "content": r["content"],
                "source_chunk_ids": list(r["source_chunk_ids"] or []),
                "entity_ids": list(r["entity_ids"] or []),
                "depth": r["depth"],
                "derived_at": r["derived_at"],
                "model_used": r["model_used"],
                "reflect_run_id": r["reflect_run_id"],
                "properties": props,
            }
        )
    return out


async def get_meta_facts_for_chunks(chunk_ids: list[str]) -> dict[str, list[dict]]:
    """Reverse lookup: chunk_id → meta-facts that reference it."""
    if not chunk_ids:
        return {}
    pool = await get_pool()
    async with pool.acquire() as conn:
        rows = await conn.fetch(
            """
            SELECT mf.id::text, mf.fact_type, mf.content, mf.depth,
                   ARRAY(SELECT x::text FROM unnest(mf.source_chunk_ids) AS x) AS source_chunk_ids,
                   chunk_id::text AS for_chunk
            FROM meta_facts mf, unnest(mf.source_chunk_ids) AS chunk_id
            WHERE chunk_id = ANY($1::uuid[])
            """,
            chunk_ids,
        )
    out: dict[str, list[dict]] = {}
    for r in rows:
        out.setdefault(r["for_chunk"], []).append(
            {
                "id": r["id"],
                "fact_type": r["fact_type"],
                "content": r["content"],
                "depth": r["depth"],
                "source_chunk_ids": list(r["source_chunk_ids"] or []),
            }
        )
    return out


async def search_meta_facts(
    namespace_id: int,
    query_embedding: list[float],
    limit: int,
) -> list[dict[str, Any]]:
    """HNSW search over meta_facts.embedding_dense — cosine similarity."""
    if not query_embedding:
        return []
    pool = await get_pool()
    vector = np.array(query_embedding, dtype=np.float32)
    cap = settings.search_dense_exact_max_rows

    def build_sql(exact: bool) -> str:
        # Same two forms as `_dense_arm_cte`: `+ 0` takes the HNSW index out of the plan.
        distance = "(embedding_dense <=> $2) + 0" if exact else "embedding_dense <=> $2"
        return f"""
            WITH near AS MATERIALIZED (
                SELECT id, fact_type, content, source_chunk_ids, entity_ids, depth, derived_at,
                       model_used, reflect_run_id, embedding_dense <=> $2 AS distance
                FROM meta_facts
                WHERE namespace_id = $1
                  AND embedding_dense IS NOT NULL
                ORDER BY {distance}, id ASC
                LIMIT $3
            )
            SELECT id::text, fact_type, content,
                   ARRAY(SELECT x::text FROM unnest(source_chunk_ids) AS x) AS source_chunk_ids,
                   ARRAY(SELECT x::text FROM unnest(entity_ids) AS x) AS entity_ids,
                   depth, derived_at::text, model_used,
                   reflect_run_id::text,
                   1 - distance AS score
            FROM near
            ORDER BY distance + 0, near.id ASC
            """

    async with acquire_search_connection(pool, dense_wanted=limit) as conn:
        count = await conn.fetchval(
            "SELECT count(*) FROM (SELECT 1 FROM meta_facts "
            "WHERE namespace_id = $1 AND embedding_dense IS NOT NULL LIMIT $2) AS capped",
            namespace_id,
            cap + 1,
        )
        exact = count <= cap
        rows = await conn.fetch(build_sql(exact), namespace_id, vector, limit)
        if not exact and len(rows) < min(limit, cap):
            logger.warning("meta-fact search: index scan gave %d of %d rows, ranking exactly", len(rows), limit)
            rows = await conn.fetch(build_sql(True), namespace_id, vector, limit)
    return [
        {
            "id": r["id"],
            "fact_type": r["fact_type"],
            "content": r["content"],
            "source_chunk_ids": list(r["source_chunk_ids"] or []),
            "entity_ids": list(r["entity_ids"] or []),
            "depth": r["depth"],
            "derived_at": r["derived_at"],
            "model_used": r["model_used"],
            "reflect_run_id": r["reflect_run_id"],
            "score": float(r["score"]),
        }
        for r in rows
    ]


async def memory_stats(namespace_ids: frozenset[int] | None = None) -> MemoryStats:
    """Get memory statistics grouped by namespace, actor, type."""
    from scrutator.memory.models import MemoryStats

    pool = await get_pool()
    async with pool.acquire() as conn:
        allowed = sorted(namespace_ids) if namespace_ids is not None else None
        total = await conn.fetchval(
            """SELECT COUNT(*)::int FROM chunks
               WHERE source_type = 'memory'
                 AND ($1::int[] IS NULL OR namespace_id = ANY($1::int[]))""",
            allowed,
        )

        ns_rows = await conn.fetch(
            """
            SELECT n.name, COUNT(*)::int AS cnt
            FROM chunks c JOIN namespaces n ON n.id = c.namespace_id
            WHERE c.source_type = 'memory'
              AND ($1::int[] IS NULL OR c.namespace_id = ANY($1::int[]))
            GROUP BY n.name ORDER BY cnt DESC
            """,
            allowed,
        )

        actor_rows = await conn.fetch(
            """
            SELECT c.metadata->>'actor' AS actor, COUNT(*)::int AS cnt
            FROM chunks c
            WHERE c.source_type = 'memory' AND c.metadata->>'actor' IS NOT NULL
              AND ($1::int[] IS NULL OR c.namespace_id = ANY($1::int[]))
            GROUP BY actor ORDER BY cnt DESC
            """,
            allowed,
        )

        type_rows = await conn.fetch(
            """
            SELECT c.metadata->>'memory_type' AS mtype, COUNT(*)::int AS cnt
            FROM chunks c
            WHERE c.source_type = 'memory' AND c.metadata->>'memory_type' IS NOT NULL
              AND ($1::int[] IS NULL OR c.namespace_id = ANY($1::int[]))
            GROUP BY mtype ORDER BY cnt DESC
            """,
            allowed,
        )

    return MemoryStats(
        total_memories=total or 0,
        by_namespace={r["name"]: r["cnt"] for r in ns_rows},
        by_actor={r["actor"]: r["cnt"] for r in actor_rows},
        by_type={r["mtype"]: r["cnt"] for r in type_rows},
    )


async def populate_exact_evidence_atomic(namespace: str, document: dict[str, Any]) -> bool:
    """Add only verified raw bytes to an existing source generation; never replace chunks.

    The caller derives namespace from the dedicated feeder capability and explicit server
    scope. Source advisory locking and chunk row locks protect concurrent replacement and
    deletion. Conflicting existing raw rows are refused, not overwritten or restamped.
    """
    raw = document.get("raw_content")
    if (
        not isinstance(raw, str)
        or document.get("content_hash") != "sha256:" + hashlib.sha256(raw.encode("utf-8")).hexdigest()
    ):
        raise ValueError("exact evidence raw body digest mismatch")
    pool = await get_pool()
    async with pool.acquire() as conn, conn.transaction():
        namespace_id = await conn.fetchval("SELECT id FROM namespaces WHERE name = $1", namespace)
        if namespace_id is None:
            raise ValueError("existing exact evidence source unavailable")
        path = document["source_path"]
        await conn.execute(
            "SELECT pg_advisory_xact_lock(hashtextextended($1::int::text || ':' || $2, 0))", namespace_id, path
        )
        chunks = await conn.fetch(
            "SELECT id::text AS chunk_id, parent_id::text AS parent_id, chunk_index, source_type, "
            "content, content_hash, token_count, metadata FROM chunks "
            "WHERE namespace_id = $1 AND source_path = $2 ORDER BY chunk_index FOR UPDATE",
            namespace_id,
            path,
        )
        if not chunks:
            raise ValueError("existing exact evidence source unavailable")
        if not matches_generation(chunks, namespace, path, document["doc_id"], document["content_hash"], raw):
            raise ValueError("exact evidence source generation mismatch")
        status = await conn.execute(
            "INSERT INTO evidence_documents (namespace_id, source_path, doc_id, content_hash, raw_content) "
            "VALUES ($1, $2, $3, $4, $5) ON CONFLICT (namespace_id, source_path) DO NOTHING",
            namespace_id,
            path,
            document["doc_id"],
            document["content_hash"],
            document["raw_content"],
        )
        row = await conn.fetchrow(
            "SELECT doc_id, content_hash, raw_content FROM evidence_documents "
            "WHERE namespace_id = $1 AND source_path = $2 FOR UPDATE",
            namespace_id,
            path,
        )
        if row is None or any(row[key] != document[key] for key in ("doc_id", "content_hash", "raw_content")):
            raise ValueError("conflicting exact evidence source retained")
    return status == "INSERT 0 1"


# ── S2.3 / S2.4 / S2.6: Graph traversal, chunk anchoring, metrics ────


async def resolve_source_chunk_anchors(
    namespace_id: int,
    source_path: str,
    object_ids: list[str] | None = None,
    page_numbers: list[int] | None = None,
) -> tuple[dict[str, str], dict[int, str]]:
    """Resolve object_id -> chunk_id and page_number -> chunk_id within a namespace."""
    obj_map: dict[str, str] = {}
    page_map: dict[int, str] = {}
    if not object_ids and not page_numbers:
        return obj_map, page_map
    pool = await get_pool()
    async with pool.acquire() as conn:
        if object_ids:
            rows = await conn.fetch(
                """
                SELECT metadata->>'object_id' AS object_id, id::text AS chunk_id
                FROM chunks
                WHERE namespace_id = $1 AND metadata->>'object_id' = ANY($2::text[])
                ORDER BY chunk_index ASC
                """,
                namespace_id,
                list(set(object_ids)),
            )
            for row in rows:
                obj_map.setdefault(row["object_id"], row["chunk_id"])
        if page_numbers:
            rows = await conn.fetch(
                """
                SELECT id::text AS chunk_id,
                       (metadata->>'page_start')::int AS page_start,
                       COALESCE((metadata->>'page_end')::int, (metadata->>'page_start')::int) AS page_end
                FROM chunks
                WHERE namespace_id = $1
                  AND source_path = $2
                  AND metadata ? 'page_start'
                ORDER BY chunk_index ASC
                """,
                namespace_id,
                source_path,
            )
            for p in set(page_numbers):
                for row in rows:
                    ps = row["page_start"]
                    pe = row["page_end"]
                    if ps is not None and pe is not None and ps <= p <= pe:
                        page_map[p] = row["chunk_id"]
                        break
    return obj_map, page_map


async def resolve_book_object_chunks(
    namespace_id: int,
    package_id: str,
    object_ids: list[str],
) -> dict[str, tuple[str, str]]:
    """Resolve (package_id, object_id) -> (chunk_id, object_type) within a namespace."""
    if not object_ids:
        return {}
    pool = await get_pool()
    async with pool.acquire() as conn:
        rows = await conn.fetch(
            """
            SELECT metadata->>'object_id' AS object_id,
                   id::text AS chunk_id,
                   COALESCE(metadata->>'object_type', 'book_object') AS object_type
            FROM chunks
            WHERE namespace_id = $1
              AND metadata->>'package_id' = $2
              AND metadata->>'object_id' = ANY($3::text[])
            ORDER BY chunk_index ASC
            """,
            namespace_id,
            package_id,
            list(set(object_ids)),
        )
    out: dict[str, tuple[str, str]] = {}
    for row in rows:
        out.setdefault(row["object_id"], (row["chunk_id"], row["object_type"]))
    return out


async def upsert_book_relations(
    namespace_id: int,
    package_id: str,
    book_id: str,
    relations: list[dict[str, Any]],
) -> int:
    """Upsert resolved book-package/2 relations into graph_edges, entities, and entity_edges.

    Each item in `relations` must carry exact resolved `source_chunk_id` and `target_chunk_id`
    (never chunk_ids[0]), `source_object_id`, `target_object_id`, `source_object_type`,
    `target_object_type`, `relation`, `weight`, optional `page`, `evidence`, `properties`.
    """
    if not relations:
        return 0
    pool = await get_pool()
    indexed = 0
    created_by = f"book-package:{package_id}"
    async with pool.acquire() as conn, conn.transaction():
        for rel in relations:
            props = dict(rel.get("properties") or {})
            props["package_id"] = package_id
            props["book_id"] = book_id
            if rel.get("page") is not None:
                props["page"] = rel["page"]
            if rel.get("evidence") is not None:
                props["evidence"] = rel["evidence"]
            props_json = json.dumps(props)
            weight = float(rel.get("weight", 1.0))

            # 1. Chunk-level graph_edges
            await conn.execute(
                """
                INSERT INTO graph_edges (
                    source_chunk_id, target_chunk_id, edge_type, weight, properties, created_by
                ) VALUES ($1::uuid, $2::uuid, $3, $4, $5::jsonb, $6)
                ON CONFLICT (source_chunk_id, target_chunk_id, edge_type)
                DO UPDATE SET
                    weight = EXCLUDED.weight,
                    properties = COALESCE(graph_edges.properties, '{}'::jsonb) || EXCLUDED.properties
                """,
                rel["source_chunk_id"],
                rel["target_chunk_id"],
                rel["relation"],
                weight,
                props_json,
                created_by,
            )

            # 2. Entity nodes anchored to exact chunk_id
            src_entity_name = f"{package_id}:{rel['source_object_id']}"
            tgt_entity_name = f"{package_id}:{rel['target_object_id']}"
            src_entity_id = await conn.fetchval(
                """
                INSERT INTO entities (namespace_id, name, entity_type, properties, source_chunk_id)
                VALUES ($1, $2, $3, $4::jsonb, $5::uuid)
                ON CONFLICT (namespace_id, name, entity_type)
                DO UPDATE SET
                    source_chunk_id = EXCLUDED.source_chunk_id,
                    properties = COALESCE(entities.properties, '{}'::jsonb) || EXCLUDED.properties,
                    updated_at = NOW()
                RETURNING id::text
                """,
                namespace_id,
                src_entity_name,
                rel["source_object_type"],
                json.dumps(
                    {
                        "package_id": package_id,
                        "book_id": book_id,
                        "object_id": rel["source_object_id"],
                    }
                ),
                rel["source_chunk_id"],
            )
            tgt_entity_id = await conn.fetchval(
                """
                INSERT INTO entities (namespace_id, name, entity_type, properties, source_chunk_id)
                VALUES ($1, $2, $3, $4::jsonb, $5::uuid)
                ON CONFLICT (namespace_id, name, entity_type)
                DO UPDATE SET
                    source_chunk_id = EXCLUDED.source_chunk_id,
                    properties = COALESCE(entities.properties, '{}'::jsonb) || EXCLUDED.properties,
                    updated_at = NOW()
                RETURNING id::text
                """,
                namespace_id,
                tgt_entity_name,
                rel["target_object_type"],
                json.dumps(
                    {
                        "package_id": package_id,
                        "book_id": book_id,
                        "object_id": rel["target_object_id"],
                    }
                ),
                rel["target_chunk_id"],
            )

            # 3. Entity-level edge anchored to exact source_chunk_id
            await conn.execute(
                """
                INSERT INTO entity_edges (
                    source_entity_id, target_entity_id, relation, weight, properties, source_chunk_id
                ) VALUES ($1::uuid, $2::uuid, $3, $4, $5::jsonb, $6::uuid)
                ON CONFLICT (source_entity_id, target_entity_id, relation)
                DO UPDATE SET
                    weight = EXCLUDED.weight,
                    properties = COALESCE(entity_edges.properties, '{}'::jsonb) || EXCLUDED.properties,
                    source_chunk_id = EXCLUDED.source_chunk_id
                """,
                src_entity_id,
                tgt_entity_id,
                rel["relation"],
                weight,
                props_json,
                rel["source_chunk_id"],
            )
            indexed += 1
    return indexed


async def traverse_graph(
    namespace_id: int,
    seed_chunk_ids: list[str] | None = None,
    seed_entity_names: list[str] | None = None,
    seed_object_ids: list[str] | None = None,
    max_hops: int = 1,
    edge_types: list[str] | None = None,
    limit: int = 50,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Bounded 1-2 hop traversal across graph_edges and entity_edges within one namespace.

    Returns (neighbor_chunks, entity_nodes, edges) with deterministic ordering.
    Strictly enforces namespace_id ACL on every chunk and entity touched.
    """
    max_hops = max(1, min(int(max_hops), 2))
    limit = max(1, min(int(limit), 200))
    pool = await get_pool()

    chunk_seeds: set[str] = set(seed_chunk_ids or [])
    entity_names: set[str] = set(seed_entity_names or [])
    object_ids: list[str] = list(seed_object_ids or [])

    neighbor_chunks_by_id: dict[str, dict[str, Any]] = {}
    entities_by_id: dict[str, dict[str, Any]] = {}
    edges_out: list[dict[str, Any]] = []
    seen_edge_keys: set[tuple[str, str, str, str]] = set()

    async with acquire_search_connection(pool) as conn:
        # 0. Resolve seed_object_ids -> chunk_ids in this namespace
        if object_ids:
            obj_rows = await conn.fetch(
                """
                SELECT id::text AS chunk_id
                FROM chunks
                WHERE namespace_id = $1 AND metadata->>'object_id' = ANY($2::text[])
                """,
                namespace_id,
                object_ids,
            )
            for r in obj_rows:
                chunk_seeds.add(r["chunk_id"])

        # Validate that seed_chunk_ids belong to this namespace (ACL enforcement)
        if chunk_seeds:
            valid_rows = await conn.fetch(
                """
                SELECT id::text AS chunk_id
                FROM chunks
                WHERE namespace_id = $1 AND id = ANY($2::uuid[])
                """,
                namespace_id,
                sorted(chunk_seeds),
            )
            chunk_seeds = {r["chunk_id"] for r in valid_rows}

        # 1. Chunk-level BFS over graph_edges (1..max_hops)
        frontier_chunks = set(chunk_seeds)
        visited_chunks = set(chunk_seeds)
        for hop in range(1, max_hops + 1):
            if not frontier_chunks:
                break
            edge_filter = "AND ge.edge_type = ANY($3::text[])" if edge_types else ""
            g_params: list[Any] = [namespace_id, sorted(frontier_chunks)]
            if edge_types:
                g_params.append(list(edge_types))
            g_params.append(limit * 4)
            lim_idx = len(g_params)
            rows = await conn.fetch(
                f"""
                SELECT
                    ge.source_chunk_id::text AS source_id,
                    ge.target_chunk_id::text AS target_id,
                    ge.edge_type,
                    ge.weight::float AS weight,
                    ge.properties,
                    nbr.id::text AS neighbor_chunk_id,
                    nbr.source_path,
                    nbr.source_type,
                    nbr.chunk_index,
                    nbr.metadata
                FROM graph_edges ge
                JOIN chunks src ON src.id = ge.source_chunk_id AND src.namespace_id = $1
                JOIN chunks tgt ON tgt.id = ge.target_chunk_id AND tgt.namespace_id = $1
                JOIN chunks nbr ON nbr.id = CASE
                    WHEN ge.source_chunk_id = ANY($2::uuid[]) THEN ge.target_chunk_id
                    ELSE ge.source_chunk_id
                END
                WHERE (ge.source_chunk_id = ANY($2::uuid[]) OR ge.target_chunk_id = ANY($2::uuid[]))
                  {edge_filter}
                ORDER BY ge.weight DESC, nbr.id ASC
                LIMIT ${lim_idx}
                """,
                *g_params,
            )
            next_frontier: set[str] = set()
            for row in rows:
                raw_props = row["properties"]
                props = json.loads(raw_props) if isinstance(raw_props, str) else dict(raw_props or {})
                ekey = ("chunk", row["source_id"], row["target_id"], row["edge_type"])
                if ekey not in seen_edge_keys:
                    seen_edge_keys.add(ekey)
                    edges_out.append(
                        {
                            "source_id": row["source_id"],
                            "target_id": row["target_id"],
                            "edge_type": row["edge_type"],
                            "weight": float(row["weight"]),
                            "hop_distance": hop,
                            "kind": "chunk",
                            "evidence": props.get("evidence"),
                        }
                    )
                nbr_id = row["neighbor_chunk_id"]
                if nbr_id in visited_chunks:
                    continue
                visited_chunks.add(nbr_id)
                next_frontier.add(nbr_id)
                meta = json.loads(row["metadata"]) if isinstance(row["metadata"], str) else dict(row["metadata"] or {})
                neighbor_chunks_by_id[nbr_id] = {
                    "chunk_id": nbr_id,
                    "source_path": row["source_path"],
                    "source_type": row["source_type"],
                    "chunk_index": row["chunk_index"],
                    "hop_distance": hop,
                    "score": float(row["weight"]) / hop,
                    "object_id": meta.get("object_id"),
                    "page_start": meta.get("page_start"),
                    "page_end": meta.get("page_end"),
                    "package_id": meta.get("package_id"),
                }
            frontier_chunks = next_frontier

        # 2. Seed entities from seed_entity_names AND seed_chunk_ids
        seed_entity_ids: set[str] = set()
        if entity_names or chunk_seeds:
            conds: list[str] = []
            e_params: list[Any] = [namespace_id]
            if entity_names:
                e_params.append(sorted(entity_names))
                conds.append(f"name = ANY(${len(e_params)}::text[])")
            if chunk_seeds:
                e_params.append(sorted(chunk_seeds))
                conds.append(f"source_chunk_id = ANY(${len(e_params)}::uuid[])")
            ent_rows = await conn.fetch(
                f"""
                SELECT id::text AS entity_id, name, entity_type,
                       source_chunk_id::text AS source_chunk_id, properties
                FROM entities
                WHERE namespace_id = $1 AND ({" OR ".join(conds)})
                ORDER BY name ASC, id ASC
                """,
                *e_params,
            )
            for r in ent_rows:
                eid = r["entity_id"]
                seed_entity_ids.add(eid)
                props = json.loads(r["properties"]) if isinstance(r["properties"], str) else dict(r["properties"] or {})
                entities_by_id[eid] = {
                    "entity_id": eid,
                    "name": r["name"],
                    "entity_type": r["entity_type"],
                    "source_chunk_id": r["source_chunk_id"],
                    "hop_distance": 0,
                    "properties": props,
                }

        # 3. Entity-level BFS over entity_edges (1..max_hops)
        frontier_entities = set(seed_entity_ids)
        visited_entities = set(seed_entity_ids)
        entity_neighbor_chunk_hops: dict[str, tuple[int, float]] = {}
        for hop in range(1, max_hops + 1):
            if not frontier_entities:
                break
            rel_filter = "AND ee.relation = ANY($3::text[])" if edge_types else ""
            ee_params: list[Any] = [namespace_id, sorted(frontier_entities)]
            if edge_types:
                ee_params.append(list(edge_types))
            ee_params.append(limit * 4)
            lim_idx = len(ee_params)
            rows = await conn.fetch(
                f"""
                SELECT
                    ee.source_entity_id::text AS source_id,
                    ee.target_entity_id::text AS target_id,
                    ee.relation,
                    ee.weight::float AS weight,
                    ee.properties,
                    ee.source_chunk_id::text AS edge_chunk_id,
                    nbr.id::text AS nbr_entity_id,
                    nbr.name AS nbr_name,
                    nbr.entity_type AS nbr_type,
                    nbr.source_chunk_id::text AS nbr_chunk_id,
                    nbr.properties AS nbr_properties
                FROM entity_edges ee
                JOIN entities src ON src.id = ee.source_entity_id AND src.namespace_id = $1
                JOIN entities tgt ON tgt.id = ee.target_entity_id AND tgt.namespace_id = $1
                JOIN entities nbr ON nbr.id = CASE
                    WHEN ee.source_entity_id = ANY($2::uuid[]) THEN ee.target_entity_id
                    ELSE ee.source_entity_id
                END
                WHERE (ee.source_entity_id = ANY($2::uuid[]) OR ee.target_entity_id = ANY($2::uuid[]))
                  {rel_filter}
                ORDER BY ee.weight DESC, nbr.id ASC
                LIMIT ${lim_idx}
                """,
                *ee_params,
            )
            next_e_frontier: set[str] = set()
            for row in rows:
                raw_props = row["properties"]
                props = json.loads(raw_props) if isinstance(raw_props, str) else dict(raw_props or {})
                ekey = ("entity", row["source_id"], row["target_id"], row["relation"])
                if ekey not in seen_edge_keys:
                    seen_edge_keys.add(ekey)
                    edges_out.append(
                        {
                            "source_id": row["source_id"],
                            "target_id": row["target_id"],
                            "edge_type": row["relation"],
                            "weight": float(row["weight"]),
                            "hop_distance": hop,
                            "kind": "entity",
                            "evidence": props.get("evidence"),
                        }
                    )
                nbr_eid = row["nbr_entity_id"]
                if nbr_eid not in visited_entities:
                    visited_entities.add(nbr_eid)
                    next_e_frontier.add(nbr_eid)
                    nbr_props = (
                        json.loads(row["nbr_properties"])
                        if isinstance(row["nbr_properties"], str)
                        else dict(row["nbr_properties"] or {})
                    )
                    entities_by_id[nbr_eid] = {
                        "entity_id": nbr_eid,
                        "name": row["nbr_name"],
                        "entity_type": row["nbr_type"],
                        "source_chunk_id": row["nbr_chunk_id"],
                        "hop_distance": hop,
                        "properties": nbr_props,
                    }
                for cand_cid in (row["nbr_chunk_id"], row["edge_chunk_id"]):
                    if cand_cid and cand_cid not in visited_chunks and cand_cid not in neighbor_chunks_by_id:
                        prev = entity_neighbor_chunk_hops.get(cand_cid)
                        score_val = float(row["weight"]) / hop
                        if prev is None or (hop, -score_val) < (prev[0], -prev[1]):
                            entity_neighbor_chunk_hops[cand_cid] = (hop, score_val)
            frontier_entities = next_e_frontier

        # Hydrate any neighbor chunks discovered via entity_edges (strictly scoped to namespace_id)
        if entity_neighbor_chunk_hops:
            c_rows = await conn.fetch(
                """
                SELECT id::text AS chunk_id, source_path, source_type, chunk_index, metadata
                FROM chunks
                WHERE namespace_id = $1 AND id = ANY($2::uuid[])
                """,
                namespace_id,
                sorted(entity_neighbor_chunk_hops.keys()),
            )
            for row in c_rows:
                cid = row["chunk_id"]
                hop, score_val = entity_neighbor_chunk_hops[cid]
                meta = json.loads(row["metadata"]) if isinstance(row["metadata"], str) else dict(row["metadata"] or {})
                neighbor_chunks_by_id[cid] = {
                    "chunk_id": cid,
                    "source_path": row["source_path"],
                    "source_type": row["source_type"],
                    "chunk_index": row["chunk_index"],
                    "hop_distance": hop,
                    "score": score_val,
                    "object_id": meta.get("object_id"),
                    "page_start": meta.get("page_start"),
                    "page_end": meta.get("page_end"),
                    "package_id": meta.get("package_id"),
                }

    sorted_chunks = sorted(
        neighbor_chunks_by_id.values(),
        key=lambda c: (c["hop_distance"], -c["score"], c["chunk_id"]),
    )[:limit]
    sorted_entities = sorted(
        entities_by_id.values(),
        key=lambda e: (e["hop_distance"], e["name"], e["entity_id"]),
    )[:limit]
    sorted_edges = sorted(
        edges_out,
        key=lambda e: (e["hop_distance"], -e["weight"], e["source_id"], e["target_id"], e["edge_type"]),
    )[:limit]
    return sorted_chunks, sorted_entities, sorted_edges


async def fetch_chunks_by_ids(
    namespace_id: int,
    chunk_ids: list[str],
    *,
    maturity: str | None = None,
    project: str | None = None,
    source_type: str | None = None,
    package_id: str | None = None,
    book_id: str | None = None,
    object_types: list[str] | None = None,
    page_min: int | None = None,
    page_max: int | None = None,
    include_damaged: bool = False,
) -> list[SearchResult]:
    """Hydrate chunk rows by ID within one namespace, applying the same search filters."""
    if not chunk_ids:
        return []
    # $1 = chunk_ids, $2 = namespace_id (matches _build_hybrid_filter_clauses's $2 namespace_id!)
    filter_sql, filter_params = _build_hybrid_filter_clauses(
        start_idx=3,
        maturity=maturity,
        project=project,
        source_type=source_type,
        package_id=package_id,
        book_id=book_id,
        object_types=object_types,
        page_min=page_min,
        page_max=page_max,
        include_damaged=include_damaged,
    )
    pool = await get_pool()
    async with acquire_search_connection(pool) as conn:
        rows = await conn.fetch(
            f"""
            SELECT
                c.id AS chunk_id,
                c.content, c.source_path, c.source_type, c.chunk_index,
                c.metadata, n.name AS namespace_name,
                p.name AS project_name
            FROM chunks c
            JOIN namespaces n ON n.id = c.namespace_id
            LEFT JOIN projects p ON p.id = c.project_id
            WHERE c.id = ANY($1::uuid[])
              AND c.namespace_id = $2
              {filter_sql}
            """,
            chunk_ids,
            namespace_id,
            *filter_params,
        )
    results: list[SearchResult] = []
    for row in rows:
        meta = json.loads(row["metadata"]) if isinstance(row["metadata"], str) else dict(row["metadata"] or {})
        source_id, content_hash = doc_fields_from_metadata(meta)
        results.append(
            SearchResult(
                chunk_id=str(row["chunk_id"]),
                content=row["content"],
                source_path=row["source_path"],
                source_type=row["source_type"],
                chunk_index=row["chunk_index"],
                score=0.0,
                namespace=row["namespace_name"],
                project=row["project_name"],
                metadata=meta,
                heading_hierarchy=meta.get("heading_hierarchy", []),
                source_id=source_id,
                content_hash=content_hash,
            )
        )
    return results


async def get_metrics_counts() -> tuple[dict[str, int], int, int]:
    """Return (namespace_chunks, graph_edges_total, entity_edges_total) for Prometheus /metrics."""
    pool = await get_pool()
    async with pool.acquire() as conn:
        ns_rows = await conn.fetch(
            """
            SELECT n.name, COUNT(c.id)::int AS chunk_count
            FROM namespaces n
            LEFT JOIN chunks c ON c.namespace_id = n.id
            GROUP BY n.name
            """
        )
        graph_edges_total = await conn.fetchval("SELECT COUNT(*)::int FROM graph_edges") or 0
        entity_edges_total = await conn.fetchval("SELECT COUNT(*)::int FROM entity_edges") or 0
    return (
        {r["name"]: int(r["chunk_count"]) for r in ns_rows},
        int(graph_edges_total),
        int(entity_edges_total),
    )
