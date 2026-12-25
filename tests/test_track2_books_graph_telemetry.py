"""Focused tests for Track 2 (S2.1–S2.6): indexed sparse, filter unification, graph RRF,
book-package/2 ingest, page-anchor citations, and telemetry / Prometheus metrics.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from scrutator.auth.capabilities import NamespaceCapability
from scrutator.auth.models import TenantContext
from scrutator.chunker.engine import chunk_document
from scrutator.chunker.splitters import _hard_split, extract_page_numbers
from scrutator.config import settings
from scrutator.db.models import (
    BookDocumentSlice,
    BookPackageIngestRequest,
    BookPackageManifest,
    BookPackageObject,
    BookPackageRelation,
    GraphTraverseRequest,
    SearchRequest,
    SearchResult,
)
from scrutator.health import app
from scrutator.ltm.models import IngestRequest, StructuredGraph, StructuredGraphEdge, StructuredGraphEntity
from scrutator.ltm.router import ingest as ltm_ingest
from scrutator.search.book_ingest import ingest_book_package
from scrutator.search.searcher import search
from tests.conftest import search_fetchval

REPO_ROOT = Path(__file__).resolve().parents[1]
CHUNK_1 = "11111111-1111-4111-8111-111111111111"
CHUNK_2 = "22222222-2222-4222-8222-222222222222"
CHUNK_3 = "33333333-3333-4333-8333-333333333333"


def _make_pool_mock(conn: AsyncMock) -> MagicMock:
    tx = MagicMock()
    tx.__aenter__ = AsyncMock(return_value=None)
    tx.__aexit__ = AsyncMock(return_value=False)
    conn.transaction = MagicMock(return_value=tx)
    conn.fetchval = AsyncMock(side_effect=search_fetchval())
    pool = MagicMock()
    cm = MagicMock()
    cm.__aenter__ = AsyncMock(return_value=conn)
    cm.__aexit__ = AsyncMock(return_value=False)
    pool.acquire.return_value = cm
    pool.get_size.return_value = 4
    pool.get_idle_size.return_value = 3
    return pool


# ── S2.1: Indexed sparse_postings + use_sparse ───────────────────────


def test_schema_declares_indexed_sparse_postings_and_metadata_indexes():
    schema = (REPO_ROOT / "src/scrutator/db/schema.sql").read_text()
    assert "CREATE TABLE IF NOT EXISTS sparse_postings" in schema
    assert "PRIMARY KEY (namespace_id, token, chunk_id)" in schema
    assert "ON sparse_postings(namespace_id, token, weight DESC)" in schema
    assert "idx_chunks_meta_package_id" in schema
    assert "idx_chunks_meta_book_id" in schema
    assert "idx_chunks_meta_object_type" in schema
    assert "idx_chunks_meta_object_id" in schema
    assert "idx_chunks_meta_page_start" in schema


@pytest.mark.asyncio
async def test_hybrid_search_uses_indexed_sparse_postings_not_jsonb_scan():
    from scrutator.db.repository import hybrid_search

    conn = AsyncMock()
    conn.fetch.return_value = []
    pool = _make_pool_mock(conn)

    with patch("scrutator.db.repository.get_pool", new_callable=AsyncMock, return_value=pool):
        await hybrid_search(
            query_embedding=[0.1] * 1024,
            query_text="quantum entanglement",
            namespace_id=7,
            query_sparse={"quantum": 1.8, "entanglement": 2.4},
        )

    sql = conn.fetch.call_args[0][0]
    params = conn.fetch.call_args[0][1:]
    assert "FROM sparse_postings sp" in sql
    assert "unnest($6::text[], $7::real[])" in sql
    assert "sp.namespace_id = $2" in sql
    assert "jsonb_each_text" not in sql
    assert "FROM sparse_vectors" not in sql
    assert params[5] == ["quantum", "entanglement"]
    assert params[6] == [1.8, 2.4]


@pytest.mark.asyncio
async def test_search_use_sparse_false_skips_sparse_embedding():
    with (
        patch("scrutator.search.searcher.embed_single", new_callable=AsyncMock, return_value=[0.1] * 1024),
        patch("scrutator.search.searcher.embed_sparse", new_callable=AsyncMock) as mock_sparse,
        patch("scrutator.search.searcher.hybrid_search", new_callable=AsyncMock, return_value=[]) as mock_hybrid,
    ):
        resp = await search(query="hello", namespace_id=1, use_sparse=False)

    mock_sparse.assert_not_awaited()
    assert mock_hybrid.await_args.kwargs["query_sparse"] is None
    assert resp.telemetry is not None
    assert resp.telemetry.rrf_mode == "2way"
    assert resp.telemetry.sparse_ms == 0.0


# ── S2.2: Filter unification (project, source_type, structured metadata) ──


@pytest.mark.asyncio
async def test_hybrid_search_applies_project_source_type_and_book_filters_in_all_ctes():
    from scrutator.db.repository import hybrid_search

    conn = AsyncMock()
    conn.fetch.return_value = []
    pool = _make_pool_mock(conn)

    with patch("scrutator.db.repository.get_pool", new_callable=AsyncMock, return_value=pool):
        await hybrid_search(
            query_embedding=[0.1] * 1024,
            query_text="ethics",
            namespace_id=3,
            query_sparse={"ethics": 1.2},
            project="books-proj",
            source_type="book_object",
            package_id="pkg-001",
            book_id="book-001",
            object_types=["fact", "claim"],
            page_min=10,
            page_max=25,
        )

    sql = conn.fetch.call_args[0][0]
    for cte in ("semantic AS (", "fulltext AS (", "sparse_match AS ("):
        cte_idx = sql.find(cte)
        assert cte_idx != -1, cte
        limit_idx = sql.find("LIMIT $3", cte_idx)
        segment = sql[cte_idx:limit_idx]
        assert "c.project_id =" in segment
        assert "c.source_type =" in segment
        assert "c.metadata->>'package_id'" in segment
        assert "c.metadata->>'book_id'" in segment
        assert "c.metadata->>'object_type' = ANY" in segment
        assert "page_end" in segment
        assert "page_start" in segment
        # without the condition of the partial index PostgreSQL reads every chunk of the namespace
        for key in ("package_id", "book_id", "object_type"):
            assert f"c.metadata ? '{key}'" in segment
        assert "c.metadata->>'page_start' IS NOT NULL" in segment


@pytest.mark.asyncio
async def test_source_type_retains_sparse_and_colbert_rerank():
    candidate = SearchResult(
        chunk_id=CHUNK_1,
        content="Page 12 fact about thermodynamics.",
        source_path="books/pkg-1/objects/obj-1",
        source_type="book_object",
        chunk_index=0,
        score=0.03,
        namespace="arcanada-books-kb",
        metadata={"package_id": "pkg-1", "object_id": "obj-1", "page_start": 12, "page_end": 12},
    )
    with (
        patch.object(settings, "rerank_enabled", True),
        patch("scrutator.search.searcher.embed_single", new_callable=AsyncMock, return_value=[0.1] * 1024),
        patch("scrutator.search.searcher.embed_sparse", new_callable=AsyncMock, return_value=[{"thermo": 2.0}]) as sp,
        patch("scrutator.search.searcher.hybrid_search", new_callable=AsyncMock, return_value=[candidate]) as hyb,
        patch("scrutator.search.reranker.embed_colbert", new_callable=AsyncMock, return_value=[[[1.0] * 4]]),
    ):
        resp = await search(query="thermodynamics", namespace_id=5, source_type="book_object", project="p1")

    sp.assert_awaited_once()
    assert hyb.await_args.kwargs["source_type"] == "book_object"
    assert hyb.await_args.kwargs["project"] == "p1"
    assert resp.results[0].citation is not None
    assert resp.results[0].citation.score_kind == "colbert_rerank"
    assert resp.results[0].citation.page_start == 12
    assert resp.results[0].citation.package_id == "pkg-1"
    assert resp.results[0].citation.object_id == "obj-1"
    assert resp.telemetry is not None
    assert resp.telemetry.rerank_used is True


def test_search_request_rejects_inverted_page_range():
    with pytest.raises(ValueError, match="page_max must be >= page_min"):
        SearchRequest(query="hello", page_min=50, page_max=10)


# ── S2.3: Graph anchoring, /v1/graph/traverse, and 4-way RRF ─────────


def test_structured_graph_edge_allows_arbitrary_weight_and_provenance():
    edge = StructuredGraphEdge(
        source="A",
        target="B",
        relation="supports",
        weight=0.75,
        source_chunk_id=CHUNK_2,
        object_id="obj-42",
        page_number=17,
        evidence="Quoted evidence on page 17",
        properties={"confidence": "high"},
    )
    assert edge.weight == pytest.approx(0.75)
    assert edge.source_chunk_id == CHUNK_2
    assert edge.object_id == "obj-42"
    assert edge.page_number == 17
    assert edge.evidence == "Quoted evidence on page 17"

    # Paginated append batch may reference entities from earlier batches
    graph = StructuredGraph(
        schema_version=1,
        content_hash="b" * 64,
        entities=[],
        edges=[edge],
        batch_index=1,
        batch_total=3,
        append=True,
    )
    assert graph.append is True


@pytest.mark.asyncio
async def test_ltm_structured_ingest_resolves_explicit_chunk_and_object_anchors():
    req = IngestRequest(
        content="Multi-chunk document",
        source_path="books/doc.md",
        namespace="arcanada-books-kb",
        structured_graph=StructuredGraph(
            schema_version=1,
            content_hash="c" * 64,
            entities=[
                StructuredGraphEntity(name="E1", entity_type="fact", object_id="obj-1"),
                StructuredGraphEntity(name="E2", entity_type="fact", source_chunk_id=CHUNK_3),
            ],
            edges=[
                StructuredGraphEdge(
                    source="E1", target="E2", relation="supports", weight=0.88, page_number=5, evidence="p5"
                )
            ],
        ),
    )
    cap = NamespaceCapability(namespaces=frozenset({"arcanada-books-kb"}))
    with (
        patch("scrutator.ltm.router.repository.get_namespace_id", new_callable=AsyncMock, return_value=9),
        patch("scrutator.ltm.router.repository.get_structured_graph_hash", new_callable=AsyncMock, return_value=None),
        patch("scrutator.ltm.router.repository.create_ltm_job", new_callable=AsyncMock, return_value="job-1"),
        patch("scrutator.ltm.router.repository.update_ltm_job", new_callable=AsyncMock),
        patch(
            "scrutator.ltm.router.repository.get_source_graph_provenance",
            new_callable=AsyncMock,
            return_value={"entity_ids": [], "edge_ids": []},
        ),
        patch(
            "scrutator.search.indexer.index_document",
            new_callable=AsyncMock,
            return_value=MagicMock(chunks_indexed=3),
        ),
        patch(
            "scrutator.ltm.router.repository.get_chunk_ids_by_source",
            new_callable=AsyncMock,
            return_value=[CHUNK_1, CHUNK_2, CHUNK_3],
        ),
        patch(
            "scrutator.ltm.router.repository.resolve_source_chunk_anchors",
            new_callable=AsyncMock,
            return_value=({"obj-1": CHUNK_2}, {5: CHUNK_3}),
        ),
        patch(
            "scrutator.ltm.router.repository.apply_structured_graph",
            new_callable=AsyncMock,
            return_value={"entities_upserted": 2, "edges_upserted": 1, "idempotent_noop": False},
        ) as mock_apply,
    ):
        await ltm_ingest(req, cap)

    entities_arg = mock_apply.await_args.kwargs["entities"]
    edges_arg = mock_apply.await_args.kwargs["edges"]
    assert entities_arg[0]["source_chunk_id"] == CHUNK_2  # resolved from object_id, NOT CHUNK_1
    assert entities_arg[1]["source_chunk_id"] == CHUNK_3  # explicit source_chunk_id
    assert edges_arg[0]["source_chunk_id"] == CHUNK_3  # resolved from page_number=5, NOT CHUNK_1
    assert edges_arg[0]["weight"] == pytest.approx(0.88)


@pytest.mark.asyncio
async def test_search_4way_rrf_with_graph_hops_fuses_neighbors_deterministically():
    base_hit = SearchResult(
        chunk_id=CHUNK_1,
        content="Seed chunk content",
        source_path="books/pkg-1/document.md",
        source_type="markdown",
        chunk_index=0,
        score=1.0 / 61.0,
        namespace="arcanada-books-kb",
        metadata={"package_id": "pkg-1", "page_start": 1, "page_end": 2},
    )
    neighbor_hit = SearchResult(
        chunk_id=CHUNK_2,
        content="Graph neighbor content",
        source_path="books/pkg-1/objects/obj-2",
        source_type="book_object",
        chunk_index=0,
        score=0.0,
        namespace="arcanada-books-kb",
        metadata={"package_id": "pkg-1", "object_id": "obj-2", "page_start": 42, "page_end": 42},
    )
    with (
        patch("scrutator.search.searcher.embed_single", new_callable=AsyncMock, return_value=[0.1] * 1024),
        patch("scrutator.search.searcher.embed_sparse", new_callable=AsyncMock, return_value=[{"seed": 1.0}]),
        patch("scrutator.search.searcher.hybrid_search", new_callable=AsyncMock, return_value=[base_hit]),
        patch(
            "scrutator.search.searcher.traverse_graph",
            new_callable=AsyncMock,
            return_value=(
                [
                    {
                        "chunk_id": CHUNK_2,
                        "source_path": "books/pkg-1/objects/obj-2",
                        "source_type": "book_object",
                        "chunk_index": 0,
                        "hop_distance": 1,
                        "score": 0.9,
                    }
                ],
                [],
                [],
            ),
        ),
        patch("scrutator.search.searcher.fetch_chunks_by_ids", new_callable=AsyncMock, return_value=[neighbor_hit]),
    ):
        resp = await search(query="seed query", namespace_id=5, limit=5, graph_hops=2, graph_weight=1.0)

    assert resp.total == 2
    assert [r.chunk_id for r in resp.results] == [CHUNK_1, CHUNK_2]
    assert resp.results[1].score == pytest.approx(1.0 / 61.0)
    assert resp.results[1].citation is not None
    assert resp.results[1].citation.graph_hop == 1
    assert resp.results[1].citation.page_start == 42
    assert resp.telemetry is not None
    assert resp.telemetry.rrf_mode == "4way"
    assert resp.telemetry.graph_ms >= 0.0
    assert resp.telemetry.chunks_scanned == 2


def test_graph_traverse_endpoint_respects_acl_and_returns_telemetry():
    ctx = TenantContext(
        principal_id="reader-1",
        principal_type="service",
        allowed_namespace_ids=frozenset({5}),
        allowed_namespace_names=frozenset({"arcanada-books-kb"}),
        scopes=frozenset({"kb:ltm.read"}),
    )
    app.dependency_overrides = {}
    from scrutator.auth.dependency import require_tenant_context

    app.dependency_overrides[require_tenant_context] = lambda: ctx
    try:
        with (
            patch("scrutator.health.resolve_namespace_selector", new_callable=AsyncMock, return_value=5),
            patch(
                "scrutator.health.traverse_graph",
                new_callable=AsyncMock,
                return_value=(
                    [
                        {
                            "chunk_id": CHUNK_2,
                            "source_path": "books/pkg-1/objects/obj-2",
                            "source_type": "book_object",
                            "chunk_index": 0,
                            "hop_distance": 1,
                            "score": 0.9,
                            "object_id": "obj-2",
                            "page_start": 42,
                            "page_end": 42,
                            "package_id": "pkg-1",
                        }
                    ],
                    [
                        {
                            "entity_id": CHUNK_3,
                            "name": "pkg-1:obj-2",
                            "entity_type": "fact",
                            "source_chunk_id": CHUNK_2,
                            "hop_distance": 1,
                            "properties": {},
                        }
                    ],
                    [
                        {
                            "source_id": CHUNK_1,
                            "target_id": CHUNK_2,
                            "edge_type": "supports",
                            "weight": 0.9,
                            "hop_distance": 1,
                            "kind": "chunk",
                            "evidence": "p42",
                        }
                    ],
                ),
            ),
            TestClient(app) as client,
        ):
            r = client.post(
                "/v1/graph/traverse",
                json={
                    "namespace": "arcanada-books-kb",
                    "seed_chunk_ids": [CHUNK_1],
                    "max_hops": 2,
                    "edge_types": ["supports"],
                    "limit": 20,
                },
            )
        assert r.status_code == 200, r.text
        data = r.json()
        assert data["namespace"] == "arcanada-books-kb"
        assert len(data["neighbor_chunks"]) == 1
        assert data["neighbor_chunks"][0]["chunk_id"] == CHUNK_2
        assert data["neighbor_chunks"][0]["hop_distance"] == 1
        assert len(data["entities"]) == 1
        assert len(data["edges"]) == 1
        assert data["telemetry"]["chunks_scanned"] == 1
    finally:
        app.dependency_overrides.clear()


def test_graph_traverse_request_requires_at_least_one_seed():
    with pytest.raises(ValueError, match="at least one of"):
        GraphTraverseRequest(namespace="arcanada-books-kb")


# ── S2.4: Page anchors + native book-package/2 ingest ────────────────


def test_chunker_parses_canonical_and_legacy_page_anchors_without_splitting_mid_anchor():
    doc = (
        "# Chapter 1\n\n"
        '<a id="p0001"></a>\n'
        "First page intro text.\n\n"
        '<a id="p0002"></a>\n'
        "Second page continuation.\n\n"
        "## Section 1.2\n\n"
        "Text continuing on page two before page three.\n\n"
        "<!-- page: 3 -->\n"
        "Third page legacy comment anchor.\n"
    )
    res = chunk_document(doc, source_path="books/pkg-1/document.md", source_type="markdown")
    assert len(res.chunks) == 2
    assert res.chunks[0].metadata.page_start == 1
    assert res.chunks[0].metadata.page_end == 2
    assert res.chunks[1].metadata.page_start == 2
    assert res.chunks[1].metadata.page_end == 3

    # Verify _hard_split never slices inside a <a id="pNNNN"></a> anchor
    dense_text = ("word " * 8) + '<a id="p0042"></a>' + ("word " * 8)
    parts = _hard_split(dense_text, max_tokens=10)
    assert all(extract_page_numbers(p) == [42] or "<a id=" not in p for p in parts), (
        f"anchor was split across chunks: {parts}"
    )


@pytest.mark.asyncio
async def test_book_package_ingest_anchors_relations_to_exact_object_chunks():
    req = BookPackageIngestRequest(
        namespace="arcanada-books-kb",
        package_id="pkg-example-001",
        manifest=BookPackageManifest(
            schema_version="book-package/2",
            book_id="book-example-001",
            title="Example Book",
            language="en",
            content_sha256="sha256:" + "a" * 64,
        ),
        batch_index=0,
        batch_total=1,
        document_slices=[
            BookDocumentSlice(
                source_path="books/pkg-example-001/document.md#part-0",
                content='# Intro\n<a id="p0001"></a>\nPage one content.\n<a id="p0002"></a>\nPage two.',
            )
        ],
        objects=[
            BookPackageObject(object_id="obj-001", object_type="fact", page=1, content="Fact one"),
            BookPackageObject(object_id="obj-002", object_type="claim", page=2, content="Claim two"),
        ],
        relations=[
            BookPackageRelation(
                source_object_id="obj-001",
                target_object_id="obj-002",
                relation="supports",
                weight=0.9,
                page=1,
                evidence="Page 1 supports claim on page 2",
            ),
            BookPackageRelation(
                source_object_id="obj-001",
                target_object_id="obj-missing",
                relation="refutes",
                weight=0.5,
            ),
        ],
    )

    persisted_chunks: list[dict] = []

    async def fake_replace(chunks, embeddings, sparse_weights, namespace_id, project_id=None, **_kw):
        persisted_chunks.extend(chunks)
        return len(chunks)

    with (
        patch("scrutator.search.book_ingest.upsert_namespace", new_callable=AsyncMock, return_value=11),
        patch(
            "scrutator.search.book_ingest._embed_single_document",
            new_callable=AsyncMock,
            side_effect=lambda texts: ([[0.1] * 1024 for _ in texts], [{"t": 1.0} for _ in texts]),
        ),
        patch("scrutator.search.book_ingest.replace_source_chunks_atomic", side_effect=fake_replace),
        patch("scrutator.search.book_ingest.resolve_book_object_chunks", new_callable=AsyncMock, return_value={}),
        patch(
            "scrutator.search.book_ingest.upsert_book_relations", new_callable=AsyncMock, return_value=1
        ) as mock_upsert_rels,
    ):
        resp = await ingest_book_package(req)

    assert resp.package_id == "pkg-example-001"
    assert resp.namespace == "arcanada-books-kb"
    assert resp.chunks_indexed == 3  # 1 document slice chunk + 2 object chunks
    assert resp.objects_indexed == 2
    assert resp.edges_indexed == 1
    assert resp.unresolved_relations == 1
    assert len(resp.doc_ids) == 3
    assert "books/pkg-example-001/document.md#part-0" in resp.content_hashes

    # Verify exact object chunk anchoring (never document slice chunk_ids[0])
    doc_chunk_id = persisted_chunks[0]["id"]
    obj1_chunk_id = persisted_chunks[1]["id"]
    obj2_chunk_id = persisted_chunks[2]["id"]
    assert persisted_chunks[0]["metadata"]["page_start"] == 1
    assert persisted_chunks[0]["metadata"]["page_end"] == 2
    assert persisted_chunks[1]["source_type"] == "book_object"
    assert persisted_chunks[1]["metadata"]["object_id"] == "obj-001"

    rels_passed = mock_upsert_rels.await_args.kwargs["relations"]
    assert len(rels_passed) == 1
    assert rels_passed[0]["source_chunk_id"] == obj1_chunk_id
    assert rels_passed[0]["target_chunk_id"] == obj2_chunk_id
    assert rels_passed[0]["source_chunk_id"] != doc_chunk_id


def test_book_package_ingest_endpoint_enforces_feeder_namespace_scope():
    from scrutator.auth.capabilities import require_feeder_capability

    app.dependency_overrides[require_feeder_capability] = lambda: NamespaceCapability(
        namespaces=frozenset({"other-ns"})
    )
    try:
        with TestClient(app) as client:
            r = client.post(
                "/v1/book-package/ingest",
                json={
                    "namespace": "arcanada-books-kb",
                    "package_id": "pkg-1",
                    "manifest": {
                        "schema_version": "book-package/2",
                        "book_id": "b-1",
                        "title": "Book",
                        "language": "en",
                        "content_sha256": "sha256:" + "0" * 64,
                    },
                    "objects": [{"object_id": "o1", "object_type": "fact", "page": 1, "content": "hi"}],
                },
            )
        assert r.status_code == 403
    finally:
        app.dependency_overrides.clear()


# ── S2.6: Prometheus /metrics exposition ─────────────────────────────


def test_metrics_endpoint_exposes_prometheus_text_format():
    pool = _make_pool_mock(AsyncMock())
    with (
        patch("scrutator.health.get_pool", new_callable=AsyncMock, return_value=pool),
        patch(
            "scrutator.health.get_metrics_counts",
            new_callable=AsyncMock,
            return_value=({"arcanada-books-kb": 42}, 10, 25),
        ),
        TestClient(app) as client,
    ):
        r = client.get("/metrics")
    assert r.status_code == 200
    assert "text/plain" in r.headers["content-type"]
    body = r.text
    assert "# TYPE scrutator_search_stage_duration_seconds histogram" in body
    assert "# TYPE scrutator_search_requests_total counter" in body
    assert "# TYPE scrutator_ingest_requests_total counter" in body
    assert "scrutator_db_pool_size 4" in body
    assert "scrutator_db_pool_free 3" in body
    assert 'scrutator_namespace_chunks{namespace="arcanada-books-kb"} 42' in body
    assert "scrutator_graph_edges_total 10" in body
    assert "scrutator_entity_edges_total 25" in body


# ── Bug 4: GET /v1/chunks package_id lookup & 422 guard ──────────────


@pytest.mark.asyncio
async def test_get_chunks_by_package_id_filters_metadata_and_optional_source_path():
    from scrutator.db.repository import get_chunks_by_package_id

    conn = AsyncMock()
    conn.fetch.return_value = [
        {
            "chunk_id": CHUNK_1,
            "chunk_index": 0,
            "source_type": "book_object",
            "source_path": "books/pkg-42/objects/obj-1",
            "content_preview": "Canonical fact",
            "metadata": '{"package_id": "pkg-42", "object_id": "obj-1"}',
        }
    ]
    pool = _make_pool_mock(conn)

    with patch("scrutator.db.repository.get_pool", new_callable=AsyncMock, return_value=pool):
        rows = await get_chunks_by_package_id("pkg-42", namespace_id=5, source_path="books/pkg-42/objects/obj-1")

    assert len(rows) == 1
    assert rows[0].chunk_id == CHUNK_1
    assert rows[0].metadata["package_id"] == "pkg-42"
    sql = conn.fetch.call_args[0][0]
    params = conn.fetch.call_args[0][1:]
    assert "metadata->>'package_id' = $1" in sql
    assert "namespace_id = $2" in sql
    assert "source_path = $3" in sql
    assert params == ("pkg-42", 5, "books/pkg-42/objects/obj-1")


def test_chunks_endpoint_accepts_package_id_and_returns_list():
    from scrutator.auth.dependency import require_tenant_context
    from scrutator.db.models import ChunkLookupResult

    ctx = TenantContext(
        principal_id="reader-1",
        principal_type="service",
        allowed_namespace_ids=frozenset({5}),
        allowed_namespace_names=frozenset({"arcanada-books-kb"}),
        scopes=frozenset({"kb:ltm.read"}),
    )
    mock_rows = [
        ChunkLookupResult(
            chunk_id=CHUNK_1,
            chunk_index=0,
            source_path="books/pkg-42/objects/obj-1",
            source_type="book_object",
            content_preview="Fact 1",
            metadata={"package_id": "pkg-42", "object_id": "obj-1"},
        )
    ]
    app.dependency_overrides[require_tenant_context] = lambda: ctx
    try:
        with (
            patch("scrutator.health.resolve_namespace_selector", new_callable=AsyncMock, return_value=5),
            patch(
                "scrutator.health.get_chunks_by_package_id",
                new_callable=AsyncMock,
                return_value=mock_rows,
            ) as mock_by_pkg,
            TestClient(app) as client,
        ):
            r = client.get("/v1/chunks", params={"namespace": "arcanada-books-kb", "package_id": "pkg-42"})
        assert r.status_code == 200, r.text
        data = r.json()
        assert isinstance(data, list)
        assert len(data) == 1
        assert data[0]["chunk_id"] == CHUNK_1
        assert data[0]["metadata"]["package_id"] == "pkg-42"
        mock_by_pkg.assert_awaited_once_with(
            "pkg-42",
            namespace_id=5,
            source_path=None,
            include_content=True,
            include_metadata=True,
            limit=None,
            offset=0,
        )
    finally:
        app.dependency_overrides.clear()


def test_chunks_endpoint_include_content_false_forwards_flag_and_projects_content_hash():
    from scrutator.auth.dependency import require_tenant_context
    from scrutator.db.models import ChunkLookupResult

    doc_hash = "sha256:" + "b" * 64
    ctx = TenantContext(
        principal_id="reader-1",
        principal_type="service",
        allowed_namespace_ids=frozenset({5}),
        allowed_namespace_names=frozenset({"arcanada-books-kb"}),
        scopes=frozenset({"kb:ltm.read"}),
    )
    mock_rows = [
        ChunkLookupResult(
            chunk_id=CHUNK_1,
            chunk_index=0,
            source_path="books/pkg-42/objects/obj-1",
            source_type="book_object",
            content_preview="",
            content_hash=doc_hash,
            metadata={"package_id": "pkg-42", "object_id": "obj-1", "section": {"doc_content_hash": doc_hash}},
        )
    ]
    app.dependency_overrides[require_tenant_context] = lambda: ctx
    try:
        with (
            patch("scrutator.health.resolve_namespace_selector", new_callable=AsyncMock, return_value=5),
            patch(
                "scrutator.health.get_chunks_by_package_id",
                new_callable=AsyncMock,
                return_value=mock_rows,
            ) as mock_by_pkg,
            TestClient(app) as client,
        ):
            r = client.get(
                "/v1/chunks",
                params={"namespace": "arcanada-books-kb", "package_id": "pkg-42", "include_content": "false"},
            )
        assert r.status_code == 200, r.text
        data = r.json()
        assert len(data) == 1
        assert data[0]["content_hash"] == doc_hash
        assert data[0]["content_preview"] == ""
        mock_by_pkg.assert_awaited_once_with(
            "pkg-42",
            namespace_id=5,
            source_path=None,
            include_content=False,
            include_metadata=True,
            limit=None,
            offset=0,
        )
    finally:
        app.dependency_overrides.clear()


def test_chunks_endpoint_requires_source_path_or_package_id():
    from scrutator.auth.dependency import require_tenant_context

    ctx = TenantContext(
        principal_id="reader-1",
        principal_type="service",
        allowed_namespace_ids=frozenset({5}),
        allowed_namespace_names=frozenset({"arcanada-books-kb"}),
        scopes=frozenset({"kb:ltm.read"}),
    )
    app.dependency_overrides[require_tenant_context] = lambda: ctx
    try:
        with TestClient(app) as client:
            r = client.get("/v1/chunks", params={"namespace": "arcanada-books-kb"})
        assert r.status_code == 422
    finally:
        app.dependency_overrides.clear()


# ── Bug 2: Canonical KCBookObject/v2 + KCBookRelation/v2 + manifest ──


def test_book_package_ingest_accepts_canonical_v2_aliases_and_nested_manifest():
    from scrutator.auth.capabilities import require_feeder_capability

    payload = {
        "namespace": "arcanada-books-kb",
        "package_id": "pkg-canonical-001",
        "manifest": {
            "schema_version": "book-package/2",
            "work": {"work_id": "work-canonical-001", "title": "Canonical Book Title"},
            "edition": {"language": "ru"},
            "content_sha256": "sha256:" + "d" * 64,
        },
        "objects": [
            {
                "object_id": "obj-a",
                "object_kind": "fact",
                "text": "Canonical fact text from KCBookObject/v2",
                "evidence": [{"page": 11, "quote": "p11"}],
            },
            {
                "object_id": "obj-b",
                "object_kind": "claim",
                "text": "Canonical claim text from KCBookObject/v2",
                "evidence": [{"anchor": {"page": 14, "section": "ch2"}}],
            },
        ],
        "relations": [
            {
                "from": "obj-a",
                "to": "obj-b",
                "relation_type": "supports",
                "weight": 0.85,
                "evidence": [{"anchor": {"page": 14}, "quote": "supports claim"}],
            },
            {
                "from": "obj-b",
                "to": "obj-a",
                "relation_type": "cites",
                "evidence": {"page": 15, "quote": "back reference"},
            },
        ],
    }

    req = BookPackageIngestRequest.model_validate(payload)
    assert req.manifest.book_id == "work-canonical-001"
    assert req.manifest.title == "Canonical Book Title"
    assert req.manifest.language == "ru"
    assert req.objects[0].object_type == "fact"
    assert req.objects[0].content == "Canonical fact text from KCBookObject/v2"
    assert req.objects[0].page == 11
    assert req.objects[1].object_type == "claim"
    assert req.objects[1].page == 14
    assert req.relations[0].source_object_id == "obj-a"
    assert req.relations[0].target_object_id == "obj-b"
    assert req.relations[0].relation == "supports"
    assert req.relations[0].page == 14
    assert isinstance(req.relations[0].evidence, str)
    assert '"page": 14' in req.relations[0].evidence
    assert req.relations[1].page == 15
    assert isinstance(req.relations[1].evidence, str)
    assert '"page": 15' in req.relations[1].evidence

    persisted_chunks: list[dict] = []

    async def fake_replace(chunks, embeddings, sparse_weights, namespace_id, project_id=None, **_kw):
        persisted_chunks.extend(chunks)
        return len(chunks)

    app.dependency_overrides[require_feeder_capability] = lambda: NamespaceCapability(
        namespaces=frozenset({"arcanada-books-kb"})
    )
    try:
        with (
            patch("scrutator.search.book_ingest.upsert_namespace", new_callable=AsyncMock, return_value=11),
            patch(
                "scrutator.search.book_ingest._embed_single_document",
                new_callable=AsyncMock,
                side_effect=lambda texts: ([[0.1] * 1024 for _ in texts], [{"t": 1.0} for _ in texts]),
            ),
            patch("scrutator.search.book_ingest.replace_source_chunks_atomic", side_effect=fake_replace),
            patch("scrutator.search.book_ingest.resolve_book_object_chunks", new_callable=AsyncMock, return_value={}),
            patch(
                "scrutator.search.book_ingest.upsert_book_relations", new_callable=AsyncMock, return_value=2
            ) as mock_upsert_rels,
            TestClient(app) as client,
        ):
            r = client.post("/v1/book-package/ingest", json=payload)
        assert r.status_code == 200, r.text
        data = r.json()
        assert data["objects_indexed"] == 2
        assert data["edges_indexed"] == 2
        assert data["unresolved_relations"] == 0
        assert persisted_chunks[0]["metadata"]["book_id"] == "work-canonical-001"
        assert persisted_chunks[0]["metadata"]["book_language"] == "ru"
        assert persisted_chunks[0]["metadata"]["page_start"] == 11
        assert persisted_chunks[1]["metadata"]["page_start"] == 14
        rels_passed = mock_upsert_rels.await_args.kwargs["relations"]
        assert len(rels_passed) == 2
        assert rels_passed[0]["relation"] == "supports"
        assert rels_passed[0]["page"] == 14
        assert rels_passed[1]["relation"] == "cites"
        assert rels_passed[1]["page"] == 15
    finally:
        app.dependency_overrides.clear()


# ── KC2 §4 Provenance, Admission Honesty, Rights Gate, PIP-R013 ──────


@pytest.mark.asyncio
async def test_book_package_ingest_persists_kc2_provenance_and_v2_semantic_contract():
    req = BookPackageIngestRequest(
        namespace="arcanada-books-kb",
        package_id="pkg-kc2-001",
        manifest=BookPackageManifest(
            schema_version="book-package/2",
            book_id="book-kc2-001",
            title="KC2 Canon Book",
            language="en",
            content_sha256="sha256:" + "e" * 64,
            repository="Arcanada-one/books-vault",
            source_commit="deadbeef12345678",
            relative_path="books/kc2-canon/package.json",
            revision_id="rev-2026-12-21",
            byte_digest="sha256:" + "1" * 64,
            semantic_content_digest="sha256:" + "2" * 64,
            generation_id="gen-42",
            kc2_admission="admitted",
            semantics_status="verified",
            extraction_status="complete",
            quality_status="OK",
            damage_place_count=0,
            package_status="published",
            rights_license_class="third_party_restricted",
            publishable_layers=["metadata", "objects"],
            integrity_status="verified",
        ),
        document_slices=[
            BookDocumentSlice(
                source_path="books/pkg-kc2-001/document.md#part-0",
                content='# Ch 1\n<a id="p0005"></a>\nBody text on page 5.',
            )
        ],
        objects=[
            BookPackageObject(
                object_id="obj-1",
                object_type="claim",
                page=5,
                page_end=6,
                content="Author claim with qualifiers",
                origin="extracted_direct",
                presented_as_author=True,
                status="active",
                qualifiers={"certainty": "high"},
                conditions=["under_load"],
                facets={"domain": "systems"},
            ),
            BookPackageObject(
                object_id="obj-2",
                object_type="fact",
                page=7,
                content="Supporting fact",
                origin="editorial_note",
                presented_as_author=False,
                status="active",
            ),
        ],
        relations=[
            BookPackageRelation(
                source_object_id="obj-2",
                target_object_id="obj-1",
                relation="supports",
                page=7,
                origin="extracted_direct",
                presented_as_author=True,
                status="active",
                qualifiers={"strength": "strong"},
                conditions={"scope": "chapter_1"},
                facets=["causal"],
            )
        ],
    )

    persisted_chunks: list[dict] = []

    async def fake_replace(chunks, embeddings, sparse_weights, namespace_id, project_id=None, **_kw):
        persisted_chunks.extend(chunks)
        return len(chunks)

    with (
        patch("scrutator.search.book_ingest.upsert_namespace", new_callable=AsyncMock, return_value=11),
        patch(
            "scrutator.search.book_ingest._embed_single_document",
            new_callable=AsyncMock,
            side_effect=lambda texts: ([[0.1] * 1024 for _ in texts], [{"t": 1.0} for _ in texts]),
        ),
        patch("scrutator.search.book_ingest.replace_source_chunks_atomic", side_effect=fake_replace),
        patch("scrutator.search.book_ingest.resolve_book_object_chunks", new_callable=AsyncMock, return_value={}),
        patch(
            "scrutator.search.book_ingest.upsert_book_relations", new_callable=AsyncMock, return_value=1
        ) as mock_upsert_rels,
    ):
        resp = await ingest_book_package(req)

    assert resp.chunks_indexed == 3
    assert resp.objects_indexed == 2
    assert resp.edges_indexed == 1

    # Every chunk (document slice AND book_object) carries full KC2 §4 provenance + admission + rights
    for chunk in persisted_chunks:
        meta = chunk["metadata"]
        assert meta["repository"] == "Arcanada-one/books-vault"
        assert meta["source_commit"] == "deadbeef12345678"
        assert meta["relative_path"] == "books/kc2-canon/package.json"
        assert meta["revision_id"] == "rev-2026-12-21"
        assert meta["byte_digest"] == "sha256:" + "1" * 64
        assert meta["semantic_content_digest"] == "sha256:" + "2" * 64
        assert meta["generation_id"] == "gen-42"
        assert meta["kc2_admission"] == "admitted"
        assert meta["semantics_status"] == "verified"
        assert meta["extraction_status"] == "complete"
        assert meta["quality_status"] == "OK"
        assert meta["damage_place_count"] == 0
        assert meta["package_status"] == "published"
        assert meta["rights_license_class"] == "third_party_restricted"
        assert meta["publishable_layers"] == ["metadata", "objects"]
        assert meta["integrity_status"] == "verified"
        assert meta["content_sha256"] == "sha256:" + "e" * 64

    # KCBookObject/v2 fields preserved on object chunks (never silently stripped)
    obj1_meta = persisted_chunks[1]["metadata"]
    assert obj1_meta["origin"] == "extracted_direct"
    assert obj1_meta["presented_as_author"] is True
    assert obj1_meta["status"] == "active"
    assert obj1_meta["qualifiers"] == {"certainty": "high"}
    assert obj1_meta["conditions"] == ["under_load"]
    assert obj1_meta["facets"] == {"domain": "systems"}

    # KCBookRelation/v2 fields preserved into relation properties
    rels_passed = mock_upsert_rels.await_args.kwargs["relations"]
    assert len(rels_passed) == 1
    rel_props = rels_passed[0]["properties"]
    assert rel_props["origin"] == "extracted_direct"
    assert rel_props["presented_as_author"] is True
    assert rel_props["status"] == "active"
    assert rel_props["qualifiers"] == {"strength": "strong"}
    assert rel_props["conditions"] == {"scope": "chapter_1"}
    assert rel_props["facets"] == ["causal"]


@pytest.mark.asyncio
async def test_book_package_ingest_objects_only_skips_document_slices():
    req = BookPackageIngestRequest(
        namespace="arcanada-books-kb",
        package_id="pkg-obj-only",
        manifest=BookPackageManifest(
            book_id="book-obj-only",
            title="Objects Only Book",
            content_sha256="sha256:" + "f" * 64,
        ),
        objects_only=True,
        document_slices=[
            BookDocumentSlice(
                source_path="books/pkg-obj-only/document.md#part-0",
                content="# Ignored Slice\nThis slice must be skipped when objects_only=True.",
            )
        ],
        objects=[
            BookPackageObject(object_id="obj-1", object_type="fact", page=3, content="Indexed object"),
        ],
    )

    persisted_chunks: list[dict] = []

    async def fake_replace(chunks, embeddings, sparse_weights, namespace_id, project_id=None, **_kw):
        persisted_chunks.extend(chunks)
        return len(chunks)

    with (
        patch("scrutator.search.book_ingest.upsert_namespace", new_callable=AsyncMock, return_value=11),
        patch(
            "scrutator.search.book_ingest._embed_single_document",
            new_callable=AsyncMock,
            side_effect=lambda texts: ([[0.1] * 1024 for _ in texts], [{"t": 1.0} for _ in texts]),
        ),
        patch("scrutator.search.book_ingest.replace_source_chunks_atomic", side_effect=fake_replace),
    ):
        resp = await ingest_book_package(req)

    assert resp.chunks_indexed == 1
    assert resp.objects_indexed == 1
    assert len(persisted_chunks) == 1
    assert persisted_chunks[0]["source_type"] == "book_object"
    assert persisted_chunks[0]["metadata"]["object_id"] == "obj-1"


@pytest.mark.asyncio
async def test_book_package_ingest_filters_stale_and_rejected_by_default():
    def _make_req(*, include_inactive: bool) -> BookPackageIngestRequest:
        return BookPackageIngestRequest(
            namespace="arcanada-books-kb",
            package_id="pkg-status-filter",
            manifest=BookPackageManifest(
                book_id="book-status-filter",
                title="Status Filter Book",
                content_sha256="sha256:" + "a" * 64,
            ),
            include_inactive=include_inactive,
            objects=[
                BookPackageObject(object_id="obj-ok", object_type="fact", content="Active fact", status="active"),
                BookPackageObject(object_id="obj-none", object_type="fact", content="Unlabeled fact"),
                BookPackageObject(object_id="obj-stale", object_type="fact", content="Stale fact", status="stale"),
                BookPackageObject(
                    object_id="obj-rejected", object_type="fact", content="Rejected fact", status="rejected"
                ),
            ],
            relations=[
                BookPackageRelation(
                    source_object_id="obj-ok",
                    target_object_id="obj-none",
                    relation="supports",
                    status="active",
                ),
                BookPackageRelation(
                    source_object_id="obj-ok",
                    target_object_id="obj-none",
                    relation="cites",
                    status="stale",
                ),
                BookPackageRelation(
                    source_object_id="obj-ok",
                    target_object_id="obj-none",
                    relation="refutes",
                    status="rejected",
                ),
            ],
        )

    async def _run(include_inactive: bool):
        persisted: list[dict] = []

        async def fake_replace(chunks, embeddings, sparse_weights, namespace_id, project_id=None, **_kw):
            persisted.extend(chunks)
            return len(chunks)

        with (
            patch("scrutator.search.book_ingest.upsert_namespace", new_callable=AsyncMock, return_value=11),
            patch(
                "scrutator.search.book_ingest._embed_single_document",
                new_callable=AsyncMock,
                side_effect=lambda texts: ([[0.1] * 1024 for _ in texts], [{"t": 1.0} for _ in texts]),
            ),
            patch("scrutator.search.book_ingest.replace_source_chunks_atomic", side_effect=fake_replace),
            patch("scrutator.search.book_ingest.resolve_book_object_chunks", new_callable=AsyncMock, return_value={}),
            patch(
                "scrutator.search.book_ingest.upsert_book_relations",
                new_callable=AsyncMock,
                side_effect=lambda **kw: len(kw["relations"]),
            ) as mock_rels,
        ):
            resp = await ingest_book_package(_make_req(include_inactive=include_inactive))
        return resp, persisted, mock_rels.await_args.kwargs["relations"]

    resp_default, chunks_default, rels_default = await _run(include_inactive=False)
    assert resp_default.objects_indexed == 2
    assert {c["metadata"]["object_id"] for c in chunks_default} == {"obj-ok", "obj-none"}
    assert len(rels_default) == 1
    assert rels_default[0]["relation"] == "supports"

    resp_all, chunks_all, rels_all = await _run(include_inactive=True)
    assert resp_all.objects_indexed == 4
    assert {c["metadata"]["object_id"] for c in chunks_all} == {"obj-ok", "obj-none", "obj-stale", "obj-rejected"}
    assert len(rels_all) == 3


@pytest.mark.asyncio
async def test_hybrid_search_excludes_damaged_by_default_and_allows_opt_in():
    from scrutator.db.repository import hybrid_search

    conn = AsyncMock()
    conn.fetch.return_value = []
    pool = _make_pool_mock(conn)

    with patch("scrutator.db.repository.get_pool", new_callable=AsyncMock, return_value=pool):
        await hybrid_search(
            query_embedding=[0.1] * 1024,
            query_text="damaged test",
            namespace_id=5,
            query_sparse={"damaged": 1.0},
        )
    sql_default = conn.fetch.call_args[0][0]
    assert "COALESCE(c.metadata->>'quality_status', '') != 'DAMAGED'" in sql_default

    conn.fetch.reset_mock()
    with patch("scrutator.db.repository.get_pool", new_callable=AsyncMock, return_value=pool):
        await hybrid_search(
            query_embedding=[0.1] * 1024,
            query_text="damaged test",
            namespace_id=5,
            query_sparse={"damaged": 1.0},
            include_damaged=True,
        )
    sql_opt_in = conn.fetch.call_args[0][0]
    assert "DAMAGED" not in sql_opt_in


@pytest.mark.asyncio
async def test_search_citation_projection_damaged_honesty_and_rights_gate():
    clean_hit = SearchResult(
        chunk_id=CHUNK_1,
        content="Clean verified evidence on page 10.",
        source_path="books/pkg-1/objects/obj-1",
        source_type="book_object",
        chunk_index=0,
        score=0.04,
        namespace="arcanada-books-kb",
        metadata={
            "package_id": "pkg-1",
            "object_id": "obj-1",
            "page_start": 10,
            "page_end": 12,
            "quality_status": "OK",
            "damage_place_count": 0,
            "kc2_admission": "admitted",
            "rights_license_class": "third_party_restricted",
            "content_sha256": "sha256:" + "c" * 64,
            "repository": "Arcanada-one/books",
            "source_commit": "abc1234",
            "generation_id": "gen-7",
            "origin": "extracted_direct",
        },
    )
    damaged_hit = SearchResult(
        chunk_id=CHUNK_2,
        content="Corrupted OCR fragment.",
        source_path="books/pkg-bad/objects/obj-bad",
        source_type="book_object",
        chunk_index=0,
        score=0.05,
        namespace="arcanada-books-kb",
        metadata={
            "package_id": "pkg-bad",
            "object_id": "obj-bad",
            "page_start": 4,
            "page_end": 4,
            "quality_status": "DAMAGED",
            "damage_place_count": 17,
            "kc2_admission": "not_measured",
            "rights_license_class": "open",
        },
    )

    with (
        patch("scrutator.search.searcher.embed_single", new_callable=AsyncMock, return_value=[0.1] * 1024),
        patch("scrutator.search.searcher.embed_sparse", new_callable=AsyncMock, return_value=[{"q": 1.0}]),
        patch(
            "scrutator.search.searcher.hybrid_search",
            new_callable=AsyncMock,
            return_value=[damaged_hit, clean_hit],
        ),
    ):
        # Default: DAMAGED excluded, restricted verbatim retained unless opted into redaction
        resp_default = await search(query="evidence", namespace_id=5)
        assert [r.chunk_id for r in resp_default.results] == [CHUNK_1]
        cit = resp_default.results[0].citation
        assert cit is not None
        assert cit.quality_status == "OK"
        assert cit.damage_place_count == 0
        assert cit.kc2_admission == "admitted"
        assert cit.rights_license_class == "third_party_restricted"
        assert cit.content_sha256 == "sha256:" + "c" * 64
        assert cit.repository == "Arcanada-one/books"
        assert cit.source_commit == "abc1234"
        assert cit.generation_id == "gen-7"
        assert cit.origin == "extracted_direct"
        assert cit.dedup_key == "pkg-1:10:12"
        assert resp_default.results[0].content == "Clean verified evidence on page 10."

        # include_damaged=True + exclude_restricted_verbatim=True:
        # DAMAGED hit is surfaced with honest quality_status/damage_place_count;
        # third_party_restricted hit has verbatim content omitted while keeping citation metadata.
        resp_opts = await search(
            query="evidence",
            namespace_id=5,
            include_damaged=True,
            exclude_restricted_verbatim=True,
        )
        assert [r.chunk_id for r in resp_opts.results] == [CHUNK_2, CHUNK_1]
        assert resp_opts.results[0].citation is not None
        assert resp_opts.results[0].citation.quality_status == "DAMAGED"
        assert resp_opts.results[0].citation.damage_place_count == 17
        assert resp_opts.results[0].citation.dedup_key == "pkg-bad:4:4"
        assert resp_opts.results[0].content == "Corrupted OCR fragment."

        assert resp_opts.results[1].content == ""
        assert resp_opts.results[1].citation is not None
        assert resp_opts.results[1].citation.rights_license_class == "third_party_restricted"
        assert resp_opts.results[1].citation.dedup_key == "pkg-1:10:12"


# ── SRCH-EMBED-LATENCY-01: Query embedding LRU+TTL cache & ingest semaphore ──


@pytest.mark.asyncio
async def test_search_query_embed_cache_miss_then_hit_avoids_second_embed_call():
    from scrutator.metrics import metrics

    before_hits = metrics._embed_cache_hits
    before_misses = metrics._embed_cache_misses

    # Default: telemetry_include_cache_hit=False omits embed_cache_hit from wire JSON
    # for strict downstream schemas (e.g. Custodium additionalProperties=false).
    with (
        patch("scrutator.search.searcher.embed_single", new_callable=AsyncMock, return_value=[0.25] * 1024) as m_dense,
        patch(
            "scrutator.search.searcher.embed_sparse", new_callable=AsyncMock, return_value=[{"cache": 1.5}]
        ) as m_sparse,
        patch("scrutator.search.searcher.hybrid_search", new_callable=AsyncMock, return_value=[]),
    ):
        resp_miss = await search(query="unique latency query", namespace_id=5, use_sparse=True)
        resp_hit = await search(query="unique latency query", namespace_id=5, use_sparse=True)

    assert resp_miss.telemetry is not None
    assert resp_miss.telemetry.embed_cache_hit is None
    assert "embed_cache_hit" not in resp_miss.telemetry.model_dump()
    assert resp_hit.telemetry is not None
    assert resp_hit.telemetry.embed_cache_hit is None
    assert "embed_cache_hit" not in resp_hit.telemetry.model_dump()
    # Zero second HTTP embed call on cache hit
    m_dense.assert_awaited_once_with("unique latency query")
    m_sparse.assert_awaited_once_with(["unique latency query"])
    assert metrics._embed_cache_misses == before_misses + 1
    assert metrics._embed_cache_hits == before_hits + 1

    # Opt-in: telemetry_include_cache_hit=True exposes embed_cache_hit on wire JSON
    with (
        patch.object(settings, "telemetry_include_cache_hit", True),
        patch("scrutator.search.searcher.embed_single", new_callable=AsyncMock, return_value=[0.5] * 1024) as m_dense2,
        patch(
            "scrutator.search.searcher.embed_sparse", new_callable=AsyncMock, return_value=[{"optin": 1.0}]
        ) as m_sparse2,
        patch("scrutator.search.searcher.hybrid_search", new_callable=AsyncMock, return_value=[]),
    ):
        resp_opt_miss = await search(query="opt-in cache telemetry query", namespace_id=5, use_sparse=True)
        resp_opt_hit = await search(query="opt-in cache telemetry query", namespace_id=5, use_sparse=True)

    assert resp_opt_miss.telemetry is not None
    assert resp_opt_miss.telemetry.embed_cache_hit is False
    assert resp_opt_miss.telemetry.model_dump()["embed_cache_hit"] is False
    assert resp_opt_hit.telemetry is not None
    assert resp_opt_hit.telemetry.embed_cache_hit is True
    assert resp_opt_hit.telemetry.model_dump()["embed_cache_hit"] is True
    m_dense2.assert_awaited_once_with("opt-in cache telemetry query")
    m_sparse2.assert_awaited_once_with(["opt-in cache telemetry query"])

    rendered = metrics.render()
    assert "# TYPE scrutator_embed_cache_hits_total counter" in rendered
    assert "# TYPE scrutator_embed_cache_misses_total counter" in rendered


def test_query_embed_cache_ttl_expiry_lru_eviction_and_sha256_key():
    from scrutator.search.embedder import QueryEmbeddingCache, _query_cache_key

    now = [100.0]
    cache = QueryEmbeddingCache(clock=lambda: now[0])

    with (
        patch.object(settings, "query_embed_cache_max_size", 2),
        patch.object(settings, "query_embed_cache_ttl_s", 10.0),
    ):
        cache.put("bge-m3", "secret query A", [1.0] * 4, {"a": 1.0}, has_sparse=True)
        cache.put("bge-m3", "secret query B", [2.0] * 4, {"b": 1.0}, has_sparse=True)

        # Raw query text never stored in keys (sha256(model_id + "\0" + query_text))
        expected_key_a = _query_cache_key("bge-m3", "secret query A")
        assert expected_key_a in cache._store
        assert all("secret query" not in k for k in cache._store)
        # Model ID isolates cache keys
        assert cache.get("other-model", "secret query A", require_sparse=True) is None

        # Touch A so B becomes least-recently-used; inserting C evicts B, keeps A & C
        assert cache.get("bge-m3", "secret query A", require_sparse=True) == ([1.0] * 4, {"a": 1.0})
        cache.put("bge-m3", "secret query C", [3.0] * 4, {"c": 1.0}, has_sparse=True)
        assert len(cache) == 2
        assert cache.get("bge-m3", "secret query B", require_sparse=True) is None
        assert cache.get("bge-m3", "secret query A", require_sparse=True) == ([1.0] * 4, {"a": 1.0})
        assert cache.get("bge-m3", "secret query C", require_sparse=True) == ([3.0] * 4, {"c": 1.0})

        # Advance clock past TTL -> entry expires
        now[0] += 10.1
        assert cache.get("bge-m3", "secret query A", require_sparse=True) is None
        assert cache.get("bge-m3", "secret query C", require_sparse=True) is None


@pytest.mark.asyncio
async def test_ingest_embed_semaphore_bounds_bulk_concurrency():
    import asyncio

    from scrutator.search.indexer import _embed_single_document

    in_flight = 0
    max_in_flight = 0

    async def slow_dense(texts: list[str]) -> list[list[float]]:
        nonlocal in_flight, max_in_flight
        in_flight += 1
        max_in_flight = max(max_in_flight, in_flight)
        try:
            await asyncio.sleep(0.02)
            return [[0.1] * 1024 for _ in texts]
        finally:
            in_flight -= 1

    with (
        patch.object(settings, "ingest_embed_concurrency", 1),
        patch.object(settings, "embedding_dense_sparse_enabled", False),
        patch("scrutator.search.indexer.embed_texts", side_effect=slow_dense),
        patch(
            "scrutator.search.indexer.embed_sparse",
            new_callable=AsyncMock,
            side_effect=lambda texts: [{"tok": 1.0} for _ in texts],
        ),
    ):
        await asyncio.gather(
            _embed_single_document(["doc-1"]),
            _embed_single_document(["doc-2"]),
            _embed_single_document(["doc-3"]),
        )

    assert max_in_flight == 1


def test_the_page_filter_is_the_expression_of_its_index():
    from pathlib import Path

    from scrutator.db.repository import PAGE_RANGE_SQL, _build_hybrid_filter_clauses

    root = Path(__file__).parents[1]
    for name in ("src/scrutator/db/schema.sql", "migrations/009_chunk_page_range_index.sql"):
        text = " ".join((root / name).read_text().split())
        index = text[text.rindex("idx_chunks_meta_pages ON chunks") :].split(";")[0]
        assert f"(({PAGE_RANGE_SQL}))" in index, name
        assert index.endswith("WHERE metadata->>'page_start' IS NOT NULL"), name

    sql, params = _build_hybrid_filter_clauses(start_idx=4, book_id="b", page_max=25, maturity=None)
    assert params == ["b", None, 25] and "int4range($5::int, $6::int, '[]')" in sql
