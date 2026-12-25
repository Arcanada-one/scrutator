"""Health check endpoint + API routers — minimal FastAPI app."""

import asyncio
import logging
import time
from contextlib import asynccontextmanager, suppress
from uuid import UUID

from fastapi import Depends, FastAPI, Header, HTTPException, Query
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, PlainTextResponse

from scrutator import __version__, access_log
from scrutator.auth.capabilities import (
    CapabilityProjectionCapability,
    FeederCapabilityResponse,
    NamespaceCapability,
    RollbackCapabilityResponse,
    require_capability_projection_capability,
    require_feeder_capability,
    require_rollback_capability,
)
from scrutator.auth.dependency import (
    require_ltm_write_scope,
    require_tenant_context,
    resolve_namespace_selector,
    resolve_project_write_namespace,
)
from scrutator.auth.models import TenantContext
from scrutator.capability_projection import (
    CAPABILITY_PROJECTION_MAX_REQUEST_BYTES,
    CapabilityProjectionReceipt,
    CapabilityProjectionRequest,
    canonical_projection_content,
    capability_projection_namespace,
    capability_projection_source_path,
    validate_capability_projection_namespace_base,
)
from scrutator.chunker import model_limit
from scrutator.chunker.engine import chunk_document
from scrutator.chunker.models import ChunkRequest, ChunkResponse
from scrutator.config import settings
from scrutator.db.connection import (
    apply_schema,
    backfill_missing_section_provenance,
    backfill_sparse_postings,
    check_search_capability,
    close_pool,
    get_pool,
)
from scrutator.db.models import (
    BOOK_PACKAGE_MAX_REQUEST_BYTES,
    INDEX_BATCH_MAX_DOCUMENT_BYTES,
    INDEX_BATCH_MAX_REQUEST_BYTES,
    BatchIndexRequest,
    BatchIndexResponse,
    BookPackageIngestRequest,
    BookPackageIngestResponse,
    ChunkLookupResult,
    DeleteSourceRequest,
    DeleteSourceResponse,
    FetchRequest,
    FetchResponse,
    GraphEntityNode,
    GraphNeighborChunk,
    GraphTraverseEdge,
    GraphTraverseRequest,
    GraphTraverseResponse,
    IndexRequest,
    IndexResponse,
    IndexStats,
    NamespaceCreate,
    NamespaceInfo,
    OutlineResponse,
    ProjectWritePreflightResponse,
    SearchRequest,
    SearchResponse,
    SearchTelemetry,
    SectionContext,
)
from scrutator.db.repository import (
    delete_by_source,
    delete_edges_by_creator,
    get_chunks_by_package_id,
    get_chunks_by_source_path,
    get_edges_for_chunk,
    get_metrics_counts,
    get_namespaces,
    get_stats,
    insert_edges,
    traverse_graph,
    upsert_namespace,
)
from scrutator.dream.analyzer import analyze as dream_analyze
from scrutator.dream.edges import create_edges_by_path
from scrutator.dream.models import (
    DreamAnalysisRequest,
    DreamAnalysisResult,
    EdgeCreate,
    EdgeCreateByPath,
    EdgeCreateByPathResponse,
    EdgeInfo,
)
from scrutator.memory.models import (
    MemoryBulkRequest,
    MemoryBulkResponse,
    MemoryIndexResponse,
    MemoryRecallRequest,
    MemoryRecallResponse,
    MemoryRecord,
    MemoryStats,
)
from scrutator.memory.service import (
    bulk_index as memory_bulk_index,
)
from scrutator.memory.service import (
    get_memory_stats,
    index_memory,
)
from scrutator.memory.service import (
    recall as memory_recall,
)
from scrutator.metrics import metrics
from scrutator.request_limits import BoundedRequestBodyMiddleware
from scrutator.request_rate_limit import SlidingWindowRateLimiter
from scrutator.search.book_ingest import ingest_book_package
from scrutator.search.embedder import close_client as close_embedding_client
from scrutator.search.embedder import tally_cuts
from scrutator.search.fetcher import fetch as fetch_document
from scrutator.search.indexer import BatchIndexLimitError, index_document, index_documents, populate_exact_evidence
from scrutator.search.navigator import build_outline, build_section_context
from scrutator.search.searcher import search

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup: connect to DB and apply schema. Shutdown: close pool."""
    backfill_task: asyncio.Task[int] | None = None
    sparse_backfill_task: asyncio.Task[int] | None = None
    # Not inside the try below: without the pinned tokenizer the service must not start.
    if model_limit.enabled():
        model_limit.require_tokenizer()
    else:
        logger.warning("The model token limit is OFF: text behind it gets no vector")
    try:
        await get_pool()
        await apply_schema()
        await check_search_capability()
        backfill_task = asyncio.create_task(backfill_missing_section_provenance())
        sparse_backfill_task = asyncio.create_task(backfill_sparse_postings())
    except Exception:
        pass  # DB optional — chunking works without it
    yield
    for task in (backfill_task, sparse_backfill_task):
        if task is not None and not task.done():
            task.cancel()
            with suppress(asyncio.CancelledError, Exception):
                await task
    await close_embedding_client()
    await close_pool()


app = FastAPI(title=settings.app_name, version=settings.app_version, lifespan=lifespan)
evidence_exact_rate_limiter = SlidingWindowRateLimiter()
# Bound the wire body before JSON decoding; escaped content can take up to six
# wire bytes per UTF-8 content byte, with a bounded envelope allowance.
app.add_middleware(
    BoundedRequestBodyMiddleware,
    path="/v1/index/evidence-exact",
    max_bytes=6 * settings.evidence_population_max_bytes + 65536,
)
app.add_middleware(
    BoundedRequestBodyMiddleware,
    path="/v1/index/batch",
    max_bytes=INDEX_BATCH_MAX_REQUEST_BYTES,
)
app.add_middleware(
    BoundedRequestBodyMiddleware,
    path="/v1/index/capability-projection",
    max_bytes=CAPABILITY_PROJECTION_MAX_REQUEST_BYTES,
)
app.add_middleware(
    BoundedRequestBodyMiddleware,
    path="/v1/project/index",
    max_bytes=INDEX_BATCH_MAX_REQUEST_BYTES,
)
app.add_middleware(
    BoundedRequestBodyMiddleware,
    path="/v1/book-package/ingest",
    max_bytes=BOOK_PACKAGE_MAX_REQUEST_BYTES,
)


# Durable access log (Muneral 4e0054f0). Added LAST so that it is the OUTERMOST middleware and also records
# the requests the body-size guards above refuse. It never reads credentials or bodies; see access_log.py.
app.add_middleware(
    access_log.AccessLogMiddleware,
    directory=settings.access_log_dir or None,
    backups=settings.access_log_backups,
)


@app.exception_handler(RequestValidationError)
async def non_echoing_request_validation_error(_request, exc: RequestValidationError) -> JSONResponse:
    """Return typed validation details without echoing unencodable request values."""
    detail = [
        {
            "type": error["type"],
            "loc": list(error["loc"]),
            "msg": error["msg"],
        }
        for error in exc.errors()
    ]
    return JSONResponse(status_code=422, content={"detail": detail})


# LTM router
from scrutator.ltm.router import router as ltm_router  # noqa: E402

app.include_router(ltm_router)
from scrutator.kc_router import router as kc_private_router  # noqa: E402

app.include_router(kc_private_router)


@app.get("/health")
async def health() -> dict:
    return {
        "status": "ok",
        "service": settings.app_name,
        "version": __version__,
    }


@app.get("/metrics", response_class=PlainTextResponse)
async def metrics_endpoint() -> PlainTextResponse:
    """Prometheus text exposition metrics (S2.6) scrapeable by obs-alloy / obs-mimir."""
    db_pool_size: int | None = None
    db_pool_free: int | None = None
    namespace_chunks: dict[str, int] | None = None
    graph_edges_total: int | None = None
    entity_edges_total: int | None = None
    try:
        pool = await get_pool()
        if hasattr(pool, "get_size"):
            db_pool_size = int(pool.get_size())
        if hasattr(pool, "get_idle_size"):
            db_pool_free = int(pool.get_idle_size())
        namespace_chunks, graph_edges_total, entity_edges_total = await get_metrics_counts()
    except Exception:
        pass
    body = metrics.render(
        db_pool_size=db_pool_size,
        db_pool_free=db_pool_free,
        namespace_chunks=namespace_chunks,
        graph_edges_total=graph_edges_total,
        entity_edges_total=entity_edges_total,
    )
    return PlainTextResponse(body, media_type="text/plain; version=0.0.4; charset=utf-8")


@app.post("/v1/chunk", response_model=ChunkResponse)
async def chunk_endpoint(request: ChunkRequest, ctx: TenantContext = Depends(require_tenant_context)) -> ChunkResponse:
    result = chunk_document(
        content=request.content,
        source_path=request.source_path,
        source_type=request.source_type,
        max_tokens=request.max_tokens,
        overlap_tokens=request.overlap_tokens,
    )
    return ChunkResponse(
        chunks=result.chunks,
        total_chunks=result.total_chunks,
        total_tokens=result.total_tokens,
        strategy_used=result.strategy_used,
    )


@app.post("/v1/index/evidence-exact", response_model=IndexResponse)
async def exact_evidence_endpoint(
    request: IndexRequest,
    capability: NamespaceCapability = Depends(require_feeder_capability),
) -> IndexResponse:
    # Select namespace exclusively from explicit server scope and dedicated writer authority;
    # payload namespace cannot redirect the effect or confer reader-to-writer authority.
    scope = settings.evidence_exact_namespaces
    if not settings.evidence_exact_bytes or scope is None or len(scope) != 1:
        raise HTTPException(status_code=409, detail="explicit singleton exact evidence scope required")
    namespace = scope[0]
    access_log.note_namespace(namespace)
    if namespace not in capability.namespaces or not settings.evidence_exact_enabled_for(namespace):
        raise HTTPException(status_code=403, detail="exact evidence namespace outside feeder scope")
    try:
        retry_after = evidence_exact_rate_limiter.try_acquire(namespace)
    except ValueError as exc:
        logger.error("Exact evidence rate limiter scope changed after initialization")
        raise HTTPException(status_code=503, detail="exact evidence rate limiter unavailable") from exc
    if retry_after is not None:
        raise HTTPException(
            status_code=429,
            detail="exact evidence request rate limit exceeded",
            headers={"Retry-After": str(retry_after)},
        )
    try:
        return await populate_exact_evidence(request.content, request.source_path, namespace)
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except Exception as exc:
        # Driver errors can include query argument text. Record only the class and
        # return a fixed response so private raw content never enters error output.
        logger.error("Exact evidence population failed: error_type=%s", type(exc).__name__)
        raise HTTPException(status_code=503, detail="exact evidence population failed") from None


@app.post("/v1/index", response_model=IndexResponse)
async def index_endpoint(
    request: IndexRequest,
    capability: NamespaceCapability = Depends(require_feeder_capability),
) -> IndexResponse:
    # Reader namespace grants never imply mutation authority. Indexing is
    # intentionally restricted to the dedicated, namespace-scoped Feeder
    # credential even when the bearer principal may read this namespace.
    access_log.note_namespace(request.namespace)
    if request.namespace not in capability.namespaces:
        raise HTTPException(status_code=403, detail="namespace outside feeder scope")
    try:
        return await index_document(
            content=request.content,
            source_path=request.source_path,
            namespace=request.namespace,
            project=request.project,
            source_type=request.source_type,
            max_tokens=request.max_tokens,
            overlap_tokens=request.overlap_tokens,
        )
    except BatchIndexLimitError as exc:
        # SRCH-0038 1a: skills exact-bytes blob exceeds the 256 KB cap — client-side size fault.
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as e:
        logger.exception("Index failed for %s", request.source_path)
        raise HTTPException(status_code=503, detail=f"Index failed: {type(e).__name__}: {e}") from e


@app.post("/v1/index/capability-projection", response_model=CapabilityProjectionReceipt)
async def capability_projection_endpoint(
    request: CapabilityProjectionRequest,
    capability: CapabilityProjectionCapability = Depends(require_capability_projection_capability),
) -> CapabilityProjectionReceipt:
    """Index one PostgreSQL-origin capability as non-authorizing search evidence."""
    try:
        namespace_base = validate_capability_projection_namespace_base(settings.capability_projection_namespace_base)
    except ValueError as exc:
        logger.error("Capability projection namespace configuration is invalid")
        raise HTTPException(
            status_code=503,
            detail="Capability projection target is unavailable",
        ) from exc
    if request.tenant_id not in capability.tenants:
        raise HTTPException(
            status_code=403,
            detail="tenant outside capability projection scope",
        )
    namespace = capability_projection_namespace(namespace_base, request.tenant_id)
    source_path = capability_projection_source_path(
        namespace_base,
        request.tenant_id,
        request.revision,
    )
    try:
        indexed = await index_document(
            content=canonical_projection_content(request),
            source_path=source_path,
            namespace=namespace,
            project="capability-registry",
            source_type="capability-registry",
            max_tokens=512,
            overlap_tokens=50,
        )
    except BatchIndexLimitError as exc:
        raise HTTPException(status_code=422, detail="Capability projection exceeds index limits") from exc
    except Exception as exc:
        logger.exception("Capability projection indexing failed for %s", source_path)
        raise HTTPException(status_code=503, detail="Capability projection indexing failed") from exc
    if indexed.source_path != source_path or indexed.namespace != namespace:
        logger.error("Capability projection index result crossed its server-derived scope")
        raise HTTPException(status_code=503, detail="Capability projection index result is inconsistent")
    return CapabilityProjectionReceipt(
        tenant_id=request.tenant_id,
        revision=request.revision,
        digest=request.digest,
        source_path=indexed.source_path,
        namespace=indexed.namespace,
        chunks_indexed=indexed.chunks_indexed,
        strategy_used=indexed.strategy_used,
    )


@app.get("/v1/index/capability", response_model=FeederCapabilityResponse)
async def feeder_capability_endpoint(
    capability: NamespaceCapability = Depends(require_feeder_capability),
) -> FeederCapabilityResponse:
    """Return only the effective namespace scope for this feeder credential."""
    return FeederCapabilityResponse(namespaces=sorted(capability.namespaces))


@app.get(
    "/v1/index/rollback-capability",
    response_model=RollbackCapabilityResponse,
)
async def rollback_capability_endpoint(
    capability: NamespaceCapability = Depends(require_rollback_capability),
) -> RollbackCapabilityResponse:
    """Return only the effective scope of this rollback credential."""
    return RollbackCapabilityResponse(
        namespaces=sorted(capability.namespaces),
        operator=capability.operator,
    )


@app.post("/v1/index/batch", response_model=BatchIndexResponse)
async def batch_index_endpoint(
    request: BatchIndexRequest,
    capability: NamespaceCapability = Depends(require_feeder_capability),
) -> BatchIndexResponse:
    for document in request.documents:
        access_log.note_namespace(document.namespace)
    if request.documents[0].namespace not in capability.namespaces:
        raise HTTPException(status_code=403, detail="namespace outside feeder scope")
    try:
        with tally_cuts() as tally:
            results = await index_documents(request.documents)
        return BatchIndexResponse(results=results, chunks_cut=tally.chunks_cut)
    except BatchIndexLimitError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.delete("/v1/index", response_model=DeleteSourceResponse)
async def delete_source_endpoint(
    request: DeleteSourceRequest,
    capability: NamespaceCapability = Depends(require_rollback_capability),
) -> DeleteSourceResponse:
    """Tombstone one source inside a namespace granted to the caller."""
    # Read-capable bearer principals cannot delete. Only the two dedicated
    # rollback credentials carry mutation authority.
    access_log.note_namespace(request.namespace)
    if not capability.operator and request.namespace not in capability.namespaces:
        raise HTTPException(status_code=403, detail="namespace outside rollback scope")
    pool = await get_pool()
    async with pool.acquire() as conn:
        namespace_id = await conn.fetchval("SELECT id FROM namespaces WHERE name=$1", request.namespace)
    if namespace_id is None:
        raise HTTPException(status_code=404, detail="namespace not found")
    try:
        deleted = await delete_by_source(request.source_path, namespace_id)
        return DeleteSourceResponse(
            namespace=request.namespace,
            source_path=request.source_path,
            chunks_deleted=deleted,
        )
    except Exception as e:
        raise HTTPException(status_code=503, detail=f"Delete failed: {e}") from e


@app.get("/v1/project/write-preflight", response_model=ProjectWritePreflightResponse)
async def project_write_preflight(
    namespace: str,
    ctx: TenantContext = Depends(require_ltm_write_scope),
) -> ProjectWritePreflightResponse:
    """Check current principal scope and namespace grant without a mutation."""
    effective_namespace, _ = await resolve_project_write_namespace(ctx, namespace)
    return ProjectWritePreflightResponse(namespace=effective_namespace)


@app.post("/v1/project/index", response_model=IndexResponse)
async def project_index_endpoint(
    request: IndexRequest,
    ctx: TenantContext = Depends(require_ltm_write_scope),
) -> IndexResponse:
    """Index through the principal's dedicated namespace, never a Feeder token."""
    namespace, namespace_id = await resolve_project_write_namespace(ctx, request.namespace)
    if request.project is not None and request.project != namespace:
        raise HTTPException(status_code=403, detail="project outside write scope")
    try:
        if len(request.content.encode("utf-8")) > INDEX_BATCH_MAX_DOCUMENT_BYTES:
            raise HTTPException(status_code=422, detail="document content exceeds project write byte limit")
    except UnicodeEncodeError as exc:
        raise HTTPException(status_code=422, detail="document content has invalid Unicode") from exc
    try:
        result = await index_document(
            content=request.content,
            source_path=request.source_path,
            namespace=namespace,
            project=namespace,
            source_type=request.source_type,
            max_tokens=request.max_tokens,
            overlap_tokens=request.overlap_tokens,
            authorized_namespace_id=namespace_id,
        )
    except BatchIndexLimitError as exc:
        raise HTTPException(status_code=422, detail="project document exceeds index limits") from exc
    except Exception as exc:
        logger.error("Project index failed: error_type=%s", type(exc).__name__)
        raise HTTPException(status_code=503, detail="project index failed") from None
    if result.namespace != namespace or result.source_path != request.source_path:
        logger.error("Project index result crossed its server-derived source scope")
        raise HTTPException(status_code=503, detail="project index result is inconsistent")
    return result


@app.delete("/v1/project/index", response_model=DeleteSourceResponse)
async def project_delete_source_endpoint(
    request: DeleteSourceRequest,
    ctx: TenantContext = Depends(require_ltm_write_scope),
) -> DeleteSourceResponse:
    """Delete one source through the principal's dedicated namespace grant."""
    namespace, namespace_id = await resolve_project_write_namespace(ctx, request.namespace)
    try:
        deleted = await delete_by_source(request.source_path, namespace_id)
    except Exception as exc:
        logger.error("Project source delete failed: error_type=%s", type(exc).__name__)
        raise HTTPException(status_code=503, detail="project source delete failed") from None
    return DeleteSourceResponse(namespace=namespace, source_path=request.source_path, chunks_deleted=deleted)


@app.post("/v1/search", response_model=SearchResponse)
async def search_endpoint(
    request: SearchRequest, ctx: TenantContext = Depends(require_tenant_context)
) -> SearchResponse:
    # ARAS-0057: maturity floor is valid only for the configured skills namespace.
    # A supplied floor with a non-skills or omitted namespace is a clear 422,
    # validated BEFORE namespace resolution so the error is never masked by a
    # cross-namespace 404 or an authz 401/403.
    if request.maturity is not None and request.namespace != settings.skills_namespace:
        raise HTTPException(
            status_code=422,
            detail="maturity floor requires the configured skills namespace",
        )
    access_log.note_query(request.query)
    namespace_id = await resolve_namespace_selector(ctx, request.namespace)
    try:
        search_kwargs: dict = {
            "query": request.query,
            "namespace_id": namespace_id,
            "project": request.project,
            "source_type": request.source_type,
            "limit": request.limit,
            "min_score": request.min_score,
            "include_content": request.include_content,
            "group_by": request.group_by,
            "maturity": request.maturity,
        }
        if not request.use_sparse:
            search_kwargs["use_sparse"] = False
        if request.package_id is not None:
            search_kwargs["package_id"] = request.package_id
        if request.book_id is not None:
            search_kwargs["book_id"] = request.book_id
        if request.object_types is not None:
            search_kwargs["object_types"] = request.object_types
        if request.page_min is not None:
            search_kwargs["page_min"] = request.page_min
        if request.page_max is not None:
            search_kwargs["page_max"] = request.page_max
        if request.graph_hops:
            search_kwargs["graph_hops"] = request.graph_hops
        if request.graph_edge_types is not None:
            search_kwargs["graph_edge_types"] = request.graph_edge_types
        if request.graph_weight != 1.0:
            search_kwargs["graph_weight"] = request.graph_weight
        if request.include_damaged:
            search_kwargs["include_damaged"] = True
        if request.exclude_restricted_verbatim:
            search_kwargs["exclude_restricted_verbatim"] = True
        return await search(**search_kwargs)
    except Exception as e:
        metrics.inc_search_request("unknown", "error")
        raise HTTPException(status_code=503, detail=f"Search failed: {e}") from e


@app.post("/v1/graph/traverse", response_model=GraphTraverseResponse)
async def graph_traverse_endpoint(
    request: GraphTraverseRequest,
    ctx: TenantContext = Depends(require_tenant_context),
) -> GraphTraverseResponse:
    """Bounded 1-2 hop graph traversal across graph_edges and entity_edges (S2.3)."""
    start = time.monotonic()
    access_log.note_namespace(request.namespace)
    namespace_id = await resolve_namespace_selector(ctx, request.namespace)
    try:
        neighbor_chunks, entity_nodes, edges = await traverse_graph(
            namespace_id=namespace_id,
            seed_chunk_ids=request.seed_chunk_ids,
            seed_entity_names=request.seed_entity_names,
            seed_object_ids=request.seed_object_ids,
            max_hops=request.max_hops,
            edge_types=request.edge_types,
            limit=request.limit,
        )
        elapsed_ms = (time.monotonic() - start) * 1000.0
        metrics.observe_stage_ms("graph", elapsed_ms)
        metrics.inc_graph_traverse("ok")
        return GraphTraverseResponse(
            namespace=request.namespace,
            neighbor_chunks=[GraphNeighborChunk(**c) for c in neighbor_chunks],
            entities=[GraphEntityNode(**e) for e in entity_nodes],
            edges=[GraphTraverseEdge(**e) for e in edges],
            telemetry=SearchTelemetry(
                graph_ms=round(elapsed_ms, 2),
                total_ms=round(elapsed_ms, 2),
                chunks_scanned=len(neighbor_chunks),
            ),
        )
    except HTTPException:
        raise
    except Exception as e:
        metrics.inc_graph_traverse("error")
        raise HTTPException(status_code=503, detail=f"Graph traverse failed: {e}") from e


def _call_key(value: str | None) -> str | None:
    """The header as a call key: 1-256 printable ASCII characters, else nothing is stored."""
    return value if value and len(value) <= 256 and value.isascii() and value.isprintable() else None


@app.post("/v1/book-package/ingest", response_model=BookPackageIngestResponse)
async def book_package_ingest_endpoint(
    request: BookPackageIngestRequest,
    capability: NamespaceCapability = Depends(require_feeder_capability),
    x_idempotency_key: str | None = Header(default=None),
) -> BookPackageIngestResponse:
    """Native book-package/2 bounded batch ingestion (S2.4)."""
    access_log.note_namespace(request.namespace)
    if request.namespace not in capability.namespaces:
        raise HTTPException(status_code=403, detail="namespace outside feeder scope")
    try:
        # Custodium sets this header to its own call key; a direct holder of the feeder token may set any value.
        return await ingest_book_package(request, call_key=_call_key(x_idempotency_key))
    except BatchIndexLimitError as exc:
        metrics.inc_ingest_request("book_package", "error")
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as e:
        metrics.inc_ingest_request("book_package", "error")
        logger.exception("Book-package ingest failed for %s", request.package_id)
        raise HTTPException(status_code=503, detail=f"Book-package ingest failed: {type(e).__name__}: {e}") from e


@app.post("/v1/fetch", response_model=FetchResponse)
async def fetch_endpoint(request: FetchRequest, ctx: TenantContext = Depends(require_tenant_context)) -> FetchResponse:
    """Exact whole-document fetch-by-id (SRCH-0038).

    Namespace authorization is identical to /v1/search: the caller's allowed-namespace set
    scopes every lookup (S2); an unknown or cross-namespace id answers 404 with no existence
    oracle. Selectors are opaque-only (S3, enforced at FetchRequest validation).

    `trust_class` is a NON-AUTHORIZING hint (D5): a `"skill"` label does NOT authorize
    execution — the execution gate is the ARAS interpreter's config-pinned blake3 (D8), never
    Scrutator. `content_hash` is the whole-document sha256 stamped at ingest and returned as
    stored — never recomputed over this response (S1).
    """
    try:
        return await fetch_document(request, ctx.allowed_namespace_ids)
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=503, detail=f"Fetch failed: {e}") from e


# ── Navigation endpoints (SRCH-0021) ─────────────────────────────────


@app.get("/v1/navigate/outline", response_model=OutlineResponse)
async def navigate_outline(
    namespace: str,
    source_path: str,
    max_nodes: int = 2000,
    ctx: TenantContext = Depends(require_tenant_context),
) -> OutlineResponse:
    await resolve_namespace_selector(ctx, namespace)
    return await build_outline(namespace=namespace, source_path=source_path, max_nodes=max_nodes)


@app.get("/v1/navigate/section", response_model=SectionContext)
async def navigate_section(
    chunk_id: str,
    ctx: TenantContext = Depends(require_tenant_context),
) -> SectionContext:
    return await build_section_context(chunk_id, ctx.allowed_namespace_ids)


@app.get("/v1/chunks", response_model=list[ChunkLookupResult])
async def get_chunks(
    source_path: str | None = None,
    namespace: str | None = None,
    package_id: str | None = None,
    include_content: bool = True,
    include_metadata: bool = True,
    limit: int | None = Query(default=None, ge=1),
    offset: int = Query(default=0, ge=0),
    ctx: TenantContext = Depends(require_tenant_context),
) -> list[ChunkLookupResult]:
    clean_source_path = source_path.strip() if source_path and source_path.strip() else None
    clean_package_id = package_id.strip() if package_id and package_id.strip() else None
    if clean_source_path is None and clean_package_id is None:
        raise HTTPException(
            status_code=422,
            detail="At least one of source_path or package_id is required",
        )
    namespace_id = await resolve_namespace_selector(ctx, namespace)
    try:
        if clean_package_id is not None:
            return await get_chunks_by_package_id(
                clean_package_id,
                namespace_id=namespace_id,
                source_path=clean_source_path,
                include_content=include_content,
                include_metadata=include_metadata,
                limit=limit,
                offset=offset,
            )
        assert clean_source_path is not None
        return await get_chunks_by_source_path(
            clean_source_path,
            namespace_id,
            include_content=include_content,
            include_metadata=include_metadata,
            limit=limit,
            offset=offset,
        )
    except Exception as e:
        raise HTTPException(status_code=503, detail=f"Chunk lookup failed: {e}") from e


@app.post("/v1/namespaces", response_model=NamespaceInfo)
async def create_namespace(
    request: NamespaceCreate, ctx: TenantContext = Depends(require_ltm_write_scope)
) -> NamespaceInfo:
    # Privileged write: namespace creation requires a verified principal — never permitted
    # for the grace-window anonymous context, even while SCRUTATOR_AUTH_ENFORCE=False.
    if ctx.principal_id == "anonymous":
        raise HTTPException(status_code=401, detail="namespace creation requires an authenticated principal")
    if request.name not in ctx.allowed_namespace_names:
        raise HTTPException(status_code=403, detail="namespace outside caller scope")
    try:
        ns_id = await upsert_namespace(request.name, request.description)
        return NamespaceInfo(id=ns_id, name=request.name, description=request.description, chunk_count=0)
    except Exception as e:
        raise HTTPException(status_code=503, detail=f"Namespace creation failed: {e}") from e


@app.get("/v1/namespaces", response_model=list[NamespaceInfo])
async def list_namespaces(ctx: TenantContext = Depends(require_tenant_context)) -> list[NamespaceInfo]:
    try:
        return await get_namespaces(namespace_ids=ctx.allowed_namespace_ids)
    except Exception as e:
        raise HTTPException(status_code=503, detail=f"Failed to list namespaces: {e}") from e


@app.get("/v1/stats", response_model=IndexStats)
async def stats_endpoint(ctx: TenantContext = Depends(require_tenant_context)) -> IndexStats:
    try:
        data = await get_stats(namespace_ids=ctx.allowed_namespace_ids)
        return IndexStats(**data)
    except Exception as e:
        raise HTTPException(status_code=503, detail=f"Failed to get stats: {e}") from e


# ── Dream endpoints ─────────────────────────────────────────────────


@app.post("/v1/dream/analyze", response_model=DreamAnalysisResult)
async def dream_analyze_endpoint(
    request: DreamAnalysisRequest, ctx: TenantContext = Depends(require_tenant_context)
) -> DreamAnalysisResult:
    try:
        return await dream_analyze(request, namespace_ids=ctx.allowed_namespace_ids)
    except Exception as e:
        raise HTTPException(status_code=503, detail=f"Dream analysis failed: {e}") from e


@app.post("/v1/edges")
async def create_edges(edges: list[EdgeCreate], ctx: TenantContext = Depends(require_ltm_write_scope)) -> dict:
    try:
        result = await insert_edges([e.model_dump() for e in edges], ctx.allowed_namespace_ids)
        # A2-308: `created` counts rows that did not exist before, not edges accepted for
        # upsert. `updated`/`conflicts`/`out_of_scope` are additive.
        return {
            "created": result.created,
            "updated": result.updated,
            "out_of_scope": result.out_of_scope,
            "conflicts": list(result.conflicts),
        }
    except Exception as e:
        raise HTTPException(status_code=503, detail=f"Edge creation failed: {e}") from e


@app.get("/v1/edges/{chunk_id}", response_model=list[EdgeInfo])
async def get_edges(chunk_id: UUID, ctx: TenantContext = Depends(require_tenant_context)) -> list[EdgeInfo]:
    # Typed so a malformed id is the caller's 422. As `str` it reached the `$1::uuid` cast and came
    # back as a 503 carrying the driver's error text (A2-324, measured on production).
    try:
        rows = await get_edges_for_chunk(str(chunk_id), ctx.allowed_namespace_ids)
        return [EdgeInfo(**r) for r in rows]
    except Exception as e:
        raise HTTPException(status_code=503, detail=f"Failed to get edges: {e}") from e


@app.delete("/v1/edges")
async def delete_edges(
    created_by: str,
    namespace: str | None = None,
    ctx: TenantContext = Depends(require_ltm_write_scope),
) -> dict:
    namespace_id = await resolve_namespace_selector(ctx, namespace)
    try:
        count = await delete_edges_by_creator(created_by, namespace_id)
        return {"deleted": count}
    except Exception as e:
        raise HTTPException(status_code=503, detail=f"Edge deletion failed: {e}") from e


@app.post("/v1/edges/by-path", response_model=EdgeCreateByPathResponse)
async def create_edges_by_path_endpoint(
    edges: list[EdgeCreateByPath],
    namespace: str | None = None,
    ctx: TenantContext = Depends(require_ltm_write_scope),
) -> EdgeCreateByPathResponse:
    namespace_id = await resolve_namespace_selector(ctx, namespace)
    try:
        return await create_edges_by_path(edges, namespace_id)
    except Exception as e:
        raise HTTPException(status_code=503, detail=f"Edge creation by path failed: {e}") from e


# ── Memory endpoints ───────────────────────────────────────────────


@app.post("/v1/memories", response_model=MemoryIndexResponse)
async def create_memory(
    record: MemoryRecord, ctx: TenantContext = Depends(require_ltm_write_scope)
) -> MemoryIndexResponse:
    namespace_id = await resolve_namespace_selector(ctx, record.namespace)
    try:
        return await index_memory(record, namespace_id)
    except Exception as e:
        raise HTTPException(status_code=503, detail=f"Memory index failed: {e}") from e


@app.post("/v1/memories/bulk", response_model=MemoryBulkResponse)
async def create_memories_bulk(
    request: MemoryBulkRequest, ctx: TenantContext = Depends(require_ltm_write_scope)
) -> MemoryBulkResponse:
    namespace_ids = {
        namespace: await resolve_namespace_selector(ctx, namespace)
        for namespace in {record.namespace for record in request.memories}
    }
    try:
        return await memory_bulk_index(request.memories, namespace_ids)
    except Exception as e:
        raise HTTPException(status_code=503, detail=f"Bulk memory index failed: {e}") from e


@app.post("/v1/memories/recall", response_model=MemoryRecallResponse)
async def recall_memories(
    request: MemoryRecallRequest, ctx: TenantContext = Depends(require_tenant_context)
) -> MemoryRecallResponse:
    access_log.note_query(request.query)
    namespace_id = await resolve_namespace_selector(ctx, request.namespace)
    try:
        return await memory_recall(request, namespace_id)
    except Exception as e:
        raise HTTPException(status_code=503, detail=f"Memory recall failed: {e}") from e


@app.get("/v1/memories/stats", response_model=MemoryStats)
async def memory_stats_endpoint(ctx: TenantContext = Depends(require_tenant_context)) -> MemoryStats:
    try:
        return await get_memory_stats(ctx.allowed_namespace_ids)
    except Exception as e:
        raise HTTPException(status_code=503, detail=f"Memory stats failed: {e}") from e


@app.delete("/v1/memories")
async def delete_memories(
    actor: str,
    namespace: str | None = None,
    ctx: TenantContext = Depends(require_ltm_write_scope),
) -> dict:
    from scrutator.db.repository import delete_memories_by_actor

    namespace_id = await resolve_namespace_selector(ctx, namespace)
    try:
        count = await delete_memories_by_actor(actor, namespace_id)
        return {"deleted": count}
    except Exception as e:
        raise HTTPException(status_code=503, detail=f"Memory deletion failed: {e}") from e
