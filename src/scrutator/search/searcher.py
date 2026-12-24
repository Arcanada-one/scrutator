"""Hybrid search engine — embed query, RRF ranking, optional graph expansion, telemetry."""

from __future__ import annotations

import logging
import time
from collections.abc import Awaitable, Callable
from typing import Literal

import httpx
from tenacity import RetryError

from scrutator.chunker.tokenizer import token_count
from scrutator.config import settings
from scrutator.db.kc_generations import GenerationEligibility
from scrutator.db.models import (
    Citation,
    GroupedSearchResult,
    InjectionSignal,
    SearchResponse,
    SearchResult,
    SearchTelemetry,
    build_citation,
)
from scrutator.db.repository import fetch_chunks_by_ids, hybrid_search, traverse_graph
from scrutator.metrics import metrics
from scrutator.search.embedder import (
    EmbeddingError,
    embed_query_dense_sparse,
    embed_single,
    embed_sparse,
    get_cached_query_embedding,
    put_cached_query_embedding,
)
from scrutator.search.ingest_safety import source_trust_tier
from scrutator.search.reranker import rerank

logger = logging.getLogger(__name__)


def _apply_ingest_safety(results: list[SearchResult]) -> None:
    """ARAS-0055: surface `trust_tier` (derived server-side from `source_path`) and the
    ingest-time `injection` signal (READ from `metadata.injection`) on every hit. One uniform
    point so the filtered, hybrid, and reranked branches all get it. Neither field feeds
    `trust_class` — this is a composing weight/label, never a promotion."""
    for r in results:
        r.trust_tier = source_trust_tier(r.source_path)
        stamp = (r.metadata or {}).get("injection")
        if stamp:
            r.injection = InjectionSignal(**stamp)


def _build_citation(r: SearchResult, score_kind: str, *, graph_hop: int | None = None) -> Citation:
    """Build a Citation from a SearchResult's own fields (no extra DB round-trip)."""
    return build_citation(r, score_kind, graph_hop=graph_hop)  # type: ignore[arg-type]


def _group_key(r: SearchResult, group_by: Literal["document", "section"]) -> str:
    """SRCH-0021 D-REQ-05: fold key. Falls back to source_path when un-backfilled
    (no `section` key yet) — same degrade-gracefully posture as the nav endpoints."""
    section = r.metadata.get("section") if r.metadata else None
    if group_by == "document":
        return (section or {}).get("doc_id") or r.source_path
    return (section or {}).get("section_key") or r.source_path


def _fold_by_group(results: list[SearchResult], group_by: Literal["document", "section"]) -> list[GroupedSearchResult]:
    """Post-fusion, in-memory fold — never touches the RRF query/order upstream (V-AC-5)."""
    order: list[str] = []
    groups: dict[str, list[SearchResult]] = {}
    for r in results:
        key = _group_key(r, group_by)
        if key not in groups:
            groups[key] = []
            order.append(key)
        groups[key].append(r)

    grouped: list[GroupedSearchResult] = []
    for key in order:
        members = groups[key]
        representative = max(members, key=lambda m: m.score)
        section = representative.metadata.get("section") if representative.metadata else None
        grouped.append(
            GroupedSearchResult(
                group_key=key,
                doc_id=(section or {}).get("doc_id", ""),
                score=max(m.score for m in members),
                representative=representative,
                member_chunk_ids=[m.chunk_id for m in members],
                member_count=len(members),
            )
        )
    return grouped


async def search(
    query: str,
    namespace_id: int,
    project: str | None = None,
    source_type: str | None = None,
    limit: int = 10,
    min_score: float = 0.0,
    include_content: bool = True,
    group_by: Literal["document", "section"] | None = None,
    maturity: Literal["draft", "validated", "production"] | None = None,
    generation: GenerationEligibility | None = None,
    pre_disclosure_check: Callable[[], Awaitable[None]] | None = None,
    use_sparse: bool = True,
    package_id: str | None = None,
    book_id: str | None = None,
    object_types: list[str] | None = None,
    page_min: int | None = None,
    page_max: int | None = None,
    graph_hops: int = 0,
    graph_edge_types: list[str] | None = None,
    graph_weight: float = 1.0,
    include_damaged: bool = False,
    exclude_restricted_verbatim: bool = False,
) -> SearchResponse:
    """Execute hybrid search: embed query → dense+sparse+FTS → optional graph RRF → optional ColBERT rerank.

    S2.1: indexed sparse_postings lookup; toggleable via `use_sparse`.
    S2.2: `project`, `source_type`, `package_id`, `book_id`, `object_types`, `page_min`, `page_max`
          are unified into `hybrid_search()` so sparse vectors and ColBERT reranking are retained.
    S2.3: when `graph_hops > 0` (1..2), expands from top seed chunks via `traverse_graph` and fuses
          neighbor chunks as a 4th RRF arm (`graph_weight / (60 + g.rank)`) with deterministic tie-break
          and zero external LLM reranker.
    S2.6: returns additive `SearchTelemetry` with per-stage latencies and records Prometheus metrics.
    """
    start = time.monotonic()

    # 1. Embed query (dense + optional sparse) with bounded LRU + TTL cache
    embed_start = time.monotonic()
    embed_cache_hit = False
    cached_embed = get_cached_query_embedding(query, require_sparse=use_sparse)
    if cached_embed is not None:
        query_embedding, query_sparse = cached_embed
        embed_cache_hit = True
        metrics.inc_embed_cache_hit()
    else:
        metrics.inc_embed_cache_miss()
        query_embedding = None
        query_sparse = None
        sparse_ok = False
        ask_sparse = use_sparse
        if use_sparse and settings.embedding_dense_sparse_enabled:
            try:
                query_embedding, query_sparse = await embed_query_dense_sparse(query)
                sparse_ok = True
            except EmbeddingError as error:  # an answer, but not a usable one: ask for each vector on its own
                logger.warning("query dense-sparse fallback, both vectors on their own: %s", error)
                metrics.inc_query_pair_fallback()
            except RetryError as error:  # no answer from the pair route
                cause = error.last_attempt.exception()
                if isinstance(cause, httpx.ReadTimeout):
                    raise
                logger.warning("query dense-sparse fallback, dense only: %s", type(cause).__name__)
                metrics.inc_query_pair_fallback()
                ask_sparse = False
        if query_embedding is None:
            query_embedding = await embed_single(query)
            if ask_sparse:
                try:
                    sparse_results = await embed_sparse([query])
                    query_sparse = sparse_results[0] if sparse_results else None
                    sparse_ok = query_sparse is not None
                except Exception:
                    query_sparse = None  # Fallback to 2-way RRF if sparse fails
        put_cached_query_embedding(
            query,
            query_embedding,
            query_sparse,
            has_sparse=sparse_ok,
        )
    embed_ms = (time.monotonic() - embed_start) * 1000.0

    # 2. Hybrid SQL retrieval (dense + optional indexed sparse + FTS)
    widen_for_rerank = settings.rerank_enabled
    widen_for_graph = graph_hops > 0
    fetch_multiplier = settings.rerank_pool_multiplier if widen_for_rerank else 3
    return_pool = widen_for_rerank or widen_for_graph

    sql_start = time.monotonic()
    hybrid_kwargs: dict = {
        "query_embedding": query_embedding,
        "query_text": query,
        "namespace_id": namespace_id,
        "limit": limit,
        "query_sparse": query_sparse,
        "maturity": maturity,
        "generation": generation,
    }
    if widen_for_rerank:
        hybrid_kwargs["fetch_multiplier"] = fetch_multiplier
        hybrid_kwargs["return_pool"] = True
    elif return_pool:
        hybrid_kwargs["return_pool"] = True
    if project is not None:
        hybrid_kwargs["project"] = project
    if source_type is not None:
        hybrid_kwargs["source_type"] = source_type
    if package_id is not None:
        hybrid_kwargs["package_id"] = package_id
    if book_id is not None:
        hybrid_kwargs["book_id"] = book_id
    if object_types is not None:
        hybrid_kwargs["object_types"] = object_types
    if page_min is not None:
        hybrid_kwargs["page_min"] = page_min
    if page_max is not None:
        hybrid_kwargs["page_max"] = page_max
    if include_damaged:
        hybrid_kwargs["include_damaged"] = True

    results = await hybrid_search(**hybrid_kwargs)
    if not include_damaged:
        results = [r for r in results if (r.metadata or {}).get("quality_status") != "DAMAGED"]
    sql_ms = (time.monotonic() - sql_start) * 1000.0
    if query_sparse:
        dense_ms = sql_ms / 3.0
        sparse_ms = sql_ms / 3.0
        fts_ms = sql_ms / 3.0
    else:
        dense_ms = sql_ms / 2.0
        sparse_ms = 0.0
        fts_ms = sql_ms / 2.0

    chunks_scanned = len(results)

    # 3. Optional 4th RRF arm: bounded 1-2 hop graph expansion (zero external LLM)
    graph_ms = 0.0
    graph_hop_by_id: dict[str, int] = {}
    graph_used = False
    if graph_hops > 0 and results:
        graph_used = True
        g_start = time.monotonic()
        seed_count = min(len(results), max(limit, 10))
        seed_chunk_ids = [r.chunk_id for r in results[:seed_count]]
        neighbor_chunks, _entities, _edges = await traverse_graph(
            namespace_id=namespace_id,
            seed_chunk_ids=seed_chunk_ids,
            max_hops=graph_hops,
            edge_types=graph_edge_types,
            limit=min(limit * 3, 200),
        )
        chunks_scanned += len(neighbor_chunks)
        by_id: dict[str, SearchResult] = {r.chunk_id: r for r in results}
        missing_ids = [n["chunk_id"] for n in neighbor_chunks if n["chunk_id"] not in by_id]
        if missing_ids:
            fetch_kwargs: dict = {
                "namespace_id": namespace_id,
                "chunk_ids": missing_ids,
                "maturity": maturity,
                "project": project,
                "source_type": source_type,
                "package_id": package_id,
                "book_id": book_id,
                "object_types": object_types,
                "page_min": page_min,
                "page_max": page_max,
            }
            if include_damaged:
                fetch_kwargs["include_damaged"] = True
            hydrated = await fetch_chunks_by_ids(**fetch_kwargs)
            for h in hydrated:
                if not include_damaged and (h.metadata or {}).get("quality_status") == "DAMAGED":
                    continue
                by_id[h.chunk_id] = h

        for rank_idx, nbr in enumerate(neighbor_chunks, start=1):
            cid = nbr["chunk_id"]
            if cid not in by_id:
                continue
            graph_rrf = graph_weight * (1.0 / (60.0 + rank_idx))
            by_id[cid] = by_id[cid].model_copy(update={"score": by_id[cid].score + graph_rrf})
            graph_hop_by_id[cid] = int(nbr["hop_distance"])

        # Deterministic tie-break: (-score, chunk_id)
        fused = sorted(by_id.values(), key=lambda r: (-r.score, r.chunk_id))
        results = fused if widen_for_rerank else fused[:limit]
        graph_ms = (time.monotonic() - g_start) * 1000.0
    elif return_pool and not widen_for_rerank:
        results = results[:limit]

    # 4. Optional ColBERT rerank
    rerank_ms = 0.0
    rerank_used = False
    if settings.rerank_enabled:
        if pre_disclosure_check is not None:
            await pre_disclosure_check()  # no external model sees bodies before the use boundary
        # Pre-attach graph_hop on citations so reranker preserves it
        for r in results:
            if r.chunk_id in graph_hop_by_id:
                r.citation = _build_citation(r, "rrf", graph_hop=graph_hop_by_id[r.chunk_id])
        rr_start = time.monotonic()
        results = await rerank(query=query, candidates=results, top_k=limit)
        rerank_ms = (time.monotonic() - rr_start) * 1000.0
        rerank_used = any(r.citation is not None and r.citation.score_kind == "colbert_rerank" for r in results)
    else:
        for r in results:
            r.citation = _build_citation(r, "rrf", graph_hop=graph_hop_by_id.get(r.chunk_id))

    # ARAS-0055: label tier + injection on every hit before folding/filtering.
    _apply_ingest_safety(results)

    # Apply filters
    if min_score > 0:
        results = [r for r in results if r.score >= min_score]

    if exclude_restricted_verbatim:
        for r in results:
            if (r.metadata or {}).get("rights_license_class") == "third_party_restricted":
                r.content = ""

    returned_tokens = sum(token_count(r.content) for r in results) if include_content else 0
    if not include_content:
        for r in results:
            r.content = ""

    if pre_disclosure_check is not None:
        await pre_disclosure_check()  # response/use commit point

    elapsed_ms = (time.monotonic() - start) * 1000.0

    arm_count = 2 + (1 if query_sparse else 0) + (1 if graph_used else 0)
    rrf_mode: Literal["2way", "3way", "4way"] = "4way" if arm_count >= 4 else ("3way" if arm_count == 3 else "2way")

    telemetry = SearchTelemetry(
        embed_ms=round(embed_ms, 2),
        embed_cache_hit=embed_cache_hit if settings.telemetry_include_cache_hit else None,
        dense_ms=round(dense_ms, 2),
        sparse_ms=round(sparse_ms, 2),
        fts_ms=round(fts_ms, 2),
        graph_ms=round(graph_ms, 2),
        rerank_ms=round(rerank_ms, 2),
        total_ms=round(elapsed_ms, 2),
        chunks_scanned=chunks_scanned,
        returned_tokens=returned_tokens,
        rrf_mode=rrf_mode,
        rerank_used=rerank_used,
    )

    metrics.observe_stage_ms("embed", embed_ms)
    metrics.observe_stage_ms("dense", dense_ms)
    if query_sparse:
        metrics.observe_stage_ms("sparse", sparse_ms)
    metrics.observe_stage_ms("fts", fts_ms)
    if graph_used:
        metrics.observe_stage_ms("graph", graph_ms)
    if rerank_used:
        metrics.observe_stage_ms("rerank", rerank_ms)
    metrics.observe_stage_ms("total", elapsed_ms)
    metrics.inc_search_request(rrf_mode, "ok")

    if group_by:
        grouped = _fold_by_group(results, group_by)
        return SearchResponse(
            results=grouped,
            total=len(grouped),
            query=query,
            search_time_ms=round(elapsed_ms, 2),
            telemetry=telemetry,
        )

    return SearchResponse(
        results=results,
        total=len(results),
        query=query,
        search_time_ms=round(elapsed_ms, 2),
        telemetry=telemetry,
    )
