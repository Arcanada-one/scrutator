"""FastAPI router for LTM endpoints."""

from __future__ import annotations

import json
import logging
import time
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException

from scrutator import access_log
from scrutator.auth.capabilities import NamespaceCapability, require_ltm_writer_capability
from scrutator.auth.dependency import (
    require_ltm_write_scope,
    require_tenant_context,
    resolve_namespace_selector,
)
from scrutator.auth.models import TenantContext
from scrutator.config import settings
from scrutator.db import repository
from scrutator.ltm.llm import LtmLlmClient
from scrutator.ltm.models import (
    IngestRequest,
    IngestResponse,
    JobStatus,
    LtmJob,
    RecallRequest,
    RecallResponse,
    RecallResult,
    ReflectRequest,
    ReflectResponse,
    SourceDeleteRequest,
    SourceDeleteResponse,
)
from scrutator.ltm.pipeline import IngestPipeline, RecallPipeline
from scrutator.ltm.reflect import ReflectBudget, ReflectJob
from scrutator.search.searcher import search

log = logging.getLogger("scrutator.ltm.router")

router = APIRouter(prefix="/v1/ltm", tags=["ltm"])


def _source_prefixes_for(namespace: str) -> tuple[str, ...] | None:
    """Parse the destructive-path allowlist, returning None on any invalid config."""
    try:
        mapping = json.loads(settings.ltm_writer_source_prefixes)
    except (json.JSONDecodeError, TypeError):
        return None
    if not isinstance(mapping, dict) or not mapping:
        return None
    for key, prefixes in mapping.items():
        if (
            not isinstance(key, str)
            or not key.strip()
            or not isinstance(prefixes, list)
            or not prefixes
            or any(not isinstance(prefix, str) or not prefix for prefix in prefixes)
        ):
            return None
    configured = mapping.get(namespace)
    return tuple(configured) if configured is not None else ()


def _create_llm_client() -> LtmLlmClient:
    return LtmLlmClient(
        mc_url=settings.ltm_mc_url,
        connector=settings.ltm_connector,
        model=settings.ltm_model,
        api_key=settings.ltm_mc_api_key,
    )


@router.post("/ingest", response_model=IngestResponse)
async def ingest(
    req: IngestRequest,
    capability: NamespaceCapability = Depends(require_ltm_writer_capability),
) -> IngestResponse:
    """Ingest a document: chunk, embed, extract entities/edges.

    Write path — namespace auto-provisioning (`upsert_namespace`) is intentional here (SRCH-0023
    Step 3 keeps it only at write/ingest sites).
    """
    # Reader grants never imply mutation authority. Both generic and
    # structured LTM ingest require this dedicated writer credential.
    access_log.note_namespace(req.namespace)
    if req.namespace not in capability.namespaces:
        raise HTTPException(status_code=403, detail="namespace outside LTM writer scope")

    if req.structured_graph is not None:
        namespace_id = await repository.get_namespace_id(req.namespace)
        if namespace_id is not None:
            current_hash = await repository.get_structured_graph_hash(namespace_id, req.source_path)
            if current_hash == req.structured_graph.content_hash:
                return IngestResponse(
                    job_id=f"noop:{current_hash}",
                    status=JobStatus.DONE,
                    idempotent_noop=True,
                    enrichment="not_applicable",
                )
        else:
            namespace_id = await repository.upsert_namespace(req.namespace)
    else:
        namespace_id = await repository.upsert_namespace(req.namespace)

    if req.project:
        await repository.upsert_project(namespace_id, req.project)

    job_id = await repository.create_ltm_job(namespace_id, req.source_path)

    # Index content using existing Scrutator chunker + embedder
    from scrutator.search.indexer import index_document

    prior_provenance = None
    try:
        if req.structured_graph is not None:
            prior_provenance = await repository.get_source_graph_provenance(namespace_id, req.source_path)
        await repository.update_ltm_job(job_id, status="chunking", current_step="chunking")
        index_result = await index_document(
            content=req.content,
            source_path=req.source_path,
            namespace=req.namespace,
            project=req.project,
        )
        total_chunks = index_result.chunks_indexed
    except Exception as exc:
        log.exception("Ingest indexing failed for job %s", job_id)
        await repository.update_ltm_job(job_id, status="failed", error="indexing_failed")
        raise HTTPException(status_code=500, detail="Ingest failed: indexing error") from exc

    if req.structured_graph is not None:
        try:
            chunk_ids = await repository.get_chunk_ids_by_source(req.source_path, namespace_id)
            graph = req.structured_graph
            default_chunk_id = chunk_ids[0] if chunk_ids else None

            # S2.3: resolve per-entity / per-edge provenance (source_chunk_id / object_id / page_number)
            # instead of pinning all entities and edges to chunk_ids[0].
            obj_ids_needed = [
                oid
                for item in (*graph.entities, *graph.edges)
                for oid in (item.object_id,)
                if oid is not None and item.source_chunk_id is None
            ]
            pages_needed = [
                pg
                for item in (*graph.entities, *graph.edges)
                for pg in (item.page_number,)
                if pg is not None and item.source_chunk_id is None
            ]
            obj_anchor_map: dict[str, str] = {}
            page_anchor_map: dict[int, str] = {}
            if obj_ids_needed or pages_needed:
                obj_anchor_map, page_anchor_map = await repository.resolve_source_chunk_anchors(
                    namespace_id=namespace_id,
                    source_path=req.source_path,
                    object_ids=obj_ids_needed,
                    page_numbers=pages_needed,
                )

            entity_payloads: list[dict] = []
            for entity in graph.entities:
                d = entity.model_dump(exclude_none=True)
                if "source_chunk_id" not in d:
                    resolved = (obj_anchor_map.get(entity.object_id) if entity.object_id is not None else None) or (
                        page_anchor_map.get(entity.page_number) if entity.page_number is not None else None
                    )
                    if resolved is not None:
                        d["source_chunk_id"] = resolved
                entity_payloads.append(d)

            edge_payloads: list[dict] = []
            for edge in graph.edges:
                d = edge.model_dump(exclude_none=True)
                if "source_chunk_id" not in d:
                    resolved = (obj_anchor_map.get(edge.object_id) if edge.object_id is not None else None) or (
                        page_anchor_map.get(edge.page_number) if edge.page_number is not None else None
                    )
                    if resolved is not None:
                        d["source_chunk_id"] = resolved
                edge_payloads.append(d)

            apply_kwargs: dict = {
                "namespace_id": namespace_id,
                "source_path": req.source_path,
                "content_hash": graph.content_hash,
                "entities": entity_payloads,
                "edges": edge_payloads,
                "source_chunk_id": default_chunk_id,
                "prior_entity_ids": prior_provenance["entity_ids"],
                "prior_edge_ids": prior_provenance["edge_ids"],
            }
            if graph.append:
                apply_kwargs["append"] = True
            result = await repository.apply_structured_graph(**apply_kwargs)
            await repository.update_ltm_job(
                job_id,
                status="done",
                current_step="complete",
                total_chunks=total_chunks,
                processed_chunks=total_chunks,
            )
        except Exception as exc:
            log.exception("Structured graph ingest failed for job %s", job_id)
            await repository.update_ltm_job(job_id, status="failed", error="structured_graph_failed")
            raise HTTPException(status_code=500, detail="Ingest failed: structured graph error") from exc
        return IngestResponse(
            job_id=job_id,
            status=JobStatus.DONE,
            total_chunks=total_chunks,
            enrichment="not_applicable",
            **result,
        )

    processed_chunks = 0
    try:
        await repository.update_ltm_job(
            job_id,
            status="extracting",
            current_step="entity_extraction",
            total_chunks=total_chunks,
        )

        # Get chunk IDs for the indexed document
        chunk_ids = await repository.get_chunk_ids_by_source(req.source_path, namespace_id)

        # Sequential entity/edge extraction per chunk
        llm = _create_llm_client()
        pipeline = IngestPipeline(
            llm=llm,
            namespace=req.namespace,
            namespace_id=namespace_id,
            max_entities_per_chunk=settings.ltm_max_entities_per_chunk,
        )

        from scrutator.db.connection import get_pool

        pool = await get_pool()
        for i, chunk_id in enumerate(chunk_ids):
            async with pool.acquire() as conn:
                row = await conn.fetchrow("SELECT content FROM chunks WHERE id = $1::uuid", chunk_id)
            if row:
                await pipeline.process_chunk(chunk_id, row["content"])
            processed_chunks = i + 1
            await repository.update_ltm_job(job_id, processed_chunks=processed_chunks)

        # Dedup: collect all entity names, ask LLM to group aliases
        await repository.update_ltm_job(job_id, status="deduping", current_step="entity_dedup")
        all_entity_names = await repository.get_entity_names_for_namespace(namespace_id)
        if len(all_entity_names) >= 2:
            dedup_groups = await pipeline.dedup_entities(all_entity_names)
            for group in dedup_groups:
                await repository.merge_entity_aliases(namespace_id, group["canonical"], group.get("aliases", []))

        await repository.update_ltm_job(job_id, status="done", current_step="complete")

    except Exception:
        log.warning("Ingest enrichment failed for indexed job %s", job_id, exc_info=True)
        await repository.update_ltm_job(
            job_id,
            status="partial",
            current_step="enrichment_failed",
            total_chunks=total_chunks,
            processed_chunks=processed_chunks,
            error="enrichment_failed",
        )
        return IngestResponse(
            job_id=job_id,
            status=JobStatus.PARTIAL,
            indexed=True,
            total_chunks=total_chunks,
            enrichment="failed",
            enrichment_error="enrichment_failed",
        )

    return IngestResponse(
        job_id=job_id,
        status=JobStatus.DONE,
        indexed=True,
        total_chunks=total_chunks,
        enrichment="complete",
    )


@router.delete("/source", response_model=SourceDeleteResponse)
async def delete_source(
    req: SourceDeleteRequest,
    capability: NamespaceCapability = Depends(require_ltm_writer_capability),
) -> SourceDeleteResponse:
    """Remove one configured source without disturbing shared graph provenance."""
    access_log.note_namespace(req.namespace)
    if req.namespace not in capability.namespaces:
        raise HTTPException(status_code=403, detail="namespace outside LTM writer scope")
    prefixes = _source_prefixes_for(req.namespace)
    if prefixes is None:
        raise HTTPException(status_code=503, detail="LTM source-prefix policy is not configured")
    if not prefixes or not req.source_path.startswith(prefixes):
        raise HTTPException(status_code=403, detail="source path outside LTM writer scope")

    namespace_id = await repository.get_namespace_id(req.namespace)
    if namespace_id is None:
        return SourceDeleteResponse(
            chunks_deleted=0,
            entity_sources_deleted=0,
            edge_sources_deleted=0,
            edges_deleted=0,
            entities_deleted=0,
            idempotent_noop=True,
        )
    return SourceDeleteResponse(**await repository.delete_ltm_source(namespace_id, req.source_path))


@router.get("/jobs/{job_id}", response_model=LtmJob)
async def get_job(job_id: UUID, ctx: TenantContext = Depends(require_tenant_context)) -> LtmJob:
    """Get job status — scoped to the caller's allowed-namespace set.

    `job_id` is typed so a malformed id is the caller's 422, not a 500 from the `$1::uuid` cast
    (A2-324: `/v1/ltm/jobs/canary-probe` answered 500 on production)."""
    job = await repository.get_ltm_job(str(job_id))
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    if job["namespace_id"] not in ctx.allowed_namespace_ids:
        raise HTTPException(status_code=403, detail="job not in caller's allowed namespace set")
    return LtmJob(
        id=job["id"],
        namespace=str(job["namespace_id"]),
        source_path=job["source_path"],
        status=JobStatus(job["status"]),
        current_step=job.get("current_step"),
        total_chunks=job.get("total_chunks", 0),
        processed_chunks=job.get("processed_chunks", 0),
        error=job.get("error"),
    )


def _search_results_to_dicts(results: list) -> list[dict]:
    return [
        {
            "chunk_id": r.chunk_id,
            "content": r.content,
            "source_path": r.source_path,
            "score": r.score,
            "namespace": r.namespace,
            "project": r.project,
            "metadata": r.metadata,
        }
        for r in results
    ]


def _dicts_to_recall_results(dicts: list[dict]) -> list[RecallResult]:
    return [
        RecallResult(
            chunk_id=r["chunk_id"],
            content=r["content"],
            source_path=r["source_path"],
            score=r["score"],
            namespace=r["namespace"],
            project=r.get("project"),
            metadata=r.get("metadata", {}),
        )
        for r in dicts
    ]


@router.post("/recall", response_model=RecallResponse)
async def recall(req: RecallRequest, ctx: TenantContext = Depends(require_tenant_context)) -> RecallResponse:
    """Recall memories with entity enrichment + optional temporal filter."""
    start = time.monotonic()
    access_log.note_query(req.query)
    namespace_id = await resolve_namespace_selector(ctx, req.namespace)

    # Fetch a wider candidate pool when temporal filter is active to keep `limit` results
    fetch_limit = req.limit * 3 if (req.as_of or req.time_range) else req.limit
    search_response = await search(
        query=req.query, namespace_id=namespace_id, limit=fetch_limit, min_score=req.min_score
    )
    results_dicts = _search_results_to_dicts(search_response.results)

    llm = _create_llm_client()
    pipeline = RecallPipeline(llm=llm, namespace=req.namespace or "arcanada", namespace_id=namespace_id)

    # LTM-0012 — temporal pre-filter (before entity enrichment to save work)
    if req.as_of is not None or req.time_range is not None:
        results_dicts = await pipeline.filter_temporal(
            results=results_dicts, as_of=req.as_of, time_range=req.time_range
        )

    if req.expand_entities and results_dicts:
        enriched = await pipeline.enrich_with_entities(results_dicts)
        # Optional temporal boost in rerank (LTM-0012)
        if req.temporal_boost > 0.0:
            chunk_ids = [r.chunk_id for r in enriched]
            events_by_chunk = await repository.get_chunk_events_summary(chunk_ids)
            enriched = pipeline.apply_temporal_boost(
                enriched, events_by_chunk=events_by_chunk, boost=req.temporal_boost
            )
        # LTM-0013 — append meta-facts as synthetic candidates (gated by flag)
        if settings.ltm_recall_include_meta_facts:
            from scrutator.search.embedder import embed_single

            try:
                q_embedding = await embed_single(req.query)
            except Exception:
                log.exception("embed_single failed for recall meta-fact enrichment")
                q_embedding = None
            enriched = await pipeline.enrich_with_meta_facts(
                enriched,
                query_embedding=q_embedding,
                score_factor=settings.ltm_recall_meta_fact_score_factor,
            )
        enriched = await pipeline.rerank(query=req.query, results=enriched)
    else:
        enriched = _dicts_to_recall_results(results_dicts)

    enriched = enriched[: req.limit]
    elapsed = (time.monotonic() - start) * 1000
    return RecallResponse(results=enriched, total=len(enriched), query=req.query, search_time_ms=round(elapsed, 2))


@router.get("/entities")
async def list_entities(
    namespace: str = "arcanada",
    limit: int = 100,
    ctx: TenantContext = Depends(require_tenant_context),
) -> dict:
    """List entities in a namespace."""
    namespace_id = await resolve_namespace_selector(ctx, namespace)
    entities = await repository.list_entities(namespace_id, min(limit, 500))
    return {"entities": entities, "total": len(entities), "namespace": namespace}


@router.get("/graph")
async def get_graph(
    namespace: str = "arcanada",
    entity_name: str | None = None,
    ctx: TenantContext = Depends(require_tenant_context),
) -> dict:
    """Get entity graph (nodes + edges) for a namespace, optionally centered on an entity."""
    namespace_id = await resolve_namespace_selector(ctx, namespace)
    nodes, edges = await repository.get_entity_graph(namespace_id, entity_name)
    return {"nodes": nodes, "edges": edges, "namespace": namespace}


@router.post("/reflect", response_model=ReflectResponse)
async def reflect(req: ReflectRequest, ctx: TenantContext = Depends(require_ltm_write_scope)) -> ReflectResponse:
    """LTM-0013 — manual trigger for one reflect run."""
    if not settings.ltm_reflect_enabled:
        raise HTTPException(status_code=503, detail="reflect disabled by config")
    namespace_id = await resolve_namespace_selector(ctx, req.namespace)
    llm = _create_llm_client()
    budget = ReflectBudget(
        max_usd=settings.ltm_reflect_budget_usd,
        max_req=settings.ltm_reflect_budget_req_count,
    )
    job = ReflectJob(
        llm=llm,
        namespace=req.namespace,
        namespace_id=namespace_id,
        budget=budget,
        max_meta_facts_per_group=settings.ltm_reflect_max_meta_facts_per_chunk,
    )
    summary, facts = await job.run(
        since=req.since,
        max_chunks=req.max_chunks,
        dry_run=req.dry_run,
    )
    return ReflectResponse(
        summary=summary,
        preview=facts if req.dry_run else None,
    )


@router.get("/meta_facts")
async def list_meta_facts(
    namespace: str = "arcanada",
    fact_type: str | None = None,
    limit: int = 100,
    ctx: TenantContext = Depends(require_tenant_context),
) -> dict:
    """LTM-0013 — debug listing of meta-facts in a namespace."""
    namespace_id = await resolve_namespace_selector(ctx, namespace)
    facts = await repository.list_meta_facts_by_namespace(
        namespace_id=namespace_id,
        fact_type=fact_type,
        limit=min(max(limit, 1), 500),
    )
    return {"meta_facts": facts, "total": len(facts), "namespace": namespace}


@router.get("/events")
async def list_events(
    entity: str,
    namespace: str = "arcanada",
    include_superseded: bool = False,
    ctx: TenantContext = Depends(require_tenant_context),
) -> dict:
    """LTM-0012 — list temporal events for an entity in a namespace."""
    namespace_id = await resolve_namespace_selector(ctx, namespace)
    events = await repository.get_events_for_entity(
        namespace_id=namespace_id,
        entity_name=entity,
        include_superseded=include_superseded,
    )
    return {"events": events, "total": len(events), "entity": entity, "namespace": namespace}
