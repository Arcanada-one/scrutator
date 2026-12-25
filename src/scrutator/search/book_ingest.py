"""Native book-package/2 ingestion pipeline (S2.4)."""

from __future__ import annotations

import hashlib
import time
import uuid
from typing import Any

from scrutator.chunker import model_limit
from scrutator.chunker.engine import chunk_document
from scrutator.chunker.model_limit import split_to_model_limit
from scrutator.chunker.splitters import compute_doc_id
from scrutator.chunker.tokenizer import token_count
from scrutator.db.models import (
    BOOK_PACKAGE_MAX_CHUNKS,
    BookPackageIngestRequest,
    BookPackageIngestResponse,
)
from scrutator.db.repository import (
    replace_source_chunks_atomic,
    resolve_book_object_chunks,
    upsert_book_relations,
    upsert_namespace,
    upsert_project,
)
from scrutator.metrics import metrics
from scrutator.search.embedder import tally_cuts
from scrutator.search.indexer import BatchIndexLimitError, _embed_single_document
from scrutator.search.ingest_safety import scan_injection

_INACTIVE_STATUSES = frozenset({"stale", "rejected"})
# Chunk metadata names the service or the platform writes; an object's free metadata never carries them in.
_RESERVED_METADATA_KEYS = ("verified_caller", "ingest_call_key", "supplier_stated_by_sender")


def _sha256_prefixed(text: str) -> str:
    return "sha256:" + hashlib.sha256(text.encode("utf-8")).hexdigest()


async def ingest_book_package(
    request: BookPackageIngestRequest, call_key: str | None = None
) -> BookPackageIngestResponse:
    """Ingest a bounded book-package/2 batch: document slices, objects, and chunk-anchored relations."""
    start = time.monotonic()

    namespace = request.namespace
    package_id = request.package_id
    manifest = request.manifest

    # 1. Build chunk records for document_slices and objects
    sources_to_persist: list[tuple[str, list[dict[str, Any]]]] = []
    doc_ids: list[str] = []
    content_hashes: dict[str, str] = {}
    local_object_chunks: dict[str, tuple[str, str]] = {}
    all_texts: list[str] = []

    provenance_base: dict[str, Any] = {
        "package_id": package_id,
        "book_id": manifest.book_id,
        "book_title": manifest.title,
        "book_language": manifest.language,
        "book_schema_version": manifest.schema_version,
        "manifest_sha256": manifest.content_sha256,
        "content_sha256": manifest.content_sha256,
        "batch_index": request.batch_index,
        "batch_total": request.batch_total,
        "kc2_admission": manifest.kc2_admission,
        "damage_place_count": manifest.damage_place_count,
        "rights_license_class": manifest.rights_license_class,
    }
    for key, val in (
        ("repository", manifest.repository),
        ("source_commit", manifest.source_commit),
        ("relative_path", manifest.relative_path),
        ("revision_id", manifest.revision_id),
        ("byte_digest", manifest.byte_digest),
        ("semantic_content_digest", manifest.semantic_content_digest),
        ("generation_id", manifest.generation_id),
        ("semantics_status", manifest.semantics_status),
        ("extraction_status", manifest.extraction_status),
        ("quality_status", manifest.quality_status),
        ("package_status", manifest.package_status),
        ("publishable_layers", manifest.publishable_layers),
        ("integrity_status", manifest.integrity_status),
    ):
        if val is not None:
            provenance_base[key] = val
    if request.supplier is not None:
        provenance_base["supplier_stated_by_sender"] = request.supplier
    if call_key is not None:
        provenance_base["ingest_call_key"] = call_key

    doc_slices = [] if request.objects_only else request.document_slices
    for doc_slice in doc_slices:
        doc_id = compute_doc_id(namespace, doc_slice.source_path)
        doc_hash = _sha256_prefixed(doc_slice.content)
        injection_stamp = scan_injection(doc_slice.content)

        chunk_res = chunk_document(
            content=doc_slice.content,
            source_path=doc_slice.source_path,
            source_type=doc_slice.source_type,
        )
        if not chunk_res.chunks:
            continue

        chunk_dicts: list[dict[str, Any]] = []
        for chunk in chunk_res.chunks:
            meta = chunk.metadata.model_dump()
            meta.update(provenance_base)
            meta["injection"] = injection_stamp
            sec = dict(meta.get("section") or {})
            sec["doc_id"] = doc_id
            sec["doc_content_hash"] = doc_hash
            meta["section"] = sec
            chunk_dicts.append(
                {
                    "id": chunk.id,
                    "source_path": doc_slice.source_path,
                    "source_type": chunk.metadata.source_type,
                    "chunk_index": chunk.chunk_index,
                    "parent_id": chunk.parent_id,
                    "content": chunk.content,
                    "content_hash": chunk.content_hash,
                    "metadata": meta,
                    "token_count": chunk.token_count,
                }
            )
            all_texts.append(chunk.content)

        sources_to_persist.append((doc_slice.source_path, chunk_dicts))
        doc_ids.append(doc_id)
        content_hashes[doc_slice.source_path] = doc_hash

    objects_indexed = 0
    for obj in request.objects:
        if not request.include_inactive and obj.status in _INACTIVE_STATUSES:
            continue
        obj_source_path = f"books/{package_id}/objects/{obj.object_id}"
        doc_id = compute_doc_id(namespace, obj_source_path)
        doc_hash = _sha256_prefixed(obj.content)
        injection_stamp = scan_injection(obj.content)

        meta: dict[str, Any] = {k: v for k, v in (obj.metadata or {}).items() if k not in _RESERVED_METADATA_KEYS}
        meta.update(provenance_base)
        meta["object_id"] = obj.object_id
        meta["object_type"] = obj.object_type
        meta["source_path"] = obj_source_path
        meta["source_type"] = "book_object"
        if obj.page is not None:
            meta["page_start"] = obj.page
            meta["page_end"] = obj.page_end if obj.page_end is not None else obj.page
        for key, val in (
            ("origin", obj.origin),
            ("presented_as_author", obj.presented_as_author),
            ("status", obj.status),
            ("qualifiers", obj.qualifiers),
            ("conditions", obj.conditions),
            ("facets", obj.facets),
        ):
            if val is not None:
                meta[key] = val
        meta["injection"] = injection_stamp
        meta["section"] = {
            "doc_id": doc_id,
            "doc_content_hash": doc_hash,
        }

        # A long object is several chunks of one source; its first chunk carries the relations.
        chunk_dicts = []
        for number, piece in enumerate(split_to_model_limit(obj.content)):
            piece_meta = dict(meta)
            if model_limit.enabled():
                piece_meta["model_tokens"] = model_limit.model_tokens(piece)
                piece_meta["chunker"] = model_limit.chunker_id()
            chunk_dicts.append(
                {
                    "id": str(uuid.uuid4()),
                    "source_path": obj_source_path,
                    "source_type": "book_object",
                    "chunk_index": number,
                    "parent_id": None,
                    "content": piece,
                    "content_hash": hashlib.sha256(piece.encode("utf-8")).hexdigest(),
                    "metadata": piece_meta,
                    "token_count": token_count(piece),
                }
            )
            all_texts.append(piece)
        sources_to_persist.append((obj_source_path, chunk_dicts))
        doc_ids.append(doc_id)
        content_hashes[obj_source_path] = doc_hash
        local_object_chunks[obj.object_id] = (chunk_dicts[0]["id"], obj.object_type)
        objects_indexed += 1

    total_chunks = len(all_texts)
    if request.chunker is not None and (not model_limit.enabled() or request.chunker != model_limit.count_identity()):
        raise BatchIndexLimitError("book-package ingest: the sender counted with another chunker; nothing was written")
    if request.expected_chunks is not None and request.expected_chunks != total_chunks:
        raise BatchIndexLimitError(
            f"book-package ingest: the sender counted {request.expected_chunks} chunks, this service makes "
            f"{total_chunks}; nothing was written"
        )
    if total_chunks > BOOK_PACKAGE_MAX_CHUNKS:
        raise BatchIndexLimitError(f"book-package ingest exceeds {BOOK_PACKAGE_MAX_CHUNKS} chunks ({total_chunks})")

    # 2. Ensure namespace & project exist
    namespace_id = await upsert_namespace(namespace)
    project_id = await upsert_project(namespace_id, request.project) if request.project else None

    # 3. Embed & persist all chunks atomically per source_path
    chunks_indexed = 0
    chunks_cut: int | None = 0
    if total_chunks > 0:
        with tally_cuts() as tally:
            embeddings, sparse_weights = await _embed_single_document(all_texts)
        chunks_cut = tally.chunks_cut
        offset = 0
        for _source_path, chunk_dicts in sources_to_persist:
            count = len(chunk_dicts)
            inserted = await replace_source_chunks_atomic(
                chunk_dicts,
                embeddings[offset : offset + count],
                sparse_weights[offset : offset + count],
                namespace_id,
                project_id,
            )
            chunks_indexed += inserted
            offset += count

    # 4. Resolve relations by exact (package_id, object_id) -> chunk_id (never chunk_ids[0])
    edges_indexed = 0
    unresolved_relations = 0
    active_relations = [
        rel for rel in request.relations if request.include_inactive or rel.status not in _INACTIVE_STATUSES
    ]
    if active_relations:
        referenced_object_ids = {
            oid
            for rel in active_relations
            for oid in (rel.source_object_id, rel.target_object_id)
            if oid not in local_object_chunks
        }
        db_object_chunks = (
            await resolve_book_object_chunks(namespace_id, package_id, sorted(referenced_object_ids))
            if referenced_object_ids
            else {}
        )
        resolved_map = {**db_object_chunks, **local_object_chunks}

        resolved_relations: list[dict[str, Any]] = []
        for rel in active_relations:
            src_info = resolved_map.get(rel.source_object_id)
            tgt_info = resolved_map.get(rel.target_object_id)
            if src_info is None or tgt_info is None:
                unresolved_relations += 1
                continue
            src_chunk_id, src_obj_type = src_info
            tgt_chunk_id, tgt_obj_type = tgt_info
            rel_props = {k: v for k, v in (rel.properties or {}).items() if k not in _RESERVED_METADATA_KEYS}
            for key, val in (
                ("origin", rel.origin),
                ("presented_as_author", rel.presented_as_author),
                ("status", rel.status),
                ("qualifiers", rel.qualifiers),
                ("conditions", rel.conditions),
                ("facets", rel.facets),
            ):
                if val is not None:
                    rel_props[key] = val
            resolved_relations.append(
                {
                    "source_chunk_id": src_chunk_id,
                    "target_chunk_id": tgt_chunk_id,
                    "source_object_id": rel.source_object_id,
                    "target_object_id": rel.target_object_id,
                    "source_object_type": src_obj_type,
                    "target_object_type": tgt_obj_type,
                    "relation": rel.relation,
                    "weight": rel.weight,
                    "page": rel.page,
                    "evidence": rel.evidence,
                    "properties": rel_props,
                }
            )
        if resolved_relations:
            edges_indexed = await upsert_book_relations(
                namespace_id=namespace_id,
                package_id=package_id,
                book_id=manifest.book_id,
                relations=resolved_relations,
            )

    elapsed_ms = (time.monotonic() - start) * 1000.0
    metrics.inc_ingest_request("book_package", "ok", chunks=chunks_indexed)

    return BookPackageIngestResponse(
        package_id=package_id,
        namespace=namespace,
        doc_ids=doc_ids,
        content_hashes=content_hashes,
        chunks_indexed=chunks_indexed,
        objects_indexed=objects_indexed,
        edges_indexed=edges_indexed,
        unresolved_relations=unresolved_relations,
        ingest_ms=round(elapsed_ms, 2),
        chunks_cut=chunks_cut,
    )
