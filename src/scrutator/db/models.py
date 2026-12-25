"""Pydantic models for search & index API contracts."""

from __future__ import annotations

import json
import re
import unicodedata
from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, Field, SerializerFunctionWrapHandler, field_validator, model_serializer, model_validator

from scrutator.config import settings


class NamespaceCreate(BaseModel):
    """Request to create a namespace."""

    name: str
    description: str | None = None


class NamespaceInfo(BaseModel):
    """Namespace with aggregate stats."""

    id: int
    name: str
    description: str | None = None
    chunk_count: int = 0


class NamespaceStats(BaseModel):
    """Per-namespace statistics."""

    name: str
    chunk_count: int
    project_count: int


class IndexStats(BaseModel):
    """Overall index statistics."""

    total_chunks: int
    total_namespaces: int
    total_projects: int
    namespaces: list[NamespaceStats] = Field(default_factory=list)


class IndexRequest(BaseModel):
    """API request for POST /v1/index."""

    content: str
    source_path: str
    source_type: str | None = None
    namespace: str = "arcanada"
    project: str | None = None
    stream: str | None = None
    max_tokens: int = 512
    overlap_tokens: int = 50

    @field_validator("content")
    @classmethod
    def content_not_empty(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("content must not be empty")
        return v


class _CutReceipt(BaseModel):
    """``chunks_cut``: texts of this ingest the embedding service did not read whole."""

    chunks_cut: int | None = None

    @model_serializer(mode="wrap")
    def _serialize_cut(self, handler: SerializerFunctionWrapHandler):
        data = handler(self)
        if isinstance(data, dict) and not settings.ingest_receipt_include_cut and not data.get("chunks_cut"):
            data.pop("chunks_cut", None)
        return data


class IndexResponse(_CutReceipt):
    """API response for POST /v1/index."""

    chunks_indexed: int
    source_path: str
    namespace: str
    strategy_used: str


INDEX_BATCH_MAX_DOCUMENT_BYTES = 262_144
INDEX_BATCH_MAX_REQUEST_BYTES = 1_048_576


class BatchIndexRequest(BaseModel):
    """Bounded request for POST /v1/index/batch."""

    documents: list[IndexRequest] = Field(min_length=1, max_length=4)

    @model_validator(mode="after")
    def one_namespace_and_unique_paths(self) -> BatchIndexRequest:
        namespaces = {document.namespace for document in self.documents}
        if len(namespaces) != 1:
            raise ValueError("all documents must use one namespace")
        paths = [document.source_path for document in self.documents]
        if len(paths) != len(set(paths)):
            raise ValueError("source_path values must be unique")
        for document in self.documents:
            try:
                content_size = len(document.content.encode("utf-8"))
            except UnicodeEncodeError:
                # Do not raise a Pydantic validation error containing the
                # unencodable input: Starlette's validation renderer would
                # fail while serializing that error and turn the intended 422
                # into a 500. The index contract maps invalid Unicode to the
                # existing safe, non-echoing client-error path.
                continue
            if content_size > INDEX_BATCH_MAX_DOCUMENT_BYTES:
                raise ValueError("document content exceeds batch byte limit")
        return self


class BatchIndexSucceeded(BaseModel):
    source_path: str
    status: Literal["succeeded"] = "succeeded"
    chunks_indexed: int


BatchIndexErrorCode = Literal[
    "chunking_failed",
    "dense_embedding_failed",
    "sparse_embedding_failed",
    "invalid_dense_embeddings",
    "invalid_sparse_embeddings",
    "persistence_failed",
]


class BatchIndexFailed(BaseModel):
    source_path: str
    status: Literal["failed"] = "failed"
    error_code: BatchIndexErrorCode


class BatchIndexResponse(_CutReceipt):
    results: list[BatchIndexSucceeded | BatchIndexFailed]


class DeleteSourceRequest(BaseModel):
    """Namespace-scoped tombstone request used by the audited Feeder."""

    namespace: str
    source_path: str


class DeleteSourceResponse(BaseModel):
    namespace: str
    source_path: str
    chunks_deleted: int


class ProjectWritePreflightResponse(BaseModel):
    """A nonmutating confirmation of one principal-bound write scope."""

    namespace: str
    writable: Literal[True] = True


_MAX_SEARCH_LIMIT = 50


class SearchRequest(BaseModel):
    """API request for POST /v1/search."""

    query: str
    namespace: str | None = None
    project: str | None = None
    source_type: str | None = None
    limit: int = 10
    min_score: float = 0.0
    include_content: bool = True
    group_by: Literal["document", "section"] | None = None  # SRCH-0021, opt-in, default off
    # ARAS-0057: typed maturity floor — applied as a pre-ranking filter in every
    # SQL candidate arm when set. Only valid for the configured skills namespace.
    maturity: Literal["draft", "validated", "production"] | None = None
    # S2.1 / S2.2 / S2.3: additive search controls (schema_version=1 compatible).
    use_sparse: bool = True
    package_id: str | None = None
    book_id: str | None = None
    object_types: list[str] | None = None
    page_min: int | None = Field(default=None, ge=0, le=1_000_000)
    page_max: int | None = Field(default=None, ge=0, le=1_000_000)
    graph_hops: int = Field(default=0, ge=0, le=2)
    graph_edge_types: list[str] | None = None
    graph_weight: float = Field(default=1.0, ge=0.0)
    # KC2 PIP-R013 & Rights Gate: additive retrieval controls (schema_version=1 compatible).
    include_damaged: bool = False
    exclude_restricted_verbatim: bool = False

    @field_validator("query")
    @classmethod
    def query_not_empty(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("query must not be empty")
        return v

    @field_validator("limit")
    @classmethod
    def limit_range(cls, v: int) -> int:
        if v < 1:
            raise ValueError("limit must be >= 1")
        return min(v, _MAX_SEARCH_LIMIT)

    @model_validator(mode="after")
    def page_range_ordered(self) -> SearchRequest:
        if self.page_min is not None and self.page_max is not None and self.page_max < self.page_min:
            raise ValueError("page_max must be >= page_min")
        return self


class InjectionSignal(BaseModel):
    """Ingest-time prompt-injection scan result (ARAS-0055).

    Computed server-side over document content at ingest (``search.ingest_safety.scan_injection``)
    and stored in each chunk's ``metadata.injection``; READ (never recomputed) on the read path.
    A NON-BLOCKING observability/labeling signal — a flagged document is still indexed and still
    returned, only labeled — feeding downstream trust weighting. It NEVER promotes or demotes the
    namespace-derived ``trust_class`` (no cross-promotion). Additive with all-defaulted fields, so
    an absent/legacy stamp degrades to an unflagged zero signal rather than breaking any contract.
    """

    flag: bool = False
    risk_score: int = 0
    patterns: list[str] = Field(default_factory=list)


# ARAS-0055: provenance trust tier. `raw` (unreviewed dumps, e.g. wiki/_raw_/) < `curated`.
# Orthogonal to `trust_class` (skill|evidence) — a weighting hint, never an authorization axis.
TrustTier = Literal["raw", "curated"]


class ChunkLookupResult(BaseModel):
    """Result of chunk lookup by source_path or package_id."""

    chunk_id: str
    chunk_index: int
    source_path: str
    source_type: str
    content_preview: str = ""
    content_hash: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class Citation(BaseModel):
    """Per-chunk source attribution. FROZEN interface contract consumed by
    ARCA-0180 (answer side). Version with `schema_version`; additive-only.

    score_kind disambiguates the scale of relevance_score:
    - 'rrf': RRF fused score (~[0, 0.05]); rerank_enabled=False
    - 'colbert_rerank': ColBERT MaxSim score (unbounded above); rerank_enabled=True
    """

    schema_version: int = 1  # bump only on breaking shape change
    chunk_id: str
    source_path: str  # relative KB path, e.g. "concepts/architecture.md"
    source_type: str  # "md" | "pdf" | "code"
    chunk_index: int  # ordinal in source
    heading_hierarchy: list[str] = Field(default_factory=list)
    relevance_score: float  # score that produced the FINAL ordering
    score_kind: Literal["rrf", "colbert_rerank"]  # which score relevance_score holds
    # S2.4: additive book-package/2 and graph provenance fields (schema_version=1 compatible).
    page_start: int | None = None
    page_end: int | None = None
    package_id: str | None = None
    object_id: str | None = None
    graph_hop: int | None = None
    # KC2 §4 provenance, admission honesty, rights gate, DAMAGED honesty (PIP-R013), overlap-dedup.
    quality_status: str | None = None
    damage_place_count: int | None = None
    kc2_admission: str | None = None
    rights_license_class: str | None = None
    content_sha256: str | None = None
    repository: str | None = None
    source_commit: str | None = None
    generation_id: str | None = None
    origin: str | None = None
    dedup_key: str | None = None


class SearchResult(BaseModel):
    """A single search result with source attribution."""

    chunk_id: str
    content: str = ""
    source_path: str
    source_type: str
    chunk_index: int
    score: float
    namespace: str
    project: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    heading_hierarchy: list[str] = Field(default_factory=list)
    citation: Citation | None = None  # M1 (SRCH-0029): typed source attribution; None until populated by searcher
    # SRCH-0038 (D2): additive, defaulted → non-breaking for the frozen search-baseline contract.
    # `source_id` is the opaque doc id (fetch selector); `content_hash` is the document-level
    # sha256 stamped at ingest — equal to the whole-doc hash returned by POST /v1/fetch (roundtrip).
    content_hash: str = ""
    source_id: str = ""
    # ARAS-0055 (additive, defaulted → non-breaking for the frozen search-baseline contract).
    # `trust_tier` is derived server-side from `source_path`; `injection` is the ingest-time scan
    # signal read from `metadata.injection`. Both compose with `trust_class` and never mutate it.
    trust_tier: TrustTier = "curated"
    injection: InjectionSignal | None = None


def doc_fields_from_metadata(metadata: dict[str, Any] | None) -> tuple[str, str]:
    """SRCH-0038 (D2): project ``(source_id, content_hash)`` from a chunk's stored
    ``metadata.section``. Returns ``("", "")`` when the section or keys are absent (un-backfilled
    legacy rows) — never a recomputed value. Used by both searcher projection sites so the
    /v1/search hit's ``content_hash`` equals the whole-doc hash returned by /v1/fetch."""
    section = (metadata or {}).get("section") or {}
    return section.get("doc_id", ""), section.get("doc_content_hash", "")


def build_citation(
    result: SearchResult,
    score_kind: Literal["rrf", "colbert_rerank"],
    *,
    relevance_score: float | None = None,
    graph_hop: int | None = None,
) -> Citation:
    """Project a typed Citation from a SearchResult and its stored metadata (no extra DB round-trip)."""
    meta = result.metadata or {}
    package_id = meta.get("package_id")
    page_start = meta.get("page_start")
    page_end = meta.get("page_end")
    dedup_key = f"{package_id}:{page_start}:{page_end}" if package_id else None
    content_sha256 = meta.get("content_sha256") or meta.get("manifest_sha256")
    return Citation(
        chunk_id=result.chunk_id,
        source_path=result.source_path,
        source_type=result.source_type,
        chunk_index=result.chunk_index,
        heading_hierarchy=result.heading_hierarchy,
        relevance_score=result.score if relevance_score is None else relevance_score,
        score_kind=score_kind,
        page_start=page_start,
        page_end=page_end,
        package_id=package_id,
        object_id=meta.get("object_id"),
        graph_hop=graph_hop,
        quality_status=meta.get("quality_status"),
        damage_place_count=meta.get("damage_place_count"),
        kc2_admission=meta.get("kc2_admission"),
        rights_license_class=meta.get("rights_license_class"),
        content_sha256=content_sha256,
        repository=meta.get("repository"),
        source_commit=meta.get("source_commit"),
        generation_id=meta.get("generation_id"),
        origin=meta.get("origin"),
        dedup_key=dedup_key,
    )


class GroupedSearchResult(BaseModel):
    """A `group_by`-folded search result (SRCH-0021, D-REQ-05). Only present when
    `SearchRequest.group_by` is set; the default (absent) search path never builds these."""

    group_key: str
    doc_id: str = ""
    score: float
    representative: SearchResult
    member_chunk_ids: list[str] = Field(default_factory=list)
    member_count: int = 0


class SearchTelemetry(BaseModel):
    """Per-stage latency and retrieval telemetry (S2.6, additive schema_version=1)."""

    embed_ms: float = 0.0
    embed_cache_hit: bool | None = None
    dense_ms: float = 0.0
    sparse_ms: float = 0.0
    fts_ms: float = 0.0
    graph_ms: float = 0.0
    rerank_ms: float = 0.0
    total_ms: float = 0.0
    chunks_scanned: int = 0
    returned_tokens: int = 0
    rrf_mode: Literal["2way", "3way", "4way"] = "2way"
    rerank_used: bool = False

    @model_serializer(mode="wrap")
    def _serialize_telemetry(self, handler: SerializerFunctionWrapHandler):
        data = handler(self)
        if isinstance(data, dict) and data.get("embed_cache_hit") is None:
            data.pop("embed_cache_hit", None)
        return data


class SearchResponse(BaseModel):
    """API response for POST /v1/search.

    `results` is `list[SearchResult]` when `group_by` is absent (default, byte-identical
    to pre-SRCH-0021 behaviour — V-AC-6) or `list[GroupedSearchResult]` when set (D-REQ-05).
    """

    results: list[SearchResult] | list[GroupedSearchResult]
    total: int
    query: str
    search_time_ms: float
    telemetry: SearchTelemetry | None = None


# ── SRCH-0038: exact whole-document fetch-by-id ──────────────────────

# Opaque document identity: compute_doc_id() → sha256(...)[:16] → 16 lowercase-hex chars.
# `document_id` and `source_id` selectors validate against this; anything path-like or
# malformed is rejected here (S3), pre-DB, before any query is constructed.
_DOC_ID_RE = re.compile(r"[0-9a-f]{16}")


def _is_opaque_doc_id(value: str) -> bool:
    return bool(_DOC_ID_RE.fullmatch(value))


def _is_uuid(value: str) -> bool:
    try:
        UUID(value)
    except (ValueError, AttributeError, TypeError):
        return False
    return True


class ParentOfChunkRange(BaseModel):
    """`range` variant: return the whole parent document of a given chunk (auto-merge-to-parent)."""

    parent_of_chunk: str
    model_config = {"extra": "forbid"}


class OffsetRange(BaseModel):
    """`range` variant: a `[offset_start:offset_end]` character slice of the reassembled full-doc
    content. The returned `content_hash` remains the WHOLE-doc ingest hash — the slice is never
    re-hashed (S1). Offsets are relative to Scrutator's reassembled concatenation (MVP, D4)."""

    offset_start: int = Field(ge=0)
    offset_end: int = Field(ge=0)
    model_config = {"extra": "forbid"}


class FetchRequest(BaseModel):
    """API request for POST /v1/fetch (SRCH-0038). Closed model (S4).

    Selectors are opaque-only (S3): `document_id`/`source_id` are aliases for the same 16-hex
    opaque doc id; `chunk_id` is a UUID. No selector accepts a filesystem path — a path-like or
    malformed id raises ValidationError (422) before any DB access.
    """

    by: Literal["document_id", "source_id", "chunk_id"]
    id: str
    range: Literal["full"] | ParentOfChunkRange | OffsetRange = "full"
    include: list[Literal["content", "provenance"]] = Field(default_factory=lambda: ["content", "provenance"])
    model_config = {"extra": "forbid"}

    @model_validator(mode="after")
    def validate_selector(self) -> FetchRequest:
        if self.by in ("document_id", "source_id"):
            if not _is_opaque_doc_id(self.id):
                raise ValueError("id must be a 16-character lowercase-hex opaque document id")
        elif not _is_uuid(self.id):  # chunk_id
            raise ValueError("chunk_id must be a UUID")
        if isinstance(self.range, ParentOfChunkRange) and not _is_uuid(self.range.parent_of_chunk):
            raise ValueError("parent_of_chunk must be a UUID")
        if isinstance(self.range, OffsetRange) and self.range.offset_end < self.range.offset_start:
            raise ValueError("offset_end must be >= offset_start")
        return self


class ChunkManifestEntry(BaseModel):
    """One chunk's position within the reassembled document (cumulative character offsets)."""

    chunk_id: str
    offset_start: int
    offset_end: int


class FetchResponse(BaseModel):
    """API response for POST /v1/fetch (SRCH-0038). Closed model (S4/D9).

    `content` is the ONLY free-text sink — document bytes can land nowhere else. Every other
    field is derived server-side from DB columns / config (never from document body text), so
    a document whose body literally contains e.g. `"trust_class":"skill"` cannot forge metadata.

    `content_hash` is the whole-document sha256 stamped at ingest and READ here — never
    recomputed over this response (S1). `trust_class` is a namespace-derived, NON-AUTHORIZING
    hint (D5): returning `"skill"` does NOT authorize execution — the execution gate is the ARAS
    interpreter's config-pinned blake3 (D8); Scrutator remains untrusted transport.
    """

    source_id: str
    path: str
    content: str
    content_len_tokens: int
    content_hash: str
    index_snapshot_id: str
    indexed_at: str
    embedding_model_id: str
    namespace: str
    trust_class: Literal["skill", "evidence"]
    chunk_manifest: list[ChunkManifestEntry] = Field(default_factory=list)
    stale: bool = False
    # ARAS-0055 (additive, defaulted → non-breaking for the SRCH-0038 fetch contract).
    # `trust_tier` is derived server-side from `path`; `injection` is the ingest-time scan signal
    # read from `metadata.injection`. Both are defense-in-depth labels that COMPOSE with the
    # (unchanged) `trust_class`: a lower-tier or flagged document stays whatever class its
    # namespace assigns — the read side keeps fencing evidence-class bytes. There is no path by
    # which a lower tier or an injection flag promotes a document to `trust_class="skill"`/exec.
    trust_tier: TrustTier = "curated"
    injection: InjectionSignal = Field(default_factory=InjectionSignal)
    # SRCH-0038 1a: True when `content` is the EXACT stored source bytes (skills namespace —
    # sha256(content) == content_hash at range="full", by construction); False when `content`
    # is a best-effort reassembly of embedding chunks (evidence namespace), which is lossy
    # (frontmatter/whitespace stripped, overlap duplicated) and NOT hash-verifiable. Additive,
    # defaulted False (conservative: absent ⇒ treat as best-effort) → non-breaking.
    content_exact: bool = False


# ── SRCH-0021: hierarchical navigation ───────────────────────────────


class OutlineNode(BaseModel):
    """One node of a document's table-of-contents tree."""

    title: str
    anchor: str
    depth: int
    section_key: str
    chunk_ids: list[str] = Field(default_factory=list)
    children: list[OutlineNode] = Field(default_factory=list)


class OutlineResponse(BaseModel):
    """API response for GET /v1/navigate/outline."""

    source_path: str
    namespace: str
    doc_id: str
    total_chunks: int
    outline: list[OutlineNode] = Field(default_factory=list)


class SectionBreadcrumb(BaseModel):
    """A lightweight section reference (used for ancestors/siblings/children)."""

    title: str
    section_key: str
    depth: int


class SectionSelf(SectionBreadcrumb):
    """The target section itself, additionally carrying its chunk ids."""

    chunk_ids: list[str] = Field(default_factory=list)


class SectionContext(BaseModel):
    """API response for GET /v1/navigate/section."""

    chunk_id: str
    doc_id: str
    section_key: str
    ancestors: list[SectionBreadcrumb] = Field(default_factory=list)
    self_: SectionSelf = Field(alias="self")
    siblings: list[SectionBreadcrumb] = Field(default_factory=list)
    children: list[SectionBreadcrumb] = Field(default_factory=list)

    model_config = {"populate_by_name": True}


# ── S2.3: Bounded graph traversal ────────────────────────────────────


class GraphTraverseRequest(BaseModel):
    """API request for POST /v1/graph/traverse."""

    namespace: str
    seed_chunk_ids: list[str] = Field(default_factory=list)
    seed_entity_names: list[str] = Field(default_factory=list)
    seed_object_ids: list[str] = Field(default_factory=list)
    max_hops: int = Field(default=1, ge=1, le=2)
    edge_types: list[str] | None = None
    limit: int = Field(default=50, ge=1, le=200)

    model_config = {"extra": "forbid"}

    @field_validator("namespace")
    @classmethod
    def namespace_not_empty(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("namespace must not be empty")
        return v.strip()

    @model_validator(mode="after")
    def validate_seeds(self) -> GraphTraverseRequest:
        if not (self.seed_chunk_ids or self.seed_entity_names or self.seed_object_ids):
            raise ValueError("at least one of seed_chunk_ids, seed_entity_names, or seed_object_ids is required")
        for cid in self.seed_chunk_ids:
            if not _is_uuid(cid):
                raise ValueError(f"seed_chunk_id must be a UUID: {cid}")
        return self


class GraphNeighborChunk(BaseModel):
    """A neighbor chunk discovered by graph traversal."""

    chunk_id: str
    source_path: str
    source_type: str
    chunk_index: int
    hop_distance: int
    score: float = 1.0
    object_id: str | None = None
    page_start: int | None = None
    page_end: int | None = None
    package_id: str | None = None


class GraphEntityNode(BaseModel):
    """An entity node discovered by graph traversal."""

    entity_id: str
    name: str
    entity_type: str
    source_chunk_id: str | None = None
    hop_distance: int
    properties: dict[str, Any] = Field(default_factory=dict)


class GraphTraverseEdge(BaseModel):
    """A connecting edge returned by graph traversal."""

    source_id: str
    target_id: str
    edge_type: str
    weight: float
    hop_distance: int
    kind: Literal["chunk", "entity"]
    evidence: str | None = None


class GraphTraverseResponse(BaseModel):
    """API response for POST /v1/graph/traverse."""

    namespace: str
    neighbor_chunks: list[GraphNeighborChunk] = Field(default_factory=list)
    entities: list[GraphEntityNode] = Field(default_factory=list)
    edges: list[GraphTraverseEdge] = Field(default_factory=list)
    telemetry: SearchTelemetry | None = None


# ── S2.4: Native book-package/2 ingestion ────────────────────────────

BOOK_PACKAGE_MAX_CONTENT_BYTES = 262_144
BOOK_PACKAGE_MAX_REQUEST_BYTES = 524_288
BOOK_PACKAGE_MAX_CHUNKS = 256


def _extract_page_from_evidence(evidence: Any) -> int | None:
    """Extract a non-negative integer page number from canonical KCBook evidence (list or dict)."""
    candidates: list[dict[str, Any]] = []
    if isinstance(evidence, list):
        candidates = [item for item in evidence if isinstance(item, dict)]
    elif isinstance(evidence, dict):
        candidates = [evidence]
    for item in candidates:
        anchor = item.get("anchor")
        for raw in (item.get("page"), anchor.get("page") if isinstance(anchor, dict) else None):
            if isinstance(raw, int) and not isinstance(raw, bool) and raw >= 0:
                return raw
            if isinstance(raw, str) and raw.strip().isdigit():
                return int(raw.strip())
    return None


class BookPackageManifest(BaseModel):
    """Provenance manifest for a book-package/2 bundle."""

    schema_version: Literal["book-package/2"] = "book-package/2"
    book_id: str
    title: str
    language: str = "en"
    content_sha256: str
    # KC2 §4 Provenance & Generation (additive, optional)
    repository: str | None = None
    source_commit: str | None = None
    relative_path: str | None = None
    revision_id: str | None = None
    byte_digest: str | None = None
    semantic_content_digest: str | None = None
    generation_id: str | None = None
    # KC2 §1 Admission & Quality (additive, optional)
    kc2_admission: str = "not_measured"
    semantics_status: str | None = None
    extraction_status: str | None = None
    quality_status: Literal["OK", "DAMAGED"] | None = None
    damage_place_count: int = Field(default=0, ge=0)
    package_status: str | None = None
    # Rights Gate (additive, optional)
    rights_license_class: str = "unknown"
    publishable_layers: list[str] | None = None
    integrity_status: str | None = None

    @model_validator(mode="before")
    @classmethod
    def _normalize_canonical_manifest(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        normalized = dict(data)
        work = normalized.get("work")
        if isinstance(work, dict):
            if not normalized.get("book_id") and work.get("work_id"):
                normalized["book_id"] = work["work_id"]
            if not normalized.get("title") and work.get("title"):
                normalized["title"] = work["title"]
        edition = normalized.get("edition")
        if isinstance(edition, dict) and not normalized.get("language") and edition.get("language"):
            normalized["language"] = edition["language"]
        provenance = normalized.get("provenance")
        if isinstance(provenance, dict):
            for key in (
                "repository",
                "source_commit",
                "relative_path",
                "revision_id",
                "byte_digest",
                "semantic_content_digest",
                "generation_id",
            ):
                if normalized.get(key) is None and provenance.get(key) is not None:
                    normalized[key] = provenance[key]
        rights = normalized.get("rights")
        if isinstance(rights, dict):
            if "rights_license_class" not in normalized:
                lic = rights.get("rights_license_class") or rights.get("license_class")
                if lic is not None:
                    normalized["rights_license_class"] = lic
            if normalized.get("publishable_layers") is None and rights.get("publishable_layers") is not None:
                normalized["publishable_layers"] = rights["publishable_layers"]
        return normalized

    @field_validator("book_id", "title", "content_sha256")
    @classmethod
    def required_non_empty(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("must not be empty")
        return v.strip()


class BookDocumentSlice(BaseModel):
    """One bounded markdown slice of a book's document.md."""

    source_path: str
    content: str
    source_type: str = "markdown"

    @field_validator("source_path", "content")
    @classmethod
    def required_non_empty(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("must not be empty")
        return v


class BookPackageObject(BaseModel):
    """One structured object row from objects.jsonl."""

    object_id: str
    object_type: str
    page: int | None = Field(default=None, ge=0)
    page_end: int | None = Field(default=None, ge=0)
    content: str
    metadata: dict[str, Any] = Field(default_factory=dict)
    # KCBookObject/v2 semantic contract fields (preserved into chunks.metadata, never stripped)
    origin: str | None = None
    presented_as_author: bool | str | None = None
    status: str | None = None
    qualifiers: dict[str, Any] | list[Any] | None = None
    conditions: dict[str, Any] | list[Any] | None = None
    facets: dict[str, Any] | list[Any] | None = None

    @model_validator(mode="before")
    @classmethod
    def _normalize_canonical_object(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        normalized = dict(data)
        if not normalized.get("object_type") and normalized.get("object_kind"):
            normalized["object_type"] = normalized["object_kind"]
        if not normalized.get("content") and normalized.get("text"):
            normalized["content"] = normalized["text"]
        if normalized.get("page") is None and "evidence" in normalized:
            extracted_page = _extract_page_from_evidence(normalized.get("evidence"))
            if extracted_page is not None:
                normalized["page"] = extracted_page
        return normalized

    @field_validator("object_id", "object_type", "content")
    @classmethod
    def required_non_empty(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("must not be empty")
        return v


class BookPackageRelation(BaseModel):
    """One object-to-object relation row from relations.jsonl."""

    source_object_id: str
    target_object_id: str
    relation: str
    weight: float = Field(default=1.0, ge=0.0)
    page: int | None = Field(default=None, ge=0)
    evidence: str | None = None
    properties: dict[str, Any] = Field(default_factory=dict)
    # KCBookRelation/v2 semantic contract fields (preserved into graph_edges/entity_edges properties)
    origin: str | None = None
    presented_as_author: bool | str | None = None
    status: str | None = None
    qualifiers: dict[str, Any] | list[Any] | None = None
    conditions: dict[str, Any] | list[Any] | None = None
    facets: dict[str, Any] | list[Any] | None = None

    @model_validator(mode="before")
    @classmethod
    def _normalize_canonical_relation(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        normalized = dict(data)
        if not normalized.get("source_object_id") and normalized.get("from"):
            normalized["source_object_id"] = normalized["from"]
        if not normalized.get("target_object_id") and normalized.get("to"):
            normalized["target_object_id"] = normalized["to"]
        if not normalized.get("relation") and normalized.get("relation_type"):
            normalized["relation"] = normalized["relation_type"]
        raw_evidence = normalized.get("evidence")
        if normalized.get("page") is None and raw_evidence is not None:
            extracted_page = _extract_page_from_evidence(raw_evidence)
            if extracted_page is not None:
                normalized["page"] = extracted_page
        if isinstance(raw_evidence, (list, dict)):
            normalized["evidence"] = json.dumps(raw_evidence, ensure_ascii=False, sort_keys=True)
        return normalized

    @field_validator("source_object_id", "target_object_id", "relation")
    @classmethod
    def required_non_empty(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("must not be empty")
        return v.strip()


class BookPackageIngestRequest(BaseModel):
    """API request for POST /v1/book-package/ingest."""

    namespace: str
    package_id: str
    manifest: BookPackageManifest
    batch_index: int = Field(default=0, ge=0)
    batch_total: int = Field(default=1, ge=1)
    document_slices: list[BookDocumentSlice] = Field(default_factory=list)
    objects: list[BookPackageObject] = Field(default_factory=list)
    relations: list[BookPackageRelation] = Field(default_factory=list)
    project: str | None = None
    objects_only: bool = False
    include_inactive: bool = False
    # A sender that counted the chunks with this service's code names that code and its count (card 4019b568);
    # a difference refuses the request before anything is written.
    chunker: str | None = Field(default=None, max_length=128)
    expected_chunks: int | None = Field(default=None, ge=0)
    # The sender's own statement of who supplied the book; stored under a name that says so, never verified.
    # The bound keeps it far below the ~2704-byte entry ceiling of the GIN index on chunks.metadata.
    supplier: str | None = Field(default=None, min_length=1, max_length=128)

    @field_validator("supplier")
    @classmethod
    def no_control_characters(cls, v: str | None) -> str | None:
        if v is not None and any(unicodedata.category(c) == "Cc" for c in v):
            raise ValueError("must not contain control characters")
        return v

    @field_validator("namespace", "package_id")
    @classmethod
    def required_non_empty(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("must not be empty")
        return v.strip()

    @model_validator(mode="after")
    def validate_bounds(self) -> BookPackageIngestRequest:
        if self.batch_index >= self.batch_total:
            raise ValueError("batch_index must be < batch_total")
        if not (self.document_slices or self.objects or self.relations):
            raise ValueError("at least one of document_slices, objects, or relations is required")
        slices_for_bytes = [] if self.objects_only else self.document_slices
        total_bytes = sum(len(s.content.encode("utf-8")) for s in slices_for_bytes) + sum(
            len(o.content.encode("utf-8")) for o in self.objects
        )
        if total_bytes > BOOK_PACKAGE_MAX_CONTENT_BYTES:
            raise ValueError(
                f"book-package ingest content exceeds {BOOK_PACKAGE_MAX_CONTENT_BYTES} bytes ({total_bytes})"
            )
        return self


class BookPackageIngestResponse(_CutReceipt):
    """API response for POST /v1/book-package/ingest."""

    package_id: str
    namespace: str
    doc_ids: list[str] = Field(default_factory=list)
    content_hashes: dict[str, str] = Field(default_factory=dict)
    chunks_indexed: int = 0
    objects_indexed: int = 0
    edges_indexed: int = 0
    unresolved_relations: int = 0
    ingest_ms: float = 0.0
