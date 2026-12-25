"""Application configuration via environment variables."""

import re
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    app_name: str = "Scrutator"
    app_version: str = "0.3.0"
    host: str = "0.0.0.0"
    port: int = 8310
    debug: bool = False

    embedding_api_url: str = "http://localhost:8300"
    embedding_timeout: float = 30.0
    embedding_max_retries: int = 3
    # Bulk dense+sparse pages are materially slower than interactive requests.
    # A bounded attempt must fit inside the Feeder's outer request timeout.
    embedding_dense_sparse_timeout: float = 900.0
    # Bulk callers own their outer retry budget. One Scrutator attempt keeps
    # the request below KB Feeder's 1,200-second client deadline.
    embedding_dense_sparse_max_retries: int = 1
    # SRCH-0038 (D7): the configured dense-embedder id, surfaced as provenance in POST /v1/fetch.
    embedding_model_id: str = "bge-m3"
    # SRCH-EMBED-LATENCY-01: bounded in-process LRU+TTL cache for interactive query embeddings,
    # keyed by sha256(model_id + "\0" + query_text) (zero query-text PII in logs/metrics).
    # 0 max_size or 0 ttl_s disables caching.
    query_embed_cache_max_size: int = Field(default=2048, ge=0)
    query_embed_cache_ttl_s: float = Field(default=3600.0, ge=0.0)
    # SRCH-EMBED-LATENCY-01: bound concurrent bulk ingest embedding calls so background
    # ingestion does not starve interactive /v1/search embedding requests on CPU embedding-api.
    ingest_embed_concurrency: int = Field(default=1, ge=1)
    # Vectors of texts that ingest has embedded, kept in this process so that a request sent again is not embedded
    # again. Oldest out first. 0 texts or 0 seconds switches it off.
    dense_sparse_memory_max_texts: int = Field(default=1000, ge=0)
    dense_sparse_memory_ttl_s: float = Field(default=1800.0, ge=0.0)
    # SRCH-EMBED-LATENCY-01: omit embed_cache_hit from /v1/search wire JSON by default until
    # strict downstream output schemas (Custodium additionalProperties=false) admit the field.
    telemetry_include_cache_hit: bool = False
    # Card 4019b568: tokens of one text the embedding model reads (special tokens included) and its
    # tokenizer, pinned by digest (BAAI/bge-m3 at 5617a9f6, baked into the image by the Dockerfile).
    # An empty path switches the bound off; a missing or different file stops the start.
    embedding_model_max_tokens: int = Field(default=512, ge=16, le=8192)
    model_tokenizer_path: str = "/app/models/bge-m3-tokenizer.json"
    model_tokenizer_sha256: str = "21106b6d7dab2952c1d496fb21d5dc9db75c28ed361a05f5020bbba27810dd08"
    # Ingest answers name ``chunks_cut`` only when it is above zero, so that strict downstream output
    # schemas keep accepting them; switch on to have the field always (null: the service did not say).
    ingest_receipt_include_cut: bool = False
    # SRCH-0038 (D5): namespace whose documents are labelled trust_class="skill" (a routing hint,
    # NOT an execution authorization — see FetchResponse docstring / PRD D5).
    skills_namespace: str = "skills"
    # SRCH-0039: exact whole-document bytes for the LARGE evidence corpus via the isolated
    # `evidence_documents` table (Mechanism C). Default-off (SCRUTATOR_EVIDENCE_EXACT_BYTES),
    # matching the rerank_enabled/auth_enforce idiom: no behaviour change on merge until the flag
    # flips. When ON, a non-skills fetch with a present evidence_documents row returns exact bytes
    # (content_exact=True); an absent row gracefully degrades to reassembly (content_exact=False),
    # NOT the skills fail-closed 409 — evidence row-absence is an expected pre-backfill state.
    # S2.5 (arcanada-books-kb evaluation): keep off by default for `arcanada-books-kb`; page-level
    # exactness is anchored via `<a id="pNNNN"></a>` in `document.md` slices and `section.doc_content_hash`.
    # Operators requiring exact whole-slice byte verification via `POST /v1/fetch` can include
    # `arcanada-books-kb` in `SCRUTATOR_EVIDENCE_EXACT_NAMESPACES`.
    evidence_exact_bytes: bool = False
    # None preserves legacy global-on compatibility; [] selects no evidence namespaces.
    # A target deployment must explicitly pin ["kc2-store"], independently of authorization.
    evidence_exact_namespaces: list[str] | None = None
    # Namespaces whose fetch must return exact stored bytes or refuse (HTTP 409); lossy chunk
    # reassembly is never served for them. The legacy default keeps kc2-store as it was. A
    # dedicated private instance (kc-corpus) adds its own namespace so that a document whose
    # exact row is missing, stale or disabled (an interrupted or partial projection) is refused
    # instead of being served as accepted content.
    evidence_exact_required_namespaces: list[str] = Field(default_factory=lambda: ["kc2-store"])
    # Dedicated raw-only operation bound; legacy ordinary ingest behavior stays separate.
    evidence_population_max_bytes: int = Field(default=262144, gt=0, le=1048576, strict=True)

    # Producer contract for narrow legacy-preamble verification; never search for a match.
    evidence_producer_max_tokens: int = Field(default=512, gt=0, le=1024, strict=True)
    evidence_producer_overlap_tokens: int = Field(default=50, ge=0, le=1024, strict=True)

    @field_validator(
        "evidence_population_max_bytes",
        "evidence_producer_max_tokens",
        "evidence_producer_overlap_tokens",
        mode="before",
    )
    @classmethod
    def parse_population_byte_bound(cls, value):
        # Settings env values are strings. Accept decimal text before strict integer
        # validation; booleans, floats, whitespace and malformed values still refuse.
        if isinstance(value, str) and re.fullmatch(r"[0-9]+", value):
            return int(value)
        return value

    @field_validator("evidence_exact_required_namespaces", mode="before")
    @classmethod
    def validate_required_evidence_namespaces(cls, value):
        if not isinstance(value, list) or any(
            type(item) is not str or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", item) for item in value
        ):
            raise ValueError("required exact evidence namespaces must be a list of explicit namespace names")
        if len(set(value)) != len(value):
            raise ValueError("required exact evidence namespaces must be unique")
        return value

    @field_validator("evidence_exact_namespaces", mode="before")
    @classmethod
    def validate_evidence_namespaces(cls, value):
        if value is None:
            return None
        if not isinstance(value, list) or any(
            type(item) is not str or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", item) for item in value
        ):
            raise ValueError("exact evidence namespaces must be a list of explicit namespace names")
        if len(set(value)) != len(value):
            raise ValueError("exact evidence namespaces must be unique")
        return value

    def evidence_exact_enabled_for(self, namespace: str) -> bool:
        return (
            self.evidence_exact_bytes
            and namespace != self.skills_namespace
            and (self.evidence_exact_namespaces is None or namespace in self.evidence_exact_namespaces)
        )

    def evidence_exact_required_for(self, namespace: str) -> bool:
        return namespace in self.evidence_exact_required_namespaces

    embedding_dense_sparse_enabled: bool = False

    database_url: str = "postgresql://scrutator:scrutator@localhost:5432/scrutator"
    database_pool_min: int = 2
    database_pool_max: int = 10

    search_limit_default: int = 10
    search_timeout_ms: int = 5000
    # Meaning arm. The HNSW index covers every namespace and the filters apply after it, so a filtered
    # set of up to this many rows is ranked exactly, without the index. A larger set uses the pgvector
    # iterative index scan (pgvector >= 0.8.0) with the settings below, local to the search transaction.
    search_dense_exact_max_rows: int = 30000
    search_hnsw_iterative_scan: Literal["relaxed_order", "strict_order"] = "relaxed_order"
    search_hnsw_ef_search: int = 200  # floor; raised to the number of rows a query asks for (1..1000)
    search_hnsw_max_scan_tuples: int = 20000
    search_hnsw_scan_mem_multiplier: int = 1

    dream_dedup_threshold: float = 0.92
    dream_crossref_threshold: float = 0.7
    dream_stale_days: int = 90
    dream_max_results: int = 50
    dream_analysis_timeout_ms: int = 30000

    memory_default_importance: float = 0.5
    memory_decay_days: int = 180
    memory_max_bulk_size: int = 100

    ltm_connector: str = "openrouter"
    ltm_model: str = "google/gemini-2.5-flash"
    ltm_mc_url: str = "https://connector.arcanada.ai"
    ltm_mc_api_key: str = ""
    ltm_max_entities_per_chunk: int = 10
    ltm_dedup_similarity: float = 0.85
    ltm_rerank_top_n: int = 5

    # LTM-0012 temporal layer
    ltm_temporal_enabled: bool = True
    ltm_auto_invalidate: bool = True
    ltm_temporal_boost: float = 0.3
    ltm_max_events_per_chunk: int = 10

    # LTM-0013 reflect layer (R in TEMPR)
    ltm_reflect_enabled: bool = True
    ltm_reflect_max_chunks_per_run: int = 50
    ltm_reflect_max_meta_facts_per_chunk: int = 5
    ltm_reflect_budget_usd: float = 0.01
    ltm_reflect_budget_req_count: int = 100
    ltm_reflect_max_depth: int = 1
    ltm_recall_include_meta_facts: bool = False
    ltm_recall_meta_fact_score_factor: float = 0.5

    # LTM-0018 reflect grouping primitive
    ltm_reflect_grouping: Literal["entity", "cosine"] = "cosine"
    ltm_reflect_cosine_threshold: float = 0.85

    # SRCH-0029 M2: ColBERT late-interaction rerank (default OFF — measure-first per consilium)
    rerank_enabled: bool = False
    rerank_pool_multiplier: int = 4  # fetch_limit = limit * multiplier when rerank ON
    rerank_colbert_max_pool: int = 30  # hard cap on candidates sent to ColBERT

    # SRCH-0023: tenant isolation — Auth Arcana identity + authorization
    auth_arcana_jwks_url: str = "https://auth.arcanada.ai/.well-known/jwks.json"
    # Generic profiles fail closed until their exact resource contract is set.
    # The dedicated LTM M2M profile below remains pinned and independently usable.
    auth_service_audience: str = ""
    auth_service_scope: str = ""
    auth_oidc_issuer: str = ""
    auth_oidc_audience: str = ""
    auth_oidc_scope: str = ""
    # LTM-0026 dedicated M2M reader profile. Literals make environment drift
    # fail at startup instead of silently widening the accepted trust domain.
    auth_ltm_issuer: Literal["https://auth.arcanada.ai"] = "https://auth.arcanada.ai"
    auth_ltm_audience: Literal["urn:arcanada:scrutator:ltm"] = "urn:arcanada:scrutator:ltm"
    auth_ltm_scope: Literal["kb:ltm.read"] = "kb:ltm.read"
    # A2-308: mutation authority is a SEPARATE scope. Pinned as a Literal for the same
    # reason as its read sibling — an env typo must fail at startup, not widen the grant.
    auth_ltm_write_scope: Literal["kb:ltm.write"] = "kb:ltm.write"
    auth_ltm_client_id: Literal["muneral-kb-sync"] = "muneral-kb-sync"
    auth_ltm_observer_client_id: Literal["kb-observer"] = "kb-observer"
    auth_ltm_agent_client_id: Literal["arcana-agent-kb-reader"] = "arcana-agent-kb-reader"
    # A2-P0-3 (ARCANADA-2-PIPELINE §8 step 3): Argana dev-host reader. Same
    # profile as the agent reader; namespace scope lives in principal_namespace_grants.
    auth_ltm_argana_client_id: Literal["argana-dev"] = "argana-dev"
    auth_ltm_max_token_lifetime_seconds: Literal[300] = 300
    auth_arcana_introspect_url: str = ""  # arc_api_* service-token introspection; [to-be-confirmed]
    # KCP-0017: bounded retry of the introspection POST on TRANSIENT failures only (timeout,
    # connect/read/protocol error, 429/500/502/503/504). A definitive answer (401/403/other 4xx,
    # invalid JSON, inactive token) is never retried. Fail-closed is unchanged: once
    # the retries or the overall deadline are spent the credential is still Unauthenticated.
    # Env: SCRUTATOR_AUTH_INTROSPECT_RETRIES / SCRUTATOR_AUTH_INTROSPECT_RETRY_DEADLINE_SECONDS.
    auth_introspect_retries: int = Field(default=2, ge=0, le=5)
    auth_introspect_retry_deadline_seconds: float = Field(default=6.0, gt=0, le=30.0)
    # KCP-0017 (KCP-ROOT-REPLY-17): short per-process POSITIVE cache of successful introspections,
    # keyed by sha256(token) — never the token. Failures, denials and inactive tokens are never
    # cached. 0 disables. Env: SCRUTATOR_AUTH_INTROSPECT_CACHE_TTL_SECONDS.
    # REVOCATION WINDOW: a key revoked or expired in Auth Arcana is still accepted by a process
    # that cached it for up to this many seconds (default 60, cap 300). The introspection answer
    # carries only active/principal_id/audience/scope and no `exp`, so nothing shorter is known;
    # if Auth Arcana ever returns `exp`, cap each entry's TTL by it.
    auth_introspect_cache_ttl_seconds: float = Field(default=60.0, ge=0, le=300.0)
    auth_arcana_openfga_url: str = ""  # OpenFGA base URL; [to-be-confirmed] — empty = FK-cache fallback only
    auth_arcana_openfga_store_id: str = ""

    # Dual-auth grace (30-day window, Auth Arcana mandate §8): False = advisory would-deny audit
    # log only, never rejects. MUST stay False until the operator explicitly flips it in prod.
    # env_prefix below makes this SCRUTATOR_AUTH_ENFORCE.
    auth_enforce: bool = False
    # KCP-0025: opt-in project-principal write adapter. The shared instance
    # leaves this empty; a dedicated instance names exactly one namespace.
    project_write_namespace: str = ""

    @field_validator("project_write_namespace")
    @classmethod
    def validate_project_write_namespace(cls, value: str) -> str:
        if value and not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", value):
            raise ValueError("project write namespace must be one explicit namespace name")
        return value

    # LTM-0025 structured/generic ingest credential. This is separate from
    # both reader grants and the /v1/index Feeder credential.
    ltm_writer_token: str = ""
    ltm_writer_namespaces: str = ""
    # JSON object mapping each writable namespace to one or more protected
    # source URI prefixes accepted by DELETE /v1/ltm/source.
    ltm_writer_source_prefixes: str = ""
    # SRCH-0048 co-located Feeder tombstone credential. This is separate from
    # reader grants and is accepted only by DELETE /v1/index.
    feeder_token: str = ""
    feeder_namespaces: str = ""
    capability_projection_token: str = ""
    capability_projection_tenants: str = ""
    capability_projection_namespace_base: str = "capability-registry"
    rollback_token: str = ""
    rollback_namespaces: str = ""
    operator_rollback_token: str = ""

    # Postgres RLS defense-in-depth (Phase 6, operator-gated) — inert until the migration lands.
    rls_enabled: bool = False

    # A2-308: DSN for the live-Postgres tests (tests/test_graph_edges_integration.py). Empty
    # in every deployment — the service never reads it; it is declared here because the key
    # exists and an undeclared key is exactly what config_schema is meant to catch.
    test_dsn: str = ""

    # Durable access log (Muneral 4e0054f0): one JSON line per request under this directory, which lies on
    # the `scrutator-logs` named volume (survives a container recreate and a Deploy). Empty disables it.
    # Daily files, `access_log_backups` kept (35 = more than 30 days).
    access_log_dir: str = "/app/logs/access"
    access_log_backups: int = 35

    model_config = {"env_prefix": "SCRUTATOR_"}


settings = Settings()
