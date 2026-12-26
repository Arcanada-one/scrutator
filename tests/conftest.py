"""Shared test fixtures (SRCH-0023): FastAPI auth-dependency override helper.

Pre-SRCH-0023 route tests exercised `/v1/*` and `/v1/ltm/*` endpoints with no credential,
relying on the (now-closed) unauthenticated-default behaviour. Those tests use
`override_tenant_context` to simulate an authenticated caller scoped to a known namespace,
matching the endpoints' new `Depends(require_tenant_context)` requirement.
"""

from __future__ import annotations

import os
from contextlib import contextmanager

import pytest

# The durable access log (Muneral 4e0054f0) is OFF in the suite unless a test builds its own middleware:
# a test run must never create the production log directory on a runner. Set before `scrutator.config`
# is imported by the lines below.
os.environ.setdefault("SCRUTATOR_ACCESS_LOG_DIR", "")
# The pinned tokenizer is baked into the image; the suite runs without it unless a test sets its own.
os.environ.setdefault("SCRUTATOR_MODEL_TOKENIZER_PATH", "")

from scrutator.auth import verifier as _verifier  # noqa: E402
from scrutator.auth.dependency import require_tenant_context  # noqa: E402
from scrutator.auth.models import TenantContext  # noqa: E402
from tests.database_gate import DatabaseGate  # noqa: E402


@pytest.fixture(autouse=True)
def _no_remembered_vectors():
    """Vectors remembered by one test would answer the same text in the next one."""
    from scrutator.search import embedder

    getattr(embedder, "clear_document_vectors", lambda: None)()


# ── SRCH-0038: fetch-endpoint test helper ────────────────────────────
#
# The whole suite is mock-based (no live Postgres); `build_indexed_doc` reproduces what the
# indexer stamps — real chunking + the real whole-doc `doc_content_hash` — in the row shape
# `repository.fetch_chunks_by_doc_id` / `fetch_chunks_by_chunk_id` return, so fetch tests
# exercise the genuine ingest→read hash path with the DB bypassed (patch the repository fns).

_DEFAULT_INDEXED_AT = "2026-07-22T10:00:00+00:00"


def build_indexed_doc(
    content: str,
    namespace: str = "arcanada",
    source_path: str = "doc.md",
    indexed_at: str = _DEFAULT_INDEXED_AT,
):
    """Return ``(doc_id, content_hash, rows)`` for ``content`` exactly as the indexer would stamp
    them (real ``chunk_document`` + real ``compute_doc_content_hash``), in fetch-row shape.

    ``content`` MUST begin with a markdown heading so every chunk carries a ``section`` (and thus
    the ``doc_id`` / ``doc_content_hash`` stamp) — matching how fetch-by-doc_id resolves rows.
    """
    from scrutator.chunker.splitters import compute_doc_id
    from scrutator.search.indexer import _chunk_dicts, chunk_document, compute_doc_content_hash

    result = chunk_document(content, source_path, max_tokens=64, overlap_tokens=8)
    chunk_dicts = _chunk_dicts(result, namespace, source_path, content)
    doc_id = compute_doc_id(namespace, source_path)
    content_hash = compute_doc_content_hash(content)
    rows = [
        {
            "chunk_id": cd["id"],
            "chunk_index": cd["chunk_index"],
            "content": cd["content"],
            "content_hash": cd["content_hash"],
            "source_path": cd["source_path"],
            "source_type": cd["source_type"],
            "token_count": cd["token_count"],
            "metadata": cd["metadata"],
            "indexed_at": indexed_at,
            "namespace": namespace,
        }
        for cd in chunk_dicts
    ]
    return doc_id, content_hash, rows


# A2-308: the two bearer scopes. `READ_SCOPES` is what every live LTM principal holds
# today; `FULL_SCOPES` additionally authorizes mutations.
READ_SCOPES = frozenset({"kb:ltm.read"})
FULL_SCOPES = frozenset({"kb:ltm.read", "kb:ltm.write"})


def make_tenant_context(
    namespace_ids: frozenset[int] = frozenset({1}),
    namespace_names: frozenset[str] = frozenset({"arcanada"}),
    principal_id: str = "test-principal",
    scopes: frozenset[str] = FULL_SCOPES,
) -> TenantContext:
    """Build a tenant context for a route test.

    `scopes` defaults to FULL so the pre-A2-308 tests keep exercising their own subject
    (namespace scoping, payload handling) rather than all failing at the scope gate. That
    the gate itself bites is proved separately, against the real verifier and a real signed
    token, in tests/security/test_route_scope_enforcement.py.
    """
    return TenantContext(
        principal_id=principal_id,
        principal_type="service",
        allowed_namespace_ids=namespace_ids,
        allowed_namespace_names=namespace_names,
        scopes=scopes,
    )


@contextmanager
def override_tenant_context(app, ctx: TenantContext | None = None):
    """Override the `require_tenant_context` FastAPI dependency for the duration of the block."""
    ctx = ctx or make_tenant_context()
    app.dependency_overrides[require_tenant_context] = lambda: ctx
    try:
        yield ctx
    finally:
        app.dependency_overrides.pop(require_tenant_context, None)


@pytest.fixture(autouse=True)
def _isolated_introspection_cache():
    """KCP-0017: the positive introspection cache is per-process; no test may see another's entries."""
    _verifier._introspection_cache.clear()
    yield
    _verifier._introspection_cache.clear()


@pytest.fixture(autouse=True)
def _isolated_query_embed_cache():
    """SRCH-EMBED-LATENCY-01: isolate the per-process query embedding cache between tests."""
    from scrutator.search.embedder import clear_query_embed_cache

    clear_query_embed_cache()
    yield
    clear_query_embed_cache()


def pytest_configure(config):
    config.pluginmanager.register(DatabaseGate(), "database-gate")


@pytest.fixture(autouse=True)
def _pgvector_capability_known(monkeypatch):
    """Mock connections have no pg_extension; tests of the version check set the flag back."""
    from scrutator.db import connection

    monkeypatch.setattr(connection, "_iterative_scan_verified", True)


@pytest.fixture(autouse=True)
def _no_remembered_row_counts():
    """A set counted as large by one search test would be counted beside the search in the next one."""
    from scrutator.db import repository

    repository._counted_many.clear()
    yield
    repository._counted_many.clear()


def search_fetchval(matching: int = 0):
    """`conn.fetchval` of a search connection: the plan-mode check, then the count of matching rows.

    0 rows leads to the exact form, a large number to the index form.
    """

    def answer(sql: str, *params: object) -> object:
        return "force_custom_plan" if "plan_cache_mode" in sql else matching

    return answer
