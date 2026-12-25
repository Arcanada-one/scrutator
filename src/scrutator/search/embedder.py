"""Embedding client — async httpx calls to Embedding API (arcana-db:8300).

Uses a singleton httpx.AsyncClient to avoid connection pool exhaustion.
SRCH-0020: per-call client creation caused 503 after 2-3 index requests.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import math
import threading
import time
from array import array
from collections import OrderedDict
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from weakref import WeakKeyDictionary

import httpx
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from scrutator.config import settings
from scrutator.metrics import metrics

logger = logging.getLogger(__name__)

# The shared Embedding API rejects HTTP batches larger than 64. Scrutator's
# higher-level index pack may contain up to 256 chunks, so transport requests
# use bounded page concurrency without weakening the indexer's independent caps.
_EMBEDDING_API_MAX_BATCH_SIZE = 64
_DENSE_SPARSE_PAGE_CONCURRENCY = 2
_COLBERT_API_MAX_BATCH_SIZE = 16
_DENSE_DIMENSIONS = 1024
_FLOAT32_MAX = 3.4028235e38
_EXACT_FLOAT32_MAX = 3.4028234663852886e38

# ── Bounded LRU + TTL query-embedding cache (SRCH-EMBED-LATENCY-01) ─


def _query_cache_key(model_id: str, query_text: str) -> str:
    """Hash (model_id, query_text) with SHA-256 so raw query text never appears in cache keys or logs."""
    return hashlib.sha256(f"{model_id}\0{query_text}".encode()).hexdigest()


@dataclass(frozen=True, slots=True)
class _QueryEmbedEntry:
    dense: list[float]
    sparse: dict[str, float] | None
    has_sparse: bool
    expires_at: float


class QueryEmbeddingCache:
    """Thread-safe bounded LRU + TTL in-process cache for interactive query embeddings."""

    def __init__(self, *, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self._lock = threading.Lock()
        self._store: OrderedDict[str, _QueryEmbedEntry] = OrderedDict()

    def get(
        self,
        model_id: str,
        query_text: str,
        *,
        require_sparse: bool = False,
    ) -> tuple[list[float], dict[str, float] | None] | None:
        if settings.query_embed_cache_max_size <= 0 or settings.query_embed_cache_ttl_s <= 0:
            return None
        key = _query_cache_key(model_id, query_text)
        now = self._clock()
        with self._lock:
            entry = self._store.get(key)
            if entry is None:
                return None
            if now >= entry.expires_at:
                del self._store[key]
                return None
            if require_sparse and not entry.has_sparse:
                return None
            self._store.move_to_end(key)
            return list(entry.dense), (dict(entry.sparse) if entry.sparse is not None else None)

    def put(
        self,
        model_id: str,
        query_text: str,
        dense: list[float],
        sparse: dict[str, float] | None = None,
        *,
        has_sparse: bool = False,
    ) -> None:
        max_size = settings.query_embed_cache_max_size
        ttl_s = settings.query_embed_cache_ttl_s
        if max_size <= 0 or ttl_s <= 0:
            return
        key = _query_cache_key(model_id, query_text)
        entry = _QueryEmbedEntry(
            dense=list(dense),
            sparse=dict(sparse) if sparse is not None else None,
            has_sparse=has_sparse,
            expires_at=self._clock() + ttl_s,
        )
        with self._lock:
            self._store[key] = entry
            self._store.move_to_end(key)
            while len(self._store) > max_size:
                self._store.popitem(last=False)

    def clear(self) -> None:
        with self._lock:
            self._store.clear()

    def __len__(self) -> int:
        with self._lock:
            return len(self._store)


_query_embed_cache = QueryEmbeddingCache()


def get_cached_query_embedding(
    query_text: str,
    *,
    require_sparse: bool = False,
    model_id: str | None = None,
) -> tuple[list[float], dict[str, float] | None] | None:
    """Look up a cached query embedding keyed by sha256(model_id + '\\0' + query_text)."""
    return _query_embed_cache.get(
        settings.embedding_model_id if model_id is None else model_id,
        query_text,
        require_sparse=require_sparse,
    )


def put_cached_query_embedding(
    query_text: str,
    dense: list[float],
    sparse: dict[str, float] | None = None,
    *,
    has_sparse: bool = False,
    model_id: str | None = None,
) -> None:
    """Store a query embedding in the bounded LRU + TTL cache."""
    _query_embed_cache.put(
        settings.embedding_model_id if model_id is None else model_id,
        query_text,
        dense,
        sparse,
        has_sparse=has_sparse,
    )


def clear_query_embed_cache() -> None:
    """Clear the in-process query embedding cache."""
    _query_embed_cache.clear()


# ── Bounded memory of embedded documents ───


class DocumentVectorMemory:
    """Vectors of ingested texts, for one process. Oldest out first; used from the event loop only."""

    def __init__(self, *, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        # key -> (expires_at, dense, sparse, truncated); truncated None: the service did not say.
        self._store: OrderedDict[bytes, tuple[float, array, dict[str, float], bool | None]] = OrderedDict()

    @staticmethod
    def enabled() -> bool:
        return settings.dense_sparse_memory_max_texts > 0 and settings.dense_sparse_memory_ttl_s > 0

    @staticmethod
    def key(text: str) -> bytes:
        """The text and everything this service knows that decides its vectors."""
        parts = (settings.embedding_api_url, "dense-sparse", settings.embedding_model_id, str(_DENSE_DIMENSIONS), text)
        return hashlib.sha256("\0".join(parts).encode("utf-8", "surrogatepass")).digest()

    def get(self, key: bytes) -> tuple[list[float], dict[str, float], bool | None] | None:
        entry = self._store.get(key)
        if entry is None or self._clock() >= entry[0]:
            return None
        return entry[1].tolist(), dict(entry[2]), entry[3]

    def put(self, key: bytes, dense: list[float], sparse: dict[str, float], truncated: bool | None) -> None:
        now = self._clock()
        self._store.pop(key, None)
        self._store[key] = (now + settings.dense_sparse_memory_ttl_s, array("d", dense), dict(sparse), truncated)
        while self._store and (
            len(self._store) > settings.dense_sparse_memory_max_texts or next(iter(self._store.values()))[0] <= now
        ):
            self._store.popitem(last=False)

    def clear(self) -> None:
        self._store.clear()

    def __len__(self) -> int:
        return len(self._store)


_document_vectors = DocumentVectorMemory()
# Set around one page of a bulk call: receives what the service said about each text of that page.
_page_truncated: ContextVar[list[bool | None] | None] = ContextVar("scrutator_page_truncated", default=None)


def clear_document_vectors() -> None:
    """Forget the remembered document vectors."""
    _document_vectors.clear()


# ── Ingest embedding concurrency throttle (SRCH-EMBED-LATENCY-01) ───

_ingest_embed_semaphores: WeakKeyDictionary[asyncio.AbstractEventLoop, tuple[int, asyncio.Semaphore]] = (
    WeakKeyDictionary()
)


def get_ingest_embed_semaphore() -> asyncio.Semaphore:
    """Return the per-event-loop semaphore throttling bulk ingest embedding calls."""
    loop = asyncio.get_running_loop()
    limit = max(1, int(settings.ingest_embed_concurrency))
    entry = _ingest_embed_semaphores.get(loop)
    if entry is None or entry[0] != limit:
        sem = asyncio.Semaphore(limit)
        _ingest_embed_semaphores[loop] = (limit, sem)
        return sem
    return entry[1]


# ── Singleton httpx client ──────────────────────────────────────────

_client: httpx.AsyncClient | None = None


async def get_client() -> httpx.AsyncClient:
    """Get or create the singleton httpx client."""
    global _client  # noqa: PLW0603
    if _client is None:
        _client = httpx.AsyncClient(
            timeout=httpx.Timeout(settings.embedding_timeout, connect=10.0),
            limits=httpx.Limits(max_connections=20, max_keepalive_connections=5),
        )
    return _client


async def close_client() -> None:
    """Close the singleton httpx client (call on shutdown)."""
    global _client  # noqa: PLW0603
    if _client is not None:
        await _client.aclose()
        _client = None


# ── Exceptions ──────────────────────────────────────────────────────


class EmbeddingError(Exception):
    """Raised when the Embedding API returns an error."""

    def __init__(self, message: str, *, status_code: int | None = None):
        super().__init__(message)
        self.status_code = status_code


# ── Retry decorator ─────────────────────────────────────────────────

_RETRYABLE = (httpx.TransportError,)


def _log_retry(retry_state, max_attempts: int) -> None:
    exception = retry_state.outcome.exception()
    logger.warning(
        "Embedding retry %d/%d: error_type=%s status_code=none",
        retry_state.attempt_number,
        max_attempts,
        type(exception).__name__,
    )


def _with_retry_attempts(fn, max_attempts: int):
    """Apply a bounded tenacity policy to an async embedding function."""
    return retry(
        stop=stop_after_attempt(max_attempts),
        wait=wait_exponential(multiplier=1, min=1, max=10),
        retry=retry_if_exception_type(_RETRYABLE),
        before_sleep=lambda retry_state: _log_retry(retry_state, max_attempts),
    )(fn)


def _with_retry(fn):
    return _with_retry_attempts(fn, settings.embedding_max_retries)


def _with_dense_sparse_retry(fn):
    return _with_retry_attempts(fn, settings.embedding_dense_sparse_max_retries)


# ── Public API ──────────────────────────────────────────────────────


def _finite_number(value: object) -> bool:
    return not isinstance(value, bool) and isinstance(value, int | float) and math.isfinite(float(value))


def _finite_dense_number(value: object) -> bool:
    return _finite_number(value) and abs(float(value)) <= _FLOAT32_MAX


def _finite_dense_sparse_number(value: object) -> bool:
    return _finite_number(value) and abs(float(value)) <= _EXACT_FLOAT32_MAX


class CutTally:
    """What the service said about texts it did not read to the end, during one ingest."""

    def __init__(self) -> None:
        self.cut = 0
        self.unknown = 0

    @property
    def chunks_cut(self) -> int | None:
        """``None`` (not measured): some answer did not say, and none said that it cut."""
        return None if self.unknown and not self.cut else self.cut


_cut_tally: ContextVar[CutTally | None] = ContextVar("scrutator_cut_tally", default=None)


@contextmanager
def tally_cuts() -> Iterator[CutTally]:
    tally = CutTally()
    token = _cut_tally.set(tally)
    try:
        yield tally
    finally:
        _cut_tally.reset(token)


def _note_cuts(data: list[dict]) -> None:
    cut = sum(1 for item in data if item.get("truncated") is True)
    unknown = sum(1 for item in data if not isinstance(item.get("truncated"), bool))
    metrics.inc_embed_inputs(cut=cut, unknown=unknown)
    said = _page_truncated.get()
    if said is not None:
        said.extend(flag if isinstance(flag := item.get("truncated"), bool) else None for item in data)
    if cut:
        logger.warning("Embedding: the service cut %d of %d texts", cut, len(data))
    tally = _cut_tally.get()
    if tally is not None:
        tally.cut += cut
        tally.unknown += unknown


def _response_data(response: httpx.Response, expected_count: int) -> list[dict]:
    try:
        data = response.json()["data"]
    except Exception as exc:
        raise EmbeddingError("Embedding API returned an invalid response") from exc
    if not isinstance(data, list) or len(data) != expected_count:
        raise EmbeddingError("Embedding API response cardinality mismatch")
    if not all(isinstance(item, dict) for item in data):
        raise EmbeddingError("Embedding API returned an invalid response")
    indices = [item.get("index") for item in data]
    if not all(type(index) is int for index in indices) or indices != list(range(expected_count)):
        raise EmbeddingError("Embedding API response index order mismatch")
    _note_cuts(data)
    return data


@_with_retry
async def _embed_dense_page(texts: list[str]) -> list[list[float]]:
    client = await get_client()
    response = await client.post(
        f"{settings.embedding_api_url}/v1/embeddings",
        json={"input": texts},
    )
    if response.status_code != 200:
        raise EmbeddingError(
            f"Embedding API returned status {response.status_code}",
            status_code=response.status_code,
        )

    data = _response_data(response, len(texts))
    embeddings = [item.get("embedding") for item in data]
    if not all(
        isinstance(vector, list)
        and len(vector) == _DENSE_DIMENSIONS
        and all(_finite_dense_number(value) for value in vector)
        for vector in embeddings
    ):
        raise EmbeddingError("Embedding API returned invalid dense embeddings")
    return embeddings


async def embed_texts(texts: list[str]) -> list[list[float]]:
    """Get ordered dense embeddings, paging to the provider's 64-item cap."""
    embeddings: list[list[float]] = []
    for offset in range(0, len(texts), _EMBEDDING_API_MAX_BATCH_SIZE):
        embeddings.extend(await _embed_dense_page(texts[offset : offset + _EMBEDDING_API_MAX_BATCH_SIZE]))
    return embeddings


@_with_retry
async def _embed_sparse_page(texts: list[str]) -> list[dict[str, float]]:
    client = await get_client()
    response = await client.post(
        f"{settings.embedding_api_url}/v1/embeddings/sparse",
        json={"input": texts},
    )
    if response.status_code != 200:
        raise EmbeddingError(
            f"Sparse Embedding API returned status {response.status_code}",
            status_code=response.status_code,
        )

    data = _response_data(response, len(texts))
    embeddings = [item.get("sparse_weights") for item in data]
    if not all(
        isinstance(vector, dict)
        and all(isinstance(token, str) and _finite_number(weight) for token, weight in vector.items())
        for vector in embeddings
    ):
        raise EmbeddingError("Embedding API returned invalid sparse embeddings")
    return embeddings


async def embed_sparse(texts: list[str]) -> list[dict[str, float]]:
    """Get ordered sparse embeddings, paging to the provider's 64-item cap."""
    embeddings: list[dict[str, float]] = []
    for offset in range(0, len(texts), _EMBEDDING_API_MAX_BATCH_SIZE):
        embeddings.extend(await _embed_sparse_page(texts[offset : offset + _EMBEDDING_API_MAX_BATCH_SIZE]))
    return embeddings


def _dense_sparse_vectors(response: httpx.Response, count: int) -> tuple[list[list[float]], list[dict[str, float]]]:
    if response.status_code != 200:
        raise EmbeddingError(f"Dense-sparse Embedding API returned status {response.status_code}")

    data = _response_data(response, count)
    dense = [item.get("dense") for item in data]
    if not all(
        isinstance(vector, list)
        and len(vector) == _DENSE_DIMENSIONS
        and all(_finite_dense_sparse_number(value) for value in vector)
        for vector in dense
    ):
        raise EmbeddingError("Embedding API returned invalid dense embeddings")

    sparse = [item.get("sparse_weights") for item in data]
    if not all(
        isinstance(vector, dict)
        and all(isinstance(token, str) and _finite_number(weight) for token, weight in vector.items())
        for vector in sparse
    ):
        raise EmbeddingError("Embedding API returned invalid sparse embeddings")
    return dense, sparse


@_with_dense_sparse_retry
async def _embed_dense_sparse_page(texts: list[str]) -> tuple[list[list[float]], list[dict[str, float]]]:
    client = await get_client()
    response = await client.post(
        f"{settings.embedding_api_url}/v1/embeddings/dense-sparse",
        json={"input": texts},
        timeout=settings.embedding_dense_sparse_timeout,
    )
    return _dense_sparse_vectors(response, len(texts))


@_with_retry
async def embed_query_dense_sparse(text: str) -> tuple[list[float], dict[str, float]]:
    """Dense and sparse vectors of one search query in one call, with the interactive timeout."""
    client = await get_client()
    response = await client.post(f"{settings.embedding_api_url}/v1/embeddings/dense-sparse", json={"input": [text]})
    dense, sparse = _dense_sparse_vectors(response, 1)
    return dense[0], sparse[0]


async def embed_dense_sparse(texts: list[str]) -> tuple[list[list[float]], list[dict[str, float]]]:
    """Get ordered paired vectors with bounded page-level parallelism.

    A text embedded within the time limit is answered from memory. Each page is remembered as soon as it is answered
    and checked, so a call that fails later, or whose caller has gone, leaves its finished pages behind.
    """
    memory = _document_vectors
    remember = memory.enabled()
    # What is asked of the service is named by its key; with the memory off, by its position (nothing is merged).
    keys: list = [memory.key(text) for text in texts] if remember else list(range(len(texts)))
    known: dict = {}
    missing: dict = {}
    for key, text in zip(keys, texts, strict=True):
        if key in known or key in missing:
            continue
        hit = memory.get(key) if remember else None
        if hit is None:
            missing[key] = text
        else:
            known[key] = hit
    from_memory = sum(1 for key in keys if key in known)
    asked_keys = list(missing)
    semaphore = asyncio.Semaphore(_DENSE_SPARSE_PAGE_CONCURRENCY)

    async def embed_page(page_keys: list) -> None:
        said: list[bool | None] = []
        async with semaphore:
            token = _page_truncated.set(said)
            try:
                dense, sparse = await _embed_dense_sparse_page([missing[key] for key in page_keys])
            finally:
                _page_truncated.reset(token)
        # Without one statement per text the cut tally of a later call could not be told: not remembered.
        told = len(said) == len(page_keys)
        for number, key in enumerate(page_keys):
            truncated = said[number] if told else None
            known[key] = (dense[number], sparse[number], truncated)
            if remember and told:
                memory.put(key, dense[number], sparse[number], truncated)

    await asyncio.gather(
        *(
            embed_page(asked_keys[offset : offset + _EMBEDDING_API_MAX_BATCH_SIZE])
            for offset in range(0, len(asked_keys), _EMBEDDING_API_MAX_BATCH_SIZE)
        )
    )

    tally = _cut_tally.get()
    dense_out: list[list[float]] = []
    sparse_out: list[dict[str, float]] = []
    sent: set = set()
    for key in keys:
        dense, sparse, truncated = known[key]
        if key in missing and key not in sent:
            sent.add(key)  # the service's answer has been counted already
        else:
            dense, sparse = list(dense), dict(sparse)
            if tally is not None:
                tally.cut += truncated is True
                tally.unknown += truncated is None
        dense_out.append(dense)
        sparse_out.append(sparse)

    metrics.inc_embed_memory(remembered=from_memory, embedded=len(asked_keys))
    # WARNING when memory answered: the process configures no handler that would print INFO.
    logger.log(
        logging.WARNING if from_memory else logging.INFO,
        "Embedding: %d texts asked, %d from memory, %d embedded",
        len(texts),
        from_memory,
        len(asked_keys),
    )
    return dense_out, sparse_out


async def embed_single(text: str) -> list[float]:
    """Get dense embedding for a single text."""
    results = await embed_texts([text])
    return results[0]


@_with_retry
async def _embed_colbert_page(texts: list[str]) -> list[list[list[float]]]:
    client = await get_client()
    response = await client.post(
        f"{settings.embedding_api_url}/v1/embeddings/colbert",
        json={"input": texts},
    )
    if response.status_code != 200:
        raise EmbeddingError(
            f"ColBERT Embedding API returned status {response.status_code}",
            status_code=response.status_code,
        )

    data = _response_data(response, len(texts))
    return [item["colbert_vecs"] for item in data]


async def embed_colbert(texts: list[str]) -> list[list[list[float]]]:
    """Token-level ColBERT multi-vectors from the Embedding API.

    Returns list (per text) of list (per token) of 1024-dim vectors.
    Pages requests to the provider's independent 16-item ColBERT cap.
    Field: data[i].colbert_vecs (probe-confirmed 2026-06-22).
    """
    embeddings: list[list[list[float]]] = []
    for offset in range(0, len(texts), _COLBERT_API_MAX_BATCH_SIZE):
        embeddings.extend(await _embed_colbert_page(texts[offset : offset + _COLBERT_API_MAX_BATCH_SIZE]))
    return embeddings
