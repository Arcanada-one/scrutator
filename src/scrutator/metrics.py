"""Lightweight Prometheus text exposition metrics (stdlib-only, zero external deps)."""

from __future__ import annotations

import threading
from collections import defaultdict

_LATENCY_BUCKETS: tuple[float, ...] = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0)


def _escape_label(value: str) -> str:
    return value.replace("\\", "\\\\").replace("\n", "\\n").replace('"', '\\"')


def _format_labels(labels: dict[str, str]) -> str:
    if not labels:
        return ""
    parts = [f'{k}="{_escape_label(v)}"' for k, v in sorted(labels.items())]
    return "{" + ",".join(parts) + "}"


class MetricsRegistry:
    """In-process Prometheus metrics store for Scrutator search, graph, and ingest."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._stage_buckets: dict[str, list[int]] = {}
        self._stage_sum: dict[str, float] = defaultdict(float)
        self._stage_count: dict[str, int] = defaultdict(int)
        self._search_requests: dict[tuple[str, str], int] = defaultdict(int)
        self._ingest_requests: dict[tuple[str, str], int] = defaultdict(int)
        self._ingest_chunks: dict[str, int] = defaultdict(int)
        self._graph_traverse_requests: dict[str, int] = defaultdict(int)
        self._embed_cache_hits: int = 0
        self._embed_cache_misses: int = 0
        self._query_pair_fallbacks: int = 0
        self._embed_inputs_cut: int = 0
        self._embed_inputs_cut_unknown: int = 0
        self._embed_memory_texts: int = 0
        self._embed_memory_embedded: int = 0

    def observe_stage_ms(self, stage: str, duration_ms: float) -> None:
        seconds = max(0.0, float(duration_ms)) / 1000.0
        with self._lock:
            buckets = self._stage_buckets.get(stage)
            if buckets is None:
                buckets = [0] * (len(_LATENCY_BUCKETS) + 1)
                self._stage_buckets[stage] = buckets
            for idx, upper in enumerate(_LATENCY_BUCKETS):
                if seconds <= upper:
                    buckets[idx] += 1
            buckets[-1] += 1  # +Inf
            self._stage_sum[stage] += seconds
            self._stage_count[stage] += 1

    def inc_search_request(self, rrf_mode: str, status: str = "ok") -> None:
        with self._lock:
            self._search_requests[(rrf_mode, status)] += 1

    def inc_ingest_request(self, endpoint: str, status: str = "ok", chunks: int = 0) -> None:
        with self._lock:
            self._ingest_requests[(endpoint, status)] += 1
            if chunks > 0:
                self._ingest_chunks[endpoint] += int(chunks)

    def inc_graph_traverse(self, status: str = "ok") -> None:
        with self._lock:
            self._graph_traverse_requests[status] += 1

    def inc_embed_inputs(self, cut: int = 0, unknown: int = 0) -> None:
        with self._lock:
            self._embed_inputs_cut += int(cut)
            self._embed_inputs_cut_unknown += int(unknown)

    def inc_embed_memory(self, remembered: int = 0, embedded: int = 0) -> None:
        with self._lock:
            self._embed_memory_texts += int(remembered)
            self._embed_memory_embedded += int(embedded)

    def inc_embed_cache_hit(self) -> None:
        with self._lock:
            self._embed_cache_hits += 1

    def inc_embed_cache_miss(self) -> None:
        with self._lock:
            self._embed_cache_misses += 1

    def inc_query_pair_fallback(self) -> None:
        with self._lock:
            self._query_pair_fallbacks += 1

    def render(
        self,
        *,
        db_pool_size: int | None = None,
        db_pool_free: int | None = None,
        namespace_chunks: dict[str, int] | None = None,
        graph_edges_total: int | None = None,
        entity_edges_total: int | None = None,
    ) -> str:
        lines: list[str] = []
        with self._lock:
            # Stage latency histograms
            lines.append(
                "# HELP scrutator_search_stage_duration_seconds Latency of Scrutator search stages in seconds."
            )
            lines.append("# TYPE scrutator_search_stage_duration_seconds histogram")
            for stage in sorted(self._stage_buckets):
                buckets = self._stage_buckets[stage]
                for idx, upper in enumerate(_LATENCY_BUCKETS):
                    lbl = _format_labels({"stage": stage, "le": f"{upper:g}"})
                    lines.append(f"scrutator_search_stage_duration_seconds_bucket{lbl} {buckets[idx]}")
                inf_lbl = _format_labels({"stage": stage, "le": "+Inf"})
                lines.append(f"scrutator_search_stage_duration_seconds_bucket{inf_lbl} {buckets[-1]}")
                stage_lbl = _format_labels({"stage": stage})
                lines.append(f"scrutator_search_stage_duration_seconds_sum{stage_lbl} {self._stage_sum[stage]:.6f}")
                lines.append(f"scrutator_search_stage_duration_seconds_count{stage_lbl} {self._stage_count[stage]}")

            # Search counters
            lines.append("# HELP scrutator_search_requests_total Total /v1/search requests by RRF mode and status.")
            lines.append("# TYPE scrutator_search_requests_total counter")
            for (rrf_mode, status), count in sorted(self._search_requests.items()):
                lbl = _format_labels({"rrf_mode": rrf_mode, "status": status})
                lines.append(f"scrutator_search_requests_total{lbl} {count}")

            # Ingest counters
            lines.append("# HELP scrutator_ingest_requests_total Total ingest requests by endpoint and status.")
            lines.append("# TYPE scrutator_ingest_requests_total counter")
            for (endpoint, status), count in sorted(self._ingest_requests.items()):
                lbl = _format_labels({"endpoint": endpoint, "status": status})
                lines.append(f"scrutator_ingest_requests_total{lbl} {count}")

            lines.append("# HELP scrutator_ingest_chunks_total Total chunks indexed by endpoint.")
            lines.append("# TYPE scrutator_ingest_chunks_total counter")
            for endpoint, count in sorted(self._ingest_chunks.items()):
                lbl = _format_labels({"endpoint": endpoint})
                lines.append(f"scrutator_ingest_chunks_total{lbl} {count}")

            # Graph traverse counters
            lines.append("# HELP scrutator_graph_traverse_requests_total Total /v1/graph/traverse requests by status.")
            lines.append("# TYPE scrutator_graph_traverse_requests_total counter")
            for status, count in sorted(self._graph_traverse_requests.items()):
                lbl = _format_labels({"status": status})
                lines.append(f"scrutator_graph_traverse_requests_total{lbl} {count}")

            # Query embedding cache counters
            lines.append("# HELP scrutator_embed_cache_hits_total Total query embedding cache hits.")
            lines.append("# TYPE scrutator_embed_cache_hits_total counter")
            lines.append(f"scrutator_embed_cache_hits_total {self._embed_cache_hits}")

            lines.append("# HELP scrutator_embed_cache_misses_total Total query embedding cache misses.")
            lines.append("# TYPE scrutator_embed_cache_misses_total counter")
            lines.append(f"scrutator_embed_cache_misses_total {self._embed_cache_misses}")
            lines.append("# HELP scrutator_query_pair_fallback_total Queries without the one-call vector pair.")
            lines.append("# TYPE scrutator_query_pair_fallback_total counter")
            lines.append(f"scrutator_query_pair_fallback_total {self._query_pair_fallbacks}")
            lines.append("# HELP scrutator_embedding_inputs_cut_total Texts the embedding service did not read whole.")
            lines.append("# TYPE scrutator_embedding_inputs_cut_total counter")
            lines.append(f"scrutator_embedding_inputs_cut_total {self._embed_inputs_cut}")
            lines.append("# HELP scrutator_embedding_inputs_cut_unknown_total Texts for which the service did not say.")
            lines.append("# TYPE scrutator_embedding_inputs_cut_unknown_total counter")
            lines.append(f"scrutator_embedding_inputs_cut_unknown_total {self._embed_inputs_cut_unknown}")
            lines.append("# HELP scrutator_embed_memory_texts_total Ingest texts answered from the vector memory.")
            lines.append("# TYPE scrutator_embed_memory_texts_total counter")
            lines.append(f"scrutator_embed_memory_texts_total {self._embed_memory_texts}")
            lines.append("# HELP scrutator_embed_memory_embedded_total Ingest texts sent to the embedding service.")
            lines.append("# TYPE scrutator_embed_memory_embedded_total counter")
            lines.append(f"scrutator_embed_memory_embedded_total {self._embed_memory_embedded}")

        # DB & corpus gauges (live, fail-soft)
        if db_pool_size is not None:
            lines.append("# HELP scrutator_db_pool_size Current asyncpg pool size.")
            lines.append("# TYPE scrutator_db_pool_size gauge")
            lines.append(f"scrutator_db_pool_size {db_pool_size}")
        if db_pool_free is not None:
            lines.append("# HELP scrutator_db_pool_free Idle connections in asyncpg pool.")
            lines.append("# TYPE scrutator_db_pool_free gauge")
            lines.append(f"scrutator_db_pool_free {db_pool_free}")
        if namespace_chunks is not None:
            lines.append("# HELP scrutator_namespace_chunks Total indexed chunks per namespace.")
            lines.append("# TYPE scrutator_namespace_chunks gauge")
            for ns_name, cnt in sorted(namespace_chunks.items()):
                lbl = _format_labels({"namespace": ns_name})
                lines.append(f"scrutator_namespace_chunks{lbl} {cnt}")
        if graph_edges_total is not None:
            lines.append("# HELP scrutator_graph_edges_total Total rows in graph_edges.")
            lines.append("# TYPE scrutator_graph_edges_total gauge")
            lines.append(f"scrutator_graph_edges_total {graph_edges_total}")
        if entity_edges_total is not None:
            lines.append("# HELP scrutator_entity_edges_total Total rows in entity_edges.")
            lines.append("# TYPE scrutator_entity_edges_total gauge")
            lines.append(f"scrutator_entity_edges_total {entity_edges_total}")

        return "\n".join(lines) + "\n"


metrics = MetricsRegistry()
