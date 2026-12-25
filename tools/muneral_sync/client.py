"""Authenticated and fail-closed client for structured LTM ingest."""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

import httpx

from .secretscan import ScanError, ScanResult, clear_spans, scan_serialized, uuid_findings


class ProtocolError(RuntimeError):
    """A 2xx LTM response did not satisfy the success envelope contract."""


_INGEST_COUNTS = ("entities_upserted", "edges_upserted")
_TOMBSTONE_COUNTS = (
    "chunks_deleted",
    "entity_sources_deleted",
    "edge_sources_deleted",
    "edges_deleted",
    "entities_deleted",
)


def _scan_summary(result: Any) -> dict[str, Any]:
    """Reduce a scan result to its hashed findings; the wire text itself is never retained."""
    if hasattr(result, "as_dict"):
        summary = result.as_dict()
    else:
        summary = {
            "verdict": getattr(result, "verdict", None),
            "findings": [
                finding.as_dict() if hasattr(finding, "as_dict") else dict(finding) for finding in result.findings
            ],
        }
    findings = summary.get("findings") if isinstance(summary, dict) else None
    # The same span recurs wherever the payload repeats a field (title, rendered content,
    # properties): report each (rule, span) once, in first-seen order.
    unique: dict[tuple[Any, Any], dict[str, Any]] = {}
    for finding in findings or []:
        if not isinstance(finding, dict):
            continue
        unique.setdefault(
            (finding.get("rule"), finding.get("span_hash")),
            {key: finding.get(key) for key in ("rule", "severity", "line", "span_hash")},
        )
    return {"verdict": summary.get("verdict") if isinstance(summary, dict) else None, "findings": list(unique.values())}


def _decode_success(
    response: Any, count_fields: tuple[str, ...], *, require_completed_job: bool = False
) -> dict[str, int | bool]:
    try:
        body = response.json()
    except Exception:
        raise ProtocolError("invalid LTM success response") from None
    if not isinstance(body, dict):
        raise ProtocolError("invalid LTM success response")
    if require_completed_job:
        job_id = body.get("job_id")
        if type(job_id) is not str or not job_id.strip() or body.get("status") != "done":
            raise ProtocolError("invalid LTM success response")
    decoded: dict[str, int | bool] = {}
    for field in count_fields:
        value = body.get(field)
        if type(value) is not int or value < 0:
            raise ProtocolError("invalid LTM success response")
        decoded[field] = value
    idempotent_noop = body.get("idempotent_noop")
    if type(idempotent_noop) is not bool:
        raise ProtocolError("invalid LTM success response")
    decoded["idempotent_noop"] = idempotent_noop
    return decoded


# Longest wait for one ingest answer. Measured need: 13-19 texts at 6-7 s each, about 130 s, on a loaded
# host. 300 s is twice that and still leaves the run inside the unit's TimeoutStartSec=10min (see cli.py).
INGEST_READ_TIMEOUT_SECONDS = 300.0


class LtmClient:
    def __init__(
        self,
        endpoint: str,
        writer_credential: Path,
        *,
        http: Any | None = None,
        scanner: Callable[[str], ScanResult] = scan_serialized,
        existing_task_ids: Callable[[list[str]], Awaitable[set[str]]] | None = None,
    ) -> None:
        self.endpoint = endpoint
        self.writer_credential = writer_credential
        self._http = http or httpx.AsyncClient(timeout=httpx.Timeout(INGEST_READ_TIMEOUT_SECONDS, connect=10.0))
        self._owns_http = http is None
        self._scanner = scanner
        self._existing_task_ids = existing_task_ids

    async def close(self) -> None:
        if self._owns_http:
            await self._http.aclose()

    def _token(self) -> str:
        token = self.writer_credential.read_text().strip()
        if not token:
            raise ValueError("writer credential is empty")
        return token

    async def _serialize_and_scan(self, payload: dict[str, Any]) -> bytes:
        serialized = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
        try:
            result = self._scanner(serialized.decode())
        except Exception as exc:
            raise ScanError("secret scanner failed closed") from exc
        if result.is_critical and self._existing_task_ids is not None:
            # The id of an existing task is no secret. A failed lookup is raised as it is: nothing is sent.
            candidates = uuid_findings(result, serialized.decode())
            if candidates:
                existing = await self._existing_task_ids(sorted(candidates))
                clear_spans(result, {span for task_id in existing for span in candidates.get(task_id, ())})
        if result.is_critical:
            scan = _scan_summary(result)
            rules = sorted({str(finding.get("rule")) for finding in scan["findings"]})
            raise ScanError(
                f"secret scanner blocked outbound payload: {len(scan['findings'])} finding(s), rules {rules}",
                scan=scan,
            )
        return serialized

    async def ingest(self, payload: dict[str, Any]) -> dict[str, Any]:
        token = self._token()
        serialized = await self._serialize_and_scan(payload)
        response = await self._http.post(
            self.endpoint,
            content=serialized,
            headers={"Content-Type": "application/json", "X-LTM-Writer-Token": token},
        )
        response.raise_for_status()
        return _decode_success(response, _INGEST_COUNTS, require_completed_job=True)

    async def tombstone(self, namespace: str, source_path: str) -> dict[str, int | bool]:
        token = self._token()
        serialized = await self._serialize_and_scan({"namespace": namespace, "source_path": source_path})
        endpoint = self.endpoint.removesuffix("/ingest") + "/source"
        response = await self._http.request(
            "DELETE",
            endpoint,
            content=serialized,
            headers={"Content-Type": "application/json", "X-LTM-Writer-Token": token},
        )
        response.raise_for_status()
        return _decode_success(response, _TOMBSTONE_COUNTS)
