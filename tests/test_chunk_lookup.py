"""Tests for chunk lookup by source_path — repository + API."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from scrutator.db.models import ChunkLookupResult

from .conftest import override_tenant_context

# ── Model tests ───────────────────────────────────────────────────


class TestChunkLookupResult:
    def test_defaults(self):
        result = ChunkLookupResult(
            chunk_id="abc-123",
            chunk_index=0,
            source_path="wiki/AI/ML.md",
            source_type="markdown",
        )
        assert result.content_preview == ""
        assert result.content_hash is None
        assert result.metadata == {}

    def test_full(self):
        result = ChunkLookupResult(
            chunk_id="abc-123",
            chunk_index=2,
            source_path="wiki/AI/ML.md",
            source_type="markdown",
            content_preview="Some content...",
            content_hash="sha256:" + "a" * 64,
            metadata={"heading": "Introduction"},
        )
        assert result.chunk_index == 2
        assert result.content_preview == "Some content..."
        assert result.content_hash == "sha256:" + "a" * 64
        assert result.metadata["heading"] == "Introduction"


# ── Repository tests ──────────────────────────────────────────────


def _mock_pool():
    """Create a mock asyncpg pool with context manager support."""
    pool = MagicMock()
    conn = AsyncMock()
    ctx = AsyncMock()
    ctx.__aenter__ = AsyncMock(return_value=conn)
    ctx.__aexit__ = AsyncMock(return_value=False)
    pool.acquire.return_value = ctx
    return pool, conn


class TestGetChunksBySourcePath:
    @pytest.mark.asyncio
    async def test_returns_chunks(self):
        pool, conn = _mock_pool()
        conn.fetch.return_value = [
            {
                "chunk_id": "uuid-1",
                "chunk_index": 0,
                "source_type": "markdown",
                "source_path": "wiki/AI/ML.md",
                "content_preview": "Machine learning is...",
                "metadata": "{}",
            },
            {
                "chunk_id": "uuid-2",
                "chunk_index": 1,
                "source_type": "markdown",
                "source_path": "wiki/AI/ML.md",
                "content_preview": "Supervised learning...",
                "metadata": '{"heading": "Types"}',
            },
        ]

        with patch("scrutator.db.repository.get_pool", return_value=pool):
            from scrutator.db.repository import get_chunks_by_source_path

            results = await get_chunks_by_source_path("wiki/AI/ML.md")
            assert len(results) == 2
            assert results[0].chunk_id == "uuid-1"
            assert results[0].chunk_index == 0
            assert results[1].chunk_index == 1
            assert results[1].metadata == {"heading": "Types"}

    @pytest.mark.asyncio
    async def test_no_results(self):
        pool, conn = _mock_pool()
        conn.fetch.return_value = []

        with patch("scrutator.db.repository.get_pool", return_value=pool):
            from scrutator.db.repository import get_chunks_by_source_path

            results = await get_chunks_by_source_path("nonexistent/path.md")
            assert results == []

    @pytest.mark.asyncio
    async def test_with_namespace(self):
        pool, conn = _mock_pool()
        conn.fetch.return_value = [
            {
                "chunk_id": "uuid-1",
                "chunk_index": 0,
                "source_type": "markdown",
                "source_path": "wiki/AI/ML.md",
                "content_preview": "Content",
                "metadata": "{}",
            },
        ]

        with patch("scrutator.db.repository.get_pool", return_value=pool):
            from scrutator.db.repository import get_chunks_by_source_path

            results = await get_chunks_by_source_path("wiki/AI/ML.md", namespace_id=1)
            assert len(results) == 1
            # Verify the namespace_id branch was used (2 params in query)
            call_args = conn.fetch.call_args
            assert call_args[0][1] == "wiki/AI/ML.md"
            assert call_args[0][2] == 1

    @pytest.mark.asyncio
    async def test_ordered_by_chunk_index(self):
        pool, conn = _mock_pool()
        # Return in correct order (SQL ORDER BY chunk_index)
        conn.fetch.return_value = [
            {
                "chunk_id": "uuid-0",
                "chunk_index": 0,
                "source_type": "markdown",
                "source_path": "wiki/AI/ML.md",
                "content_preview": "First",
                "metadata": "{}",
            },
            {
                "chunk_id": "uuid-1",
                "chunk_index": 1,
                "source_type": "markdown",
                "source_path": "wiki/AI/ML.md",
                "content_preview": "Second",
                "metadata": "{}",
            },
            {
                "chunk_id": "uuid-2",
                "chunk_index": 2,
                "source_type": "markdown",
                "source_path": "wiki/AI/ML.md",
                "content_preview": "Third",
                "metadata": "{}",
            },
        ]

        with patch("scrutator.db.repository.get_pool", return_value=pool):
            from scrutator.db.repository import get_chunks_by_source_path

            results = await get_chunks_by_source_path("wiki/AI/ML.md")
            assert len(results) == 3
            assert [r.chunk_index for r in results] == [0, 1, 2]

    @pytest.mark.asyncio
    async def test_content_hash_projection_and_fallbacks(self):
        pool, conn = _mock_pool()
        doc_hash = "sha256:" + "1" * 64
        meta_hash = "sha256:" + "2" * 64
        col_hash = "3" * 64
        conn.fetch.return_value = [
            {
                "chunk_id": "uuid-doc",
                "chunk_index": 0,
                "source_type": "book_object",
                "source_path": "books/pkg-1/objects/obj-1",
                "content_preview": "Doc hash preferred",
                "content_hash": col_hash,
                "metadata": {
                    "content_hash": meta_hash,
                    "section": {"doc_id": "0123456789abcdef", "doc_content_hash": doc_hash},
                },
            },
            {
                "chunk_id": "uuid-meta",
                "chunk_index": 1,
                "source_type": "markdown",
                "source_path": "books/pkg-1/objects/obj-1",
                "content_preview": "Meta fallback",
                "content_hash": col_hash,
                "metadata": {"content_hash": meta_hash},
            },
            {
                "chunk_id": "uuid-col",
                "chunk_index": 2,
                "source_type": "markdown",
                "source_path": "books/pkg-1/objects/obj-1",
                "content_preview": "Column fallback",
                "content_hash": col_hash,
                "metadata": {},
            },
            {
                "chunk_id": "uuid-none",
                "chunk_index": 3,
                "source_type": "markdown",
                "source_path": "books/pkg-1/objects/obj-1",
                "content_preview": "Legacy missing",
                "metadata": {},
            },
        ]

        with patch("scrutator.db.repository.get_pool", return_value=pool):
            from scrutator.db.repository import get_chunks_by_source_path

            results = await get_chunks_by_source_path("books/pkg-1/objects/obj-1", namespace_id=5)
            assert [r.content_hash for r in results] == [doc_hash, meta_hash, col_hash, None]
            sql = conn.fetch.call_args[0][0]
            assert "content_hash" in sql

    @pytest.mark.asyncio
    async def test_include_content_false_omits_preview_in_sql_and_result(self):
        pool, conn = _mock_pool()
        doc_hash = "sha256:" + "a" * 64
        conn.fetch.return_value = [
            {
                "chunk_id": "uuid-1",
                "chunk_index": 0,
                "source_type": "markdown",
                "source_path": "wiki/AI/ML.md",
                "content_preview": "Should be blanked",
                "content_hash": "b" * 64,
                "metadata": {"section": {"doc_content_hash": doc_hash}},
            },
        ]

        with patch("scrutator.db.repository.get_pool", return_value=pool):
            from scrutator.db.repository import get_chunks_by_source_path

            results = await get_chunks_by_source_path("wiki/AI/ML.md", namespace_id=1, include_content=False)
            assert len(results) == 1
            assert results[0].content_preview == ""
            assert results[0].content_hash == doc_hash
            sql = conn.fetch.call_args[0][0]
            assert "'' AS content_preview" in sql
            assert "LEFT(content, 200)" not in sql

    @pytest.mark.asyncio
    async def test_include_metadata_false_and_pagination_source_path(self):
        pool, conn = _mock_pool()
        doc_hash = "sha256:" + "d" * 64
        conn.fetch.return_value = [
            {
                "chunk_id": "uuid-2",
                "chunk_index": 2,
                "source_type": "markdown",
                "source_path": "wiki/AI/ML.md",
                "content_preview": "",
                "content_hash": doc_hash,
                "metadata": {"section": {"doc_content_hash": doc_hash}, "big": "payload"},
            },
        ]

        with patch("scrutator.db.repository.get_pool", return_value=pool):
            from scrutator.db.repository import get_chunks_by_source_path

            results = await get_chunks_by_source_path(
                "wiki/AI/ML.md",
                namespace_id=1,
                include_content=False,
                include_metadata=False,
                limit=50,
                offset=10,
            )
            assert len(results) == 1
            assert results[0].metadata == {}
            assert results[0].content_hash == doc_hash
            sql = conn.fetch.call_args[0][0]
            params = conn.fetch.call_args[0][1:]
            assert "'{}'::jsonb AS metadata" in sql
            assert "ORDER BY source_path, chunk_index" in sql
            assert "LIMIT $3" in sql
            assert "OFFSET $4" in sql
            assert params == ("wiki/AI/ML.md", 1, 50, 10)

    @pytest.mark.asyncio
    async def test_include_metadata_false_and_pagination_package_id(self):
        pool, conn = _mock_pool()
        doc_hash = "sha256:" + "e" * 64
        conn.fetch.return_value = [
            {
                "chunk_id": "uuid-3",
                "chunk_index": 0,
                "source_type": "book_object",
                "source_path": "books/pkg-1/objects/obj-1",
                "content_preview": "",
                "content_hash": doc_hash,
                "metadata": {},
            },
        ]

        with patch("scrutator.db.repository.get_pool", return_value=pool):
            from scrutator.db.repository import get_chunks_by_package_id

            results = await get_chunks_by_package_id(
                "pkg-1",
                namespace_id=5,
                include_content=False,
                include_metadata=False,
                limit=100,
                offset=200,
            )
            assert len(results) == 1
            assert results[0].metadata == {}
            assert results[0].content_hash == doc_hash
            sql = conn.fetch.call_args[0][0]
            params = conn.fetch.call_args[0][1:]
            assert "'{}'::jsonb AS metadata" in sql
            assert "ORDER BY source_path, chunk_index" in sql
            assert "LIMIT $3" in sql
            assert "OFFSET $4" in sql
            assert params == ("pkg-1", 5, 100, 200)


# ── API tests ─────────────────────────────────────────────────────


class TestChunkLookupAPI:
    def test_get_chunks_endpoint(self):
        mock_results = [
            ChunkLookupResult(
                chunk_id="uuid-1",
                chunk_index=0,
                source_path="wiki/AI/ML.md",
                source_type="markdown",
                content_preview="Content preview",
            ),
        ]

        from scrutator.health import app

        with (
            patch("scrutator.health.get_chunks_by_source_path", new_callable=AsyncMock, return_value=mock_results),
            patch("scrutator.health.get_namespaces", new_callable=AsyncMock, return_value=[]),
            override_tenant_context(app),
        ):
            client = TestClient(app, raise_server_exceptions=False)
            resp = client.get("/v1/chunks", params={"source_path": "wiki/AI/ML.md"})
            assert resp.status_code == 200
            data = resp.json()
            assert len(data) == 1
            assert data[0]["chunk_id"] == "uuid-1"
            assert data[0]["chunk_index"] == 0

    def test_get_chunks_endpoint_empty(self):
        from scrutator.health import app

        with (
            patch("scrutator.health.get_chunks_by_source_path", new_callable=AsyncMock, return_value=[]),
            patch("scrutator.health.get_namespaces", new_callable=AsyncMock, return_value=[]),
            override_tenant_context(app),
        ):
            client = TestClient(app, raise_server_exceptions=False)
            resp = client.get("/v1/chunks", params={"source_path": "nonexistent.md"})
            assert resp.status_code == 200
            assert resp.json() == []

    def test_get_chunks_endpoint_include_content_false_and_content_hash(self):
        doc_hash = "sha256:" + "c" * 64
        mock_results = [
            ChunkLookupResult(
                chunk_id="uuid-1",
                chunk_index=0,
                source_path="wiki/AI/ML.md",
                source_type="markdown",
                content_preview="",
                content_hash=doc_hash,
            ),
        ]

        from scrutator.health import app

        with (
            patch(
                "scrutator.health.get_chunks_by_source_path",
                new_callable=AsyncMock,
                return_value=mock_results,
            ) as mock_lookup,
            patch("scrutator.health.get_namespaces", new_callable=AsyncMock, return_value=[]),
            override_tenant_context(app),
        ):
            client = TestClient(app, raise_server_exceptions=False)
            resp = client.get(
                "/v1/chunks",
                params={"source_path": "wiki/AI/ML.md", "include_content": "false"},
            )
            assert resp.status_code == 200
            data = resp.json()
            assert len(data) == 1
            assert data[0]["content_hash"] == doc_hash
            assert data[0]["content_preview"] == ""
            mock_lookup.assert_awaited_once_with(
                "wiki/AI/ML.md",
                1,
                include_content=False,
                include_metadata=True,
                limit=None,
                offset=0,
            )

    def test_get_chunks_endpoint_include_metadata_false_and_pagination(self):
        doc_hash = "sha256:" + "f" * 64
        mock_results = [
            ChunkLookupResult(
                chunk_id="uuid-2",
                chunk_index=1,
                source_path="wiki/AI/ML.md",
                source_type="markdown",
                content_preview="",
                content_hash=doc_hash,
                metadata={},
            ),
        ]

        from scrutator.health import app

        with (
            patch(
                "scrutator.health.get_chunks_by_source_path",
                new_callable=AsyncMock,
                return_value=mock_results,
            ) as mock_lookup,
            patch("scrutator.health.get_namespaces", new_callable=AsyncMock, return_value=[]),
            override_tenant_context(app),
        ):
            client = TestClient(app, raise_server_exceptions=False)
            resp = client.get(
                "/v1/chunks",
                params={
                    "source_path": "wiki/AI/ML.md",
                    "include_content": "false",
                    "include_metadata": "false",
                    "limit": "250",
                    "offset": "500",
                },
            )
            assert resp.status_code == 200
            data = resp.json()
            assert len(data) == 1
            assert data[0]["metadata"] == {}
            assert data[0]["content_hash"] == doc_hash
            mock_lookup.assert_awaited_once_with(
                "wiki/AI/ML.md",
                1,
                include_content=False,
                include_metadata=False,
                limit=250,
                offset=500,
            )
