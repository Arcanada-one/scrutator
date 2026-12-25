-- Migration 009: page range of a chunk, for the search filters page_min and page_max.
-- The expression and the condition must stay those of PAGE_RANGE_SQL in src/scrutator/db/repository.py.
-- Run outside a transaction (CONCURRENTLY). Way back: DROP INDEX CONCURRENTLY idx_chunks_meta_pages;
-- An interrupted build leaves an invalid index of this name: drop it first, IF NOT EXISTS would keep it.

CREATE INDEX CONCURRENTLY IF NOT EXISTS idx_chunks_meta_pages
    ON chunks USING gist ((int4range((metadata->>'page_start')::int,
        GREATEST((metadata->>'page_start')::int, (metadata->>'page_end')::int), '[]')))
    WHERE metadata->>'page_start' IS NOT NULL;
