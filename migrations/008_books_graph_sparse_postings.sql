-- Migration 008 (Track 2 S2.1-S2.4): indexed sparse_postings, book metadata indexes,
-- and additive JSONB properties on graph_edges / entity_edges.
-- Idempotent and safe to run online on existing PostgreSQL 18 deployments.

CREATE INDEX IF NOT EXISTS idx_chunks_meta_package_id
    ON chunks ((metadata->>'package_id')) WHERE metadata ? 'package_id';
CREATE INDEX IF NOT EXISTS idx_chunks_meta_book_id
    ON chunks ((metadata->>'book_id')) WHERE metadata ? 'book_id';
CREATE INDEX IF NOT EXISTS idx_chunks_meta_object_type
    ON chunks ((metadata->>'object_type')) WHERE metadata ? 'object_type';
CREATE INDEX IF NOT EXISTS idx_chunks_meta_object_id
    ON chunks ((metadata->>'package_id'), (metadata->>'object_id')) WHERE metadata ? 'object_id';
CREATE INDEX IF NOT EXISTS idx_chunks_meta_page_start
    ON chunks (((metadata->>'page_start')::int)) WHERE metadata ? 'page_start';

CREATE TABLE IF NOT EXISTS sparse_postings (
    namespace_id INT NOT NULL REFERENCES namespaces(id) ON DELETE CASCADE,
    token TEXT NOT NULL,
    chunk_id UUID NOT NULL REFERENCES chunks(id) ON DELETE CASCADE,
    weight REAL NOT NULL,
    PRIMARY KEY (namespace_id, token, chunk_id)
);

CREATE INDEX IF NOT EXISTS idx_sparse_postings_lookup
    ON sparse_postings(namespace_id, token, weight DESC);
CREATE INDEX IF NOT EXISTS idx_sparse_postings_chunk
    ON sparse_postings(chunk_id);

ALTER TABLE graph_edges ADD COLUMN IF NOT EXISTS properties JSONB DEFAULT '{}';
ALTER TABLE entity_edges ADD COLUMN IF NOT EXISTS properties JSONB DEFAULT '{}';
