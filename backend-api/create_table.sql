-- Create table for CUAD v1 clause embeddings
-- Requires pgvector extension

CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS cuad_clauses (
    id TEXT PRIMARY KEY,
    embedding vector(1536),
    clause_text TEXT NOT NULL,
    clause_type TEXT NOT NULL,
    source TEXT NOT NULL DEFAULT 'CUAD',
    question TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS cuad_clauses_embedding_idx
ON cuad_clauses
USING hnsw (embedding vector_cosine_ops)
WITH (m = 16, ef_construction = 64);

CREATE INDEX IF NOT EXISTS cuad_clauses_clause_type_idx
ON cuad_clauses (clause_type);

CREATE INDEX IF NOT EXISTS cuad_clauses_source_idx
ON cuad_clauses (source);
