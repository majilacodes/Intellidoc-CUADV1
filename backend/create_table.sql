-- Create table for CUAD v1 clause embeddings
-- Requires pgvector extension

-- Enable pgvector extension if not already enabled
CREATE EXTENSION IF NOT EXISTS vector;

-- Create the cuad_clauses table
CREATE TABLE IF NOT EXISTS cuad_clauses (
    id TEXT PRIMARY KEY,
    embedding vector(1536),  -- Using 1536 dimensions (reduced from 3072) to stay within Supabase's 2000 dimension limit
    clause_text TEXT NOT NULL,
    clause_type TEXT NOT NULL,
    source TEXT NOT NULL DEFAULT 'CUAD',
    question TEXT NOT NULL
);

-- Create index on embedding for vector similarity search
CREATE INDEX IF NOT EXISTS cuad_clauses_embedding_idx 
ON cuad_clauses 
USING hnsw (embedding vector_cosine_ops)
WITH (m = 16, ef_construction = 64);

-- Create index on clause_type for filtering
CREATE INDEX IF NOT EXISTS cuad_clauses_clause_type_idx 
ON cuad_clauses (clause_type);

-- Create index on source for filtering
CREATE INDEX IF NOT EXISTS cuad_clauses_source_idx 
ON cuad_clauses (source);
