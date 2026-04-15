-- Create function for vector similarity search in cuad_clauses

CREATE OR REPLACE FUNCTION match_clauses(
    query_embedding vector(1536),
    match_threshold float DEFAULT 0.0,
    match_count int DEFAULT 3
)
RETURNS TABLE (
    clause_text text,
    clause_type text,
    question text,
    similarity float
)
LANGUAGE plpgsql
AS $$
BEGIN
    RETURN QUERY
    SELECT
        c.clause_text,
        c.clause_type,
        c.question,
        1 - (c.embedding <=> query_embedding) as similarity
    FROM cuad_clauses c
    WHERE 1 - (c.embedding <=> query_embedding) >= match_threshold
    ORDER BY c.embedding <=> query_embedding
    LIMIT match_count;
END;
$$;
