import io
import json
import os
import re
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Dict, Iterator, List, Tuple

import google.generativeai as genai
import openai
import pdfplumber
from supabase import Client, create_client


@dataclass
class AnalyzePipelineResult:
    clause_map: Dict[str, List[Dict[str, Any]]]
    chunk_texts: List[str]
    chunk_embeddings: List[List[float]]


def cosine_similarity(a: List[float], b: List[float]) -> float:
    if len(a) != len(b) or not a:
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = sum(x * x for x in a) ** 0.5
    nb = sum(x * x for x in b) ** 0.5
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)


def check_env_vars() -> None:
    required = {
        "OPENAI_API_KEY": os.getenv("OPENAI_API_KEY"),
        "SUPABASE_URL": os.getenv("SUPABASE_URL"),
        "SUPABASE_KEY": os.getenv("SUPABASE_KEY"),
        "GOOGLE_API_KEY": os.getenv("GOOGLE_API_KEY"),
    }

    missing = [var for var, value in required.items() if not value]
    if missing:
        missing_display = ", ".join(missing)
        raise ValueError(f"Missing required environment variables: {missing_display}")


def extract_text_from_pdf_bytes(pdf_bytes: bytes) -> str:
    full_text: List[str] = []
    with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
        for page in pdf.pages:
            text = page.extract_text()
            if text:
                full_text.append(text)
    return "\n\n".join(full_text)


def chunk_text(text: str, chunk_size: int = 800, overlap: int = 150) -> List[str]:
    words = text.split()
    chunks: List[str] = []

    i = 0
    while i < len(words):
        chunk_words = words[i : i + chunk_size]
        chunks.append(" ".join(chunk_words))
        i += chunk_size - overlap

    return chunks


def generate_embedding(text: str, openai_client: openai.OpenAI) -> List[float]:
    response = openai_client.embeddings.create(
        model="text-embedding-3-large",
        input=text,
        dimensions=1536,
    )
    return response.data[0].embedding


def query_supabase_vector_search(
    embedding: List[float], supabase_client: Client, top_k: int = 3
) -> List[Dict[str, Any]]:
    try:
        response = supabase_client.rpc(
            "match_clauses",
            {
                "query_embedding": embedding,
                "match_threshold": 0.0,
                "match_count": top_k,
            },
        ).execute()

        results = []
        if response.data:
            for row in response.data:
                results.append(
                    {
                        "clause_text": row.get("clause_text", ""),
                        "clause_type": row.get("clause_type", ""),
                        "question": row.get("question", ""),
                        "similarity": row.get("similarity", 0.0),
                    }
                )

        return results
    except Exception:
        response = (
            supabase_client.table("cuad_clauses")
            .select("clause_text, clause_type, question")
            .limit(top_k)
            .execute()
        )

        results = []
        for row in response.data:
            results.append(
                {
                    "clause_text": row.get("clause_text", ""),
                    "clause_type": row.get("clause_type", ""),
                    "question": row.get("question", ""),
                    "similarity": 0.0,
                }
            )
        return results


def analyze_chunk_with_gemini(
    chunk_text_value: str, retrieved_clauses: List[Dict[str, Any]], gemini_client: Any
) -> List[Dict[str, Any]]:
    examples_text = "\n\n".join(
        [
            f"Example {i + 1} - Clause Type: {clause['clause_type']}\n"
            f"Question: {clause.get('question', 'N/A')}\n"
            f"Clause Text: {clause['clause_text']}"
            for i, clause in enumerate(retrieved_clauses)
        ]
    )

    prompt = f"""You are a legal contract reviewer.

Below is a portion of a contract.

Below that are real examples of clauses lawyers care about from other contracts.

Using those examples as references, identify which clause types appear in this contract text and extract the exact spans.

Return JSON in this format:

[
{{
"clause_type": "...",
"extracted_span": "...",
"confidence": "high/medium/low"
}}
]

Only extract spans that are clearly supported by the references.

---

CONTRACT TEXT:
{chunk_text_value}

---

REFERENCE EXAMPLES:
{examples_text}

---

Return only valid JSON, no additional text."""

    model = None
    model_names = ["gemini-2.5-flash", "gemini-2.0-flash-exp", "gemini-1.5-flash"]
    for model_name in model_names:
        try:
            model = gemini_client.GenerativeModel(model_name)
            break
        except Exception:
            continue

    if model is None:
        return []

    try:
        response = model.generate_content(prompt)
        response_text = response.text.strip()

        json_match = re.search(r"```(?:json)?\s*(\[.*?\])\s*```", response_text, re.DOTALL)
        if json_match:
            response_text = json_match.group(1)
        else:
            json_match = re.search(r"(\[.*?\])", response_text, re.DOTALL)
            if json_match:
                response_text = json_match.group(1)

        results = json.loads(response_text)
        if not isinstance(results, list):
            return [results] if results else []
        return results
    except Exception:
        return []


def deduplicate_spans(clauses: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    seen = set()
    unique_clauses: List[Dict[str, Any]] = []

    for clause in clauses:
        span = clause.get("extracted_span", "").strip().lower()
        clause_type = clause.get("clause_type", "").strip().lower()
        key = (clause_type, span)
        if key not in seen and span:
            seen.add(key)
            unique_clauses.append(clause)

    return unique_clauses


def merge_results(all_results: List[List[Dict[str, Any]]]) -> Dict[str, List[Dict[str, Any]]]:
    clause_map: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    all_clauses: List[Dict[str, Any]] = []

    for chunk_results in all_results:
        all_clauses.extend(chunk_results)

    unique_clauses = deduplicate_spans(all_clauses)
    for clause in unique_clauses:
        clause_type = clause.get("clause_type", "Unknown")
        clause_map[clause_type].append(clause)

    return dict(clause_map)


def analyze_pipeline_iter(pdf_bytes: bytes) -> Iterator[Dict[str, Any]]:
    """
    Yields progress events (dict with type \"progress\"), then returns AnalyzePipelineResult
    via StopIteration.value (use consume_analyze_pipeline or the streaming endpoint).
    """
    check_env_vars()

    yield {
        "type": "progress",
        "step": "extract",
        "label": "Extracting text from PDF",
    }
    full_text = extract_text_from_pdf_bytes(pdf_bytes)

    yield {"type": "progress", "step": "chunk", "label": "Chunking document"}
    chunks = chunk_text(full_text, chunk_size=800, overlap=150)
    n = len(chunks)

    openai_client = openai.OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
    genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))
    gemini_client = genai

    supabase_url = os.getenv("SUPABASE_URL")
    supabase_key = os.getenv("SUPABASE_KEY")
    supabase_client = create_client(supabase_url, supabase_key)

    chunk_texts: List[str] = []
    chunk_embeddings: List[List[float]] = []

    for i, chunk in enumerate(chunks):
        yield {
            "type": "progress",
            "step": "index",
            "label": "Indexing document",
            "current": i + 1,
            "total": n,
        }
        embedding = generate_embedding(chunk, openai_client)
        chunk_texts.append(chunk)
        chunk_embeddings.append(embedding)

    all_results: List[List[Dict[str, Any]]] = []
    for i, chunk in enumerate(chunks):
        yield {
            "type": "progress",
            "step": "analyze",
            "label": "Analyzing clauses",
            "current": i + 1,
            "total": n,
        }
        embedding = chunk_embeddings[i]
        retrieved_clauses = query_supabase_vector_search(embedding, supabase_client, top_k=3)
        chunk_results = analyze_chunk_with_gemini(chunk, retrieved_clauses, gemini_client)
        all_results.append(chunk_results)

    yield {"type": "progress", "step": "merge", "label": "Merging results"}

    result = AnalyzePipelineResult(
        clause_map=merge_results(all_results),
        chunk_texts=chunk_texts,
        chunk_embeddings=chunk_embeddings,
    )
    return result


def consume_analyze_pipeline(pdf_bytes: bytes) -> AnalyzePipelineResult:
    """Run analysis without streaming progress (discards yielded events)."""
    gen = analyze_pipeline_iter(pdf_bytes)
    try:
        while True:
            next(gen)
    except StopIteration as stop:
        if stop.value is None:
            raise RuntimeError("Analysis pipeline returned no result") from stop
        return stop.value  # type: ignore[return-value]


def analyze_contract_pdf_bytes(pdf_bytes: bytes) -> AnalyzePipelineResult:
    return consume_analyze_pipeline(pdf_bytes)


def answer_contract_question(
    question: str,
    chunk_texts: List[str],
    chunk_embeddings: List[List[float]],
    openai_client: openai.OpenAI,
    gemini_client: Any,
    top_k: int = 6,
) -> str:
    if not question.strip():
        return "Please enter a question."
    if not chunk_texts or not chunk_embeddings:
        return "No contract text is available to search. Upload and analyze a PDF first."

    q_emb = generate_embedding(question.strip(), openai_client)
    scored: List[Tuple[float, int]] = []
    for i, emb in enumerate(chunk_embeddings):
        scored.append((cosine_similarity(q_emb, emb), i))
    scored.sort(key=lambda x: x[0], reverse=True)
    top_indices = [idx for _, idx in scored[:top_k]]

    context_blocks = []
    for j, i in enumerate(top_indices):
        context_blocks.append(f"[Excerpt {j + 1}]\n{chunk_texts[i]}")
    context = "\n\n".join(context_blocks)

    prompt = f"""You are LexEye, a legal document assistant. Answer the user's question using ONLY the contract excerpts below.

Rules:
- Base your answer strictly on the excerpts. If the excerpts do not contain enough information, say so clearly.
- Do not invent clauses, parties, dates, or obligations that are not supported by the excerpts.
- Be concise and professional. Quote short phrases from the contract when helpful.
- If the question is not about this contract, say that you can only discuss the provided material.

CONTRACT EXCERPTS:
{context}

USER QUESTION:
{question.strip()}

Answer:"""

    model = None
    model_names = ["gemini-2.5-flash", "gemini-2.0-flash-exp", "gemini-1.5-flash"]
    for model_name in model_names:
        try:
            model = gemini_client.GenerativeModel(model_name)
            break
        except Exception:
            continue

    if model is None:
        return "Could not initialize the language model."

    try:
        response = model.generate_content(prompt)
        text = (response.text or "").strip()
        return text if text else "No response generated."
    except Exception as exc:
        return f"Could not generate an answer: {exc}"
