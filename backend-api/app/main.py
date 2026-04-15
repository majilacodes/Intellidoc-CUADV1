import json
import os
from typing import Any, Dict, List, Optional

import google.generativeai as genai
import openai
from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from app.document_store import get_document, store_chunks
from app.pipeline import AnalyzePipelineResult, analyze_pipeline_iter, answer_contract_question

load_dotenv()

app = FastAPI(title="LexEye API")

frontend_origin = os.getenv("FRONTEND_ORIGIN", "http://localhost:3000")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[frontend_origin],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ChatRequest(BaseModel):
    document_id: str = Field(..., min_length=1)
    message: str = Field(..., min_length=1)


@app.get("/health")
def health() -> Dict[str, str]:
    return {"status": "ok"}


@app.post("/analyze")
async def analyze_contract(file: UploadFile = File(...)) -> StreamingResponse:
    if file.content_type != "application/pdf":
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    pdf_bytes = await file.read()
    if not pdf_bytes:
        raise HTTPException(status_code=400, detail="Uploaded PDF is empty.")

    def ndjson_stream():
        try:
            gen = analyze_pipeline_iter(pdf_bytes)
            result: Optional[AnalyzePipelineResult] = None
            while True:
                try:
                    event = next(gen)
                except StopIteration as stop:
                    result = stop.value
                    break
                yield json.dumps(event, default=str) + "\n"

            if result is None:
                yield json.dumps({"type": "error", "detail": "Analysis produced no result."}) + "\n"
                return

            document_id = store_chunks(result.chunk_texts, result.chunk_embeddings)
            total_spans = sum(len(clauses) for clauses in result.clause_map.values())
            done = {
                "type": "done",
                "document_id": document_id,
                "clause_map": result.clause_map,
                "total_clause_types": len(result.clause_map),
                "total_extracted_spans": total_spans,
            }
            yield json.dumps(done, default=str) + "\n"
        except ValueError as exc:
            yield json.dumps({"type": "error", "detail": str(exc)}) + "\n"
        except Exception as exc:
            yield json.dumps({"type": "error", "detail": f"Analysis failed: {exc}"}) + "\n"

    return StreamingResponse(ndjson_stream(), media_type="application/x-ndjson")


@app.post("/chat")
def chat_with_contract(body: ChatRequest) -> Dict[str, str]:
    doc = get_document(body.document_id)
    if doc is None:
        raise HTTPException(
            status_code=404,
            detail="Document session not found or expired. Analyze the contract again.",
        )

    chunk_texts: List[str] = doc["chunk_texts"]
    chunk_embeddings: List[List[float]] = doc["chunk_embeddings"]

    try:
        openai_client = openai.OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))
    gemini_client = genai

    if not os.getenv("OPENAI_API_KEY") or not os.getenv("GOOGLE_API_KEY"):
        raise HTTPException(status_code=500, detail="Missing API keys for QnA.")

    answer = answer_contract_question(
        body.message,
        chunk_texts,
        chunk_embeddings,
        openai_client,
        gemini_client,
        top_k=6,
    )
    return {"answer": answer}
