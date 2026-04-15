import time
import uuid
from typing import Any, Dict, List, Optional

DOCUMENT_TTL_SECONDS = 86400
MAX_DOCUMENTS = 100

# In-memory store (single process). For multi-worker deployments use Redis or a database.
_documents: Dict[str, Dict[str, Any]] = {}


def _prune_expired() -> None:
    now = time.time()
    expired = [
        doc_id
        for doc_id, data in _documents.items()
        if now - float(data.get("created_at", 0)) > DOCUMENT_TTL_SECONDS
    ]
    for doc_id in expired:
        del _documents[doc_id]


def _prune_count() -> None:
    while len(_documents) > MAX_DOCUMENTS:
        oldest_id = min(_documents.items(), key=lambda x: float(x[1].get("created_at", 0)))[0]
        del _documents[oldest_id]


def store_chunks(chunk_texts: List[str], chunk_embeddings: List[List[float]]) -> str:
    _prune_expired()
    doc_id = str(uuid.uuid4())
    _documents[doc_id] = {
        "chunk_texts": chunk_texts,
        "chunk_embeddings": chunk_embeddings,
        "created_at": time.time(),
    }
    _prune_count()
    return doc_id


def get_document(doc_id: str) -> Optional[Dict[str, Any]]:
    _prune_expired()
    return _documents.get(doc_id)
