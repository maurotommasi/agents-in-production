"""Semantic search service: FastAPI application.

Run locally:
    pip install -r requirements.txt
    uvicorn app.main:app --host 0.0.0.0 --port 8080

Then index documents and search:
    python client_demo.py

Production shape: the app is stateless. All state lives in the
store (PostgreSQL + pgvector), so you can run many replicas behind
a load balancer and scale ingestion and search independently.
"""
import re
import time
import uuid

from fastapi import FastAPI, HTTPException

from .config import settings
from .embeddings import build_embedder
from .models import BulkIn, DocumentIn, IngestResult, SearchHit, SearchIn, SearchOut
from .store import Chunk, build_store
from .text import chunk_text

app = FastAPI(title="Semantic Search Service", version="1.0.0")
embedder = build_embedder(settings)
store = build_store(settings)


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "embedder": embedder.model_name,
            "store": settings.store_backend, "chunks": store.count()}


def _index_document(doc: DocumentIn) -> IngestResult:
    if len(doc.text) > settings.max_document_chars:
        raise HTTPException(413, f"document too large: {len(doc.text)} chars")
    # Re-indexing replaces the old chunks of this document.
    store.delete_document(doc.id)
    pieces = chunk_text(doc.text, settings.chunk_chars, settings.chunk_overlap)
    chunks = [
        Chunk(
            chunk_id=f"{doc.id}#{i}",
            document_id=doc.id,
            title=doc.title,
            text=piece,
            metadata=dict(doc.metadata),
        )
        for i, piece in enumerate(pieces)
    ]
    vectors = embedder.embed([c.text for c in chunks])
    store.upsert(chunks, vectors)
    return IngestResult(document_id=doc.id, chunks_indexed=len(chunks))


@app.post("/documents", response_model=IngestResult)
def add_document(doc: DocumentIn) -> IngestResult:
    return _index_document(doc)


@app.post("/documents/bulk", response_model=list[IngestResult])
def add_documents(payload: BulkIn) -> list[IngestResult]:
    return [_index_document(doc) for doc in payload.documents]


@app.delete("/documents/{document_id}")
def remove_document(document_id: str) -> dict:
    removed = store.delete_document(document_id)
    return {"document_id": document_id, "chunks_removed": removed}


TOKEN_RE = re.compile(r"[a-z0-9]+")
# Hybrid re-rank weight: the largest score a chunk can gain from exact
# word matches. Small on purpose, so exact strings can break a tie
# between two chunks of similar meaning but cannot outrank a chunk
# that clearly means the right thing.
HYBRID_BOOST = 0.10


def _hybrid_boost(query: str, chunk) -> float:
    """Fraction of the distinct query words that also appear in the
    chunk title or text, scaled by HYBRID_BOOST."""
    query_terms = set(TOKEN_RE.findall(query.lower()))
    if not query_terms:
        return 0.0
    chunk_terms = set(TOKEN_RE.findall((chunk.title + " " + chunk.text).lower()))
    matched = len(query_terms & chunk_terms)
    return HYBRID_BOOST * matched / len(query_terms)


@app.post("/search", response_model=SearchOut)
def search(payload: SearchIn) -> SearchOut:
    started = time.perf_counter()
    query_vector = embedder.embed([payload.query])[0]
    # Ask the store for a wider pool than top_k, then re-rank it with
    # the hybrid boost and keep the best top_k. Re-ranking only the
    # first top_k results could never promote a chunk ranked just
    # below the cut, which is exactly where exact matches hide.
    pool_size = min(max(payload.top_k * 4, payload.top_k), 50)
    pool = store.search(query_vector, pool_size, payload.filters)
    results = sorted(
        ((chunk, score + _hybrid_boost(payload.query, chunk)) for chunk, score in pool),
        key=lambda pair: pair[1],
        reverse=True,
    )[: payload.top_k]
    hits = [
        SearchHit(
            document_id=chunk.document_id,
            chunk_id=chunk.chunk_id,
            title=chunk.title,
            text=chunk.text,
            score=round(score, 4),
            metadata=chunk.metadata,
        )
        for chunk, score in results
    ]
    took_ms = (time.perf_counter() - started) * 1000.0
    return SearchOut(query=payload.query, hits=hits, took_ms=round(took_ms, 2))


@app.get("/stats")
def stats() -> dict:
    return {"chunks": store.count(), "embedder": embedder.model_name,
            "request_id": uuid.uuid4().hex[:8]}
