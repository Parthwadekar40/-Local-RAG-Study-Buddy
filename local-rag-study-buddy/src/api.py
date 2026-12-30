"""FastAPI backend for the local RAG study buddy.

The module creates the ASGI app without opening database or Ollama connections.
Schema initialization is performed lazily on the first data endpoint, allowing
``GET /health`` to report a degraded service instead of preventing startup.
"""
from __future__ import annotations

import tempfile
import threading
import time
from pathlib import Path
from typing import Literal

import ollama
from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel, Field

from . import db, ingest, rag
from .config import OLLAMA_BASE_URL, TOP_K


class AskRequest(BaseModel):
    """Validated request body for ``POST /ask``."""

    question: str = Field(..., min_length=1)
    search_mode: Literal["vector", "keyword", "hybrid"] = "vector"
    top_k: int = Field(default=TOP_K, ge=1, le=100)


app = FastAPI(
    title="Local RAG Study Buddy API",
    version="1.0.0",
    description="Local, zero-API-key document ingestion and RAG service",
)

_schema_lock = threading.Lock()
_schema_ready = False


def _ensure_schema() -> None:
    """Initialize/migrate the schema once per API process, retrying failures."""
    global _schema_ready
    if _schema_ready:
        return
    with _schema_lock:
        if not _schema_ready:
            db.init_db()
            _schema_ready = True


def _source_metadata(sources: list[dict]) -> list[dict]:
    """Keep query-log entries small while retaining source/page information."""
    metadata = []
    for source in sources:
        score = source.get("score")
        metadata.append(
            {
                "filename": source.get("filename"),
                "page": source.get("page"),
                "chunk_index": source.get("chunk_index"),
                "score": float(score) if score is not None else None,
            }
        )
    return metadata


def _public_sources(sources: list[dict]) -> list[dict]:
    """Convert database numeric values into JSON-friendly response values."""
    public = []
    for source in sources:
        item = dict(source)
        if item.get("score") is not None:
            item["score"] = float(item["score"])
        public.append(item)
    return public


def _service_error(action: str, exc: Exception) -> HTTPException:
    """Build a consistent service error without exposing a traceback."""
    return HTTPException(status_code=503, detail=f"{action}: {exc}")


@app.get("/health")
def health() -> dict:
    """Check PostgreSQL and Ollama independently and report both states."""
    postgres_error = None
    try:
        db.ping()
    except Exception as exc:  # noqa: BLE001
        postgres_error = str(exc)

    ollama_error = None
    try:
        ollama.Client(host=OLLAMA_BASE_URL).list()
    except Exception as exc:  # noqa: BLE001
        ollama_error = str(exc)

    healthy = postgres_error is None and ollama_error is None
    return {
        "status": "ok" if healthy else "degraded",
        "healthy": healthy,
        "postgresql": "ok" if postgres_error is None else "error",
        "ollama": "ok" if ollama_error is None else "error",
        "details": {
            "postgresql": postgres_error,
            "ollama": ollama_error,
        },
    }


@app.post("/ingest")
def ingest_documents(files: list[UploadFile] = File(...)) -> dict:
    """Ingest multiple PDF uploads and return per-file counts and latency."""
    if not files:
        raise HTTPException(status_code=400, detail="Upload at least one PDF.")

    started = time.perf_counter()
    try:
        _ensure_schema()
        with tempfile.TemporaryDirectory(prefix="rag_api_") as temp_dir:
            paths: list[tuple[str, Path]] = []
            for index, upload in enumerate(files):
                # Strip client-side directory components before writing a file.
                filename = (upload.filename or "").replace("\\", "/").split("/")[-1]
                if not filename or not filename.lower().endswith(".pdf"):
                    raise HTTPException(
                        status_code=400, detail="Every upload must be a PDF."
                    )
                destination_dir = Path(temp_dir) / str(index)
                destination_dir.mkdir()
                destination = destination_dir / filename
                destination.write_bytes(upload.file.read())
                paths.append((filename, destination))

            results = []
            for filename, path in paths:
                chunk_count = ingest.ingest_pdf(path)
                results.append({"filename": filename, "chunk_count": chunk_count})

        return {
            "files": results,
            "total_chunks": sum(item["chunk_count"] for item in results),
            "ingestion_latency_ms": round(
                (time.perf_counter() - started) * 1000, 2
            ),
        }
    except HTTPException:
        raise
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        raise _service_error("Ingestion failed", exc) from exc


@app.post("/ask")
def ask(request: AskRequest) -> dict:
    """Retrieve context, generate an answer, verify citations, and log metrics."""
    question = request.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question cannot be blank.")

    try:
        _ensure_schema()
        retrieval_started = time.perf_counter()
        sources = rag.retrieve(
            question, top_k=request.top_k, search_mode=request.search_mode
        )
        retrieval_latency_ms = (time.perf_counter() - retrieval_started) * 1000

        generation_started = time.perf_counter()
        answer = rag.generate_answer(question, sources) or ""
        generation_latency_ms = (time.perf_counter() - generation_started) * 1000

        citation_verified = rag.verify_citations(answer, sources)
        citations = rag.extract_citations(answer)
        db.log_query(
            question=question,
            search_mode=request.search_mode,
            retrieval_latency_ms=retrieval_latency_ms,
            generation_latency_ms=generation_latency_ms,
            sources=_source_metadata(sources),
            citation_verified=citation_verified,
        )
        return {
            "answer": answer,
            "citations": citations,
            "sources": _public_sources(sources),
            "search_mode": request.search_mode,
            "retrieval_latency_ms": round(retrieval_latency_ms, 2),
            "generation_latency_ms": round(generation_latency_ms, 2),
            "citation_verified": citation_verified,
        }
    except HTTPException:
        raise
    except Exception as exc:  # noqa: BLE001
        raise _service_error("Ask failed", exc) from exc


@app.get("/documents")
def list_documents() -> dict:
    """List indexed filenames and chunk counts."""
    try:
        _ensure_schema()
        return {"documents": db.list_documents()}
    except Exception as exc:  # noqa: BLE001
        raise _service_error("Could not list documents", exc) from exc


@app.delete("/documents/{filename}")
def delete_document(filename: str) -> dict:
    """Delete all chunks for one indexed filename."""
    try:
        _ensure_schema()
        deleted = db.delete_document(filename)
    except Exception as exc:  # noqa: BLE001
        raise _service_error("Could not delete document", exc) from exc
    if deleted == 0:
        raise HTTPException(status_code=404, detail="Document not found.")
    return {"filename": filename, "deleted_chunks": deleted}


@app.get("/metrics")
def metrics() -> dict:
    """Return aggregate latency and citation metrics from query logs."""
    try:
        _ensure_schema()
        return db.get_metrics()
    except Exception as exc:  # noqa: BLE001
        raise _service_error("Could not calculate metrics", exc) from exc
