"""PDF ingestion: text extraction, overlapping chunking, embedding, storage.

The chunking function (:func:`chunk_text`) is pure and dependency-free so it
can be unit-tested without a live database or running Ollama.
"""
from __future__ import annotations

import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import pymupdf as fitz  # PyMuPDF (modern import; still exposes the `fitz` API)
import ollama

from .config import (
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    EMBED_MODEL,
    OLLAMA_BASE_URL,
)
from . import db

# A single reusable Ollama client (respects OLLAMA_BASE_URL from config).
client = ollama.Client(host=OLLAMA_BASE_URL)


@dataclass(frozen=True)
class Chunk:
    """A single page-aware text chunk produced during ingestion."""

    doc_id: str
    filename: str
    page: int
    chunk_index: int
    content: str


def chunk_text(
    text: str,
    chunk_size: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP,
) -> list[str]:
    """Split ``text`` into overlapping character windows.

    The window slides by ``chunk_size - overlap`` characters so that
    ``overlap`` characters are shared between consecutive chunks, which keeps
    context coherent across boundaries. Whitespace-only windows are skipped.

    Parameters
    ----------
    text:
        Raw text to split.
    chunk_size:
        Maximum characters per chunk (must be > 0).
    overlap:
        Characters shared between adjacent chunks (``0 <= overlap < chunk_size``).

    Returns
    -------
    list[str]
        Non-empty chunk strings, in document order.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must satisfy 0 <= overlap < chunk_size")

    text = text.strip()
    if not text:
        return []

    chunks: list[str] = []
    start = 0
    step = chunk_size - overlap
    n = len(text)
    while start < n:
        window = text[start : start + chunk_size].strip()
        if window:
            chunks.append(window)
        if start + chunk_size >= n:
            break
        start += step
    return chunks


def extract_pdf_text(pdf_path: str | Path) -> list[tuple[int, str]]:
    """Return ``(page_number, text)`` pairs for every page of a PDF.

    Page numbers are 1-indexed to match how humans cite documents.
    """
    pdf_path = Path(pdf_path)
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    pages: list[tuple[int, str]] = []
    doc = fitz.open(pdf_path)
    try:
        for i, page in enumerate(doc):
            pages.append((i + 1, page.get_text("text")))
    finally:
        doc.close()
    return pages


DEFAULT_EMBED_BATCH_SIZE = 16


def _embed_batch(batch: list[str]) -> list[list[float]]:
    """Embed one bounded batch and return embeddings in input order."""
    try:
        try:
            resp = client.embed(model=EMBED_MODEL, input=batch)
            try:
                embeddings = resp["embeddings"]
            except (TypeError, KeyError):
                embeddings = resp.embeddings  # pydantic response object
        except TypeError:
            # Older Ollama clients only expose the single-prompt API.
            embeddings = [
                client.embeddings(model=EMBED_MODEL, prompt=text)["embedding"]
                for text in batch
            ]
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(
            f"Ollama embedding failed for a batch of {len(batch)} chunks. "
            "Restart Ollama and check that it is running and that "
            f"'{EMBED_MODEL}' is pulled. Original error: {exc}"
        ) from exc

    if not embeddings or len(embeddings) != len(batch):
        raise RuntimeError(
            "Ollama returned an unexpected number of embeddings. Is Ollama "
            f"running and is '{EMBED_MODEL}' pulled? "
            f"(ollama pull {EMBED_MODEL})"
        )
    return [list(embedding) for embedding in embeddings]


def embed_texts(
    texts: list[str], batch_size: int = DEFAULT_EMBED_BATCH_SIZE
) -> list[list[float]]:
    """Return embeddings for ``texts`` using bounded local Ollama requests.

    Large PDFs can produce thousands of chunks. Sending all of them in one
    request can crash Ollama's tokenizer runner, so requests are split into
    smaller batches while preserving the original text order.
    """
    if not texts:
        return []
    if (
        not isinstance(batch_size, int)
        or isinstance(batch_size, bool)
        or batch_size < 1
    ):
        raise ValueError("batch_size must be a positive integer")

    embeddings: list[list[float]] = []
    for start in range(0, len(texts), batch_size):
        batch = texts[start : start + batch_size]
        embeddings.extend(_embed_batch(batch))
    return embeddings


def build_chunks(pdf_path: str | Path) -> list[Chunk]:
    """Extract text from a PDF and split it into page-aware chunks."""
    pdf_path = Path(pdf_path)
    pages = extract_pdf_text(pdf_path)
    doc_id = uuid.uuid4().hex
    chunks: list[Chunk] = []
    for page_num, page_text in pages:
        for idx, window in enumerate(chunk_text(page_text)):
            chunks.append(
                Chunk(
                    doc_id=doc_id,
                    filename=pdf_path.name,
                    page=page_num,
                    chunk_index=idx,
                    content=window,
                )
            )
    return chunks


def ingest_pdf(pdf_path: str | Path) -> int:
    """Ingest a single PDF into PostgreSQL. Returns the number of stored chunks."""
    pdf_path = Path(pdf_path)
    chunks = build_chunks(pdf_path)
    if not chunks:
        raise ValueError(
            f"No extractable text found in '{pdf_path.name}'. Use a PDF with "
            "a selectable/searchable text layer, or OCR scanned pages first."
        )

    embeddings = embed_texts([c.content for c in chunks])
    rows = [
        (c.doc_id, c.filename, c.page, c.chunk_index, c.content, emb)
        for c, emb in zip(chunks, embeddings)
    ]
    db.insert_chunks(rows)
    return len(rows)


def ingest_pdfs(pdf_paths: Iterable[str | Path]) -> int:
    """Ingest multiple PDFs. Returns the total number of stored chunks."""
    total = 0
    for path in pdf_paths:
        total += ingest_pdf(path)
    return total
