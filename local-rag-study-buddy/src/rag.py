"""Retrieval-augmented generation over ingested PDF chunks.

Supports vector, keyword, and SQL-based hybrid (Reciprocal Rank Fusion)
retrieval, plus local Ollama generation with source-grounded citations.
"""
from __future__ import annotations

import re
from typing import Iterable

import ollama

from .config import CHAT_MODEL, OLLAMA_BASE_URL, TOP_K
from . import db
from .ingest import embed_texts

client = ollama.Client(host=OLLAMA_BASE_URL)
SEARCH_MODES = ("vector", "keyword", "hybrid")
CITATION_RE = re.compile(r"\[\s*([^\[\]\n]+?)\s*,\s*p\.\s*(\d+)\s*\]")


def _validate_top_k(top_k: int) -> None:
    """Validate the number of requested retrieval results."""
    if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k < 1:
        raise ValueError("top_k must be a positive integer")


def embed_query(text: str) -> list[float]:
    """Return the embedding vector for a single query string."""
    embeddings = embed_texts([text])
    return embeddings[0]


def search_similar(embedding: list[float], top_k: int = TOP_K) -> list[dict]:
    """Return the ``top_k`` most cosine-similar chunks to ``embedding``.

    This is the original vector-only search API. The explicit vector cast is
    important because psycopg otherwise adapts a Python list as an array.
    """
    _validate_top_k(top_k)
    query_vector = db.vector_literal(embedding)
    with db.get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT id, doc_id, filename, page, chunk_index, content,
                       1 - (embedding <=> CAST(%s AS vector)) AS score
                FROM doc_chunks
                ORDER BY embedding <=> CAST(%s AS vector), id
                LIMIT %s;
                """,
                (query_vector, query_vector, top_k),
            )
            return cur.fetchall()


def search_keyword(query: str, top_k: int = TOP_K) -> list[dict]:
    """Return chunks ranked by PostgreSQL full-text ``ts_rank``."""
    _validate_top_k(top_k)
    if not query.strip():
        return []
    with db.get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                WITH keyword_query AS (
                    SELECT plainto_tsquery('english', %s) AS ts_query
                )
                SELECT d.id, d.doc_id, d.filename, d.page, d.chunk_index,
                       d.content,
                       ts_rank(d.search_vector, k.ts_query) AS score
                FROM doc_chunks d
                CROSS JOIN keyword_query k
                WHERE d.search_vector @@ k.ts_query
                ORDER BY score DESC, d.id
                LIMIT %s;
                """,
                (query, top_k),
            )
            return cur.fetchall()


def search_hybrid(
    query: str, embedding: list[float], top_k: int = TOP_K
) -> list[dict]:
    """Combine vector and keyword rankings using RRF directly in SQL.

    Each input ranking uses row numbers starting at 1. A chunk missing from one
    ranking contributes zero for that ranking. The RRF constant is 60, a common
    default that makes the fusion insensitive to small rank changes.
    """
    _validate_top_k(top_k)
    if not query.strip():
        return []
    query_vector = db.vector_literal(embedding)
    candidate_limit = max(top_k * 4, top_k)
    with db.get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                WITH query_embedding AS (
                    SELECT CAST(%s AS vector) AS embedding
                ),
                vector_ranked AS (
                    SELECT d.id,
                           row_number() OVER (
                               ORDER BY d.embedding <=> q.embedding, d.id
                           ) AS rank_position
                    FROM doc_chunks d
                    CROSS JOIN query_embedding q
                    ORDER BY d.embedding <=> q.embedding, d.id
                    LIMIT %s
                ),
                keyword_query AS (
                    SELECT plainto_tsquery('english', %s) AS ts_query
                ),
                keyword_ranked AS (
                    SELECT d.id,
                           row_number() OVER (
                               ORDER BY ts_rank(d.search_vector, k.ts_query) DESC,
                                        d.id
                           ) AS rank_position
                    FROM doc_chunks d
                    CROSS JOIN keyword_query k
                    WHERE d.search_vector @@ k.ts_query
                    ORDER BY ts_rank(d.search_vector, k.ts_query) DESC, d.id
                    LIMIT %s
                ),
                rrf_scores AS (
                    SELECT COALESCE(v.id, k.id) AS id,
                           COALESCE(
                               1.0 / (60.0 + v.rank_position), 0.0
                           ) + COALESCE(
                               1.0 / (60.0 + k.rank_position), 0.0
                           ) AS score
                    FROM vector_ranked v
                    FULL OUTER JOIN keyword_ranked k ON k.id = v.id
                )
                SELECT d.id, d.doc_id, d.filename, d.page, d.chunk_index,
                       d.content, r.score
                FROM rrf_scores r
                JOIN doc_chunks d ON d.id = r.id
                ORDER BY r.score DESC, d.id
                LIMIT %s;
                """,
                (query_vector, candidate_limit, query, candidate_limit, top_k),
            )
            return cur.fetchall()


def retrieve(
    query: str, top_k: int = TOP_K, search_mode: str = "vector"
) -> list[dict]:
    """Retrieve chunks using ``vector``, ``keyword``, or ``hybrid`` mode.

    ``top_k`` remains the second positional argument for compatibility with the
    original project. Keyword mode does not require an embedding; vector and
    hybrid modes embed the query through local Ollama.
    """
    _validate_top_k(top_k)
    mode = search_mode.lower() if isinstance(search_mode, str) else search_mode
    if mode not in SEARCH_MODES:
        raise ValueError(f"search_mode must be one of {SEARCH_MODES}")
    if not query.strip():
        return []
    if mode == "keyword":
        return search_keyword(query, top_k=top_k)

    embedding = embed_query(query)
    if mode == "vector":
        return search_similar(embedding, top_k=top_k)
    return search_hybrid(query, embedding, top_k=top_k)


def extract_citations(answer: str) -> list[str]:
    """Return citation strings matching ``[filename, p.X]`` in ``answer``."""
    return [match.group(0) for match in CITATION_RE.finditer(answer or "")]


def verify_citations(
    answer: str, sources: Iterable[dict] | None = None
) -> bool:
    """Check citation syntax and, when supplied, retrieved-source membership.

    With no ``sources`` argument this is a pure regex check. When sources are
    supplied, at least one citation must match a retrieved filename and page.
    """
    matches = list(CITATION_RE.finditer(answer or ""))
    if not matches:
        return False
    if sources is None:
        return True

    source_set: set[tuple[str, int]] = set()
    for source in sources:
        try:
            source_set.add(
                (str(source["filename"]).strip(), int(source["page"]))
            )
        except (KeyError, TypeError, ValueError):
            continue
    if not source_set:
        return False

    for match in matches:
        citation = (match.group(1).strip(), int(match.group(2)))
        if citation in source_set:
            return True
    return False


# A descriptive alias for callers that prefer a noun-shaped predicate.
def citation_verified(answer: str, sources: Iterable[dict] | None = None) -> bool:
    """Alias for :func:`verify_citations`."""
    return verify_citations(answer, sources)


_SYSTEM_PROMPT = """You are a meticulous study assistant. Answer the user's \
question using ONLY the context excerpts below. If the answer is not present \
in the context, say clearly that you could not find it in the provided \
documents instead of guessing.

For every factual claim, cite the source inline using the format \
[filename, p.X] where X is the page number. After your answer, list the \
sources you cited.

--- CONTEXT ---
{context}
--- END CONTEXT ---
"""


def _format_context(sources: Iterable[dict]) -> str:
    lines: list[str] = []
    for i, s in enumerate(sources, start=1):
        lines.append(
            f"[{i}] {s['filename']} (page {s['page']}):\n{s['content']}\n"
        )
    return "\n".join(lines) if lines else "(no context retrieved)"


def build_messages(history: list[dict], query: str, sources: list[dict]) -> list[dict]:
    """Assemble chat messages sent to the LLM, with grounding + history."""
    system = _SYSTEM_PROMPT.format(context=_format_context(sources))
    messages: list[dict] = [{"role": "system", "content": system}]
    for turn in history:
        messages.append({"role": turn["role"], "content": turn["content"]})
    messages.append({"role": "user", "content": query})
    return messages


def _stream_tokens(query: str, sources: list[dict], history: list[dict]):
    """Yield answer tokens streamed from the local LLM."""
    messages = build_messages(history, query, sources)
    try:
        stream = client.chat(model=CHAT_MODEL, messages=messages, stream=True)
        for chunk in stream:
            if isinstance(chunk, dict):
                delta = chunk.get("message", {}).get("content", "")
            else:
                delta = chunk.message.content
            if delta:
                yield delta
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(
            "Ollama chat failed. Is Ollama running and is the "
            f"'{CHAT_MODEL}' model pulled? (ollama pull {CHAT_MODEL})"
        ) from exc


def stream_answer(
    query: str, sources: list[dict], history: list[dict] | None = None
):
    """Public streaming helper (generator of text tokens)."""
    yield from _stream_tokens(query, sources, history or [])


def generate_answer(
    query: str, sources: list[dict], history: list[dict] | None = None
) -> str:
    """Return a full (non-streamed) answer from the local LLM."""
    messages = build_messages(history or [], query, sources)
    try:
        resp = client.chat(model=CHAT_MODEL, messages=messages, stream=False)
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(
            "Ollama chat failed. Is Ollama running and is the "
            f"'{CHAT_MODEL}' model pulled? (ollama pull {CHAT_MODEL})"
        ) from exc
    if isinstance(resp, dict):
        return resp["message"]["content"]
    return resp.message.content
