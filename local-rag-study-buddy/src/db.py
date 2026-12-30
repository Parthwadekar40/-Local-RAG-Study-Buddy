"""PostgreSQL + pgvector data-access layer.

The module owns connection management, idempotent schema migrations, document
storage, hybrid-search support, query logging, and aggregate metrics. No
connection is opened at import time, so importing it in unit tests is safe.
"""
from __future__ import annotations

import json
from contextlib import contextmanager
from typing import Iterator

import psycopg
from psycopg.rows import dict_row
from pgvector.psycopg import register_vector

from .config import DB_URL, EMBED_DIM

SEARCH_MODES = ("vector", "keyword", "hybrid")

# Statements are executed in order by init_db(). The ALTER and UPDATE statements
# are intentional: they migrate databases created by the original project
# without dropping existing document chunks.
SCHEMA_STATEMENTS: tuple[str, ...] = (
    "CREATE EXTENSION IF NOT EXISTS vector;",
    f"""
    CREATE TABLE IF NOT EXISTS doc_chunks (
        id           BIGSERIAL PRIMARY KEY,
        doc_id       TEXT NOT NULL,
        filename     TEXT NOT NULL,
        page         INTEGER NOT NULL,
        chunk_index  INTEGER NOT NULL,
        content      TEXT NOT NULL,
        embedding    vector({EMBED_DIM}),
        search_vector tsvector
    );
    """,
    """
    ALTER TABLE doc_chunks
    ADD COLUMN IF NOT EXISTS search_vector tsvector;
    """,
    """
    UPDATE doc_chunks
    SET search_vector = to_tsvector('english', content)
    WHERE search_vector IS NULL;
    """,
    """
    CREATE INDEX IF NOT EXISTS doc_chunks_embedding_idx
    ON doc_chunks
    USING hnsw (embedding vector_cosine_ops);
    """,
    """
    CREATE INDEX IF NOT EXISTS doc_chunks_search_vector_idx
    ON doc_chunks
    USING GIN (search_vector);
    """,
    """
    CREATE TABLE IF NOT EXISTS query_logs (
        id                   BIGSERIAL PRIMARY KEY,
        question             TEXT NOT NULL,
        search_mode          TEXT NOT NULL,
        retrieval_latency_ms DOUBLE PRECISION NOT NULL,
        generation_latency_ms DOUBLE PRECISION NOT NULL,
        sources              JSONB NOT NULL DEFAULT '[]'::jsonb,
        citation_verified    BOOLEAN NOT NULL DEFAULT FALSE,
        created_at           TIMESTAMPTZ NOT NULL DEFAULT NOW()
    );
    """,
    """
    CREATE INDEX IF NOT EXISTS query_logs_created_at_idx
    ON query_logs (created_at);
    """,
)


def vector_literal(embedding: list[float]) -> str:
    """Convert an embedding to pgvector's text input representation.

    Psycopg adapts a plain Python list as a PostgreSQL numeric array. Sending
    this text representation with an explicit SQL cast ensures inserts and
    cosine-search parameters are treated as pgvector ``vector`` values.
    """
    return "[" + ",".join(str(float(value)) for value in embedding) + "]"


def _connect() -> psycopg.Connection:
    """Open a PostgreSQL connection with a helpful connection error."""
    try:
        return psycopg.connect(DB_URL, row_factory=dict_row, connect_timeout=5)
    except psycopg.OperationalError as exc:
        raise RuntimeError(
            "Could not connect to PostgreSQL. Is Docker Desktop running and is "
            "the 'postgres' container up? Start it with: docker compose up -d"
        ) from exc


@contextmanager
def get_conn() -> Iterator[psycopg.Connection]:
    """Yield a connection with the ``vector`` type registered.

    Call :func:`init_db` first. On a fresh database the ``vector`` type does
    not exist until the extension is created, so this function must not be
    used to perform that initial extension creation.
    """
    conn = _connect()
    try:
        register_vector(conn)
        yield conn
    finally:
        conn.close()


def init_db() -> None:
    """Create or migrate all schema objects without dropping existing data.

    The first statement creates the extension before any pgvector type
    registration. The ALTER/UPDATE statements add and backfill full-text
    search data for databases created by earlier versions of the project.
    """
    conn = _connect()
    try:
        for stmt in SCHEMA_STATEMENTS:
            conn.execute(stmt)
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def ping() -> None:
    """Check PostgreSQL connectivity without requiring schema initialization."""
    conn = _connect()
    try:
        conn.execute("SELECT 1;")
    finally:
        conn.close()


def clear_db() -> int:
    """Remove all document chunks and return the number removed.

    Query logs are intentionally retained so historical metrics remain useful.
    """
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT count(*) AS n FROM doc_chunks;")
            deleted = cur.fetchone()["n"]
            cur.execute("TRUNCATE TABLE doc_chunks;")
            conn.commit()
    return int(deleted)


def insert_chunks(rows: list[tuple]) -> None:
    """Bulk-insert chunk rows into ``doc_chunks``.

    Each row is a tuple of ``(doc_id, filename, page, chunk_index, content,
    embedding)``. The embedding is explicitly cast to ``vector`` and the
    content is also used to populate the ``search_vector`` tsvector column.
    """
    if not rows:
        return
    sql = """
        INSERT INTO doc_chunks
            (doc_id, filename, page, chunk_index, content, embedding, search_vector)
        VALUES (
            %s, %s, %s, %s, %s, CAST(%s AS vector),
            to_tsvector('english', %s)
        );
    """
    adapted_rows = [
        (*row[:-1], vector_literal(row[-1]), row[4])
        for row in rows
    ]
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.executemany(sql, adapted_rows)
        conn.commit()


def list_documents() -> list[dict]:
    """Return indexed filenames and their chunk counts."""
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT filename, COUNT(*) AS chunk_count
                FROM doc_chunks
                GROUP BY filename
                ORDER BY filename;
                """
            )
            return cur.fetchall()


def delete_document(filename: str) -> int:
    """Delete every chunk belonging to ``filename`` and return the count."""
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute("DELETE FROM doc_chunks WHERE filename = %s;", (filename,))
            deleted = cur.rowcount or 0
            conn.commit()
    return int(deleted)


def log_query(
    question: str,
    search_mode: str,
    retrieval_latency_ms: float,
    generation_latency_ms: float,
    sources: list[dict],
    citation_verified: bool,
) -> None:
    """Persist one retrieval/generation observation in ``query_logs``.

    ``sources`` is stored as JSONB and should contain filename/page metadata
    (additional chunk fields are allowed). Failures are left to the caller so
    they can be reported through the API or UI.
    """
    if search_mode not in SEARCH_MODES:
        raise ValueError(f"search_mode must be one of {SEARCH_MODES}")
    payload = json.dumps(sources, default=str)
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO query_logs (
                    question, search_mode, retrieval_latency_ms,
                    generation_latency_ms, sources, citation_verified
                )
                VALUES (%s, %s, %s, %s, CAST(%s AS jsonb), %s);
                """,
                (
                    question,
                    search_mode,
                    float(retrieval_latency_ms),
                    float(generation_latency_ms),
                    payload,
                    bool(citation_verified),
                ),
            )
            conn.commit()


def get_metrics() -> dict:
    """Return aggregate query metrics with safe zero-value defaults."""
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT
                    COUNT(*) AS total_queries,
                    COALESCE(AVG(retrieval_latency_ms), 0) AS avg_retrieval_latency_ms,
                    COALESCE(AVG(generation_latency_ms), 0) AS avg_generation_latency_ms,
                    COALESCE(
                        AVG(CASE WHEN citation_verified THEN 1.0 ELSE 0.0 END),
                        0
                    ) AS citation_pass_rate
                FROM query_logs;
                """
            )
            row = cur.fetchone() or {}
    return {
        "total_queries": int(row.get("total_queries", 0)),
        "avg_retrieval_latency_ms": float(row.get("avg_retrieval_latency_ms") or 0),
        "avg_generation_latency_ms": float(
            row.get("avg_generation_latency_ms") or 0
        ),
        "citation_pass_rate": float(row.get("citation_pass_rate") or 0),
    }
