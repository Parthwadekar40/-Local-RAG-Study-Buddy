"""Streamlit UI for the local RAG study buddy.

Run with:  streamlit run app.py
The UI calls the same local services as the FastAPI backend, so it continues
to work when started on its own.
"""
from __future__ import annotations

import tempfile
import time
from pathlib import Path

import streamlit as st

from src import db, ingest, rag
from src.config import CHAT_MODEL, EMBED_MODEL, TOP_K

st.set_page_config(page_title="Local RAG Study Buddy", page_icon="📚", layout="wide")


def ensure_db() -> None:
    """Initialize or migrate the database schema once per browser session."""
    if "db_initialised" not in st.session_state:
        db.init_db()
        st.session_state.db_initialised = True


def _render_metrics(metrics: dict | None, citation_verified: bool | None) -> None:
    """Render latency and citation information for one answer."""
    if not metrics:
        return
    st.caption(
        f"Retrieval: {metrics['retrieval_latency_ms']:.1f} ms · "
        f"Generation: {metrics['generation_latency_ms']:.1f} ms"
    )
    if citation_verified:
        st.success("✅ Citation verified")
    elif citation_verified is False:
        st.warning("⚠️ Citation not verified")


def _render_sidebar_metrics() -> None:
    """Show the most recent request metrics in the sidebar."""
    metrics = st.session_state.get("last_metrics")
    if not metrics:
        return
    st.sidebar.divider()
    st.sidebar.markdown("**Last request**")
    st.sidebar.metric(
        "Retrieval", f"{metrics['retrieval_latency_ms']:.1f} ms"
    )
    st.sidebar.metric(
        "Generation", f"{metrics['generation_latency_ms']:.1f} ms"
    )
    if metrics.get("citation_verified"):
        st.sidebar.success("✅ Citation verified")
    else:
        st.sidebar.warning("⚠️ Citation not verified")


def main() -> None:
    st.title("📚 Local RAG Study Buddy")
    st.caption(
        "100% local · FastAPI-ready backend · PostgreSQL + pgvector · "
        "Ollama · zero API keys"
    )

    with st.sidebar:
        st.header("Documents")
        uploaded = st.file_uploader(
            "Upload PDFs", type="pdf", accept_multiple_files=True
        )
        process = st.button("Process PDFs")
        clear = st.button("Clear Database", type="primary")

        if process and uploaded:
            _handle_process(uploaded)
        elif process and not uploaded:
            st.warning("Upload at least one PDF first.")

        if clear:
            _handle_clear()

        st.divider()
        search_mode = st.sidebar.radio(
            "Search mode",
            options=["vector", "hybrid"],
            format_func=lambda mode: "Vector" if mode == "vector" else "Hybrid (RRF)",
            help="Vector uses cosine similarity; Hybrid combines vector and keyword ranks with RRF.",
        )
        st.markdown("**Models**")
        st.code(f"chat:    {CHAT_MODEL}\nembed:   {EMBED_MODEL}\ntop_k:    {TOP_K}")

    if "messages" not in st.session_state:
        st.session_state.messages = []

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            _render_sources(msg.get("sources"))
            if msg["role"] == "assistant":
                _render_metrics(msg.get("metrics"), msg.get("citation_verified"))

    if prompt := st.chat_input("Ask a question about your documents…"):
        _handle_question(prompt, search_mode=search_mode)

    _render_sidebar_metrics()


def _handle_process(uploaded) -> None:
    started = time.perf_counter()
    try:
        ensure_db()
        tmp_dir = Path(tempfile.mkdtemp(prefix="rag_"))
        paths = []
        for uploaded_file in uploaded:
            # UploadedFile names are client-provided; keep only the basename.
            filename = uploaded_file.name.replace("\\", "/").split("/")[-1]
            dest = tmp_dir / filename
            dest.write_bytes(uploaded_file.getbuffer())
            paths.append(dest)
        with st.spinner(f"Ingesting {len(paths)} PDF(s)…"):
            total = ingest.ingest_pdfs(paths)
        latency_ms = (time.perf_counter() - started) * 1000
        st.sidebar.success(
            f"Stored {total} chunks from {len(paths)} PDF(s) in {latency_ms:.0f} ms."
        )
    except Exception as exc:  # noqa: BLE001
        st.sidebar.error(f"Ingestion failed: {exc}")


def _handle_clear() -> None:
    try:
        ensure_db()
        deleted = db.clear_db()
        st.session_state.messages = []
        st.session_state.pop("last_metrics", None)
        st.sidebar.success(f"Cleared {deleted} chunks from the database.")
    except Exception as exc:  # noqa: BLE001
        st.sidebar.error(f"Clear failed: {exc}")


def _handle_question(prompt: str, search_mode: str = "vector") -> None:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    try:
        ensure_db()
        retrieval_started = time.perf_counter()
        sources = rag.retrieve(
            prompt, top_k=TOP_K, search_mode=search_mode
        )
        retrieval_latency_ms = (time.perf_counter() - retrieval_started) * 1000
    except Exception as exc:  # noqa: BLE001
        st.error(f"Retrieval failed: {exc}")
        return

    try:
        generation_started = time.perf_counter()
        with st.chat_message("assistant"):
            answer_text = st.write_stream(
                rag.stream_answer(prompt, sources, history=_chat_history())
            ) or ""
        generation_latency_ms = (time.perf_counter() - generation_started) * 1000
        citation_verified = rag.verify_citations(answer_text, sources)
        metrics = {
            "retrieval_latency_ms": retrieval_latency_ms,
            "generation_latency_ms": generation_latency_ms,
            "citation_verified": citation_verified,
            "search_mode": search_mode,
        }
        _render_metrics(metrics, citation_verified)
        _render_sources(sources)
    except Exception as exc:  # noqa: BLE001
        st.error(f"Generation failed: {exc}")
        return

    try:
        db.log_query(
            question=prompt,
            search_mode=search_mode,
            retrieval_latency_ms=retrieval_latency_ms,
            generation_latency_ms=generation_latency_ms,
            sources=sources,
            citation_verified=citation_verified,
        )
    except Exception as exc:  # noqa: BLE001
        # A logging problem should not discard an otherwise valid answer.
        st.sidebar.warning(f"Query logging failed: {exc}")

    st.session_state.last_metrics = metrics
    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": answer_text,
            "sources": sources,
            "metrics": metrics,
            "citation_verified": citation_verified,
        }
    )


def _chat_history() -> list[dict]:
    """Previous turns (excluding the just-added user message) for context."""
    return [
        {"role": m["role"], "content": m["content"]}
        for m in st.session_state.messages[:-1]
    ]


def _render_sources(sources) -> None:
    if not sources:
        return
    with st.expander("Retrieved Sources"):
        for source in sources:
            score = source.get("score")
            try:
                score_txt = f"(score {float(score):.3f})" if score is not None else ""
            except (TypeError, ValueError):
                score_txt = ""
            st.markdown(f"**{source['filename']}** — page {source['page']} {score_txt}")
            snippet = source["content"]
            st.caption(snippet[:400] + ("…" if len(snippet) > 400 else ""))


if __name__ == "__main__":
    main()
