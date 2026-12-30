"""Unit tests for ingestion helpers (no live DB or Ollama required)."""
from __future__ import annotations

import math

import pytest

from src.ingest import chunk_text


def test_empty_string_returns_no_chunks():
    assert chunk_text("") == []
    assert chunk_text("   \n\t  ") == []


def test_short_text_single_chunk():
    text = "Hello world, this is a short note."
    chunks = chunk_text(text, chunk_size=1000, overlap=50)
    assert chunks == [text]


def test_chunk_size_zero_raises():
    with pytest.raises(ValueError):
        chunk_text("abc", chunk_size=0)


def test_invalid_overlap_raises():
    with pytest.raises(ValueError):
        chunk_text("abc", chunk_size=10, overlap=10)  # overlap == chunk_size
    with pytest.raises(ValueError):
        chunk_text("abc", chunk_size=10, overlap=-1)


def test_long_text_chunk_count_and_coverage():
    chunk_size, overlap = 100, 20
    text = "word " * 1000  # ~6000 chars of repeated whole words
    chunks = chunk_text(text, chunk_size=chunk_size, overlap=overlap)

    assert len(chunks) > 1
    # Every original word appears in at least one chunk.
    assert set(text.split()) <= {w for c in chunks for w in c.split()}
    # The joined chunks still contain every original word (overlaps allowed).
    assert "".join(chunks).count("word") >= text.count("word")


def test_overlap_is_shared_between_chunks():
    chunk_size, overlap = 10, 2
    text = "A" * 30  # no whitespace -> .strip() is a no-op, exact overlaps
    chunks = chunk_text(text, chunk_size=chunk_size, overlap=overlap)

    expected = math.ceil((len(text) - chunk_size) / (chunk_size - overlap)) + 1
    assert len(chunks) == expected
    for a, b in zip(chunks, chunks[1:]):
        assert a[-overlap:] == b[:overlap]


def test_exact_multiple_of_chunk_size_no_overlap():
    text = "B" * 40
    chunks = chunk_text(text, chunk_size=10, overlap=0)
    assert len(chunks) == 4
    assert all(len(c) == 10 for c in chunks)
    assert "".join(chunks) == text


def test_whitespace_only_window_is_skipped():
    # Page with only whitespace between two real blocks.
    text = "alpha " + (" " * 200) + "beta"
    chunks = chunk_text(text, chunk_size=10, overlap=0)
    assert chunks == ["alpha", "beta"]
