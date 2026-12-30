"""Unit tests for batched Ollama embedding requests (no live Ollama required)."""
from __future__ import annotations

import pytest

from src import ingest


def test_embed_texts_splits_large_inputs_into_ordered_batches(monkeypatch):
    calls = []

    def fake_embed(model, input):
        calls.append(list(input))
        return {
            "embeddings": [[float(len(text)), 1.0] for text in input]
        }

    monkeypatch.setattr(ingest.client, "embed", fake_embed)
    result = ingest.embed_texts(["a", "bb", "ccc", "dddd", "ee"], batch_size=2)

    assert calls == [["a", "bb"], ["ccc", "dddd"], ["ee"]]
    assert len(result) == 5
    assert result[0] == [1.0, 1.0]
    assert result[-1] == [2.0, 1.0]


def test_embed_texts_empty_input_does_not_call_ollama(monkeypatch):
    def unexpected_call(**kwargs):
        raise AssertionError("Ollama should not be called for empty input")

    monkeypatch.setattr(ingest.client, "embed", unexpected_call)
    assert ingest.embed_texts([]) == []


def test_embed_texts_rejects_invalid_batch_size():
    with pytest.raises(ValueError):
        ingest.embed_texts(["text"], batch_size=0)
