"""Pure unit tests for evaluation metrics and the golden dataset schema."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from evals.metrics import hit_rate_at_k, mean_reciprocal_rank, mrr


def test_hit_rate_at_k_counts_only_top_k_ranks():
    ranks = [1, 5, 6, None]
    assert hit_rate_at_k(ranks, k=5) == pytest.approx(0.5)
    assert hit_rate_at_k(ranks, k=6) == pytest.approx(0.75)


def test_hit_rate_handles_empty_and_invalid_input():
    assert hit_rate_at_k([], k=5) == 0.0
    assert hit_rate_at_k([0, -1, None], k=5) == 0.0
    with pytest.raises(ValueError):
        hit_rate_at_k([1], k=0)


def test_mean_reciprocal_rank_rewards_earlier_results():
    ranks = [1, 2, 4, None]
    expected = (1.0 + 0.5 + 0.25 + 0.0) / 4
    assert mean_reciprocal_rank(ranks) == pytest.approx(expected)
    assert mrr(ranks) == pytest.approx(expected)


def test_mean_reciprocal_rank_empty_input_is_zero():
    assert mean_reciprocal_rank([]) == 0.0
    assert mean_reciprocal_rank([None, 0]) == 0.0


def test_golden_dataset_has_clean_required_schema():
    dataset_path = Path(__file__).parents[1] / "evals" / "golden_dataset.json"
    dataset = json.loads(dataset_path.read_text(encoding="utf-8"))
    assert isinstance(dataset, list) and dataset
    required = {"question", "expected_source", "expected_page", "reference_answer"}
    for example in dataset:
        assert required <= set(example)
        assert isinstance(example["question"], str) and example["question"]
        assert isinstance(example["expected_source"], str)
        assert isinstance(example["expected_page"], int)
        assert isinstance(example["reference_answer"], str)
