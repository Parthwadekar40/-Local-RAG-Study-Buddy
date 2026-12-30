"""Pure-Python retrieval evaluation metrics.

The helpers accept one-based ranks for each query. ``None``, zero, or a
negative rank means that the expected result was not retrieved.
"""
from __future__ import annotations

from collections.abc import Iterable


def hit_rate_at_k(ranks: Iterable[int | None], k: int = 5) -> float:
    """Return the fraction of queries with a relevant result in the top ``k``.

    This is Hit Rate@K and is also used as the single-relevant-document
    Recall@K measure in the benchmark. Empty input returns ``0.0``.
    """
    if not isinstance(k, int) or isinstance(k, bool) or k < 1:
        raise ValueError("k must be a positive integer")
    values = list(ranks)
    if not values:
        return 0.0
    hits = sum(
        1 for rank in values if rank is not None and 0 < rank <= k
    )
    return hits / len(values)


def mean_reciprocal_rank(ranks: Iterable[int | None]) -> float:
    """Return MRR: the mean of ``1 / rank`` with zero for missing results."""
    values = list(ranks)
    if not values:
        return 0.0
    reciprocal_sum = sum(
        1.0 / rank for rank in values if rank is not None and rank > 0
    )
    return reciprocal_sum / len(values)


def recall_at_k(ranks: Iterable[int | None], k: int = 5) -> float:
    """Alias for Hit Rate@K used as single-document Recall@K."""
    return hit_rate_at_k(ranks, k=k)


def mrr(ranks: Iterable[int | None]) -> float:
    """Alias for :func:`mean_reciprocal_rank`."""
    return mean_reciprocal_rank(ranks)
