"""Benchmark vector and hybrid retrieval against a golden dataset.

Run from the project root with::

    python evals/run_eval.py

The module is import-safe: database and Ollama calls happen only when main()
or evaluate_mode() is explicitly called.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

# When Python runs this file by path, the project root is not always on
# sys.path. Add it so both `python evals/run_eval.py` and imports work.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from evals.metrics import (  # noqa: E402
    hit_rate_at_k,
    mean_reciprocal_rank,
    mrr,
    recall_at_k,
)
from src import rag  # noqa: E402

DEFAULT_DATASET = Path(__file__).with_name("golden_dataset.json")
EVAL_K = 5
REQUIRED_FIELDS = {
    "question",
    "expected_source",
    "expected_page",
    "reference_answer",
}


def load_golden_dataset(path: str | Path = DEFAULT_DATASET) -> list[dict[str, Any]]:
    """Load and validate the golden dataset without contacting any service."""
    dataset_path = Path(path)
    with dataset_path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    # Accept a bare list (the supplied format) or an {"examples": [...]} wrapper.
    if isinstance(data, dict):
        data = data.get("examples", [])
    if not isinstance(data, list):
        raise ValueError("Golden dataset must be a list of question objects.")
    for index, example in enumerate(data, start=1):
        if not isinstance(example, dict):
            raise ValueError(f"Golden dataset item {index} must be an object.")
        missing = REQUIRED_FIELDS - set(example)
        if missing:
            raise ValueError(
                f"Golden dataset item {index} is missing: {sorted(missing)}"
            )
    return data


def _basename(value: str) -> str:
    """Normalize Windows/POSIX paths for source filename comparisons."""
    return value.replace("\\", "/").split("/")[-1].casefold()


def expected_rank(
    results: list[dict], expected_source: str, expected_page: int | None
) -> int | None:
    """Return the 1-based rank of the expected source/page, or ``None``."""
    expected_name = _basename(expected_source)
    for rank, source in enumerate(results, start=1):
        source_name = _basename(str(source.get("filename", "")))
        if source_name != expected_name:
            continue
        if expected_page is not None:
            try:
                if int(source.get("page", -1)) != int(expected_page):
                    continue
            except (TypeError, ValueError):
                continue
        return rank
    return None


def evaluate_mode(
    mode: str, examples: list[dict[str, Any]], top_k: int = EVAL_K
) -> dict[str, Any]:
    """Evaluate one search mode and return ranks, metrics, and latencies."""
    if not examples:
        raise ValueError("At least one golden dataset example is required.")
    ranks: list[int | None] = []
    latencies_ms: list[float] = []
    for example in examples:
        started = time.perf_counter()
        results = rag.retrieve(
            example["question"], top_k=top_k, search_mode=mode
        )
        latencies_ms.append((time.perf_counter() - started) * 1000)
        ranks.append(
            expected_rank(
                results,
                example["expected_source"],
                example.get("expected_page"),
            )
        )

    return {
        "mode": mode,
        "hit_rate_at_5": hit_rate_at_k(ranks, k=EVAL_K),
        "mrr": mean_reciprocal_rank(ranks),
        "avg_retrieval_latency_ms": (
            sum(latencies_ms) / len(latencies_ms) if latencies_ms else 0.0
        ),
        "ranks": ranks,
        "latencies_ms": latencies_ms,
    }


def markdown_table(results: list[dict[str, Any]]) -> str:
    """Format benchmark results as a clean Markdown comparison table."""
    lines = [
        "| Search mode | Hit Rate@5 (Recall@5) | MRR | Avg retrieval latency (ms) |",
        "|---|---:|---:|---:|",
    ]
    for result in results:
        label = "Vector-only" if result["mode"] == "vector" else "Hybrid (RRF)"
        lines.append(
            f"| {label} | {result['hit_rate_at_5']:.2%} | "
            f"{result['mrr']:.3f} | "
            f"{result['avg_retrieval_latency_ms']:.2f} |"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """Run vector vs hybrid evaluation and print a Markdown table."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        type=Path,
        default=DEFAULT_DATASET,
        help="Path to golden_dataset.json (default: bundled sample).",
    )
    args = parser.parse_args(argv)
    try:
        examples = load_golden_dataset(args.dataset)
        if not examples:
            raise ValueError("The golden dataset is empty.")
        results = [
            evaluate_mode(mode, examples) for mode in ("vector", "hybrid")
        ]
    except Exception as exc:  # noqa: BLE001
        print(f"Evaluation failed: {exc}", file=sys.stderr)
        return 1

    print(f"Evaluated {len(examples)} golden questions.")
    print(markdown_table(results))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
