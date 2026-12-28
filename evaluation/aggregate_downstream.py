#!/usr/bin/env python3
"""Reproduce the paper's RULER and LongBench-v2 aggregate table.

The exact-CSA row is averaged per example over its repeated runs (two for
RULER and three for LongBench-v2).  Each Linear Indexer arm has one run.  The
RULER input combines the 12 standard-task records with ``ruler_vt`` evaluated
at a 128-token generation budget, matching the paper.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

import numpy as np


ARM_ORDER = ("exact", "B2048", "B1024", "B512")


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def mean(values: Iterable[float]) -> float:
    values = list(values)
    if not values:
        raise ValueError("cannot average an empty sequence")
    return math.fsum(values) / len(values)


def canonicalize_numbers(value: Any) -> Any:
    """Make serialized aggregates stable across Python/NumPy versions."""
    if isinstance(value, float):
        return round(value, 12)
    if isinstance(value, dict):
        return {key: canonicalize_numbers(item) for key, item in value.items()}
    if isinstance(value, list):
        return [canonicalize_numbers(item) for item in value]
    return value


def key_for(record: dict[str, Any]) -> tuple[Any, ...]:
    if record["benchmark"] == "ruler":
        return record["task"], int(record["length"]), record["id"]
    return record["task"], record["id"]


def collapse_repeats(
    records: list[dict[str, Any]], benchmark: str
) -> tuple[dict[str, dict[tuple[Any, ...], float]], dict[str, int]]:
    grouped = defaultdict(lambda: defaultdict(dict))
    repeats = defaultdict(set)
    for record in records:
        arm, repeat = record["arm"], int(record["repeat"])
        if record["benchmark"] != benchmark or arm not in ARM_ORDER:
            raise ValueError(f"{benchmark}: unexpected benchmark or arm {arm}")
        key = key_for(record)
        score = float(record["score"])
        if not 0 <= score <= 1 or not record["id"]:
            raise ValueError(f"{benchmark}: invalid score or example ID")
        if repeat in grouped[arm][key]:
            raise ValueError(f"{benchmark}: duplicate {arm} repeat {repeat} for {key}")
        grouped[arm][key][repeat] = score
        repeats[arm].add(repeat)
    for arm in ARM_ORDER:
        n = (2 if benchmark == "ruler" else 3) if arm == "exact" else 1
        expected = set(range(1, n + 1))
        if repeats[arm] != expected or any(set(row) != expected for row in grouped[arm].values()):
            raise ValueError(f"{benchmark}: incomplete or unexpected repeats for {arm}")
        if grouped[arm].keys() != grouped["exact"].keys():
            raise ValueError(f"{benchmark}: unmatched examples for {arm}")
    collapsed = {
        arm: {key: mean(scores.values()) for key, scores in values.items()}
        for arm, values in grouped.items()
    }
    return collapsed, {arm: len(values) for arm, values in repeats.items()}


def paired_ci(
    diffs: list[float], iterations: int, seed: int
) -> tuple[float, float]:
    """Percentile bootstrap CI without materializing the full sample matrix."""
    rng = np.random.default_rng(seed)
    values = np.asarray(diffs, dtype=np.float64)
    n = len(diffs)
    draws = np.empty(iterations, dtype=np.float64)
    # RULER contains thousands of paired examples.  Sampling in bounded chunks
    # keeps the 100k-replicate paper protocol fast without a multi-GB matrix.
    batch_size = max(1, min(1_024, iterations))
    for start in range(0, iterations, batch_size):
        stop = min(start + batch_size, iterations)
        indices = rng.integers(0, n, size=(stop - start, n))
        draws[start:stop] = values[indices].mean(axis=1)
    draws.sort()
    return (
        float(draws[int(0.025 * iterations)]),
        float(draws[int(0.975 * iterations)]),
    )


def summarize(
    records: list[dict[str, Any]], benchmark: str, iterations: int, seed: int
) -> dict[str, Any]:
    scores, repeats = collapse_repeats(records, benchmark)
    common = set(scores["exact"])
    if benchmark == "ruler":
        tasks = {key[0] for key in common}
        counts = Counter((task, length) for task, length, _ in common)
        if len(tasks) != 13 or "ruler_vt" not in tasks or len(common) != 2600 or any(
            counts[task, length] != 50 for task in tasks for length in (32768, 65536, 131072, 262144)
        ):
            raise ValueError("expected 13 RULER tasks × 4 lengths × 50 examples")
    elif len(common) != 407:
        raise ValueError("expected 407 LongBench-v2 examples")

    result: dict[str, Any] = {
        "n_common": len(common),
        "repeat_count": repeats,
        "mean": {
            arm: mean(scores[arm][key] for key in common) for arm in ARM_ORDER
        },
        "difference_from_exact": {},
    }
    for index, arm in enumerate(ARM_ORDER[1:]):
        diffs = [scores[arm][key] - scores["exact"][key] for key in sorted(common)]
        lo, hi = paired_ci(diffs, iterations, seed + index)
        result["difference_from_exact"][arm] = {
            "mean": mean(diffs),
            "ci95": [lo, hi],
        }

    if benchmark == "ruler":
        lengths = sorted({int(key[1]) for key in common})
        tasks = sorted({str(key[0]) for key in common})
        result["by_length"] = {
            str(length): {
                arm: mean(
                    scores[arm][key] for key in common if int(key[1]) == length
                )
                for arm in ARM_ORDER
            }
            for length in lengths
        }
        result["by_task_and_length"] = {
            task: {
                str(length): {
                    arm: mean(
                        scores[arm][key]
                        for key in common
                        if key[0] == task and int(key[1]) == length
                    )
                    for arm in ARM_ORDER
                }
                for length in lengths
            }
            for task in tasks
        }
    return result


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--ruler",
        type=Path,
        default=repo_root / "results/downstream/paired_scores/ruler_paired_scores.jsonl",
    )
    parser.add_argument(
        "--longbench",
        type=Path,
        default=repo_root / "results/downstream/paired_scores/longbench2_paired_scores.jsonl",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=repo_root / "results/downstream/downstream_summary.json",
    )
    parser.add_argument("--bootstrap", type=int, default=100_000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    output = {
        "protocol": {
            "exact_aggregation": "per-example mean across repeated exact runs",
            "ruler_vt_max_gen_toks": 128,
            "bootstrap_iterations": args.bootstrap,
            "bootstrap_seed": args.seed,
        },
        "ruler": summarize(load_jsonl(args.ruler), "ruler", args.bootstrap, args.seed),
        "longbench2": summarize(
            load_jsonl(args.longbench), "longbench2", args.bootstrap, args.seed
        ),
    }
    output = canonicalize_numbers(output)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(output, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
