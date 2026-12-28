#!/usr/bin/env python3
"""Export the exact matched-quality points used by paper Figure 6(b)."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from datetime import datetime
from pathlib import Path
from typing import Any

from benchmark_all import METHOD_LABELS, METHODS, METHOD_SPECS


ROOT = Path(__file__).resolve().parent
REPO_ROOT = ROOT.parents[1]
DEFAULT_INPUT = REPO_ROOT / "results/baselines/source/misa_baseline_matched.json"
DEFAULT_OUTPUT = REPO_ROOT / "results/baselines/fig6b_quality.json"

# Rounded values printed in Appendix H.2, used only as a cache-integrity check.
EXPECTED_TABLE9 = {
    "linear_direct_b2048": (1.00, 0.7113, 0.5643),
    "misa_h8": (8.06, 0.6561, 0.4980),
    "linear_refined_b4096": (9.76, 0.8982, 0.8292),
    "misa_dagger_h8_b4096": (16.83, 0.8527, 0.7557),
    "hisa_b128_m32": (9.37, 0.6932, 0.5479),
    "linear_refined_b8192": (18.53, 0.9739, 0.9535),
    "misa_dagger_h8_b8192": (25.59, 0.9595, 0.9269),
    "hisa_b128_m64": (18.10, 0.8466, 0.7510),
    "linear_refined_b16384": (36.06, 0.9958, 0.9921),
    "misa_dagger_h8_b16384": (43.12, 0.9941, 0.9888),
    "hisa_b128_m128": (35.54, 0.9512, 0.9146),
}


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Summarize the cached 28,548-row Figure 6(b) sweep."
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="validate the compact cache without writing an output file",
    )
    parser.add_argument("--expected-rows", type=int, default=28548)
    parser.add_argument("--strict", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    return parser


def _weighted_mean(
    rows: list[dict[str, Any]], value_key: str, count_key: str
) -> float:
    numerator = 0.0
    denominator = 0
    for row in rows:
        value = row.get(value_key)
        count = int(row.get(count_key, 0) or 0)
        if count <= 0 or value is None or not math.isfinite(float(value)):
            continue
        numerator += float(value) * count
        denominator += count
    return numerator / denominator if denominator else float("nan")


def _analysis_arm(method: str, spec: dict[str, Any]) -> str | None:
    family = spec["family"]
    if family == "exact":
        return None
    if family == "linear_direct":
        return "lin1"
    if family == "linear_refined":
        return f"lin2_k{spec['budget']}"
    if family == "misa":
        return f"misa{spec['heads']}"
    if family == "misa_dagger":
        return f"misa2_h{spec['heads']}_k{spec['budget']}"
    if family == "hisa":
        return f"hisa_k{spec['budget']}"
    raise ValueError(f"unsupported method family: {family}")


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)


def main() -> int:
    args = _parser().parse_args()
    raw_bytes = args.input.read_bytes()
    payload = json.loads(raw_bytes)
    rows = payload["per_file"]
    query_rows = sum(int(row.get("n_rows", 0) or 0) for row in rows)
    nonempty_files = sum(int(row.get("n_rows", 0) or 0) > 0 for row in rows)

    methods: dict[str, dict[str, Any]] = {}
    checks: list[str] = []
    for method in METHODS:
        spec = METHOD_SPECS[method]
        arm = _analysis_arm(method, spec)
        if arm is None:
            result = {
                "label": METHOD_LABELS[method],
                "analysis_arm": "production DSA reference",
                "normalized_scoring_compute": 64.0,
                "recall": 1.0,
                "iou": 1.0,
                "rows": query_rows,
                "mean_candidate_count": None,
                "saturated_rows_excluded": 0,
            }
        else:
            count_key = f"{arm}_n"
            mean_cost = _weighted_mean(rows, f"{arm}_cost", count_key)
            mean_nv = _weighted_mean(rows, f"{arm}_nv", count_key)
            result = {
                "label": METHOD_LABELS[method],
                "analysis_arm": arm,
                # This is the aggregation used by the existing Figure 6(b)
                # script and Table 9: mean(C_t) / mean(n_t).
                "normalized_scoring_compute": mean_cost / mean_nv,
                "recall": _weighted_mean(rows, f"{arm}_recall", count_key),
                "iou": _weighted_mean(rows, f"{arm}_iou", count_key),
                "rows": sum(int(row.get(count_key, 0) or 0) for row in rows),
                "mean_candidate_count": _weighted_mean(
                    rows, f"{arm}_ncand", count_key
                ),
                "saturated_rows_excluded": sum(
                    int(row.get(f"{arm}_sat_n", 0) or 0) for row in rows
                ),
            }
        methods[method] = result

        for metric in ("normalized_scoring_compute", "recall", "iou"):
            value = float(result[metric])
            if not math.isfinite(value):
                checks.append(f"{method} {metric} is not finite")
        if int(result["rows"]) <= 0:
            checks.append(f"{method} has no retained rows")

        expected = EXPECTED_TABLE9.get(method)
        if expected is not None:
            observed = (
                result["normalized_scoring_compute"],
                result["recall"],
                result["iou"],
            )
            tolerances = (0.015, 0.00015, 0.00015)
            for name, got, want, tolerance in zip(
                ("cost", "recall", "iou"), observed, expected, tolerances
            ):
                if not math.isfinite(float(got)) or \
                        abs(float(got) - want) > tolerance:
                    checks.append(
                        f"{method} {name}: observed {got:.6f}, expected {want:.6f}"
                    )

    if query_rows != args.expected_rows:
        checks.append(
            f"matched row count is {query_rows}, expected {args.expected_rows}"
        )

    output = args.output
    try:
        source_name = str(args.input.resolve().relative_to(REPO_ROOT))
    except ValueError:
        source_name = str(args.input)

    result_payload = {
        "status": "ok" if not checks else "mismatch",
        "created_at": datetime.now().astimezone().isoformat(),
        "source": source_name,
        "source_sha256": hashlib.sha256(raw_bytes).hexdigest(),
        "protocol": {
            "capture_files": len(rows),
            "nonempty_capture_files": nonempty_files,
            "query_layer_rows": query_rows,
            "row_selection": (
                "per file: linspace up to 32 rows first, then retain "
                "valid_entry_count >= 16385"
            ),
            "reference": "Top-2048 of captured production_scores",
            "stage1_numeric_path": "offline FP32 on dequantized captures",
            "partial_block_semantics": (
                "offline analysis truncates and re-averages each query's "
                "final visible MISA/HISA block"
            ),
            "compute_axis": (
                "dominant scoring arithmetic only; mean(C_t)/mean(n_t), "
                "single-head full scan = 1"
            ),
            "hisa_semantics": (
                "offline Figure 6(b): Top-m blocks, then union first/last; "
                "candidate count can exceed nominal B and is charged as realized"
            ),
            "known_sample_detail": (
                "all plotted arms use 28,548 rows except offline HISA B=16384, "
                "which excludes five rows whose boundary-expanded candidate "
                "set saturates the visible prefix"
            ),
        },
        "methods": methods,
        "integrity_mismatches": checks,
    }
    if not args.check_only:
        _atomic_json(output.resolve(), result_payload)

    if not args.quiet:
        print(
            f"matched cache: {len(rows)} files, {nonempty_files} nonempty, "
            f"{query_rows} query-layer rows"
        )
        print(
            f"{'method':46s} {'cost':>8s} {'recall':>9s} "
            f"{'IoU':>9s} {'rows':>8s}"
        )
        print("-" * 84)
        for method in METHODS:
            row = methods[method]
            print(
                f"{row['label'][:46]:46s} "
                f"{row['normalized_scoring_compute']:8.2f} "
                f"{row['recall']:9.4f} {row['iou']:9.4f} {row['rows']:8d}"
            )
        if args.check_only:
            print("validated without writing (--check-only)")
        else:
            print(f"saved: {output.resolve()}")
    if checks:
        print("integrity mismatches:")
        for check in checks:
            print(f"  - {check}")
    return 2 if args.strict and checks else 0


if __name__ == "__main__":
    raise SystemExit(main())
