#!/usr/bin/env python3
"""Extract measurements and plot the paper's two-panel efficiency figure.

The script reads the single-layer Pareto JSON files and the three served
prefill comparison JSON files directly. It writes both a vector PDF and a
300-dpi PNG, together with the extracted values used by the plot.
"""

import argparse
import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt


CONTEXT_TOKENS = (65_536, 131_072, 262_144)
CONTEXT_LABELS = ("64K", "128K", "256K")
BUDGETS = (2048, 1024, 512)

PREFILL_RESULT_FILES = {
    2048: "e2e_compare_baseline_vs_final-b2048-shfold-local_20260917_152841.json",
    1024: "e2e_compare_baseline_vs_final-b1024-shfold-local_20260917_152841.json",
    512: "e2e_compare_baseline_vs_final-b512-shfold-local_20260917_152841.json",
}

KERNEL_RESULT_PATTERN = "pareto_B{budget}_tok{tokens}_n{entries}.json"

COLORS = {
    2048: "#2f5da8",
    1024: "#6497cf",
    512: "#a6cbe8",
}


def read_json(path):
    if not path.is_file():
        raise FileNotFoundError(f"missing result file: {path}")
    with path.open() as handle:
        return json.load(handle)


def extract_kernel_speedups(results_dir):
    """Read the production single-layer indexer measurements."""
    extracted = {}  # type: Dict[int, List[float]]
    for budget in BUDGETS:
        values = []
        for tokens in CONTEXT_TOKENS:
            entries = tokens // 4
            path = results_dir / KERNEL_RESULT_PATTERN.format(
                budget=budget, tokens=tokens, entries=entries
            )
            record = read_json(path)["prefill"]

            if record["budget"] != budget or record["rows"] != 8192:
                raise ValueError(f"unexpected kernel configuration in {path}")
            if record["entries"] != entries:
                raise ValueError(f"unexpected entry count in {path}")

            # B=512 dispatches directly after the linear scan, so the relevant
            # production path is the recorded stage-2-skip measurement.
            key = (
                "speedup_s2skip_vs_baseline"
                if budget == 512
                else "speedup_twostage_vs_baseline"
            )
            values.append(float(record[key]))
        extracted[budget] = values
    return extracted


def extract_prefill_measurements(prefill_files):
    """Read served TTFT and recompute exact-CSA/Linear speedups."""
    speedups = {}  # type: Dict[int, List[float]]
    ttft = {}  # type: Dict[int, Dict[str, List[float]]]
    reference_baseline = None  # type: Optional[List[float]]

    for budget in BUDGETS:
        path = prefill_files[budget]
        rows = read_json(path)["suites"]["prefill"]["rows"]
        by_length = {int(row["length"]): row for row in rows}

        if len(by_length) != len(rows):
            raise ValueError(f"duplicate lengths in {path}")
        exact_ms = []
        linear_ms = []
        values = []
        for tokens in CONTEXT_TOKENS:
            if tokens not in by_length:
                raise ValueError(f"length {tokens} is missing from {path}")
            row = by_length[tokens]
            baseline = row["baseline"]
            linear = row["twostage"]

            if baseline["n_ok"] != 3 or linear["n_ok"] != 3:
                raise ValueError(f"expected three successful trials in {path}")
            if baseline["n_fail"] or linear["n_fail"]:
                raise ValueError(f"failed timing trials recorded in {path}")

            exact = float(baseline["ttft_ms"])
            candidate = float(linear["ttft_ms"])
            if not all(math.isfinite(ms) and ms > 0 for ms in (exact, candidate)):
                raise ValueError(f"invalid TTFT in {path}")
            if not baseline.get("provenance") or baseline["provenance"] != linear.get("provenance"):
                raise ValueError(f"unmatched prompts in {path}")
            if baseline.get("body_sha256") != linear.get("body_sha256"):
                raise ValueError(f"unmatched token sequences in {path}")
            recomputed = exact / candidate
            if not math.isclose(recomputed, float(row["speedup"]), rel_tol=1e-9):
                raise ValueError(f"reported speedup does not match TTFT in {path}")

            exact_ms.append(exact)
            linear_ms.append(candidate)
            values.append(recomputed)

        if reference_baseline is None:
            reference_baseline = exact_ms
        elif any(
            not math.isclose(a, b, rel_tol=0.0, abs_tol=1e-9)
            for a, b in zip(reference_baseline, exact_ms)
        ):
            raise ValueError(f"exact-CSA baseline differs across files: {path}")

        speedups[budget] = values
        ttft[budget] = {"exact_ms": exact_ms, "linear_ms": linear_ms}

    return speedups, ttft


def save_extracted_data(
    path,
    kernel_speedups,
    prefill_speedups,
    prefill_ttft,
    prefill_files,
    repo_root,
):
    def display_path(source):
        try:
            return str(source.relative_to(repo_root))
        except ValueError:
            return str(source)

    payload = {
        "context_tokens": list(CONTEXT_TOKENS),
        "budgets": list(BUDGETS),
        "kernel_speedup": kernel_speedups,
        "prefill_speedup": prefill_speedups,
        "prefill_ttft_ms": prefill_ttft,
        "prefill_source_files": {
            str(budget): display_path(prefill_files[budget])
            for budget in BUDGETS
        },
        "kernel_source_pattern": KERNEL_RESULT_PATTERN,
        "latency_statistic": "median CUDA-event latency",
    }
    with path.open("w") as handle:
        json.dump(payload, handle, indent=2)
        handle.write("\n")


def add_panel(
    ax,
    values,
    title,
    ylim,
    decimals,
    expand_from_baseline=False,
):
    x = np.arange(len(CONTEXT_LABELS))
    width = 0.245
    offsets = (-width, 0.0, width)
    # For the expanded panel, draw bars from the visible lower bound so the
    # 0.9x--1.0x region is filled while the dashed line still marks 1x.
    bottom = ylim[0] if expand_from_baseline else 0.0

    for offset, budget in zip(offsets, BUDGETS):
        heights = np.asarray(values[budget]) - bottom
        bars = ax.bar(
            x + offset,
            heights,
            bottom=bottom,
            width=width,
            color=COLORS[budget],
            edgecolor="#333333",
            linewidth=0.45,
            label=fr"$B={budget}$",
            zorder=3,
        )
        for bar, value in zip(bars, values[budget]):
            ax.annotate(
                f"{value:.{decimals}f}x",
                xy=(bar.get_x() + bar.get_width() / 2, value),
                xytext=(0, 2),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.2,
            )

    ax.axhline(1.0, color="#666666", linestyle="--", linewidth=0.9, zorder=2)
    ax.set_xticks(x)
    ax.set_xticklabels(CONTEXT_LABELS)
    ax.set_xlabel("Context length")
    ax.set_ylabel(r"Speedup over exact CSA ($\times$)")
    ax.set_title(title, fontsize=10, fontweight="bold", pad=7)
    ax.set_ylim(*ylim)
    ax.grid(axis="y", color="#d9d9d9", linewidth=0.6, zorder=0)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path(__file__).resolve().parents[2],
        help="release repository root",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="default: <repo-root>/figures",
    )
    parser.add_argument(
        "--prefill-result",
        action="append",
        default=[],
        metavar="B=PATH",
        help=(
            "override a served-prefill result, for example "
            "2048=results/system/runs/e2e_compare_....json; repeat for "
            "each newly measured budget"
        ),
    )
    args = parser.parse_args()

    repo_root = args.repo_root.resolve()
    results_dir = repo_root / "results" / "system"
    output_dir = (
        args.output_dir.resolve()
        if args.output_dir is not None
        else repo_root / "figures"
    )
    prefill_files = {
        budget: results_dir / filename
        for budget, filename in PREFILL_RESULT_FILES.items()
    }
    for spec in args.prefill_result:
        if "=" not in spec:
            parser.error(f"invalid --prefill-result {spec!r}; expected B=PATH")
        raw_budget, raw_path = spec.split("=", 1)
        try:
            budget = int(raw_budget)
        except ValueError:
            parser.error(f"invalid prefill budget in {spec!r}")
        if budget not in BUDGETS:
            parser.error(
                f"unsupported prefill budget {budget}; expected one of {BUDGETS}"
            )
        source = Path(raw_path).expanduser()
        if not source.is_absolute():
            source = repo_root / source
        prefill_files[budget] = source.resolve()

    kernel_speedups = extract_kernel_speedups(results_dir)
    prefill_speedups, prefill_ttft = extract_prefill_measurements(prefill_files)

    plt.rcParams.update(
        {
            "font.size": 8.5,
            "axes.linewidth": 0.8,
            "xtick.major.width": 0.8,
            "ytick.major.width": 0.8,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.65))
    kernel_ylim = (0.0, 11.4)
    prefill_upper = 1.44
    baseline_fraction = (1.0 - kernel_ylim[0]) / (
        kernel_ylim[1] - kernel_ylim[0]
    )
    prefill_lower = (1.0 - baseline_fraction * prefill_upper) / (
        1.0 - baseline_fraction
    )
    add_panel(
        axes[0],
        kernel_speedups,
        "(a) Indexer kernel",
        kernel_ylim,
        decimals=1,
    )
    add_panel(
        axes[1],
        prefill_speedups,
        "(b) End-to-end prefill",
        (prefill_lower, prefill_upper),
        decimals=2,
        expand_from_baseline=True,
    )
    axes[1].set_yticks((1.0, 1.1, 1.2, 1.3, 1.4))

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.035),
        ncol=3,
        frameon=False,
        handlelength=1.2,
        columnspacing=1.7,
    )
    fig.subplots_adjust(left=0.09, right=0.995, bottom=0.19, top=0.82, wspace=0.30)

    output_dir.mkdir(parents=True, exist_ok=True)
    stem = output_dir / "fig_system_speedup"
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)

    save_extracted_data(
        output_dir / "fig_system_speedup_data.json",
        kernel_speedups,
        prefill_speedups,
        prefill_ttft,
        prefill_files,
        repo_root,
    )
    print(f"saved {stem.with_suffix('.pdf')}")
    print(f"saved {stem.with_suffix('.png')}")


if __name__ == "__main__":
    main()
