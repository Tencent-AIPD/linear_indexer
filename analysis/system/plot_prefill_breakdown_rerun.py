#!/usr/bin/env python3
"""Plot a reproducible batch-size-1 prefill breakdown from fresh profiles.

Unlike the legacy plotting script, input directories are supplied explicitly.
Each directory must contain component_categories.csv produced by
benchmarks/profile_deepseek_v4.py. Duplicate input lengths are rejected.
"""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[2]
DISPLAY = [
    ("MoE experts", {"moe_experts"}, "#4C72B0"),
    ("Attn projections", {"attention_projection"}, "#DD8452"),
    ("CSA attention", {"csa_attention"}, "#55A868"),
    ("CSA indexer", {"csa_indexer"}, "#C44E52"),
    ("HCA attention", {"hca_attention"}, "#8172B3"),
]
OTHER_COLOR = "#c7c7c7"
INDEXER_LABEL = "CSA indexer"


def read_rows(source):
    csv_path = source / "component_categories.csv"
    if not csv_path.is_file():
        raise FileNotFoundError("missing profile CSV: {}".format(csv_path))
    with csv_path.open() as handle:
        return list(csv.DictReader(handle))


def validate_manifest(source, batch_size):
    path = source / "manifest.json"
    if not path.is_file():
        raise FileNotFoundError("missing profile manifest: {}".format(path))
    with path.open() as handle:
        manifest = json.load(handle)
    workloads = manifest.get("workloads", [])
    if not workloads:
        raise ValueError("manifest has no workloads: {}".format(path))
    bad = [item for item in workloads if int(item["batch_size"]) != batch_size]
    if bad:
        raise ValueError("unexpected batch size in {}: {}".format(path, bad))
    return manifest


def load_breakdown(sources, batch_size):
    """Return ({input_len: {display_label: share_pct}}, manifests)."""
    output = {}
    manifests = []
    owner = {}

    for source in sources:
        source = source.resolve()
        try:
            source_name = str(source.relative_to(REPO_ROOT))
        except ValueError:
            source_name = str(source)
        manifests.append(
            {
                "source": source_name,
                "manifest": validate_manifest(source, batch_size),
            }
        )
        rows = read_rows(source)
        lengths = sorted(
            {
                int(row["input_len"])
                for row in rows
                if int(row["batch_size"]) == batch_size
                and row["phase"] in ("prefill", "mixed")
            }
        )
        if not lengths:
            raise ValueError("no prefill rows found in {}".format(source))

        for length in lengths:
            if length in owner:
                raise ValueError(
                    "input length {} appears in both {} and {}".format(
                        length, owner[length], source
                    )
                )
            owner[length] = source

            attributed = {}
            phase_by_rank = {}
            for row in rows:
                if int(row["batch_size"]) != batch_size:
                    continue
                if int(row["input_len"]) != length:
                    continue
                if row["phase"] not in ("prefill", "mixed"):
                    continue
                category = row["category"]
                attributed[category] = attributed.get(category, 0.0) + float(
                    row["gpu_busy_attributed_ms"]
                )
                phase_by_rank[(row["rank"], row["phase"])] = float(
                    row["phase_gpu_busy_ms"]
                )

            phase_total = sum(phase_by_rank.values())
            if phase_total <= 0.0:
                raise ValueError("zero GPU busy time for length {}".format(length))

            shares = {}
            other = 0.0
            for category, milliseconds in attributed.items():
                label = next(
                    (name for name, members, _ in DISPLAY if category in members),
                    None,
                )
                share = milliseconds / phase_total * 100.0
                if label is None:
                    other += share
                else:
                    shares[label] = shares.get(label, 0.0) + share
            for label, _, _ in DISPLAY:
                shares.setdefault(label, 0.0)
            shares["Other"] = other
            output[length] = shares

    return output, manifests


def save_data(path, breakdown, manifests, batch_size):
    payload = {
        "metric": "GPU busy-time share",
        "batch_size": batch_size,
        "sources": manifests,
        "breakdown_pct": {str(length): values for length, values in sorted(breakdown.items())},
    }
    with path.open("w") as handle:
        json.dump(payload, handle, indent=2)
        handle.write("\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--source",
        action="append",
        required=True,
        type=Path,
        help="profile output directory; repeat for multiple length groups",
    )
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--stem", default="fig_prefill_breakdown")
    args = parser.parse_args()

    breakdown, manifests = load_breakdown(args.source, args.batch_size)
    lengths = sorted(breakdown)
    labels = [label for label, _, _ in DISPLAY] + ["Other"]
    colors = {label: color for label, _, color in DISPLAY}
    colors["Other"] = OTHER_COLOR

    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.linewidth": 0.8,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    x = np.arange(len(lengths))
    fig, ax = plt.subplots(figsize=(7.0, 3.7))
    bottom = np.zeros(len(lengths))
    for label in labels:
        values = np.asarray([breakdown[length][label] for length in lengths])
        ax.bar(
            x,
            values,
            0.62,
            bottom=bottom,
            color=colors[label],
            edgecolor="white",
            linewidth=0.35,
            label=label,
            zorder=3,
        )
        for xpos, value, base in zip(x, values, bottom):
            if value >= 4.0:
                ax.text(
                    xpos,
                    base + value / 2.0,
                    "{:.1f}".format(value),
                    ha="center",
                    va="center",
                    fontsize=7.5,
                    color="white",
                    fontweight="bold",
                )
            elif label == INDEXER_LABEL:
                ax.text(
                    xpos,
                    base + value + 0.6,
                    "{:.1f}".format(value),
                    ha="center",
                    va="bottom",
                    fontsize=7.2,
                    color=colors[label],
                )
        bottom += values

    ax.set_xticks(x)
    ax.set_xticklabels(["{}K".format(length // 1024) for length in lengths])
    ax.set_xlabel("Input length")
    ax.set_ylabel("GPU busy-time share (%)")
    ax.set_ylim(0, 104)
    ax.grid(axis="y", alpha=0.3, zorder=0)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(
        fontsize=8,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=3,
        frameon=False,
    )
    fig.tight_layout()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    stem = args.output_dir / args.stem
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    save_data(
        args.output_dir / "{}_data.json".format(args.stem),
        breakdown,
        manifests,
        args.batch_size,
    )

    print("saved {}".format(stem.with_suffix(".pdf")))
    print("saved {}".format(stem.with_suffix(".png")))
    header = "{:>18s} ".format("category") + " ".join(
        "{:>6d}K".format(length // 1024) for length in lengths
    )
    print("\n" + header)
    for label in labels:
        print(
            "{:>18s} ".format(label)
            + " ".join("{:7.2f}".format(breakdown[length][label]) for length in lengths)
        )


if __name__ == "__main__":
    main()
