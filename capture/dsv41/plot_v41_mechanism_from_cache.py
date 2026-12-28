#!/usr/bin/env python3
"""Regenerate the V4.1 layer-wise mechanism figure from cached records.

This lightweight entry point reads the released JSON and does not import
PyTorch or require the model-derived tensor captures.
"""

import argparse
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def finite_mean(values):
    values = [float(value) for value in values if math.isfinite(float(value))]
    return sum(values) / len(values) if values else float("nan")


def main():
    parser = argparse.ArgumentParser()
    repo_root = Path(__file__).resolve().parents[2]
    parser.add_argument(
        "--records",
        type=Path,
        default=repo_root / "results" / "mechanism" / "v41"
        / "mechanism_signatures_v41.json",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=repo_root / "figures"
    )
    args = parser.parse_args()

    records = json.loads(args.records.read_text())

    plt.rcParams.update({
        "font.family": "sans-serif",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    domains = sorted(set(str(row["domain"]) for row in records))
    layers = sorted(set(int(row["layer_id"]) for row in records))
    colors = plt.get_cmap("tab20")
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))

    for axis in axes:
        axis.axvspan(22, max(layers) + 2, color="#F3F3F3", zorder=0)
        axis.axvline(20, color="#888888", lw=0.8, ls="--", zorder=1)
        axis.set_xticks(layers)
        axis.set_xlabel("layer")

    for index, domain in enumerate(domains):
        selected = [row for row in records if row["domain"] == domain]
        lookup = {int(row["layer_id"]): row for row in selected}
        recall = [float(lookup[layer]["r_direct"]) for layer in layers]
        polarized = [float(lookup[layer]["p_pd_nd"]) for layer in layers]
        color = colors(index)
        axes[0].plot(
            layers, recall, marker=".", ms=4, lw=1,
            color=color, label=domain,
        )
        axes[1].plot(
            layers, polarized, marker=".", ms=4, lw=1,
            color=color, label=domain,
        )

    axes[0].set_title("recall@512 vs layer (64K)")
    axes[1].set_title("head polarization vs layer (64K)")
    axes[0].set_ylabel("fold recall@512")
    axes[1].set_ylabel("PD + ND fraction")
    axes[0].legend(fontsize=6, ncol=2)
    axes[1].legend(fontsize=6, ncol=2)
    fig.tight_layout()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        args.output_dir / "fig_v41_recall_pol_vs_layer.pdf",
        bbox_inches="tight",
    )
    fig.savefig(
        args.output_dir / "fig_v41_recall_pol_vs_layer.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(fig)
    print("Regenerated figure in {}".format(args.output_dir))


if __name__ == "__main__":
    main()
