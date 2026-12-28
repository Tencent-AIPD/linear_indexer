#!/usr/bin/env python3
"""Redraw fig_abs_score.png from abs_score.json with renamed legends.

Left:  Signed fold  L = sum_h w_h x_h
       Absolute     A = sum_h w_h |x_h|
       Unsigned         sum_h |w_h| |x_h|
Right: Pearson corr(I, L), Pearson corr(I, A)   (I = exact indexer score)
"""

import json
from pathlib import Path

import numpy as np

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO_ROOT = Path(__file__).resolve().parents[2]
RESULT = REPO_ROOT / "results/mechanism/abs_score.json"
FIG = REPO_ROOT / "figures"


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    results = json.loads(RESULT.read_text())
    layers = sorted({r["layer"] for r in results})

    def per_layer(key):
        return [np.mean([r[key] for r in results if r["layer"] == l]) for l in layers]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    ax = axes[0]
    for key, c, mk, lab in (
        ("fold", "#7c3aed", "o", "Signed fold: $L=\\sum_h w_h x_h$"),
        ("abs_w", "#dc2626", "s", "Absolute: $A=\\sum_h w_h |x_h|$"),
        ("abs_mag", "#f59e0b", "^", "Unsigned: $\\sum_h |w_h| |x_h|$"),
    ):
        ax.plot(layers, per_layer(key), marker=mk, ms=4, lw=1.4, color=c, label=lab)
    ax.set_xlabel("layer")
    ax.set_ylabel("recall@512 vs production exact")
    ax.set_title("Sign preservation vs absolute value")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=9)
    ax = axes[1]
    for key, c, mk, lab in (
        ("rho_fold", "#7c3aed", "o", "Pearson corr($I, L$)"),
        ("rho_abs_w", "#dc2626", "s", "Pearson corr($I, A$)"),
    ):
        ax.plot(layers, per_layer(key), marker=mk, ms=4, lw=1.4, color=c, label=lab)
    ax.axhline(0, color="gray", lw=0.8)
    ax.set_xlabel("layer")
    ax.set_ylabel("per-row Pearson correlation")
    ax.set_title("Correlation with exact scores")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG / "fig_abs_score.png", dpi=170)
    print("saved", FIG / "fig_abs_score.png")


if __name__ == "__main__":
    main()
