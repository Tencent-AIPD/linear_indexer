#!/usr/bin/env python3
"""Regenerate the V3.2 panels under the native Top-2048 budget.

Reads the compact V3.2 metrics and writes the derived panels to ``figures/``.
"""

import json
from pathlib import Path

import numpy as np

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT = REPO_ROOT / "results/mechanism/v32"
FIG = REPO_ROOT / "figures"


def spear(x, y):
    rx = np.argsort(np.argsort(x))
    ry = np.argsort(np.argsort(y))
    return float(np.corrcoef(rx, ry)[0, 1])


def heatmap(domains, lengths, M, title, fname, vmin, vmax):
    fig, ax = plt.subplots(figsize=(7, 5.5))
    im = ax.imshow(M, aspect="auto", vmin=vmin, vmax=vmax, cmap="viridis")
    ax.set_xticks(range(len(lengths)), [str(l) for l in lengths])
    ax.set_yticks(range(len(domains)), domains)
    ax.set_xlabel("context length")
    ax.set_title(title)
    for i in range(len(domains)):
        for j in range(len(lengths)):
            ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center",
                    fontsize=7, color="w" if M[i, j] < (vmin + vmax) / 2 else "k")
    fig.colorbar(im)
    fig.tight_layout()
    fig.savefig(FIG / fname, dpi=150)
    plt.close(fig)


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    rs = json.load(open(OUT / "metrics.json"))
    fa = json.load(open(OUT / "fold_abs_metrics.json"))
    domains = sorted({r["domain"] for r in rs})
    lengths = sorted({r["length"] for r in rs})
    layers = sorted({r["layer"] for r in rs})
    cmap = plt.get_cmap("tab20")

    def pivot(records, keyfn, dm, ln):
        vals = [keyfn(r) for r in records
                if r["domain"] == dm and r["length"] == ln]
        return float(np.nanmean(vals)) if vals else float("nan")

    # ---- recall@2048 heatmap ----
    M = np.array([[pivot(rs, lambda r: r["recall_native"], dm, ln)
                   for ln in lengths] for dm in domains])
    heatmap(domains, lengths, M,
            "fold recall@2048 (trained, V3.2 native budget)",
            "fig_recall_heatmap.png", 0.5, 1.0)

    # ---- recall@2048 vs layer + polarization ----
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    for di, dm in enumerate(domains):
        xs, ys = [], []
        for l in layers:
            vals = [r["recall_native"] for r in rs
                    if r["domain"] == dm and r["layer"] == l]
            if vals:
                xs.append(l)
                ys.append(float(np.nanmean(vals)))
        axes[0].plot(xs, ys, marker=".", ms=4, color=cmap(di), label=dm, lw=1)
        ys2 = [float(np.nanmean([r["pd_frac"] + r["nd_frac"] for r in rs
                                 if r["domain"] == dm and r["layer"] == l]))
               for l in layers]
        axes[1].plot(layers, ys2, marker=".", ms=4, color=cmap(di), label=dm, lw=1)
    axes[0].set_xlabel("layer")
    axes[0].set_ylabel("fold recall@2048")
    axes[0].set_title("recall@2048 vs layer (mean over lengths)")
    axes[0].legend(fontsize=6, ncol=2)
    axes[1].set_xlabel("layer")
    axes[1].set_ylabel("PD + ND fraction")
    axes[1].set_title("head polarization vs layer (mean over lengths)")
    axes[1].legend(fontsize=6, ncol=2)
    fig.tight_layout()
    fig.savefig(FIG / "fig_recall_pol_vs_layer.png", dpi=150)
    plt.close(fig)

    # ---- recall@2048 vs length ----
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for di, dm in enumerate(domains):
        ys = [float(np.nanmean([r["recall_native"] for r in rs
                                if r["domain"] == dm and r["length"] == ln]))
              for ln in lengths]
        ax.plot([str(l // 1024) + "k" for l in lengths], ys,
                marker="o", ms=4, color=cmap(di), label=dm, lw=1)
    ax.set_xlabel("context length")
    ax.set_ylabel("fold recall@2048")
    ax.set_title("recall@2048 vs context length (mean over layers)")
    ax.legend(fontsize=6, ncol=2)
    fig.tight_layout()
    fig.savefig(FIG / "fig_recall_vs_length.png", dpi=150)
    plt.close(fig)

    # ---- mechanism scatter vs recall@2048 ----
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, key, xl in ((axes[0], "nd_noise_share", "ND noise budget share"),
                        (axes[1], "coh_trained", "coherence")):
        for di, dm in enumerate(domains):
            xs = [r[key] for r in rs if r["domain"] == dm]
            ys = [r["recall_native"] for r in rs if r["domain"] == dm]
            ax.scatter(xs, ys, s=8, alpha=0.6, color=cmap(di), label=dm)
        xv = np.array([r[key] for r in rs])
        yv = np.array([r["recall_native"] for r in rs])
        ax.set_xlabel(xl)
        ax.set_ylabel("fold recall@2048")
        ax.set_title(f"spearman rho = {spear(xv, yv):.2f}")
        ax.legend(fontsize=6, ncol=2)
    fig.tight_layout()
    fig.savefig(FIG / "fig_mechanism_scatter.png", dpi=150)
    plt.close(fig)

    # ---- fold/abs @2048: beta vs gap scatter + gap heatmap ----
    fig, ax = plt.subplots(figsize=(6.5, 5))
    for di, dm in enumerate(domains):
        xs = [r["beta"] for r in fa if r["domain"] == dm]
        ys = [r["recall_fold_native"] - r["recall_abs_native"]
              for r in fa if r["domain"] == dm]
        ax.scatter(xs, ys, s=8, alpha=0.6, color=cmap(di), label=dm)
    bv = np.array([r["beta"] for r in fa])
    gv = np.array([r["recall_fold_native"] - r["recall_abs_native"] for r in fa])
    ax.set_xlabel("beta  (c ≈ alpha − beta·s)")
    ax.set_ylabel("recall_fold − recall_abs  @2048")
    ax.set_title(f"beta explains fold-over-abs advantage @2048 "
                 f"(spearman rho = {spear(bv, gv):.2f})")
    ax.legend(fontsize=6, ncol=2)
    fig.tight_layout()
    fig.savefig(FIG / "fold_abs_beta_vs_gap.png", dpi=150)
    plt.close(fig)

    M = np.array([[pivot(fa, lambda r: r["recall_fold_native"]
                         - r["recall_abs_native"], dm, ln)
                   for ln in lengths] for dm in domains])
    heatmap(domains, lengths, M, "recall_fold − recall_abs @2048",
            "fold_abs_gap_heatmap.png", M.min(), M.max())

    # ---- summary print ----
    print("per-length recall@2048 (mean over domains x layers):")
    for ln in lengths:
        v = [r["recall_native"] for r in rs if r["length"] == ln]
        print(f"  {ln:>6}: {np.nanmean(v):.3f}")
    print("per-length fold/abs gap @2048:")
    for ln in lengths:
        f = [r["recall_fold_native"] for r in fa if r["length"] == ln]
        a = [r["recall_abs_native"] for r in fa if r["length"] == ln]
        print(f"  {ln:>6}: fold {np.nanmean(f):.3f} abs {np.nanmean(a):.3f} "
              f"gap {np.nanmean(f) - np.nanmean(a):.3f}")
    print("figs ->", FIG)


if __name__ == "__main__":
    main()
