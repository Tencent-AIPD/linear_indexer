#!/usr/bin/env python3
"""Test the sign-preservation hypothesis: fold keeps ND heads' contributions
NEGATIVE (w*x, co-varying with PD contributions), while an absolute-value score
sum_h w_h*|x_hj| flips them positive and anti-correlated, scrambling the ranking.

Scores compared (recall@512 vs production exact top-512):
  fold      : sum_h w_h * x_hj            (linear fold, baseline)
  abs_w     : sum_h w_h * |x_hj|          (absolute-value score)
  abs_mag   : sum_h |w_h| * |x_hj|        (magnitude-only score)
Also per-row Pearson corr of each score with production exact scores.
"""

import json
import time
from pathlib import Path

import numpy as np
import torch

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO_ROOT = Path(__file__).resolve().parents[2]
CAP = REPO_ROOT / "data/dsv4_64k_capture_pilot_v2"
FIG = REPO_ROOT / "figures"
OUT = REPO_ROOT / "results/mechanism/abs_score.json"
TOPK = 512


def recall_of(scores, ref_topk, vm, k=TOPK):
    fs = scores.masked_fill(~vm, float("-inf"))
    top = fs.topk(k, dim=1).indices
    gtm = torch.zeros(scores.shape[0], scores.shape[1], dtype=torch.bool)
    gtm.scatter_(1, ref_topk.clamp_min(0), True)
    hit = gtm.gather(1, top).float().mean(1)
    enough = vm.sum(1) >= k
    return float(hit[enough].mean()) if enough.any() else float("nan")


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    paths = sorted(CAP.glob("prompt_*/layer_*.csa.rank000.pt"))
    results = []
    t0 = time.time()
    for ip, pth in enumerate(paths):
        d = torch.load(pth, map_location="cpu")
        layer = int(pth.name.split("_")[1].split(".")[0])
        q = d["q_index_post_rope"].float()
        w = d["index_head_weights"].float()
        k = d["k_index_post_rope_dequant"].float()
        prod = d["production_scores"].float()
        valid = d["valid_entry_count"].long()
        gt = d["production_topk_indices"].long()
        N = k.shape[0]
        vm = torch.arange(N)[None, :] < valid[:, None]

        acc = {"fold": [], "abs_w": [], "abs_mag": [], "rho_abs_w": [], "rho_fold": []}
        for r0 in range(0, 128, 32):
            x = torch.matmul(q[r0 : r0 + 32], k.t())  # [r,H,N]
            wc = w[r0 : r0 + 32][:, :, None]
            vmc = vm[r0 : r0 + 32]
            gtc = gt[r0 : r0 + 32]
            fold = (wc * x).sum(1)
            abs_w = (wc * x.abs()).sum(1)
            abs_mag = (wc.abs() * x.abs()).sum(1)
            acc["fold"].append(recall_of(fold, gtc, vmc))
            acc["abs_w"].append(recall_of(abs_w, gtc, vmc))
            acc["abs_mag"].append(recall_of(abs_mag, gtc, vmc))
            for i in range(x.shape[0]):
                nv = int(valid[r0 + i])
                if nv < 512:
                    continue
                s = prod[r0 + i, :nv].double()
                for key, sc in (("rho_fold", fold[i, :nv]), ("rho_abs_w", abs_w[i, :nv])):
                    a = sc.double()
                    a = a - a.mean()
                    b = s - s.mean()
                    acc[key].append(
                        ((a * b).sum() / (a.norm() * b.norm()).clamp_min(1e-12)).item()
                    )
            del x
        row = {"layer": layer, "prompt": d["prompt_id"]}
        for key in acc:
            row[key] = float(np.nanmean(acc[key]))
        results.append(row)
        if (ip + 1) % 30 == 0:
            print(f"[{ip+1}/{len(paths)}] {time.time()-t0:.0f}s", flush=True)

    Path(OUT).write_text(json.dumps(results))
    layers = sorted({r["layer"] for r in results})

    def per_layer(key):
        return [np.mean([r[key] for r in results if r["layer"] == l]) for l in layers]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    ax = axes[0]
    for key, c, mk, lab in (
        ("fold", "#7c3aed", "o", "fold: $\\sum w_h x_{hj}$"),
        ("abs_w", "#dc2626", "s", "abs: $\\sum w_h |x_{hj}|$"),
        ("abs_mag", "#f59e0b", "^", "abs: $\\sum |w_h| |x_{hj}|$"),
    ):
        ax.plot(layers, per_layer(key), marker=mk, ms=4, lw=1.4, color=c, label=lab)
    ax.set_xlabel("layer")
    ax.set_ylabel("recall@512 vs production exact")
    ax.set_title("Sign preservation vs absolute value")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=9)
    ax = axes[1]
    for key, c, mk, lab in (
        ("rho_fold", "#7c3aed", "o", "Pearson corr(fold, exact)"),
        ("rho_abs_w", "#dc2626", "s", "Pearson corr($\\sum w|x|$, exact)"),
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

    print("\n=== overall means ===")
    for key in ("fold", "abs_w", "abs_mag", "rho_fold", "rho_abs_w"):
        print("%-10s %.3f" % (key, np.nanmean([r[key] for r in results])))


if __name__ == "__main__":
    main()
