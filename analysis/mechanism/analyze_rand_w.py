#!/usr/bin/env python3
"""Isolate the role of w-head-orientation co-adaptation: keep trained q/k
(polarized geometry intact), randomize only w.

Arms:
  trained       : original q, w, k
  rand-w-perm   : w permuted across heads within each row (marginals kept, pairing destroyed)
  rand-w-sign   : w magnitudes kept, signs flipped i.i.d. (pure sign-coadaptation test)

Metrics:
  A) fold recall vs FULL trained exact top-512 (production ground truth)
  B) fold recall vs each arm's OWN exact top-512 (self-consistency)
  coherence ||sum w q||/sum||w q|| per arm (mechanism check: cluster cancellation)

Usage: python3 analyze_rand_w.py              # compute + plot
       python3 analyze_rand_w.py --plot-only  # replot from cached results
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO_ROOT = Path(__file__).resolve().parents[2]
CAP = REPO_ROOT / "data/dsv4_64k_capture_pilot_v2"
FIG = REPO_ROOT / "figures"
OUT = REPO_ROOT / "results/mechanism/rand_w.json"
TOPK = 512
torch = None


def require_torch():
    """Load PyTorch only when recomputing the cached statistics."""
    global torch
    if torch is None:
        import torch as torch_module

        torch = torch_module
    return torch


def recall_of(fold, ref_topk, vm, k=TOPK):
    fs = fold.masked_fill(~vm, float("-inf"))
    top = fs.topk(k, dim=1).indices
    gtm = torch.zeros(fold.shape[0], fold.shape[1], dtype=torch.bool)
    gtm.scatter_(1, ref_topk.clamp_min(0), True)
    hit = gtm.gather(1, top).float().mean(1)
    enough = vm.sum(1) >= k
    return float(hit[enough].mean()) if enough.any() else float("nan")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--plot-only",
        action="store_true",
        help="redraw the figure from results/mechanism/rand_w.json",
    )
    args = parser.parse_args()

    FIG.mkdir(parents=True, exist_ok=True)
    if args.plot_only:
        results = json.loads(OUT.read_text())
    else:
        torch_module = require_torch()
        paths = sorted(CAP.glob("prompt_*/layer_*.csa.rank000.pt"))
        gen = torch_module.Generator().manual_seed(23)
        results = []
        t0 = time.time()
        for ip, pth in enumerate(paths):
            d = torch_module.load(pth, map_location="cpu")
            layer = int(pth.name.split("_")[1].split(".")[0])
            q = d["q_index_post_rope"].float()
            w = d["index_head_weights"].float()
            k = d["k_index_post_rope_dequant"].float()
            valid = d["valid_entry_count"].long()
            gt = d["production_topk_indices"].long()
            N = k.shape[0]
            vm = torch_module.arange(N)[None, :] < valid[:, None]

            arms = {}
            wp = w.clone()
            for r in range(w.shape[0]):
                wp[r] = w[r][torch_module.randperm(64, generator=gen)]
            arms["trained"] = w
            arms["randw_perm"] = wp
            signs = torch_module.randint(0, 2, w.shape, generator=gen) * 2 - 1
            arms["randw_sign"] = w * signs.float()

            acc = {a: {"A": [], "B": [], "coh": []} for a in arms}
            for r0 in range(0, 128, 32):
                x = torch_module.matmul(q[r0 : r0 + 32], k.t())
                vmc = vm[r0 : r0 + 32]
                gtc = gt[r0 : r0 + 32]
                for a, wf in arms.items():
                    wc = wf[r0 : r0 + 32]
                    wq = wc[:, :, None] * q[r0 : r0 + 32]
                    fold = torch_module.matmul(wq.sum(1), k.t())
                    acc[a]["coh"].append(
                        (
                            wq.sum(1).norm(dim=-1)
                            / wq.norm(dim=-1).sum(1).clamp_min(1e-12)
                        ).mean().item()
                    )
                    exact = (wc[:, :, None] * x.clamp_min(0)).sum(1)
                    acc[a]["A"].append(recall_of(fold, gtc, vmc))
                    st = exact.masked_fill(~vmc, float("-inf")).topk(
                        TOPK, dim=1
                    ).indices
                    acc[a]["B"].append(recall_of(fold, st, vmc))
                del x
            row = {"layer": layer, "prompt": d["prompt_id"]}
            for a in arms:
                row[f"{a}_A"] = float(np.nanmean(acc[a]["A"]))
                row[f"{a}_B"] = float(np.nanmean(acc[a]["B"]))
                row[f"{a}_coh"] = float(np.mean(acc[a]["coh"]))
            results.append(row)
            if (ip + 1) % 20 == 0:
                print(
                    f"[{ip+1}/{len(paths)}] {time.time()-t0:.0f}s",
                    flush=True,
                )

        OUT.write_text(json.dumps(results))
    layers = sorted({r["layer"] for r in results})

    def per_layer(key):
        return [np.mean([r[key] for r in results if r["layer"] == l]) for l in layers]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=True)
    specs = [
        ("trained", "#7c3aed", "o", "trained w"),
        ("randw_perm", "#dc2626", "s", "rand-w (permute)"),
        ("randw_sign", "#f59e0b", "^", "rand-w (sign flip)"),
    ]
    for ax, suffix, title in (
        (axes[0], "A", "A: fold recall vs FULL trained exact top-512"),
        (axes[1], "B", "B: fold recall vs each arm's OWN exact top-512"),
    ):
        for name, c, mk, lab in specs:
            ax.plot(layers, per_layer(f"{name}_{suffix}"), marker=mk, ms=4, lw=1.4, color=c, label=lab)
        ax.set_xlabel("layer")
        ax.set_ylabel("fold recall@512")
        ax.set_title(title, fontsize=10)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=9)
    fig.suptitle("w randomization with trained q/k kept: is fold recall w-co-adapted?")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(FIG / "fig_rand_w.png", dpi=170)

    print("\n=== overall means ===")
    print(f"{'arm':14s} {'A (task)':>9s} {'B (self)':>9s} {'coherence':>10s}")
    for name, _, _, lab in specs:
        a = np.nanmean([r[f"{name}_A"] for r in results])
        b = np.nanmean([r[f"{name}_B"] for r in results])
        c = np.mean([r[f"{name}_coh"] for r in results])
        print(f"{lab:14s} {a:9.3f} {b:9.3f} {c:10.3f}")


if __name__ == "__main__":
    main()
