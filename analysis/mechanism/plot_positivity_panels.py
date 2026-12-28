#!/usr/bin/env python3
"""Paper-style redraw of the head-positivity figure (pilot 6-prompt capture).

Panel (a): density of p_h = Pr(x_{t,s,h} > 0) over 1344 pooled (layer, head)
           points, trained vs norm-matched rand-q; ND/PD regions shaded.
Panel (b): p_h^top = Pr(x>0 | s in production Top-512) vs marginal p_h,
           1344 points, uniform size, class colors, y=x dashed.

Usage: python3 plot_positivity_panels.py              # compute + plot
       python3 plot_positivity_panels.py --plot-only  # replot from cache
"""

import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO_ROOT = Path(__file__).resolve().parents[2]
CAP = REPO_ROOT / "data/dsv4_64k_capture_pilot_v2"
FIG = REPO_ROOT / "figures"
CACHE = REPO_ROOT / "results/mechanism/positivity_panels.json"
TOPK = 512
ROW_CHUNK = 8
C_PD, C_MID, C_ND = "#2563eb", "#9ca3af", "#ea580c"


def compute():
    import torch

    torch.set_num_threads(48)
    paths = sorted(CAP.glob("prompt_*/layer_*.csa.rank000.pt"))
    print(f"{len(paths)} capture files", flush=True)
    pos = defaultdict(float)   # (layer, head) -> positive count
    cpos = defaultdict(float)
    rqpos = defaultdict(float)
    tot = defaultdict(float)
    ctot = defaultdict(float)
    t0 = time.time()
    for i, pth in enumerate(paths):
        d = torch.load(pth, map_location="cpu")
        layer = int(pth.name.split("_")[1].split(".")[0])
        q = d["q_index_post_rope"].float()
        k = d["k_index_post_rope_dequant"].float()
        gt = d["production_topk_indices"].long()[:, :TOPK]
        valid = d["valid_entry_count"].long()
        R, H, _ = q.shape
        N = k.shape[0]
        gen = torch.Generator().manual_seed(1234)
        kt = k.t().contiguous()
        jrange = torch.arange(N)
        pc = torch.zeros(H)
        cc = torch.zeros(H)
        rc = torch.zeros(H)
        tt = 0
        ct = 0
        for r0 in range(0, R, ROW_CHUNK):
            r1 = min(r0 + ROW_CHUNK, R)
            qc = q[r0:r1]
            vm = jrange[None, :] < valid[r0:r1, None]
            x = torch.matmul(qc, kt)
            xm = x > 0
            pc += (xm & vm[:, None, :]).sum((0, 2)).float()
            tt += int(vm.sum())
            gtm = torch.zeros(r1 - r0, N, dtype=torch.bool)
            gtm.scatter_(1, gt[r0:r1].clamp(0, N - 1), True)
            gtm &= vm
            cc += (xm & gtm[:, None, :]).sum((0, 2)).float()
            ct += int(gtm.sum())
            g = torch.randn(qc.shape, generator=gen)
            qr = qc.norm(dim=-1, keepdim=True) * g / g.norm(
                dim=-1, keepdim=True).clamp_min(1e-12)
            xr = torch.matmul(qr, kt)
            rc += ((xr > 0) & vm[:, None, :]).sum((0, 2)).float()
            del x, xr
        for h in range(H):
            pos[(layer, h)] += float(pc[h])
            cpos[(layer, h)] += float(cc[h])
            rqpos[(layer, h)] += float(rc[h])
            tot[(layer, h)] += tt
            ctot[(layer, h)] += ct
        if (i + 1) % 20 == 0:
            print(f"[{i+1}/{len(paths)}] {time.time()-t0:.0f}s", flush=True)

    keys = sorted(pos)
    p_all = np.array([pos[k2] / max(tot[k2], 1) for k2 in keys])
    p_top = np.array([cpos[k2] / max(ctot[k2], 1) for k2 in keys])
    p_rq = np.array([rqpos[k2] / max(tot[k2], 1) for k2 in keys])
    out = {
        "keys": [f"{l}:{h}" for l, h in keys],
        "p_all": p_all.tolist(), "p_top": p_top.tolist(), "p_rq": p_rq.tolist(),
        "stats": {
            "n_points": len(keys),
            "pd_frac": float((p_all > 0.9).mean()),
            "nd_frac": float((p_all < 0.1).mean()),
            "rq_mean": float(p_rq.mean()), "rq_std": float(p_rq.std()),
            "pearson_r": float(np.corrcoef(p_all, p_top)[0, 1]),
            "mean_abs_dev": float(np.abs(p_top - p_all).mean()),
        },
    }
    CACHE.write_text(json.dumps(out))
    print("saved", CACHE)
    return out


def make_fig(p_all, p_top, p_rq, st):
    cls = np.where(p_all > 0.9, 0, np.where(p_all < 0.1, 2, 1))
    colors = {0: C_PD, 1: C_MID, 2: C_ND}
    names = {0: "PD", 1: "MID", 2: "ND"}
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2))

    # ---- (a) training polarizes head activation signs ----
    ax = axes[0]
    ax.axvspan(0.0, 0.1, color="#9ca3af", alpha=0.10, zorder=0)
    ax.axvspan(0.9, 1.0, color="#9ca3af", alpha=0.10, zorder=0)
    ax.hist(p_all, bins=60, range=(0, 1), density=True, color="#7c3aed",
            alpha=0.75, label="trained")
    ax.hist(p_rq, bins=60, range=(0, 1), density=True, color="#f59e0b",
            alpha=0.85, label="rand-q (norm-matched)")
    ax.axvline(0.1, color="#6b7280", ls="--", lw=0.9, zorder=1)
    ax.axvline(0.9, color="#6b7280", ls="--", lw=0.9, zorder=1)
    ymax = ax.get_ylim()[1] * 1.22
    ax.set_ylim(0, ymax)
    ax.text(0.05, ymax * 0.97, f"ND ($p_h<0.1$): {st['nd_frac']:.1%}",
            fontsize=10, va="top", ha="left")
    ax.text(0.95, ymax * 0.97, f"PD ($p_h>0.9$): {st['pd_frac']:.1%}",
            fontsize=10, va="top", ha="right")
    ax.text(0.545, ymax * 0.42,
            f"rand-q: {st['rq_mean']:.3f} $\\pm$ {st['rq_std']:.3f}",
            fontsize=10, color="#b45309", va="center")
    ax.set_xlabel(r"$p_h = \Pr(x_{t,s,h} > 0)$")
    ax.set_ylabel("Density")
    ax.set_title("(a) Training polarizes head activation signs", fontsize=11)
    ax.legend(fontsize=9, loc="upper center", bbox_to_anchor=(0.5, 0.90),
              framealpha=0.9)
    ax.grid(alpha=0.3)

    # ---- (b) marginal polarity predicts positivity on retrieved keys ----
    ax = axes[1]
    msk = cls == 1
    ax.scatter(p_all[msk], p_top[msk], s=12, alpha=0.15, color=C_MID,
               edgecolor="none")
    for c in (2, 0):
        msk = cls == c
        ax.scatter(p_all[msk], p_top[msk], s=14, alpha=0.55,
                   color=colors[c], edgecolor="none", label=names[c])
    ax.plot([0, 1], [0, 1], ls="--", color="#6b7280", lw=1.2, zorder=0)
    ax.text(0.03, 0.97,
            f"Pearson $r = {st['pearson_r']:.3f}$\n"
            f"sign retention (PD+ND) = {st['sign_retention']:.1%}",
            transform=ax.transAxes, fontsize=11, va="top",
            bbox=dict(fc="white", ec="#d1d5db", alpha=0.85))
    ax.set_xlabel(r"Marginal positivity $p_h^{\mathrm{all}}$")
    ax.set_ylabel(r"Top-512 conditional positivity $p_h^{\mathrm{top}}$")
    ax.set_title("(b) Marginal polarity predicts positivity on retrieved keys",
                 fontsize=11)
    ax.legend(fontsize=9, markerscale=1.6, loc="lower right")
    ax.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(FIG / "fig_positivity_merged_pilot.png", dpi=180)
    fig.savefig(FIG / "fig_positivity_merged.png", dpi=180)  # paper-facing name
    fig.savefig(FIG / "fig_polarization.png", dpi=180)
    print("saved", FIG / "fig_polarization.png")


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    if "--plot-only" in sys.argv:
        j = json.loads(CACHE.read_text())
    else:
        j = compute()
    st = j["stats"]
    p_all = np.array(j["p_all"])
    p_top = np.array(j["p_top"])
    pol = (p_all > 0.9) | (p_all < 0.1)
    st["sign_retention"] = float(
        (((p_all - 0.5) * (p_top - 0.5)) > 0)[pol].mean())
    if "--plot-only" not in sys.argv:
        j["stats"] = st
        CACHE.write_text(json.dumps(j))
    print(f"points {st['n_points']}  PD {st['pd_frac']:.1%}  "
          f"ND {st['nd_frac']:.1%}  rand-q {st['rq_mean']:.3f}+/-"
          f"{st['rq_std']:.3f}  r {st['pearson_r']:.3f}  "
          f"mean|dev| {st['mean_abs_dev']:.3f}  "
          f"sign-retention(PD+ND) {st['sign_retention']:.4f}")
    make_fig(p_all, p_top, np.array(j["p_rq"]), st)


if __name__ == "__main__":
    main()
