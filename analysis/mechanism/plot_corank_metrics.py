#!/usr/bin/env python3
"""Do PD and ND group contributions co-rank keys? Rank-level metrics.

Per query-layer (row), over its valid keys:
  spearman : Spearman_s(C^PD_{t,s}, C^ND_{t,s})
  overlap  : O_{t,K} = |TopK(C^PD) ∩ TopK(C^ND)| / K,  K=512
  enrich   : E_{t,K} = O_{t,K} / (K / S_t),  S_t = valid entry count

Arms: trained / weights-permuted (per row across heads) / norm-matched rand-q.
Pooled over all 126 captures. Companion to fig_group_contributions (Pearson).

Usage: python3 plot_corank_metrics.py              # compute + plot
       python3 plot_corank_metrics.py --plot-only  # replot from cache
"""

import json
import sys
import time
from pathlib import Path

import numpy as np

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO_ROOT = Path(__file__).resolve().parents[2]
CAP = REPO_ROOT / "data/dsv4_64k_capture_pilot_v2"
MET = REPO_ROOT / "results/mechanism/geometry_metrics.json"
FIG = REPO_ROOT / "figures"
CACHE = REPO_ROOT / "results/mechanism/corank_metrics.json"
K = 512


def spearman(a, b):
    ra = a.argsort().argsort().float()
    rb = b.argsort().argsort().float()
    ra = ra - ra.mean()
    rb = rb - rb.mean()
    denom = ra.norm() * rb.norm()
    return float((ra * rb).sum() / denom) if denom > 0 else None


def compute():
    import torch

    torch.set_num_threads(48)
    m = json.loads(MET.read_text())
    fidx = {(f["layer"], f["prompt"]): i for i, f in enumerate(m["files"])}
    hn = np.array(m["head_noise"], dtype=float).reshape(len(m["files"]), 64, 6)

    paths = sorted(CAP.glob("prompt_*/layer_*.csa.rank000.pt"))
    print(f"{len(paths)} capture files", flush=True)
    gen = torch.Generator().manual_seed(3)
    arms = ("trained", "wperm", "randq")
    res = {a: {"spearman": [], "overlap": [], "enrich": []} for a in arms}
    chance = []
    t0 = time.time()
    for i, pth in enumerate(paths):
        d = torch.load(pth, map_location="cpu")
        layer = int(pth.name.split("_")[1].split(".")[0])
        prompt = d["prompt_id"]
        pu = hn[fidx[(layer, prompt)], :, 3]
        Hp = torch.nonzero(torch.tensor(pu) > 0.9).flatten()
        Hn = torch.nonzero(torch.tensor(pu) < 0.1).flatten()
        if len(Hp) == 0 or len(Hn) == 0:
            continue
        q = d["q_index_post_rope"].float()
        w = d["index_head_weights"].float()
        kcache = d["k_index_post_rope_dequant"].float()
        valid = d["valid_entry_count"].long()
        N = kcache.shape[0]
        R = q.shape[0]
        kt = kcache.t().contiguous()
        g = torch.randn(q.shape, generator=gen)
        qr = q.norm(dim=-1, keepdim=True) * g / g.norm(
            dim=-1, keepdim=True).clamp_min(1e-12)
        wp = w.clone()
        for r in range(R):
            wp[r] = w[r][torch.randperm(w.shape[1], generator=gen)]

        for r0 in range(0, R, 32):
            rc = slice(r0, r0 + 32)
            x_t = torch.matmul(q[rc], kt)
            x_r = torch.matmul(qr[rc], kt)
            for arm, x_use, w_use in (("trained", x_t, w[rc]),
                                      ("wperm", x_t, wp[rc]),
                                      ("randq", x_r, w[rc])):
                cp = (x_use[:, Hp, :] * w_use[:, Hp, None]).sum(1)
                cn = (x_use[:, Hn, :] * w_use[:, Hn, None]).sum(1)
                for j in range(cp.shape[0]):
                    nv = int(valid[r0 + j])
                    if nv < K:
                        continue
                    a = cp[j, :nv]
                    b = cn[j, :nv]
                    sp = spearman(a, b)
                    ta = set(torch.topk(a, K).indices.tolist())
                    tb = set(torch.topk(b, K).indices.tolist())
                    ov = len(ta & tb) / K
                    en = ov / (K / nv)
                    res[arm]["spearman"].append(sp)
                    res[arm]["overlap"].append(ov)
                    res[arm]["enrich"].append(en)
                    if arm == "trained":
                        chance.append(K / nv)
            del x_t, x_r
        if (i + 1) % 20 == 0:
            print(f"[{i+1}/{len(paths)}] {time.time()-t0:.0f}s", flush=True)

    stats = {}
    for a in arms:
        stats[a] = {
            "spearman_mean": float(np.mean(res[a]["spearman"])),
            "spearman_p05": float(np.percentile(res[a]["spearman"], 5)),
            "overlap_mean": float(np.mean(res[a]["overlap"])),
            "overlap_p05": float(np.percentile(res[a]["overlap"], 5)),
            "enrich_mean": float(np.mean(res[a]["enrich"])),
            "enrich_median": float(np.median(res[a]["enrich"])),
            "n": len(res[a]["overlap"]),
        }
    out = {"per_row": res, "stats": stats,
           "chance_mean": float(np.mean(chance)),
           "chance_max": float(np.max(chance))}
    CACHE.write_text(json.dumps(out))
    print("saved", CACHE)
    return out


def make_fig(out):
    st = out["stats"]
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.6))
    arms = [("trained", "#7c3aed", "trained"),
            ("wperm", "#0ea5e9", "weights permuted"),
            ("randq", "#f59e0b", "random-$q$ (norm-matched)")]

    # ---- (a) Spearman rank correlation ----
    ax = axes[0]
    bins = np.linspace(-1, 1, 81)
    for key, c, lab in arms:
        v = np.array(out["per_row"][key]["spearman"])
        ax.hist(v, bins=bins, density=True, histtype="stepfilled",
                color=c, alpha=0.08)
        ax.hist(v, bins=bins, density=True, histtype="step", lw=2.0, color=c,
                label=f"{lab} ($\\bar\\rho{{=}}{st[key]['spearman_mean']:+.2f}$)")
        ax.axvline(st[key]["spearman_mean"], color=c, lw=1.0, ls=":", alpha=0.8)
    ax.set_xlabel(r"PD--ND Spearman $\rho$ across keys")
    ax.set_ylabel("Density")
    ax.set_title("(a) Rank correlation across keys", fontsize=11)
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)

    # ---- (b) Top-512 tail overlap ----
    ax = axes[1]
    bins = np.linspace(0, 1, 81)
    for key, c, lab in arms:
        v = np.array(out["per_row"][key]["overlap"])
        lab2 = (f"{lab} ($\\bar O{{=}}{st[key]['overlap_mean']:.2f}$, "
                f"$\\bar E{{=}}\\times{st[key]['enrich_mean']:.1f}$)")
        ax.hist(v, bins=bins, density=True, histtype="stepfilled",
                color=c, alpha=0.08)
        ax.hist(v, bins=bins, density=True, histtype="step", lw=2.0,
                color=c, label=lab2)
        ax.axvline(st[key]["overlap_mean"], color=c, lw=1.0, ls=":", alpha=0.8)
    ch = out["chance_mean"]
    ax.axvline(ch, color="black", ls="--", lw=1.2)
    ax.text(ch + 0.008, ax.get_ylim()[1] * 0.93,
            f"chance $K/S_t \\approx {ch:.3f}$", fontsize=9.5)
    ax.set_xlabel(r"Top-512 overlap $O_{t,K} = "
                  r"|\mathrm{TopK}(C^{\mathrm{PD}}) \cap "
                  r"\mathrm{TopK}(C^{\mathrm{ND}})|\,/\,K$")
    ax.set_ylabel("Density")
    ax.set_title("(b) Shared retrieval tail (Top-512)", fontsize=11)
    ax.legend(fontsize=8.5)
    ax.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(FIG / "fig_corank_metrics.png", dpi=180)
    print("saved", FIG / "fig_corank_metrics.png")


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    out = json.loads(CACHE.read_text()) if "--plot-only" in sys.argv else compute()
    st = out["stats"]
    print(f"{'arm':8s} {'rho':>7s} {'O@512':>7s} {'E(x)':>6s} {'n':>6s}")
    for a in ("trained", "wperm", "randq"):
        print(f"{a:8s} {st[a]['spearman_mean']:+7.3f} "
              f"{st[a]['overlap_mean']:7.3f} {st[a]['enrich_mean']:6.1f} "
              f"{st[a]['n']:6d}")
    print(f"chance K/S_t: mean {out['chance_mean']:.4f} "
          f"max {out['chance_max']:.4f}")
    make_fig(out)


if __name__ == "__main__":
    main()
