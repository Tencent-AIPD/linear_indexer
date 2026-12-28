#!/usr/bin/env python3
"""PD/ND group-contribution co-variation (paper version of fig_scatter_weighted).

C^PD_{t,s} = sum_{h in PD} w_{t,h} x_{t,s,h},  C^ND similarly (raw x, fold
components). Panel (a): one objectively chosen representative query-layer --
the one whose trained PD-ND correlation is closest to the global median --
hexbin density with its production Top-512 keys as a red contour. Panel (b):
per query-layer Pearson r between z-scored C^PD and C^ND over all 126
captures, for three arms:
  trained  : original q/w/k
  wperm    : w permuted across heads per row (pairing destroyed, marginals kept)
  randq    : norm-matched random queries (appendix-grade control)

Usage: python3 plot_group_contributions.py              # compute + plot
       python3 plot_group_contributions.py --plot-only  # replot from cache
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
CACHE = REPO_ROOT / "results/mechanism/group_contributions.json"
TOPK = 512


def row_corr(cp, cn, nv):
    a = cp[:nv].float()
    b = cn[:nv].float()
    if nv < TOPK or a.std() < 1e-9 or b.std() < 1e-9:
        return None
    return float((((a - a.mean()) / a.std()) * ((b - b.mean()) / b.std())).mean())


def compute():
    import torch

    torch.set_num_threads(48)
    m = json.loads(MET.read_text())
    fidx = {(f["layer"], f["prompt"]): i for i, f in enumerate(m["files"])}
    hn = np.array(m["head_noise"], dtype=float).reshape(len(m["files"]), 64, 6)

    paths = sorted(CAP.glob("prompt_*/layer_*.csa.rank000.pt"))
    print(f"{len(paths)} capture files", flush=True)
    gen = torch.Generator().manual_seed(3)

    def class_heads(prompt, layer):
        pu = hn[fidx[(layer, prompt)], :, 3]
        Hp = torch.nonzero(torch.tensor(pu) > 0.9).flatten()
        Hn = torch.nonzero(torch.tensor(pu) < 0.1).flatten()
        return Hp, Hn

    # ---------- pass 1: per query-layer correlations ----------
    r_arms = {"trained": [], "wperm": [], "randq": []}
    trained_ids = []       # (r, prompt, layer, position)
    t0 = time.time()
    for i, pth in enumerate(paths):
        d = torch.load(pth, map_location="cpu")
        layer = int(pth.name.split("_")[1].split(".")[0])
        prompt = d["prompt_id"]
        Hp, Hn = class_heads(prompt, layer)
        if len(Hp) == 0 or len(Hn) == 0:
            continue
        q = d["q_index_post_rope"].float()
        w = d["index_head_weights"].float()
        k = d["k_index_post_rope_dequant"].float()
        valid = d["valid_entry_count"].long()
        positions = d["sampled_query_positions"].long()
        N = k.shape[0]
        R = q.shape[0]
        kt = k.t().contiguous()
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
                    rv = row_corr(cp[j], cn[j], int(valid[r0 + j]))
                    if rv is None:
                        continue
                    r_arms[arm].append(rv)
                    if arm == "trained":
                        trained_ids.append((rv, prompt, layer,
                                            int(positions[r0 + j]), r0 + j))
            del x_t, x_r
        if (i + 1) % 20 == 0:
            print(f"[{i+1}/{len(paths)}] {time.time()-t0:.0f}s", flush=True)

    # ---------- pick the median trained query-layer ----------
    r_tr = np.array([v[0] for v in trained_ids])
    med = float(np.median(r_tr))
    pick = min(trained_ids, key=lambda v: abs(v[0] - med))
    r_pick, prompt_p, layer_p, pos_p, row_p = pick
    print(f"median r = {med:+.3f}; representative: {prompt_p} L{layer_p} "
          f"t={pos_p} (r = {r_pick:+.3f})", flush=True)

    # ---------- pass 2: scatter data for the representative instance ----------
    pth = next(CAP.glob(f"{prompt_p}/layer_{layer_p:03d}.csa.rank000.pt"))
    d = torch.load(pth, map_location="cpu")
    Hp, Hn = class_heads(prompt_p, layer_p)
    q = d["q_index_post_rope"].float()
    w = d["index_head_weights"].float()
    k = d["k_index_post_rope_dequant"].float()
    valid = d["valid_entry_count"].long()
    gt = d["production_topk_indices"].long()[:, :TOPK]
    nv = int(valid[row_p])
    x = torch.matmul(q[row_p], k.t())                    # [64,N]
    cp = (x[Hp] * w[row_p, Hp, None]).sum(0)[:nv].numpy()
    cn = (x[Hn] * w[row_p, Hn, None]).sum(0)[:nv].numpy()
    top = np.zeros(nv, dtype=bool)
    gi = gt[row_p][(gt[row_p] >= 0) & (gt[row_p] < nv)].numpy()
    top[gi] = True

    out = {
        "r_arms": r_arms,
        "panel_a": {"X": cp.tolist(), "Y": cn.tolist(), "T": top.tolist(),
                    "prompt": prompt_p, "layer": layer_p, "pos": pos_p,
                    "r": r_pick, "median": med},
        "stats": {a: {"mean": float(np.mean(v)),
                      "p05": float(np.percentile(v, 5)),
                      "p95": float(np.percentile(v, 95)),
                      "n": len(v)}
                  for a, v in r_arms.items()},
    }
    CACHE.write_text(json.dumps(out))
    print("saved", CACHE)
    return out


def make_fig(out):
    st = out["stats"]
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.6))

    # ---- (a) representative median instance: standardized hexbin ----
    ax = axes[0]
    pa = out["panel_a"]
    X0 = np.array(pa["X"]); Y0 = np.array(pa["Y"]); T = np.array(pa["T"], bool)
    # query-internal standardization of each group contribution
    X = (X0 - X0.mean()) / X0.std()
    Y = (Y0 - Y0.mean()) / Y0.std()
    xr = np.percentile(X[~T], [0.5, 99.5])
    yr = np.percentile(Y[~T], [0.5, 99.5])
    lim = float(max(abs(xr).max(), abs(yr).max()) * 1.12)
    ax.hexbin(X[~T], Y[~T], gridsize=70, bins="log", cmap="Purples",
              mincnt=1, linewidths=0.0, extent=(-lim, lim, -lim, lim))
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim)
    ax.scatter(X[T], Y[T], s=7, alpha=0.28, color="#E64B35", edgecolors="none",
               label="production Top-512", zorder=3)
    # least-squares fit over ALL keys, including production Top-512
    slope, intercept = np.polyfit(X, Y, 1)
    xs = np.array([-lim, lim])
    ax.plot(xs, intercept + slope * xs, color="#374151", lw=1.4, zorder=4,
            label=f"least-squares fit, all keys (slope = {slope:.2f})")
    ax.axhline(0, color="#9ca3af", lw=0.8)
    ax.axvline(0, color="#9ca3af", lw=0.8)
    ax.set_xlabel("Standardized PD contribution")
    ax.set_ylabel("Standardized ND contribution")
    ax.set_title(f"(a) Near-median query--layer instance ($r = {pa['r']:.2f}$)",
                 fontsize=11)
    ax.legend(fontsize=9, loc="lower left")
    ax.grid(alpha=0.3)

    # ---- (b) per query-layer correlation distribution ----
    ax = axes[1]
    arms = [("trained", "#7c3aed", "trained"),
            ("wperm", "#0ea5e9", "weights permuted"),
            ("randq", "#f59e0b", "random-$q$ (norm-matched)")]
    bins = np.linspace(-1, 1, 81)
    for key, c, lab in arms:
        v = np.array(out["r_arms"][key])
        ax.hist(v, bins=bins, density=True, histtype="stepfilled",
                color=c, alpha=0.08)
        ax.hist(v, bins=bins, density=True, histtype="step", lw=2.0,
                color=c, label=f"{lab} ($\\bar r{{=}}{st[key]['mean']:+.2f}$)")
        ax.axvline(st[key]["mean"], color=c, lw=1.0, ls=":", alpha=0.8)
    ax.set_xlabel("PD--ND score correlation across keys")
    ax.set_ylabel("Density")
    ax.set_title("(b) Across all queries and layers", fontsize=11)
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(FIG / "fig_group_contributions.png", dpi=180)
    print("saved", FIG / "fig_group_contributions.png")


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    out = json.loads(CACHE.read_text()) if "--plot-only" in sys.argv else compute()
    st = out["stats"]
    for a in ("trained", "wperm", "randq"):
        print(f"{a:8s} mean r {st[a]['mean']:+.3f}  "
              f"[p05 {st[a]['p05']:+.3f}, p95 {st[a]['p95']:+.3f}]  n {st[a]['n']}")
    make_fig(out)


if __name__ == "__main__":
    main()
