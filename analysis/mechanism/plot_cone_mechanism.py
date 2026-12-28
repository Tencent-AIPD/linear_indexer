#!/usr/bin/env python3
"""Three-panel cone-mechanism figure (pooled over all 21 layers x 6 prompts).

Panel (a): angle distribution theta_s = arccos(k_hat . mu_k_hat), gray density.
           mu_k is per (prompt, layer); each file's key cache is counted once.
Panel (b): per (layer, head): a_h = E_{t,p} cos(q_hat_{t,h}, mu_k_hat)  vs
           p_h = Pr(q_{t,h} . k_s > 0)  (p_h from geometry_metrics.json,
           averaged over prompts). Isotonic (PAVA) R^2 on the pooled points.
Panel (c): m_h = 2 p_h - 1  vs  w~_h = E_t[w] / E_t[|w|]  (per file, then
           averaged over prompts). Opposite-sign quadrants shaded.

Usage: python3 plot_cone_mechanism.py            # full compute + plot
       python3 plot_cone_mechanism.py --plot-only  # replot from JSON cache
"""

import json
import sys
import time
from pathlib import Path

import numpy as np

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

REPO_ROOT = Path(__file__).resolve().parents[2]
CAP = REPO_ROOT / "data/dsv4_64k_capture_pilot_v2"
MET = REPO_ROOT / "results/mechanism/geometry_metrics.json"
FIG = REPO_ROOT / "figures"
CACHE = REPO_ROOT / "results/mechanism/cone_mechanism.json"

C_PD, C_MID, C_ND = "#2563eb", "#9ca3af", "#ea580c"
HIST_EDGES = np.linspace(20, 110, 181)  # 0.5-degree bins


def isotonic_r2(x, y):
    order = np.argsort(x)
    ys = y[order].copy()
    w = np.ones_like(ys)
    i = 0
    while i < len(ys) - 1:
        if ys[i] > ys[i + 1] + 1e-12:
            m = (w[i] * ys[i] + w[i + 1] * ys[i + 1]) / (w[i] + w[i + 1])
            ys[i] = ys[i + 1] = m
            w[i] = w[i + 1] = w[i] + w[i + 1]
            j = i
            while j > 0 and ys[j - 1] > ys[j] + 1e-12:
                m = (w[j - 1] * ys[j - 1] + w[j] * ys[j]) / (w[j - 1] + w[j])
                ys[j - 1] = ys[j] = m
                w[j - 1] = w[j] = w[j - 1] + w[j]
                j -= 1
            i = j
        i += 1
    fit = np.empty_like(ys)
    fit[order] = ys
    ss_res = ((y - fit) ** 2).sum()
    ss_tot = ((y - y.mean()) ** 2).sum()
    return 1.0 - ss_res / max(ss_tot, 1e-12)


def spearman(x, y):
    rx = np.argsort(np.argsort(x)).astype(float)
    ry = np.argsort(np.argsort(y)).astype(float)
    return float(np.corrcoef(rx, ry)[0, 1])


def make_fig(hist_counts, med, p99, frac_pos, A, P, W, M, cls, r2, rho,
             corr_pn, opp_pn):
    colors = {0: C_PD, 1: C_MID, 2: C_ND}
    names = {0: "PD", 1: "MID", 2: "ND"}
    fig, axes = plt.subplots(1, 3, figsize=(18.5, 5.4))

    # ---- (a) key-angle density ----
    ax = axes[0]
    ctr = (HIST_EDGES[:-1] + HIST_EDGES[1:]) / 2
    width = HIST_EDGES[1] - HIST_EDGES[0]
    dens = hist_counts / max(hist_counts.sum() * width, 1e-12)
    ax.bar(ctr, dens, width=width, color="#6b7280", alpha=0.8)
    ax.set_xlim(30, 100)
    ymax = float(dens.max()) * 1.18
    ax.set_ylim(0, ymax)
    ax.axvline(90, color="black", ls="--", lw=1.2)
    ax.axvline(med, color="#111827", lw=1.6)
    ax.axvline(p99, color="#111827", lw=1.2, ls=":")
    ax.annotate(f"median {med:.0f}$^\\circ$", xy=(med, ymax * 0.55),
                xytext=(med - 17, ymax * 0.52), fontsize=10,
                arrowprops=dict(arrowstyle="-", color="#111827", lw=0.8))
    ax.annotate(f"99th pct {p99:.0f}$^\\circ$", xy=(p99, ymax * 0.68),
                xytext=(p99 + 2, ymax * 0.72), fontsize=10,
                arrowprops=dict(arrowstyle="-", color="#111827", lw=0.8))
    ax.text(90.8, ymax * 0.9, "90$^\\circ$", fontsize=10)
    ax.text(0.03, 0.95, f"{frac_pos:.2%} of keys lie in the\npositive half-space",
            transform=ax.transAxes, fontsize=11, va="top")
    ax.set_xlabel(r"Angle to the key mean $\theta_s$ (degrees)")
    ax.set_ylabel("Density")
    ax.set_title("(a) Compressed-key cone", fontsize=11)
    ax.grid(alpha=0.3)

    # ---- (b) cone-axis alignment vs polarity ----
    ax = axes[1]
    for c in (2, 1, 0):
        msk = cls == c
        ax.scatter(A[msk], P[msk], s=14, alpha=0.55, color=colors[c],
                   edgecolor="none", label=names[c])
    for y in (0.1, 0.9):
        ax.axhline(y, color="#d1d5db", ls="--", lw=1.0, zorder=0)
    ax.text(0.97, 0.05,
            f"Spearman $\\rho = {rho:.3f}$\nisotonic fit $R^2 = {r2:.3f}$",
            transform=ax.transAxes, fontsize=11, ha="right", va="bottom")
    ax.set_xlabel(r"Cone-axis alignment $a_h$")
    ax.set_ylabel(r"Head positivity $p_h$")
    ax.set_title("(b) Cone axis predicts head polarity", fontsize=11)
    ax.legend(fontsize=9, markerscale=1.6, loc="upper left")
    ax.grid(alpha=0.3)

    # ---- (c) weights reverse polarity ----
    ax = axes[2]
    ax.set_xlim(-1.05, 1.05)
    ax.set_ylim(-1.05, 1.05)
    ax.add_patch(Rectangle((-1.05, 0), 1.05, 1.05, color="#10b981", alpha=0.06,
                           zorder=0))
    ax.add_patch(Rectangle((0, -1.05), 1.05, 1.05, color="#10b981", alpha=0.06,
                           zorder=0))
    ax.text(-1.02, 0.90, "opposite sign", fontsize=9, color="#047857", va="top",
            bbox=dict(fc="white", ec="none", alpha=0.7))
    ax.text(0.42, -0.90, "opposite sign", fontsize=9, color="#047857",
            va="bottom", bbox=dict(fc="white", ec="none", alpha=0.7))
    for c in (2, 0):
        msk = cls == c
        ax.scatter(M[msk], W[msk], s=14, alpha=0.55, color=colors[c],
                   edgecolor="none", label=names[c])
    msk = cls == 1
    ax.scatter(M[msk], W[msk], s=12, alpha=0.08, color=C_MID, edgecolor="none")
    ax.axhline(0, color="#d1d5db", ls="--", lw=1.0, zorder=1)
    ax.axvline(0, color="#d1d5db", ls="--", lw=1.0, zorder=1)
    ax.text(0.02, 0.02,
            f"{opp_pn:.0%} of polarized (PD+ND) layer--head\n"
            f"pairs have opposite signs; Pearson $r = {corr_pn:+.2f}$",
            transform=ax.transAxes, fontsize=11,
            bbox=dict(fc="white", ec="#d1d5db", alpha=0.85))
    ax.set_xlabel(r"Head polarity $m_h = 2 p_h - 1$")
    ax.set_ylabel(r"Normalized signed weight $\widetilde{w}_h$")
    ax.set_title("(c) Weights tend to oppose polarity", fontsize=11)
    ax.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(FIG / "fig_cone_mechanism.png", dpi=180)
    fig.savefig(FIG / "fig_cone.png", dpi=180)
    print("saved", FIG / "fig_cone.png")


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    if "--plot-only" in sys.argv:
        j = json.loads(CACHE.read_text())
        pa = j["panel_a"]
        make_fig(np.array(pa["hist_counts"], dtype=float), pa["median_deg"],
                 pa["p99_deg"], pa["frac_positive_halfspace"],
                 np.array(j["points"]["a_h"]), np.array(j["points"]["p_h"]),
                 np.array(j["points"]["w_tilde"]), np.array(j["points"]["m_h"]),
                 np.array(j["points"]["cls"]), j["panel_b"]["isotonic_r2"],
                 j["panel_b"]["spearman_rho"],
                 j["panel_c"]["pearson_r_polarized"],
                 j["panel_c"]["opposite_sign_frac_polarized"])
        return

    import torch

    torch.set_num_threads(48)
    m = json.loads(MET.read_text())
    fidx = {(f["layer"], f["prompt"]): i for i, f in enumerate(m["files"])}
    hn = np.array(m["head_noise"], dtype=float).reshape(len(m["files"]), 64, 6)

    # pooled class per (layer, head), from p_h alone (no capture I/O needed)
    p_pre = {}
    for i, f in enumerate(m["files"]):
        for h in range(64):
            p_pre.setdefault((f["layer"], h), []).append(float(hn[i, h, 3]))
    cls_pre = {}
    for key, v in p_pre.items():
        pv = float(np.mean(v))
        cls_pre[key] = 0 if pv > 0.9 else (2 if pv < 0.1 else 1)

    paths = sorted(CAP.glob("prompt_*/layer_*.csa.rank000.pt"))
    print(f"{len(paths)} capture files", flush=True)
    hist_counts = np.zeros(len(HIST_EDGES) - 1)
    n_keys = 0
    ang_med_samples = []
    a_map, w_map, p_map = {}, {}, {}
    ql_neg_all, ql_cnt_all = 0, 0        # query-level opposite-sign, all heads
    ql_neg_pol, ql_cnt_pol = 0, 0        # polarized (PD+ND) heads only
    t0 = time.time()
    for i, pth in enumerate(paths):
        d = torch.load(pth, map_location="cpu")
        layer = int(pth.name.split("_")[1].split(".")[0])
        prompt = d["prompt_id"]
        k = d["k_index_post_rope_dequant"].float()
        q = d["q_index_post_rope"].float()
        w = d["index_head_weights"].float()

        mu = k.mean(0)
        mu_hat = mu / mu.norm()
        k_hat = k / k.norm(dim=1, keepdim=True).clamp_min(1e-12)
        cos_k = (k_hat @ mu_hat).clamp(-1, 1)
        deg = torch.rad2deg(torch.arccos(cos_k)).numpy()
        hist_counts += np.histogram(deg, bins=HIST_EDGES)[0]
        ang_med_samples.append(deg)
        n_keys += len(deg)

        q_hat = q / q.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        cos_q = q_hat @ mu_hat                                # [128,64]
        # query-level opposite sign: w_{t,h} * (q_{t,h} . mu_k) < 0
        prod = w * cos_q
        ql_neg_all += int((prod < 0).sum())
        ql_cnt_all += prod.numel()
        pol_heads = torch.tensor([cls_pre[(layer, h)] != 1 for h in range(64)])
        ql_neg_pol += int((prod[:, pol_heads] < 0).sum())
        ql_cnt_pol += int(prod[:, pol_heads].numel())

        a_h = cos_q.mean(0).numpy()
        w_tilde = (w.mean(0) / w.abs().mean(0).clamp_min(1e-12)).numpy()
        p_h = hn[fidx[(layer, prompt)], :, 3]
        for h in range(64):
            key = (layer, h)
            a_map.setdefault(key, []).append(float(a_h[h]))
            w_map.setdefault(key, []).append(float(w_tilde[h]))
            p_map.setdefault(key, []).append(float(p_h[h]))
        if (i + 1) % 30 == 0:
            print(f"[{i+1}/{len(paths)}] {time.time()-t0:.0f}s", flush=True)

    ang = np.concatenate(ang_med_samples)
    med, p99 = float(np.median(ang)), float(np.percentile(ang, 99))
    frac_pos = float((ang < 90).mean())
    keys = sorted(a_map)
    A = np.array([np.mean(a_map[k]) for k in keys])
    W = np.array([np.mean(w_map[k]) for k in keys])
    P = np.array([np.mean(p_map[k]) for k in keys])
    M = 2 * P - 1
    cls = np.where(P > 0.9, 0, np.where(P < 0.1, 2, 1))
    pol = cls != 1
    r2 = isotonic_r2(A, P)
    rho = spearman(A, P)
    corr = float(np.corrcoef(M, W)[0, 1])
    corr_pn = float(np.corrcoef(M[pol], W[pol])[0, 1])
    opp = float((np.sign(W) == -np.sign(M)).mean())
    opp_pn = float((np.sign(W[pol]) == -np.sign(M[pol])).mean())
    opp_pd = float((np.sign(W[cls == 0]) == -np.sign(M[cls == 0])).mean())
    opp_nd = float((np.sign(W[cls == 2]) == -np.sign(M[cls == 2])).mean())
    ql_all = ql_neg_all / max(ql_cnt_all, 1)
    ql_pol = ql_neg_pol / max(ql_cnt_pol, 1)
    print(f"\n(a) keys: n={n_keys:,}  median {med:.1f} deg  p99 {p99:.1f} deg  "
          f"positive half-space {frac_pos:.4%}")
    print(f"(b) pooled isotonic R^2 = {r2:.3f}  Spearman rho = {rho:.3f}  "
          f"({len(keys)} (layer,head) points)")
    print(f"(c) corr(m, w~) all = {corr:+.3f}  PD+ND = {corr_pn:+.3f}")
    print(f"    opposite-sign frac: all {opp:.3f}  PD+ND {opp_pn:.3f} "
          f"(PD {opp_pd:.3f}, ND {opp_nd:.3f})")
    print(f"    query-level Pr[w*(q.mu)<0]: all {ql_all:.3f}  PD+ND {ql_pol:.3f}")

    make_fig(hist_counts, med, p99, frac_pos, A, P, W, M, cls, r2, rho,
             corr_pn, opp_pn)

    CACHE.write_text(json.dumps({
        "panel_a": {"n_keys": int(n_keys), "median_deg": med, "p99_deg": p99,
                    "frac_positive_halfspace": frac_pos,
                    "hist_counts": hist_counts.tolist(),
                    "hist_edges": HIST_EDGES.tolist()},
        "panel_b": {"n_points": len(keys), "isotonic_r2": r2,
                    "spearman_rho": rho},
        "panel_c": {"pearson_r": corr, "pearson_r_polarized": corr_pn,
                    "opposite_sign_frac": opp,
                    "opposite_sign_frac_polarized": opp_pn,
                    "opp_pd": opp_pd, "opp_nd": opp_nd,
                    "query_level_opposite_frac": ql_all,
                    "query_level_opposite_frac_polarized": ql_pol},
        "points": {"a_h": A.tolist(), "p_h": P.tolist(), "w_tilde": W.tolist(),
                   "m_h": M.tolist(), "cls": cls.tolist(),
                   "keys": [f"{l}:{h}" for l, h in keys]},
    }))
    print("saved", CACHE)


if __name__ == "__main__":
    main()
