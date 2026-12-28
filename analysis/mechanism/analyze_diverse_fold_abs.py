#!/usr/bin/env python3
"""Fold-vs-abs asymmetry analysis on the diverse capture (1260 files).

Verifies on 12 domains x 5 lengths x 21 layers:
  (a) algebraic identities with r = corr(s,c), k = std(c)/std(s):
        corr(fold,s) = (1 - r*k)/sqrt(1+k^2-2*r*k)
        corr(abs ,s) = (1 + r*k)/sqrt(1+k^2+2*r*k)
  (b) physical form c ~= alpha - beta*s  (beta = -r*k > 0):
        fold ~= (1+beta)*s (amplified), abs ~= (1-beta)*s (compressed)
  (c) beta explains the fold-over-abs recall advantage.

Per-file outputs: recall_fold, recall_abs, r, k, beta,
corr(fold,s), corr(abs,s) (measured), identity max-error.
Outputs: fold_abs_metrics.json/csv, figs/fold_abs_*.png
"""

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA = REPO_ROOT / "data/dsv4_diverse_capture"
OUT = REPO_ROOT / "results/mechanism/v4_diverse"
TOPK = 512
ROW_CHUNK = 16


def load_gt_topk(d, k=TOPK):
    """DSv4 stores production top-512; V3.2 stores index_topk=2048 — re-rank
    by production top-k scores and keep the first k."""
    gt = d["production_topk_indices"].long()
    if gt.shape[1] > k:
        scores = d["production_topk_scores"].float()
        order = scores.argsort(dim=1, descending=True)[:, :k]
        gt = gt.gather(1, order)
    return gt

torch.set_num_threads(32)


def topk_recall(scores, gt_topk, valid_mask, k=TOPK):
    r, n = scores.shape
    fs = scores.masked_fill(~valid_mask, float("-inf"))
    top = fs.topk(k, dim=1).indices
    gtm = torch.zeros(r, n, dtype=torch.bool)
    gtm.scatter_(1, gt_topk.clamp_min(0), True)
    hit = gtm.gather(1, top).float().mean(1)
    enough = valid_mask.sum(1) >= k
    return hit[enough].mean().item() if enough.any() else float("nan")


def process_file(path):
    d = torch.load(path, map_location="cpu")
    q = d["q_index_post_rope"].float()
    w = d["index_head_weights"].float()
    k = d["k_index_post_rope_dequant"].float()
    prod_topk = load_gt_topk(d)
    valid = d["valid_entry_count"].long()

    R, H, D = q.shape
    N = k.shape[0]
    # subsample up to 32 query rows (evenly spaced) to bound runtime
    ridx = torch.linspace(0, R - 1, steps=min(32, R)).long().unique()
    q, w = q[ridx], w[ridx]
    prod_topk, valid = prod_topk[ridx], valid[ridx]
    R = len(ridx)
    kt = k.t().contiguous()
    jrange = torch.arange(N)

    rec_f, rec_a = [], []
    # native-budget arms (V3.2 index_topk=2048; skipped for DSv4's 512-wide gt)
    # NOTE: gt_full must be sliced with the same ridx as q/w/valid above.
    gt_full = d["production_topk_indices"].long()[ridx]
    native_k = min(gt_full.shape[1], 2048)
    rec_f_nat, rec_a_nat = [], []
    rows_r, rows_k, rows_beta = [], [], []
    rows_cfs, rows_cas = [], []  # measured corr(fold,s), corr(abs,s)
    ident_err = 0.0

    for r0 in range(0, R, ROW_CHUNK):
        r1 = min(r0 + ROW_CHUNK, R)
        qc, wc = q[r0:r1], w[r0:r1]
        vm = jrange[None, :] < valid[r0:r1, None]
        x = torch.matmul(qc, kt) * vm[:, None, :]

        s = (wc[:, :, None] * x.clamp_min(0)).sum(1)      # exact
        c = (wc[:, :, None] * (-x).clamp_min(0)).sum(1)   # correction
        s_fold = s - c
        s_abs = s + c                                     # = sum w|x|

        gt = prod_topk[r0:r1]
        rec_f.append(topk_recall(s_fold, gt, vm))
        rec_a.append(topk_recall(s_abs, gt, vm))
        if native_k > TOPK:
            gtn = gt_full[r0:r1, :native_k]
            rec_f_nat.append(topk_recall(s_fold, gtn, vm, k=native_k))
            rec_a_nat.append(topk_recall(s_abs, gtn, vm, k=native_k))

        for i in range(r1 - r0):
            m = vm[i]
            if m.sum() < TOPK:
                continue
            sj = s[i][m].double()
            cj = c[i][m].double()
            sd_s, sd_c = sj.std(), cj.std()
            if sd_s < 1e-12 or sd_c < 1e-12:
                continue
            r = ((sj - sj.mean()) * (cj - cj.mean())).mean() / (sd_s * sd_c)
            r = r.item()
            kk = (sd_c / sd_s).item()
            beta = -r * kk  # slope of c ~ alpha - beta*s  =>  beta = -cov(s,c)/var(s)
            fj, aj = sj - cj, sj + cj
            cfs = (((fj - fj.mean()) * (sj - sj.mean())).mean() / (fj.std() * sd_s)).item()
            cas = (((aj - aj.mean()) * (sj - sj.mean())).mean() / (aj.std() * sd_s)).item()
            # identity check
            pred_f = (1 - r * kk) / math_sqrt(1 + kk * kk - 2 * r * kk)
            pred_a = (1 + r * kk) / math_sqrt(1 + kk * kk + 2 * r * kk)
            ident_err = max(ident_err, abs(cfs - pred_f), abs(cas - pred_a))
            rows_r.append(r)
            rows_k.append(kk)
            rows_beta.append(beta)
            rows_cfs.append(cfs)
            rows_cas.append(cas)

    return {
        "recall_fold": float(np.nanmean(rec_f)),
        "recall_abs": float(np.nanmean(rec_a)),
        "recall_fold_native": (float(np.nanmean(rec_f_nat)) if rec_f_nat else None),
        "recall_abs_native": (float(np.nanmean(rec_a_nat)) if rec_a_nat else None),
        "native_k": native_k,
        "r_sc": float(np.mean(rows_r)),
        "k_ratio": float(np.mean(rows_k)),
        "beta": float(np.mean(rows_beta)),
        "corr_fold_s": float(np.mean(rows_cfs)),
        "corr_abs_s": float(np.mean(rows_cas)),
        "identity_max_err": ident_err,
        "n_entries": N,
    }


def math_sqrt(v):
    return float(np.sqrt(max(v, 1e-18)))


def _worker_init():
    torch.set_num_threads(3)


def _run_task(task):
    f, domain, length, layer = task
    m = process_file(f)
    m.update(domain=domain, length=length, layer=layer)
    return m


def main():
    global DATA, OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(DATA))
    ap.add_argument("--out", default=str(OUT),
                    help="output dir (use a v32/ subdir for V3.2)")
    ap.add_argument("--workers", type=int, default=1)
    args = ap.parse_args()
    DATA = Path(args.data)
    OUT = Path(args.out)
    t0 = time.time()
    tasks = []
    dirs = sorted(p for p in DATA.iterdir() if p.is_dir() and p.name.startswith("prompt_"))
    for ddir in dirs:
        body = ddir.name[len("prompt_"):]
        if "_plen" in body:
            domain, plen = body.rsplit("_plen", 1)
            length = int(plen)
        else:
            domain, length = body, 65536
        for f in sorted(ddir.glob("layer_*.csa.rank*.pt")):
            layer = int(f.name.split("_")[1].split(".")[0])
            tasks.append((f, domain, length, layer))
    print(f"{len(tasks)} files, workers={args.workers}", flush=True)

    records = []
    if args.workers > 1:
        import multiprocessing as mp

        with mp.Pool(args.workers, initializer=_worker_init) as pool:
            for m in pool.imap_unordered(_run_task, tasks, chunksize=4):
                records.append(m)
                if len(records) % 50 == 0:
                    print(f"[{time.time()-t0:7.1f}s] {len(records)}/{len(tasks)}",
                          flush=True)
    else:
        for task in tasks:
            m = _run_task(task)
            records.append(m)
            print(f"[{time.time()-t0:7.1f}s] {m['domain']}/{m['length']}/L{m['layer']}: "
                  f"fold={m['recall_fold']:.3f} abs={m['recall_abs']:.3f} "
                  f"r={m['r_sc']:.3f} k={m['k_ratio']:.3f} beta={m['beta']:.3f} "
                  f"cfs={m['corr_fold_s']:.3f} cas={m['corr_abs_s']:.3f}",
                  flush=True)

    with open(OUT / "fold_abs_metrics.json", "w") as f:
        json.dump(records, f, indent=1)
    with open(OUT / "fold_abs_metrics.csv", "w", newline="") as f:
        wri = csv.DictWriter(f, fieldnames=list(records[0].keys()))
        wri.writeheader()
        wri.writerows(records)
    make_figures(records)
    summarize(records)
    print(f"done in {time.time()-t0:.0f}s, {len(records)} files")


def spear(x, y):
    rx = np.argsort(np.argsort(x))
    ry = np.argsort(np.argsort(y))
    return float(np.corrcoef(rx, ry)[0, 1])


def make_figures(records):
    fig_dir = OUT / "figs"
    fig_dir.mkdir(parents=True, exist_ok=True)
    domains = sorted({r["domain"] for r in records})
    lengths = sorted({r["length"] for r in records})
    layers = sorted({r["layer"] for r in records})
    cmap = plt.get_cmap("tab20")

    # ---- fig A: corr(fold,s) & corr(abs,s) vs layer (mean over domains x lengths) ----
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    for key, lbl, color in (("corr_fold_s", "corr(fold, s)", "tab:blue"),
                            ("corr_abs_s", "corr(abs, s)", "tab:red")):
        ys = [float(np.nanmean([r[key] for r in records if r["layer"] == l])) for l in layers]
        sd = [float(np.nanstd([r[key] for r in records if r["layer"] == l])) for l in layers]
        ax.plot(layers, ys, marker="o", ms=4, color=color, label=lbl)
        ax.fill_between(layers, np.array(ys) - sd, np.array(ys) + sd, color=color, alpha=0.15)
    ax.set_xlabel("layer")
    ax.set_ylabel("correlation with exact score s")
    ax.set_title("fold amplifies s, abs compresses s — gap tracks layer quality")
    ax.legend()
    fig.tight_layout()
    fig.savefig(fig_dir / "fold_abs_corr_vs_layer.png", dpi=150)
    plt.close(fig)

    # ---- fig B: beta vs (recall_fold - recall_abs) scatter ----
    fig, ax = plt.subplots(figsize=(6.5, 5))
    for di, dm in enumerate(domains):
        xs = [r["beta"] for r in records if r["domain"] == dm]
        ys = [r["recall_fold"] - r["recall_abs"] for r in records if r["domain"] == dm]
        ax.scatter(xs, ys, s=8, alpha=0.6, color=cmap(di), label=dm)
    xv = np.array([r["beta"] for r in records])
    yv = np.array([r["recall_fold"] - r["recall_abs"] for r in records])
    ax.set_xlabel("beta  (c ≈ alpha − beta·s)")
    ax.set_ylabel("recall_fold − recall_abs")
    ax.set_title(f"beta explains fold-over-abs advantage (spearman rho = {spear(xv, yv):.2f})")
    ax.legend(fontsize=6, ncol=2)
    fig.tight_layout()
    fig.savefig(fig_dir / "fold_abs_beta_vs_gap.png", dpi=150)
    plt.close(fig)

    # ---- fig C: heatmaps beta & recall gap (domain x length) ----
    for key, title, fname in (
        ("beta", "beta = −corr(s,c)·std(c)/std(s)", "fold_abs_beta_heatmap"),
        (None, "recall_fold − recall_abs", "fold_abs_gap_heatmap"),
    ):
        M = np.array([
            [float(np.nanmean([
                (r["recall_fold"] - r["recall_abs"]) if key is None else r[key]
                for r in records if r["domain"] == dm and r["length"] == ln]))
             for ln in lengths] for dm in domains])
        fig, ax = plt.subplots(figsize=(7, 5.5))
        im = ax.imshow(M, aspect="auto", cmap="viridis")
        ax.set_xticks(range(len(lengths)), [str(l) for l in lengths])
        ax.set_yticks(range(len(domains)), domains)
        ax.set_xlabel("context length")
        ax.set_title(title)
        for i in range(len(domains)):
            for j in range(len(lengths)):
                ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=7,
                        color="w" if M[i, j] < (M.min() + M.max()) / 2 else "k")
        fig.colorbar(im)
        fig.tight_layout()
        fig.savefig(fig_dir / f"{fname}.png", dpi=150)
        plt.close(fig)

    # ---- fig D: measured vs identity-predicted corr(fold,s) ----
    fig, ax = plt.subplots(figsize=(5.5, 5))
    meas = np.array([r["corr_fold_s"] for r in records])
    pred = np.array([(1 - r["r_sc"] * r["k_ratio"]) /
                     math_sqrt(1 + r["k_ratio"] ** 2 - 2 * r["r_sc"] * r["k_ratio"])
                     for r in records])
    ax.scatter(pred, meas, s=8, alpha=0.5)
    lim = [min(pred.min(), meas.min()) - 0.01, 1.0]
    ax.plot(lim, lim, "r--", lw=1, label="y = x")
    ax.set_xlabel("identity prediction (1−r·k)/√(1+k²−2rk)")
    ax.set_ylabel("measured corr(fold, s)")
    ax.set_title("algebraic identity holds (per-file means)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(fig_dir / "fold_abs_identity_check.png", dpi=150)
    plt.close(fig)


def summarize(records):
    layers = sorted({r["layer"] for r in records})
    lengths = sorted({r["length"] for r in records})
    err = max(r["identity_max_err"] for r in records)
    print(f"\nidentity max err over all rows: {err:.2e}")
    print("\n=== per-layer (mean over domains x lengths) ===")
    print(f"{'L':>3} {'recall_f':>8} {'recall_a':>8} {'beta':>6} {'cfs':>6} {'cas':>6} {'r':>6}")
    for l in layers:
        rs = [r for r in records if r["layer"] == l]
        print(f"{l:>3} {np.nanmean([r['recall_fold'] for r in rs]):>8.3f} "
              f"{np.nanmean([r['recall_abs'] for r in rs]):>8.3f} "
              f"{np.nanmean([r['beta'] for r in rs]):>6.3f} "
              f"{np.nanmean([r['corr_fold_s'] for r in rs]):>6.3f} "
              f"{np.nanmean([r['corr_abs_s'] for r in rs]):>6.3f} "
              f"{np.nanmean([r['r_sc'] for r in rs]):>6.3f}")
    print("\n=== per-length ===")
    for ln in lengths:
        rs = [r for r in records if r["length"] == ln]
        print(f"{ln:>6}: fold={np.nanmean([r['recall_fold'] for r in rs]):.3f} "
              f"abs={np.nanmean([r['recall_abs'] for r in rs]):.3f} "
              f"beta={np.nanmean([r['beta'] for r in rs]):.3f}")
    betas = np.array([r["beta"] for r in records])
    gap = np.array([r["recall_fold"] - r["recall_abs"] for r in records])
    print(f"\nbeta>0 fraction: {(betas > 0).mean():.4f}")
    print(f"spearman(beta, recall gap): {spear(betas, gap):.3f}")
    print(f"spearman(beta, recall_fold): "
          f"{spear(betas, np.array([r['recall_fold'] for r in records])):.3f}")


if __name__ == "__main__":
    main()
