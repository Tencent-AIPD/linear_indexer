#!/usr/bin/env python3
"""Diverse-prompt generalization analysis for the fold mechanism.

Runs the core Phase-1 metrics on data/dsv4_diverse_capture
(12 domains x 5 lengths x 21 CSA layers) and tests whether the fold mechanism
generalizes across prompt domains and context lengths:

  1. fold recall@512 (trained / rand-q baseline)
  2. head polarization: unsigned positivity p_h = P(x_hj > 0),
     PD (p>0.9) / ND (p<0.1) / MID fractions
  3. structure-only coherence ||sum_h w_h q_h|| / sum_h ||w_h q_h||
  4. ND noise share: NB_h = wbar_h^2 * Var((-x_h)+), share of ND heads
  5. corr(s, c) fingerprint (pooled per row)

Outputs: metrics.json, metrics.csv, figs/*.png
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
try:
    import torch
except ImportError:
    torch = None  # --plot-only only needs the cached metrics

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA = REPO_ROOT / "data/dsv4_diverse_capture"
OUT = REPO_ROOT / "results/mechanism/v4_diverse"
TOPK = 512
ROW_CHUNK = 16


def load_gt_topk(d, k=TOPK):
    """Ground-truth top-k indices, truncated to the strongest k entries.

    DSv4 stores production top-512; V3.2 stores index_topk=2048 entries, so
    we re-rank by the production top-k scores and keep the first k.
    """
    gt = d["production_topk_indices"].long()
    if gt.shape[1] > k:
        scores = d["production_topk_scores"].float()
        order = scores.argsort(dim=1, descending=True)[:, :k]
        gt = gt.gather(1, order)
    return gt

if torch is not None:
    torch.set_num_threads(32)


def norm_matched_random(q, gen):
    g = torch.randn(q.shape, generator=gen)
    return q.norm(dim=-1, keepdim=True) * g / g.norm(dim=-1, keepdim=True).clamp_min(1e-12)


def topk_recall(fold_scores, gt_topk, valid_mask, k=TOPK):
    r, n = fold_scores.shape
    fs = fold_scores.masked_fill(~valid_mask, float("-inf"))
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
    prod = d["production_scores"].float()
    prod_topk = load_gt_topk(d)
    valid = d["valid_entry_count"].long()

    R, H, D = q.shape
    N = k.shape[0]
    kt = k.t().contiguous()

    pos_cnt = torch.zeros(H)   # unsigned P(x > 0)
    nx_sum = torch.zeros(H)    # E[(-x)+]
    nx_sq = torch.zeros(H)     # E[((-x)+)^2]
    w_abs_sum = torch.zeros(H)
    n_cnt = 0

    wq_all = w[:, :, None] * q
    coh_tr = (wq_all.sum(1).norm(dim=-1)
              / wq_all.norm(dim=-1).sum(1).clamp_min(1e-12)).mean().item()

    rec_tr, rec_rq, rec_ex, coh_rq, sc_corr = [], [], [], [], []
    # native-budget arm: recall@2048 for V3.2 (index_topk), skipped when the
    # stored production top-k is narrower (DSv4 stores 512)
    gt_full = d["production_topk_indices"].long()
    native_k = min(gt_full.shape[1], 2048)
    rec_native = []
    gen = torch.Generator().manual_seed(1234)
    jrange = torch.arange(N)

    for r0 in range(0, R, ROW_CHUNK):
        r1 = min(r0 + ROW_CHUNK, R)
        qc, wc = q[r0:r1], w[r0:r1]
        vm = jrange[None, :] < valid[r0:r1, None]
        x = torch.matmul(qc, kt)  # [r,H,N]
        x = x * vm[:, None, :]

        nvalid = vm.sum(1).clamp_min(1)  # [r]
        pos_cnt += (x > 0).float().sum((0, 2)) / 1.0
        nx = (-x).clamp_min(0)
        nx_sum += nx.sum((0, 2))
        nx_sq += (nx * nx).sum((0, 2))
        w_abs_sum += wc.abs().sum(0)
        n_cnt += int(nvalid.sum())

        qbar = (wc[:, :, None] * qc).sum(1)
        s_fold = torch.matmul(qbar, kt)
        s_exact = (wc[:, :, None] * x.clamp_min(0)).sum(1)
        corr = (wc[:, :, None] * nx).sum(1)

        gt = prod_topk[r0:r1]
        rec_tr.append(topk_recall(s_fold, gt, vm))
        # sanity: recomputed exact scores vs production top-k (rope/quant
        # convention check — should be ~1 for a correct capture decode)
        rec_ex.append(topk_recall(s_exact, gt, vm))
        if native_k > TOPK:
            rec_native.append(
                topk_recall(s_fold, gt_full[r0:r1, :native_k], vm, k=native_k))
        q_rnd = norm_matched_random(qc, gen)
        wqr = wc[:, :, None] * q_rnd
        coh_rq.append((wqr.sum(1).norm(dim=-1)
                       / wqr.norm(dim=-1).sum(1).clamp_min(1e-12)).mean().item())
        rec_rq.append(topk_recall(torch.matmul(wqr.sum(1), kt), gt, vm))

        # corr(s, c) per row (valid entries only)
        for i in range(r1 - r0):
            m = vm[i]
            if m.sum() < TOPK:
                continue
            sj = prod[r0 + i][m].double()
            cj = corr[i][m].double()
            sc = ((sj - sj.mean()) * (cj - cj.mean())).mean() / (
                sj.std() * cj.std()).clamp_min(1e-18)
            sc_corr.append(sc.item())

    # per-head unsigned positivity: pos_cnt summed over rows x keys, n_cnt = total valid
    p_h = pos_cnt / max(n_cnt, 1)
    pd_frac = (p_h > 0.9).float().mean().item()
    nd_frac = (p_h < 0.1).float().mean().item()
    mid_frac = 1 - pd_frac - nd_frac

    # ND noise share: NB_h = wbar_h^2 * Var((-x)+)
    n_h = max(n_cnt, 1)
    ex = nx_sum / n_h
    ex2 = nx_sq / n_h
    var_nx = (ex2 - ex * ex).clamp_min(0)
    wbar = w_abs_sum / R
    nb = wbar * wbar * var_nx
    nd_mask = p_h < 0.1
    nd_share = (nb[nd_mask].sum() / nb.sum().clamp_min(1e-18)).item()

    return {
        "recall_trained": float(np.nanmean(rec_tr)),
        "recall_randq": float(np.nanmean(rec_rq)),
        "recall_exact": float(np.nanmean(rec_ex)),
        "recall_native": (float(np.nanmean(rec_native)) if rec_native else None),
        "native_k": native_k,
        "coh_trained": coh_tr,
        "coh_randq": float(np.mean(coh_rq)),
        "pd_frac": pd_frac,
        "nd_frac": nd_frac,
        "mid_frac": mid_frac,
        "pos_mean": p_h.mean().item(),
        "nd_noise_share": nd_share,
        "sc_corr": float(np.nanmean(sc_corr)) if sc_corr else float("nan"),
        "n_entries": N,
        "n_rows": R,
    }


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
    ap.add_argument("--data", default=str(DATA),
                        help="capture root (DSv4: dsv4_diverse_capture; "
                             "V3.2: dsv32_diverse_capture)")
    ap.add_argument("--out", default=str(OUT),
                        help="output dir (use a v32/ subdir for V3.2)")
    ap.add_argument("--workers", type=int, default=1,
                    help="parallel file workers (I/O bound; 12-16 on ceph)")
    ap.add_argument("--plot-only", action="store_true")
    args = ap.parse_args()
    if args.plot_only:
        make_figures(json.loads((Path(args.out) / "metrics.json").read_text()), REPO_ROOT / "figures" / "v4_diverse")
        return
    if torch is None:
        ap.error("PyTorch is required for tensor analysis")
    DATA = Path(args.data)
    OUT = Path(args.out)
    t0 = time.time()
    tasks = []
    dirs = sorted(p for p in DATA.iterdir() if p.is_dir() and p.name.startswith("prompt_"))
    for ddir in dirs:
        # prompt_{domain}_plen{len}  (diverse) or prompt_NN_longbench_* (pilot)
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
            native = (f" native@{m['native_k']}={m['recall_native']:.3f}"
                      if m["recall_native"] is not None else "")
            print(f"[{time.time()-t0:7.1f}s] {m['domain']}/{m['length']}/L{m['layer']}: "
                  f"recall={m['recall_trained']:.3f} (randq {m['recall_randq']:.3f}, "
                  f"exact {m['recall_exact']:.3f}){native} "
                  f"PD={m['pd_frac']:.2f} ND={m['nd_frac']:.2f} "
                  f"coh={m['coh_trained']:.3f} ndshare={m['nd_noise_share']:.3f}",
                  flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "metrics.json", "w") as f:
        json.dump(records, f, indent=1)

    import csv
    with open(OUT / "metrics.csv", "w", newline="") as f:
        wri = csv.DictWriter(f, fieldnames=list(records[0].keys()))
        wri.writeheader()
        wri.writerows(records)

    make_figures(records)
    print(f"done in {time.time()-t0:.0f}s, {len(records)} files")


def make_figures(records, fig_dir=None):
    fig_dir = fig_dir or OUT / "figs"
    fig_dir.mkdir(parents=True, exist_ok=True)
    domains = sorted({r["domain"] for r in records})
    lengths = sorted({r["length"] for r in records})
    layers = sorted({r["layer"] for r in records})

    def pivot(key, agg_domain, agg_len):
        vals = [r[key] for r in records
                if r["domain"] == agg_domain and r["length"] == agg_len]
        return float(np.nanmean(vals)) if vals else float("nan")

    # ---- fig 1: recall heatmaps (domain x length), trained and randq ----
    for key, title, fname, vmin, vmax in (
        ("recall_trained", "fold recall@512 (trained)", "fig_recall_heatmap", 0.5, 1.0),
        ("recall_randq", "fold recall@512 (rand-q baseline)", "fig_recall_heatmap_randq", 0.0, 0.2),
        ("pd_frac", "PD head fraction (p_h>0.9)", "fig_pd_heatmap", 0.0, 0.8),
        ("nd_frac", "ND head fraction (p_h<0.1)", "fig_nd_heatmap", 0.0, 0.8),
        ("coh_trained", "coherence ||sum w q||/sum||w q||", "fig_coh_heatmap", 0.1, 0.9),
        ("nd_noise_share", "ND noise budget share", "fig_ndshare_heatmap", 0.0, 1.0),
    ):
        M = np.array([[pivot(key, dm, ln) for ln in lengths] for dm in domains])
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
        fig.savefig(fig_dir / f"{fname}.png", dpi=150)
        plt.close(fig)

    # ---- fig 2: recall vs layer, one curve per domain (length=65536) ----
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    cmap = plt.get_cmap("tab20")
    for di, dm in enumerate(domains):
        ys, xs = [], []
        for l in layers:
            vals = [r["recall_trained"] for r in records
                    if r["domain"] == dm and r["layer"] == l]
            if vals:
                xs.append(l)
                ys.append(float(np.nanmean(vals)))
        axes[0].plot(xs, ys, marker=".", ms=4, color=cmap(di), label=dm, lw=1)
        # polarization vs layer
        ys2 = [float(np.nanmean([r["pd_frac"] + r["nd_frac"] for r in records
                                 if r["domain"] == dm and r["layer"] == l]))
               for l in layers]
        axes[1].plot(layers, ys2, marker=".", ms=4, color=cmap(di), label=dm, lw=1)
    axes[0].set_xlabel("layer")
    axes[0].set_ylabel("fold recall@512")
    axes[0].set_title("recall vs layer (mean over lengths)")
    axes[0].legend(fontsize=6, ncol=2)
    axes[1].set_xlabel("layer")
    axes[1].set_ylabel("PD + ND fraction")
    axes[1].set_title("head polarization vs layer (mean over lengths)")
    axes[1].legend(fontsize=6, ncol=2)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig_recall_pol_vs_layer.png", dpi=150)
    plt.close(fig)

    # ---- fig 3: recall vs length, per domain ----
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for di, dm in enumerate(domains):
        ys = [float(np.nanmean([r["recall_trained"] for r in records
                                if r["domain"] == dm and r["length"] == ln]))
              for ln in lengths]
        ax.plot([str(l // 1024) + "k" for l in lengths], ys,
                marker="o", ms=4, color=cmap(di), label=dm, lw=1)
    ax.set_xlabel("context length")
    ax.set_ylabel("fold recall@512")
    ax.set_title("recall vs context length (mean over layers)")
    ax.legend(fontsize=6, ncol=2)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig_recall_vs_length.png", dpi=150)
    plt.close(fig)

    # ---- fig 4: mechanism scatter: nd_noise_share / coherence vs recall ----
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, key, xl in ((axes[0], "nd_noise_share", "ND noise budget share"),
                        (axes[1], "coh_trained", "coherence")):
        for di, dm in enumerate(domains):
            xs = [r[key] for r in records if r["domain"] == dm]
            ys = [r["recall_trained"] for r in records if r["domain"] == dm]
            ax.scatter(xs, ys, s=8, alpha=0.6, color=cmap(di), label=dm)
        xv = np.array([r[key] for r in records])
        yv = np.array([r["recall_trained"] for r in records])
        good = ~np.isnan(xv) & ~np.isnan(yv)
        rx = xv[good].argsort()
        rho = np.corrcoef(xv[good].argsort().argsort(), yv[good].argsort().argsort())[0, 1]
        ax.set_xlabel(xl)
        ax.set_ylabel("fold recall@512")
        ax.set_title(f"spearman rho = {rho:.2f}")
        ax.legend(fontsize=6, ncol=2)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig_mechanism_scatter.png", dpi=150)
    plt.close(fig)

    # ---- summary print ----
    print("\n=== per-domain summary (mean over lengths, layers) ===")
    for dm in domains:
        rs = [r for r in records if r["domain"] == dm]
        print(f"{dm:>18}: recall={np.nanmean([r['recall_trained'] for r in rs]):.3f} "
              f"randq={np.nanmean([r['recall_randq'] for r in rs]):.3f} "
              f"PD={np.nanmean([r['pd_frac'] for r in rs]):.2f} "
              f"ND={np.nanmean([r['nd_frac'] for r in rs]):.2f} "
              f"coh={np.nanmean([r['coh_trained'] for r in rs]):.3f} "
              f"ndshare={np.nanmean([r['nd_noise_share'] for r in rs]):.3f}")
    print("\n=== per-length summary (mean over domains, layers) ===")
    for ln in lengths:
        rs = [r for r in records if r["length"] == ln]
        print(f"{ln:>7}: recall={np.nanmean([r['recall_trained'] for r in rs]):.3f} "
              f"randq={np.nanmean([r['recall_randq'] for r in rs]):.3f} "
              f"PD={np.nanmean([r['pd_frac'] for r in rs]):.2f} "
              f"ND={np.nanmean([r['nd_frac'] for r in rs]):.2f}")


if __name__ == "__main__":
    main()
