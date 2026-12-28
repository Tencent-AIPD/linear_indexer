#!/usr/bin/env python3
"""Candidate-budget recall sweep on the V4 pilot capture (6 x 64K prompts).

For every captured (prompt, layer) file and every one of its 128 sampled
query rows (126 files x 128 rows = 16,128 query-layer instances), compute
the folded linear score and measure candidate coverage

    recall@B = |Top-B(fold) ∩ production Top-512| / 512

and report mean, p5 and p1 at each candidate budget. Figure 1(a) pairs the mean
recall with median-based indexer speedups from the 64K kernel sweep.

Run on the GPU box (needs torch):
  python3 plot_bsweep_pilot.py [--workers 8] [--plot-only]
"""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA = REPO_ROOT / "data/dsv4_64k_capture_pilot_v2"
FIG = REPO_ROOT / "figures"
OUT_JSON = REPO_ROOT / "results/mechanism/bsweep_pilot.json"
SYSTEM_RESULTS = REPO_ROOT / "results/system"

BUDGETS = (512, 768, 1024, 1536, 2048, 4096)
TOPK = 512
ROW_CHUNK = 16

def _run_file(path):
    import torch
    torch.set_num_threads(8)
    return process_file(path, torch)


def process_file(path, torch):
    d = torch.load(path, map_location="cpu")
    q = d["q_index_post_rope"].float()
    w = d["index_head_weights"].float()
    k = d["k_index_post_rope_dequant"].float()
    gt = d["production_topk_indices"].long()
    valid = d["valid_entry_count"].long()

    R, H, D = q.shape
    N = k.shape[0]
    kt = k.t().contiguous()
    jrange = torch.arange(N)
    recalls = np.zeros((R, len(BUDGETS)), dtype=np.float32)
    for r0 in range(0, R, ROW_CHUNK):
        r1 = min(r0 + ROW_CHUNK, R)
        x = torch.matmul(q[r0:r1], kt)              # [r,H,N]
        vm = jrange[None, :] < valid[r0:r1, None]   # [r,N]
        s = (w[r0:r1, :, None] * x).sum(1)          # fold: [r,N]
        s = s.masked_fill(~vm, float("-inf"))
        enough = vm.sum(1) >= TOPK                  # [r] bool
        gtm = torch.zeros(r1 - r0, N, dtype=torch.bool)
        gtm.scatter_(1, gt[r0:r1].clamp_min(0), True)
        for bi, B in enumerate(BUDGETS):
            top = s.topk(min(B, N), dim=1).indices
            # coverage = |top-B(fold) ∩ exact Top-512| / 512 (not / B)
            hit = gtm.gather(1, top).float().sum(1) / TOPK  # [r]
            recalls[r0:r1, bi] = np.where(enough.numpy(), hit.numpy(),
                                          np.nan)
    return recalls


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--plot-only", action="store_true",
                    help="skip compute, redraw from bsweep_pilot.json")
    args = ap.parse_args()

    if args.plot_only:
        stats = json.loads(OUT_JSON.read_text())
    else:
        import torch
        torch.set_num_threads(32)
        files = sorted(
            f for ddir in sorted(p for p in DATA.iterdir()
                                 if p.is_dir() and p.name.startswith("prompt_"))
            for f in sorted(ddir.glob("layer_*.csa.rank000.pt")))
        print(f"{len(files)} files", flush=True)
        t0 = time.time()
        all_recalls = []
        if args.workers > 1:
            import multiprocessing as mp

            with mp.Pool(args.workers) as pool:
                for i, rec in enumerate(
                        pool.imap_unordered(_run_file, files, chunksize=2)):
                    all_recalls.append(rec)
                    if (i + 1) % 20 == 0:
                        print(f"[{time.time()-t0:7.1f}s] {i+1}/{len(files)}",
                              flush=True)
        else:
            for i, f in enumerate(files):
                all_recalls.append(process_file(f, torch))
                if (i + 1) % 10 == 0:
                    print(f"[{time.time()-t0:7.1f}s] {i+1}/{len(files)}",
                          flush=True)
        R_all = np.concatenate([r for r in all_recalls
                                if not np.isnan(r).all()], axis=0)
        stats = {"n_instances": int(np.sum(~np.isnan(R_all[:, 0]))),
                 "budgets": list(BUDGETS)}
        for name, fn in (("mean", np.nanmean),
                         ("p5", lambda v: np.nanpercentile(v, 5)),
                         ("p1", lambda v: np.nanpercentile(v, 1))):
            stats[name] = {str(b): float(fn(R_all[:, bi]))
                           for bi, b in enumerate(BUDGETS)}
        OUT_JSON.write_text(json.dumps(stats, indent=1))
        print(f"saved {OUT_JSON} ({time.time()-t0:.0f}s)")

    print(f"\nn_instances: {stats['n_instances']}")
    print(f"{'B':>6} {'mean':>7} {'p5':>7} {'p1':>7}")
    for b in BUDGETS:
        values = (stats[key][str(b)] for key in ("mean", "p5", "p1"))
        print(f"{b:>6}", *(f"{value:>7.3f}" for value in values))

    # ---- figure ----
    import matplotlib

    matplotlib.use("Agg")
    matplotlib.rcParams["pdf.fonttype"] = 42
    matplotlib.rcParams["ps.fonttype"] = 42
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    x = np.array(BUDGETS, dtype=float)
    mean = np.array([stats["mean"][str(b)] for b in BUDGETS])

    speed_budgets = (512, 1024, 2048, 4096)
    speedup = []
    for budget in speed_budgets:
        path = SYSTEM_RESULTS / (
            f"pareto_B{budget}_tok65536_n16384.json"
        )
        record = json.loads(path.read_text())["prefill"]
        latency = (
            record["twostage_s2skip_ms"]
            if budget == 512
            else record["twostage_ms"]
        )
        speedup.append(
            float(record["baseline_ms"]["median_ms"])
            / float(latency["median_ms"])
        )
    speedup = np.asarray(speedup)

    fig, ax = plt.subplots(figsize=(4.65, 3.3))
    ax_speed = ax.twinx()
    ax_speed.patch.set_visible(False)
    ax.set_title("(a) Retrieval--speed trade-off", fontsize=12,
                 fontweight="bold", pad=10)
    ax.plot(x, mean, color="#713bff", lw=1.9, zorder=4)
    common = np.isin(x, np.asarray(speed_budgets))
    ax.scatter(x[~common], mean[~common], s=24, color="#a78bfa",
               edgecolor="white", linewidth=0.5, zorder=5)
    ax.scatter(x[common], mean[common], s=35, color="#713bff",
               edgecolor="white", linewidth=0.6, zorder=6)
    ax_speed.plot(
        np.asarray(speed_budgets), speedup,
        color="#2878c8", lw=1.8, ls=(0, (4, 2)), marker="s", ms=5.5,
        markerfacecolor="#2878c8", markeredgecolor="white",
        markeredgewidth=0.6, zorder=7,
    )
    for b, m in zip(x, mean):
        if b in (512, 2048):  # headline points: direct recall and production B
            ax.annotate(f"{m:.3f}", (b, m), textcoords="offset points",
                        xytext=(0, 9), ha="center", fontsize=9.5,
                        fontweight="bold", color="#713bff")
        else:
            ax.annotate(f"{m:.3f}", (b, m), textcoords="offset points",
                        xytext=(0, 8), ha="center", fontsize=7.5,
                        color="#a78bfa")
    for budget, value in zip(speed_budgets, speedup):
        offset = (0, -14) if budget == 512 else (0, 7)
        ax_speed.annotate(
            f"{value:.1f}$\\times$", (budget, value),
            textcoords="offset points", xytext=offset, ha="center",
            fontsize=8.0, fontweight="bold", color="#2878c8", zorder=8,
        )
    ax.set_xscale("log", base=2)
    ax.set_xticks(x)
    ax.set_xticklabels([str(b) for b in BUDGETS])
    ax.minorticks_off()
    ax.set_xlabel("Candidate budget $B$")
    ax.set_ylabel("Top-512 recall", color="#713bff")
    ax.tick_params(axis="y", colors="#713bff")
    ax.spines["left"].set_color("#713bff")
    ax.set_ylim(0.75, 1.02)
    ax_speed.set_ylabel(
        r"Indexer speedup over exact CSA ($\times$)", color="#2878c8"
    )
    ax_speed.tick_params(axis="y", colors="#2878c8")
    ax_speed.spines["right"].set_color("#2878c8")
    ax_speed.set_ylim(1.0, math.ceil(float(speedup.max()) * 1.10))
    ax_speed.yaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
    ax.grid(alpha=0.3)
    fig.tight_layout()
    for suffix in ("pdf", "png"):
        out = FIG / f"fig_bsweep_pilot.{suffix}"
        fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.02)
        print("saved", out)


if __name__ == "__main__":
    main()
