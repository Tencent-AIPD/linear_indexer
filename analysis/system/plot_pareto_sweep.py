#!/usr/bin/env python3
"""Length sweep Pareto figures: baseline vs two-stage indexer latency.

Reads results/system/pareto_B{B}_tok{tokens}_n{entries}.json (indexer-level
microbenchmark, H20, rows=8192) and draws, over the candidate budget B
with one curve per sequence length:
  fig_pareto_sweep.png  three panels: (a) latency, (b) speedup,
                        (c) synthetic top-B recall
  fig_pareto_bars.png   grouped bars: x = length, bars = exact indexer and
                        B in {512,1024,2048,4096}. The direct B=512 path uses
                        the stage-2-skip timing when present in the JSON.

Usage:
  python3 plot_pareto_sweep.py \
    [--glob 'results/system/pareto_B*_tok*_n*.json']
"""

import argparse
import glob
import json
import re
from pathlib import Path

import numpy as np

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

REPO_ROOT = Path(__file__).resolve().parents[2]
RESULTS = REPO_ROOT / "results/system"
FIG = REPO_ROOT / "figures"

LEN_COLORS = {8192: "#7c3aed", 16384: "#0891b2", 32768: "#16a34a",
              65536: "#2563eb", 131072: "#d97706", 262144: "#dc2626"}
LEN_LABEL = {8192: "8K", 16384: "16K", 32768: "32K", 65536: "64K",
             131072: "128K", 262144: "256K"}

B_COLORS = {512: "#93c5fd", 1024: "#60a5fa", 2048: "#2563eb",
            4096: "#1e3a8a"}
EXACT_COLOR = "#f08a80"


def load(pattern):
    """-> {tokens: {B: dict(base_ms, two_ms, speedup, recall, s2skip_ms,
    s2skip_speedup)}}; skips the standalone *_skipstage2.json files."""
    out = {}
    for f in sorted(glob.glob(pattern)):
        if "skipstage2" in Path(f).name:
            continue
        m = re.search(r"_tok(\d+)_", Path(f).name)
        d = json.loads(open(f).read())["prefill"]
        tok = int(m.group(1)) if m else int(d["entries"]) * 4
        row = {
            "base_ms": float(d["baseline_ms"]["median_ms"]),
            "two_ms": float(d["twostage_ms"]["median_ms"]),
            "speedup": (
                float(d["baseline_ms"]["median_ms"])
                / float(d["twostage_ms"]["median_ms"])
            ),
            "recall": float(d["twostage_vs_baseline_recall"]),
            "s2skip_ms": None,
            "s2skip_speedup": None,
        }
        if d.get("twostage_s2skip_ms"):
            row["s2skip_ms"] = float(
                d["twostage_s2skip_ms"]["median_ms"]
            )
            row["s2skip_speedup"] = row["base_ms"] / row["s2skip_ms"]
        # Paper simplification: the with-stage-2 B=512 point is dropped; when
        # s2skip timings exist (B == topk makes rescoring a no-op), the B=512
        # point IS the skip-stage-2 measurement.
        row["no_stage2"] = row["s2skip_ms"] is not None
        row["plot_ms"] = row["s2skip_ms"] or row["two_ms"]
        row["plot_speedup"] = row["s2skip_speedup"] or row["speedup"]
        out.setdefault(tok, {})[int(d["budget"])] = row
    return out


def style_x(ax, Bs):
    ax.set_xscale("log", base=2)
    ax.set_xticks(Bs)
    ax.set_xticklabels([str(b) for b in Bs])
    ax.minorticks_off()
    ax.set_xlabel("candidate budget $B$")


def draw_bars(data, toks, Bs):
    """Grouped bars: x = sequence length, bars = exact + one per B."""
    fig, ax = plt.subplots(figsize=(11.6, 4.8))
    slots = ["exact"] + Bs
    width = 0.86 / len(slots)
    centers = np.arange(len(toks))
    labeled = set()
    for i, tok in enumerate(toks):
        # B=4096 is not meaningful at 8K (only 2048 CSA entries), so omit it
        # and recenter the remaining bars rather than plotting a duplicate.
        context_slots = slots if tok != 8192 else ["exact", 512, 1024, 2048]
        x0 = centers[i] - width * len(context_slots) / 2 + width / 2
        for j, slot in enumerate(context_slots):
            x = x0 + j * width
            present = [b for b in Bs if b in data[tok]]
            if slot == "exact":
                base = np.mean([data[tok][b]["base_ms"] for b in present])
                ax.bar(x, base, width * 0.92, color=EXACT_COLOR, zorder=3,
                       label="exact indexer" if "exact" not in labeled else None)
                labeled.add("exact")
                continue
            if slot not in data[tok]:
                continue  # sparse group: leave the slot empty
            row = data[tok][slot]
            ms, sp = row["plot_ms"], row["plot_speedup"]
            ax.bar(x, ms, width * 0.92, color=B_COLORS[slot], zorder=3,
                   edgecolor="none", linewidth=0.0,
                   label=f"$B$={slot}"
                   if slot not in labeled else None)
            labeled.add(slot)
            ax.annotate(f"{sp:.1f}x", (x, ms), textcoords="offset points",
                        xytext=(0, 2.5), ha="center", fontsize=7.6,
                        fontweight="bold", color="#1f2937")
    ax.set_xticks(centers)
    ax.set_xticklabels([LEN_LABEL[t] for t in toks])
    ax.set_xlabel("Sequence Length")
    ax.set_ylabel("Time (ms)")
    ax.set_ylim(0, max(np.mean([data[t][b]["base_ms"] for b in Bs if b in data[t]])
                       for t in toks) * 1.14)
    ax.yaxis.grid(alpha=0.3, zorder=0)
    ax.set_axisbelow(True)
    ax.legend(fontsize=8.5, loc="upper left", framealpha=0.95)
    fig.tight_layout()
    for name in ("fig_kernel_speedup", "fig_pareto_bars"):
        for suffix in ("pdf", "png"):
            out = FIG / f"{name}.{suffix}"
            fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.02)
            print("saved", out)
    plt.close(fig)


def combine_quality():
    """Side-by-side composite of the two offline quality figures.

    ``retained compressed-branch attention mass`` and ``candidate set recall
    vs exact Top-512`` are NOT in ``results/system/pareto_B*_tok*_n*.json`` (which
    only carries latency / speedup / final-topk agreement) and are NOT
    computed by this script.  The two source figures are therefore combined
    as raster images, lossless, into a single publication-ready figure whose
    panel size matches the originals (7.5 x 5.2 in at 180 dpi).
    """
    left_path = FIG / "fig_pareto_mass.png"
    right_path = FIG / "fig_pareto_recall.png"
    if not left_path.exists() or not right_path.exists():
        print(f"combine_quality: missing {left_path.name} or {right_path.name}",
              flush=True)
        return
    left = plt.imread(left_path)
    right = plt.imread(right_path)
    fig, axes = plt.subplots(1, 2, figsize=(15.2, 5.3))
    for ax, im in zip(axes, (left, right)):
        ax.imshow(im, aspect="equal")
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
    fig.tight_layout(pad=0.4)
    out = FIG / "fig_pareto_quality.png"
    fig.savefig(out, dpi=180)
    print("saved", out)


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    ap = argparse.ArgumentParser()
    ap.add_argument("--glob", default=str(RESULTS / "pareto_B*_tok*_n*.json"))
    args = ap.parse_args()

    data = load(args.glob)
    if not data:
        raise SystemExit(f"no files matched {args.glob}")
    toks = sorted(data)
    Bs = sorted({b for t in toks for b in data[t]})
    # Line panels need every budget per length; the bar chart tolerates
    # sparse groups (e.g. an 8K point measured only at B=512).
    line_toks = [t for t in toks if all(b in data[t] for b in Bs)]
    if len(line_toks) != len(toks):
        print("line panels use complete lengths "
              f"{[LEN_LABEL[t] for t in line_toks]}; "
              f"sparse: {[LEN_LABEL[t] for t in toks if t not in line_toks]}")

    fig, axes = plt.subplots(1, 3, figsize=(15.2, 4.4))

    # (a) latency
    ax = axes[0]
    for tok in line_toks:
        c = LEN_COLORS.get(tok)
        two = [data[tok][b]["plot_ms"] for b in Bs]
        base = np.mean([data[tok][b]["base_ms"] for b in Bs])
        ax.plot(Bs, two, "-o", color=c, lw=1.8, ms=5.5, zorder=3)
        ax.axhline(base, color=c, ls="--", lw=1.3, alpha=0.75, zorder=2)
        ax.annotate(f"{base:.1f}", (Bs[0] * 0.92, base), color=c, fontsize=8,
                    ha="right", va="bottom")
    style_x(ax, Bs)
    ax.set_yscale("log", base=2)
    ax.set_yticks([1, 2, 4, 8, 16, 32])
    ax.set_yticklabels(["1", "2", "4", "8", "16", "32"])
    ax.set_xlim(Bs[0] * 0.75, Bs[-1] * 1.15)
    ax.set_ylabel("Indexer latency per layer (ms)")
    handles = [Line2D([], [], color="#444", ls="-", marker="o", ms=5,
                      label="Linear Indexer (two-stage)"),
               Line2D([], [], color="#444", ls="--", label="exact indexer")]
    handles += [Line2D([], [], color=LEN_COLORS[t], lw=2,
                       label=f"{LEN_LABEL[t]} tokens") for t in line_toks]
    ax.legend(handles=handles, fontsize=8, loc="lower right")
    ax.grid(alpha=0.3, which="both")

    # (b) speedup
    ax = axes[1]
    for tok in line_toks:
        c = LEN_COLORS.get(tok)
        sp = [data[tok][b]["plot_speedup"] for b in Bs]
        ax.plot(Bs, sp, "-o", color=c, lw=1.8, ms=5.5,
                label=f"{LEN_LABEL[tok]} tokens")
    style_x(ax, Bs)
    ax.set_ylabel("Speedup vs exact indexer")
    ax.legend(fontsize=7.6, loc="upper right")
    ax.grid(alpha=0.3)

    # (c) synthetic top-B agreement
    ax = axes[2]
    for tok in line_toks:
        c = LEN_COLORS.get(tok)
        rc = [data[tok][b]["recall"] for b in Bs]
        ax.plot(Bs, rc, "-o", color=c, lw=1.8, ms=5.5,
                label=f"{LEN_LABEL[tok]} tokens")
    style_x(ax, Bs)
    ax.set_ylim(0.45, 1.03)
    ax.set_ylabel("Top-$B$ agreement with exact ranking")
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(alpha=0.3)

    fig.tight_layout()
    out = FIG / "fig_pareto_sweep.png"
    fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.02)
    print("saved", out)
    plt.close(fig)

    draw_bars(data, toks, Bs)
    combine_quality()

    print(f"\n{'len':>6s} {'B':>5s} {'base_ms':>8s} {'plot_ms':>8s} "
          f"{'speedup':>8s} {'syn_rc':>7s} note")
    for tok in toks:
        for b in sorted(data[tok]):
            r = data[tok][b]
            note = "no stage 2" if r["no_stage2"] else ""
            print(f"{LEN_LABEL[tok]:>6s} {b:5d} {r['base_ms']:8.3f} "
                  f"{r['plot_ms']:8.3f} {r['plot_speedup']:8.2f} "
                  f"{r['recall']:7.3f} {note}")


if __name__ == "__main__":
    main()
