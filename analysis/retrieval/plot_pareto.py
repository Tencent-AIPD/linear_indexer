#!/usr/bin/env python3
"""Quality--speed Pareto figures over the candidate budget B.

X axis: two-stage indexer latency per layer (ms), from
benchmarks/dsv4/benchmark_single_layer_indexer.py outputs
(results/system/pareto_B{B}_tok{tokens}_n{entries}.json by default; override
with --latency-glob to use a different sweep).

Y axis (two figures):
  fig_pareto_mass.png   : retained compressed-key attention mass (main text)
  fig_pareto_recall.png : candidate set recall vs exact Top-512 (appendix)

Default quality numbers are the reported attention-fidelity sweep
(tab:attention-fidelity). To recompute them, run attention_fidelity.py on a
capture with core-attention files and aggregate with summarize_fidelity.py.

Usage:
  python3 plot_pareto.py                      # reported quality + existing latency
  python3 plot_pareto.py --latency-glob 'results/system/pareto_B*.json'
  python3 plot_pareto.py --quality-json path/to/attention_fidelity_summary.json
"""

import argparse
import glob
import json
from pathlib import Path

import numpy as np

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

REPO_ROOT = Path(__file__).resolve().parents[2]
RESULTS = REPO_ROOT / "results/system"
FIG = REPO_ROOT / "figures"

FIDELITY = REPO_ROOT / "results/retrieval/attention_fidelity_summary.json"


def load_latency(pattern, tok=None):
    """-> {B: (twostage_ms, baseline_ms, entries, rows, s2skip_ms)}

    ``tok`` selects one sequence length when the sweep covers several
    (e.g. 65536 for the 64K-token regime used by the paper figure).
    """
    out = {}
    for f in sorted(glob.glob(pattern)):
        if "skipstage2" in Path(f).name:
            continue
        if tok is not None and f"_tok{tok}_" not in Path(f).name:
            continue
        d = json.loads(open(f).read())
        p = d.get("prefill")
        if not p:
            continue
        b = int(p.get("budget", d.get("budget", 0)))
        s2 = p.get("twostage_s2skip_ms") or None
        out[b] = (float(p["twostage_ms"]["median_ms"]),
                  float(p["baseline_ms"]["median_ms"]),
                  int(p.get("entries", 0)), int(p.get("rows", 0)),
                  float(s2["median_ms"]) if s2 else None)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--latency-glob",
                    default=str(RESULTS / "pareto_B*_tok*_n*.json"))
    ap.add_argument("--quality-json", default=FIDELITY,
                    help="optional recomputed fidelity table")
    ap.add_argument("--length-tok", type=int, default=65536,
                    help="sequence length (tokens) to use when the latency "
                         "sweep covers several lengths (default 65536 = 64K, "
                         "the paper figure's regime)")
    args = ap.parse_args()
    FIG.mkdir(parents=True, exist_ok=True)

    lat = load_latency(args.latency_glob, tok=args.length_tok or None)
    if not lat:
        raise SystemExit(f"no latency files matched {args.latency_glob}")
    entries, rows = next(iter(lat.values()))[2:4]

    qj = json.loads(Path(args.quality_json).read_text())
    if isinstance(qj, dict) and "budgets" in qj:
        quality = {int(b): {"mass": row["retained_mass"], "recall": row["set_recall"]}
                   for b, row in qj["budgets"].items() if "set_recall" in row}
    else:
        recs = qj if isinstance(qj, list) else qj["records"]
        quality = {int(r.get("budget", r.get("B"))): {
            "recall": float(r.get("set_recall", r.get("recall"))),
            "mass": float(r.get("mass", r.get("attn_mass")))} for r in recs}

    Bs = sorted(set(lat) & set(quality))
    if len(Bs) < 2:
        raise SystemExit(f"need >=2 shared B points, got latency {sorted(lat)} "
                         f"quality {sorted(quality)}")
    # B == topk (512) runs without stage 2 (a no-op re-rank of B=topk
    # candidates): when the sweep carries s2skip timings, the B=512 point
    # plots at that lower latency with identical quality, replacing the
    # with-stage-2 point entirely.
    s2_ms = lat[min(Bs)][4]
    s2_note = s2_ms is not None
    x = np.array([s2_ms if b == min(Bs) and s2_note else lat[b][0]
                  for b in Bs])
    base = np.mean([lat[b][1] for b in Bs])

    def draw(ykey, ylabel, fname):
        y = np.array([quality[b][ykey] for b in Bs])
        fig, ax = plt.subplots(figsize=(7.5, 5.2))
        ax.plot(x, y, "-o", color="#7c3aed", lw=1.8, ms=6, zorder=3,
                label="Linear Indexer")
        for b, xi, yi in zip(Bs, x, y):
            offset = (8, -12 if b == 4096 else 8)
            if b == min(Bs) and s2_note:
                offset = (8, 10)
            ax.annotate(f"B={b}", (xi, yi), textcoords="offset points",
                        xytext=offset, fontsize=9)
        ax.scatter([base], [1.0], marker="*", s=180, color="#111827",
                   zorder=4, label="exact indexer (reference)")
        ax.set_xlabel("Indexer latency per layer (ms)")
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=9, loc="lower right")
        fig.tight_layout()
        target = FIG / fname
        fig.savefig(target, dpi=300, bbox_inches="tight", pad_inches=0.02)
        fig.savefig(target.with_suffix(".pdf"), bbox_inches="tight",
                    pad_inches=0.02)
        plt.close(fig)
        print("saved", target)
        print("saved", target.with_suffix(".pdf"))

    draw("mass", "retained compressed-key attention mass",
         "fig_pareto_mass.png")
    draw("recall", "candidate set recall vs exact Top-512",
         "fig_pareto_recall.png")

    # Combined single-panel figure: recall (circles) and mass (squares)
    # share one [0,1] fidelity axis; mass > recall is visible directly.
    fig, ax = plt.subplots(figsize=(6.4, 4.8))
    series = [("recall", "candidate recall", "o", "#7c3aed", (8, -14)),
              ("mass", "retained compressed-key mass", "s", "#0e7490", (8, 6))]
    for ykey, lab, marker, color, off in series:
        yv = np.array([quality[b][ykey] for b in Bs])
        ax.plot(x, yv, linestyle="-", marker=marker, color=color, lw=1.8,
                ms=6, zorder=3, label=lab)
        if ykey == "recall":  # label B once, on the recall curve only
            for b, xi, yi in zip(Bs, x, yv):
                ax.annotate(f"B={b}", (xi, yi), textcoords="offset points",
                            xytext=off, fontsize=8.5, color=color)
    ax.scatter([base], [1.0], marker="*", s=180, color="#111827", zorder=4,
               label="exact indexer (reference)")
    ax.annotate("Exact", (base, 1.0), textcoords="offset points",
                xytext=(-2, -16), ha="right", fontsize=8.5, color="#111827")
    ax.set_xlabel("Indexer latency per layer (ms)")
    ax.set_ylabel("Retrieval and attention fidelity")
    ax.set_ylim(0.78, 1.02)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=9, loc="lower right")
    fig.tight_layout()
    for suffix in ("png", "pdf"):
        out = FIG / f"fig_pareto_tradeoffs.{suffix}"
        fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.02)
        print("saved", out)

    print("\nB      latency_ms  mass    recall")
    for b, xi in zip(Bs, x):
        note = "  (no stage 2)" if b == min(Bs) and s2_note else ""
        print(f"{b:5d}  {xi:.4f}      {quality[b]['mass']:.3f}  "
              f"{quality[b]['recall']:.3f}{note}")
    print(f"\nreference exact indexer latency: {base:.4f} ms "
          f"(64K microbenchmark regime; see scripts/run_indexer_sweep.sh "
          f"for the serving-regime sweep)")


if __name__ == "__main__":
    main()
