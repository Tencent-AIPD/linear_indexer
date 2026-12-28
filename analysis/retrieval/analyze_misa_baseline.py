#!/usr/bin/env python3
"""MISA / MISA-dagger (arXiv:2605.07363) vs the folded Linear Indexer.

Strict reproduction of the MISA indexer on the V3.2 diverse capture.  MISA's
router is *training-free* (a closed-form block-pooled statistic, Eq. 7-8), so
unlike a learned MoE gate it can be reproduced exactly from the captured
tensors -- no MISA checkpoint is needed.

Reference / ground truth (paper Appendix A, Eq. 13)
---------------------------------------------------
The DSA indexer with all H_I = 64 heads:
    S_{t,s} = sum_j w^I_{t,j} * ReLU(q^I_{t,j} . k^I_s)
    T^DSA_t = TopK(S_t, k=2048)
We take S from the capture's ``production_scores`` (the *actual* fp8 kernel
output) rather than recomputing it in fp32.  Recomputing in fp32 only agrees
with ``production_topk_indices`` at recall ~0.986-0.991, which would impose a
spurious ~1% ceiling on every exact-rerank arm.  ``production_scores`` agrees
at 0.9995 (fp16 tie noise only), so using it as *the* DSA score makes the
reference self-consistent and lets an exact rerank reach 1.000 when the
candidate set contains the reference set.

Arms
----
MISA (Sec. 4.1, single stage, k=2048)
    router  A_{t,j,b} = w_{t,j} * ReLU(q_{t,j} . kpool_b),  kpool = mean pool,
            block size B = 1024 (paper default)
            E_{t,j}   = (1/M) * sum_b |A_{t,j,b}|
            H_t       = TopK_j(E_{t,j}, h),  h = 8 (paper default)
    score   Ihat_{t,s} = sum_{j in H_t} w_{t,j} ReLU(q_{t,j} . k_s)
    output  TopK(Ihat, 2048)

MISA-dagger (Sec. 4.2 / Appendix A, two stage)
    coarse  Omega_t = TopK(Ihat_t, k') with the same routed h heads, k' = 8192
    fine    TopK({S_{t,s} | s in Omega_t}, 2048)      <-- full 64-head DSA

Figure 14 also compares eight heads selected by signed weight or at random.

HISA (Sec. 3, paper's strongest IoU competitor)
    B = 128, J_{t,b} = sum_j w_{t,j} ReLU(q_{t,j} . kpool128_b),
    top-m blocks with the first and last block always kept (m = k'/128),
    then full 64-head DSA rerank inside the union of selected blocks.
    NOTE the forced first/last blocks make |Omega_t| exceed m*B by up to 2
    blocks, so HISA's fine-stage cost is charged on the *measured* |Omega_t|,
    not on the nominal k' (see the cost model below).

Ours -- folded Linear Indexer (runtime/twostage_indexer.py)
    lin1        L_{t,s} = sum_j w_{t,j} (q_{t,j} . k_s) = (sum_j w_{t,j} q_{t,j}) . k_s
                a single folded query vector; TopK(L, 2048)
    lin2_k'     TopK(L, k') shortlist, then full 64-head DSA rerank -> 2048
                (structurally the same coarse-to-fine shape as MISA-dagger,
                 with h = 1 *folded* head instead of h = 8 routed heads)

Cost accounting -- measured per row, on the same rows as the quality numbers
---------------------------------------------------------------------------
The quantity MISA reduces is the number of per-query indexer head-token
products.  For a single query row with *actual* causal prefix nv and *actual*
candidate-set size |Omega|:

    DSA          64 nv
    MISA         h nv + 64 ceil(nv/1024)
    MISA-dagger  h nv + 64 ceil(nv/1024) + 64 |Omega|
    HISA         64 ceil(nv/128)         + 64 |Omega|
    lin1         1 nv
    lin2         1 nv                    + 64 |Omega|

Both cost and quality are accumulated **per row and averaged over exactly the
same rows**, so the Pareto plot never mixes a quality measured on 16K-64K
prefixes with a cost evaluated at a single reference length.  Two columns are
reported: ``Mprod`` = mean absolute head-token products per query (millions),
and ``cost/L`` = mean of C_t / nv_t (dimensionless, comparable to the "x L"
figures quoted in the papers).

Saturation
----------
When a row's causal prefix nv <= k', the coarse stage keeps everything and any
two-stage arm is trivially exact.  Such rows are flagged and reported
separately; the headline two-stage table uses non-saturated rows only.

Caveats
-------
* Stage-1 scores are computed in fp32 for *every* arm (MISA's routed heads and
  our folded query alike).  Production runs both in fp8; modelling that would
  need MISA's TileLang kernel, and doing it for only one side would bias the
  comparison.  Stage 2 is exact for every two-stage arm (``production_scores``).
* Only the indexer is measured.  Downstream Sparse MLA is identical across arms
  because every arm emits exactly k=2048 tokens.
* This capture suite is not MISA's LSHT subset, so absolute per-layer IoUs are
  not directly comparable to the paper's Figure 5.

Usage
  python3 analyze_misa_baseline.py [--workers 24] [--rows 32]
  # headline table, per-k' matched samples (saturated rows dropped per k')

  python3 analyze_misa_baseline.py --workers 24 --min-nv 16385 --tag matched
  # one fully matched row sample (nv > max k'), no saturated rows anywhere:
  # this is the version to quote for the cross-k' Pareto

  python3 analyze_misa_baseline.py --workers 24 --only-length 65536 \
      --min-nv 16385 --tag len64k
  # option A cross-check: a single prompt length, so cost dispersion is minimal

  python3 analyze_misa_baseline.py --smoke     # 4 files, verbose sanity checks
  python3 analyze_misa_baseline.py --plot-only [--tag matched]
  
"""

import argparse
import json
import math
import re
import time
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
FIG = REPO_ROOT / "figures"
MATCHED_CACHE = REPO_ROOT / "results/baselines/source/misa_baseline_matched.json"
RUN_DIR = REPO_ROOT / "runs/v32-proposals"

H_I = 64            # DSA indexer heads on DeepSeek-V3.2
K_FINAL = 2048      # final token budget, identical for every arm
MISA_B = 1024       # MISA router block size (paper default)
HISA_B = 128        # HISA block size (paper default)
H_ACTIVE = (4, 8, 16)          # routed heads; 8 is the paper default
KPRIME = (4096, 8192, 16384)   # coarse candidate budgets; 8192 is the paper default
NROWS = 32
MIN_NV = 0          # extra floor on the causal prefix length (see --min-nv)
RAND_SEEDS = 4      # router-ablation random subsets averaged over this many draws

SINGLE_ARMS = ["dsa_recompute", "lin1", "misaW8", "misaR8"] + [f"misa{h}" for h in H_ACTIVE]
TWO_ARMS = [f"misa2_h8_k{kp}" for kp in KPRIME] + \
           [f"lin2_k{kp}" for kp in KPRIME] + \
           [f"hisa_k{kp}" for kp in KPRIME]
ARMS = SINGLE_ARMS + TWO_ARMS

_RE_LIN2 = re.compile(r"^lin2_k(\d+)$")
_RE_MISA2 = re.compile(r"^misa2_h(\d+)_k(\d+)$")
_RE_HISA = re.compile(r"^hisa_k(\d+)$")
_RE_MISA1 = re.compile(r"^misa(?:W|R)?(\d+)$")

torch = None


def require_torch():
    """Load PyTorch only for capture recomputation, not cached plotting."""
    global torch
    if torch is None:
        import torch as torch_module

        torch = torch_module
    return torch


# --------------------------------------------------------------------------- #
# cost model: head-token products for ONE query row
# --------------------------------------------------------------------------- #
def row_cost(arm, nv, ncand=0):
    """Head-token products for one query row.

    `nv`    actual causal prefix length of this row
    `ncand` actual |Omega_t| of the coarse stage (two-stage arms only)
    """
    if arm == "dsa":
        return float(H_I * nv)
    if arm == "lin1":
        return float(nv)
    if _RE_LIN2.match(arm):
        return float(nv + H_I * ncand)
    m = _RE_MISA2.match(arm)
    if m:
        h = int(m.group(1))
        return float(h * nv + H_I * math.ceil(nv / MISA_B) + H_I * ncand)
    if _RE_HISA.match(arm):
        return float(H_I * math.ceil(nv / HISA_B) + H_I * ncand)
    m = _RE_MISA1.match(arm)
    if m:
        h = int(m.group(1))
        return float(h * nv + H_I * math.ceil(nv / MISA_B))
    return float("nan")


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def block_pool(cs, nv, B):
    """Mean-pooled keys (MISA Eq. 4 / HISA Eq. 4) for the causal prefix [0, nv).

    `cs` is the float64 prefix-sum of the full key cache, shape [N+1, D].
    Blocks are aligned to absolute positions (multiples of B) so pooled keys
    are shareable across query rows; only the final block is truncated at nv.
    """
    nb = (nv + B - 1) // B
    starts = torch.arange(nb) * B
    ends = torch.clamp(starts + B, max=nv)
    sums = cs[ends] - cs[starts]
    return (sums / (ends - starts).double()[:, None]).float(), starts, ends


def topk_set(score, k):
    return torch.topk(score, min(k, score.numel())).indices


def rerank_exact(cand, S, k):
    """Fine stage: full 64-head DSA score restricted to `cand`, keep top-k."""
    v = S[cand]
    return cand[torch.topk(v, min(k, cand.numel())).indices]


def rec_iou(sel, ref_set, k):
    a = set(sel.tolist())
    inter = len(a & ref_set)
    return inter / k, inter / max(len(a | ref_set), 1)


# --------------------------------------------------------------------------- #
# per-file worker
# --------------------------------------------------------------------------- #
def process_file(pth, verbose=False):
    require_torch()
    torch.set_num_threads(4)
    d = torch.load(pth, map_location="cpu")
    layer = int(re.search(r"layer_(\d+)", pth.name).group(1))

    q_all = d["q_index_post_rope"].float()          # [R, 64, D]
    w_all = d["index_head_weights"].float()         # [R, 64]
    k = d["k_index_post_rope_dequant"].float()      # [N, D]
    valid_all = d["valid_entry_count"].long()       # [R]
    S_all = d["production_scores"].float()          # [R, N]  <- the DSA score
    gt_all = d["production_topk_indices"].long()    # [R, 2048]

    R0, N = q_all.shape[0], k.shape[0]
    ridx = torch.linspace(0, R0 - 1, steps=min(NROWS, R0)).long().unique()

    # prefix sums once per file (float64: 65k-term accumulation in fp32 drifts)
    cs = torch.zeros(N + 1, k.shape[1], dtype=torch.float64)
    cs[1:] = torch.cumsum(k.double(), 0)

    # arm -> [(recall, iou, nv, cost), ...]
    acc = defaultdict(list)
    sat = defaultdict(list)
    gt_agree = []
    dsa_cost = []
    nvs = []

    for r in ridx.tolist():
        nv = int(valid_all[r])
        if nv < max(K_FINAL, MIN_NV):
            continue                 # IoU undefined before the prefix reaches k
        qh = q_all[r]                # [64, D]
        w = w_all[r]                 # [64]
        kv = k[:nv]
        S = S_all[r, :nv]            # exact DSA score over the causal prefix
        nvs.append(nv)
        dsa_cost.append(row_cost("dsa", nv))

        ref = topk_set(S, K_FINAL)
        ref_set = set(ref.tolist())
        prod = set(int(v) for v in gt_all[r] if 0 <= int(v) < nv)
        gt_agree.append(len(ref_set & prod) / K_FINAL)

        # ---- MISA router (Eq. 7): block-pooled per-head importance ----------
        kb, _, _ = block_pool(cs, nv, MISA_B)                  # [M, D]
        A = w[:, None] * torch.relu(qh @ kb.t())               # [64, M]
        E = A.abs().mean(1)                                    # [64]
        order_E = torch.argsort(E, descending=True)
        order_W = torch.argsort(w, descending=True)

        # ---- our folded linear stage-1 score --------------------------------
        qf = (w[:, None] * qh).sum(0)                          # [D]
        Lscore = kv @ qf                                       # [nv]

        # ---- HISA coarse pass (Eq. 5) --------------------------------------
        kb128, st128, en128 = block_pool(cs, nv, HISA_B)
        J = (w[:, None] * torch.relu(qh @ kb128.t())).sum(0)    # [M128]
        nb128 = J.numel()

        gen = torch.Generator().manual_seed(1000003 * layer + 97 * r)

        def routed_score(heads):
            hh = heads.sort().values
            return (w[hh][:, None] * torch.relu(qh[hh] @ kv.t())).sum(0)

        def rec1(arm, sel):
            """Record a single-stage arm (no candidate set)."""
            acc[arm].append((*rec_iou(sel, ref_set, K_FINAL), nv,
                             row_cost(arm, nv), 0))

        def rec2(arm, sel, ncand, saturated):
            """Record a two-stage arm, charging the *measured* |Omega_t|."""
            tgt = sat if saturated else acc
            tgt[arm].append((*rec_iou(sel, ref_set, K_FINAL), nv,
                             row_cost(arm, nv, ncand), ncand))

        # sanity arm: fp32 recomputation of the full 64-head DSA score.
        # Quantifies the capture's fp8/fp32 gap; it is NOT a method.
        S_rec = (w[:, None] * torch.relu(qh @ kv.t())).sum(0)
        acc["dsa_recompute"].append((*rec_iou(topk_set(S_rec, K_FINAL),
                                              ref_set, K_FINAL), nv,
                                     row_cost("dsa", nv), 0))
        del S_rec

        # ---- single-stage arms ---------------------------------------------
        rec1("lin1", topk_set(Lscore, K_FINAL))
        routed_cache = {}
        for h in H_ACTIVE:
            tag = f"misa{h}"
            routed_cache[tag] = routed_score(order_E[:h])
            rec1(tag, topk_set(routed_cache[tag], K_FINAL))
            # Advance the seeded stream for h=4 to preserve Figure 14's h=8 draws.
            if h != 8:
                if h == 4:
                    for _ in range(RAND_SEEDS):
                        torch.randperm(H_I, generator=gen)
                continue
            rec1("misaW8", topk_set(routed_score(order_W[:8]), K_FINAL))
            rr, ri = [], []
            for _ in range(RAND_SEEDS):
                heads = torch.randperm(H_I, generator=gen)[:h]
                a, b = rec_iou(topk_set(routed_score(heads), K_FINAL),
                               ref_set, K_FINAL)
                rr.append(a)
                ri.append(b)
            acc[f"misaR{h}"].append((float(np.mean(rr)), float(np.mean(ri)),
                                     nv, row_cost(f"misaR{h}", nv), 0))

        # ---- two-stage arms -------------------------------------------------
        for kp in KPRIME:
            saturated = nv <= kp

            cand = topk_set(routed_cache["misa8"], kp)
            rec2(f"misa2_h8_k{kp}", rerank_exact(cand, S, K_FINAL),
                 cand.numel(), saturated)

            cand = topk_set(Lscore, kp)
            rec2(f"lin2_k{kp}", rerank_exact(cand, S, K_FINAL),
                 cand.numel(), saturated)

            # HISA: top-m blocks, first and last always kept (paper, after MoBA).
            # The forced blocks make |Omega_t| > m*B, hence the measured charge.
            m = min(max(1, (kp + HISA_B - 1) // HISA_B), nb128)
            blocks = topk_set(J, m)
            blocks = torch.unique(torch.cat([
                blocks, torch.tensor([0, nb128 - 1])]))
            cand = torch.cat([torch.arange(int(st128[b]), int(en128[b]))
                              for b in blocks.tolist()])
            rec2(f"hisa_k{kp}", rerank_exact(cand, S, K_FINAL),
                 cand.numel(), nv <= cand.numel())

        if verbose:
            hb = min(max(1, (KPRIME[1] + HISA_B - 1) // HISA_B), nb128)
            bl = torch.unique(torch.cat([topk_set(J, hb),
                                         torch.tensor([0, nb128 - 1])]))
            print(f"  r={r:3d} nv={nv:6d} M={kb.shape[0]:3d} "
                  f"gt_agree={gt_agree[-1]:.4f}  "
                  f"hisa|Omega|={int(sum(int(en128[b]) - int(st128[b]) for b in bl.tolist())):6d} "
                  f"(nominal {min(KPRIME[1], nv):6d})\n"
                  f"        routerE_top8={order_E[:8].tolist()}\n"
                  f"        w_top8      ={order_W[:8].tolist()} "
                  f"(overlap {len(set(order_E[:8].tolist()) & set(order_W[:8].tolist()))})",
                  flush=True)

    mm = re.match(r"prompt_(.+)_plen(\d+)$", pth.parent.name)
    domain, plen = (mm.group(1), int(mm.group(2))) if mm else (pth.parent.name, 0)
    row = {"layer": layer, "domain": domain, "length": plen, "file": pth.name,
           "prompt": pth.parent.name, "n_rows": len(nvs),
           "gt_agree": float(np.mean(gt_agree)) if gt_agree else float("nan"),
           "nv_mean": float(np.mean(nvs)) if nvs else float("nan"),
           "dsa_cost": float(np.mean(dsa_cost)) if dsa_cost else float("nan"),
           "dsa_costrel": float(H_I)}
    for arm in ARMS:
        v = acc.get(arm, [])
        s = sat.get(arm, [])
        row[f"{arm}_recall"] = float(np.mean([t[0] for t in v])) if v else float("nan")
        row[f"{arm}_iou"] = float(np.mean([t[1] for t in v])) if v else float("nan")
        row[f"{arm}_n"] = len(v)
        # cost, averaged over exactly the rows the quality is averaged over.
        # cost/L is reported as the aggregate ratio mean(C_t)/mean(nv_t), so the
        # table's Mprod and cost/L columns are mutually consistent.
        row[f"{arm}_cost"] = float(np.mean([t[3] for t in v])) if v else float("nan")
        row[f"{arm}_nv"] = float(np.mean([t[2] for t in v])) if v else float("nan")
        row[f"{arm}_ncand"] = float(np.mean([t[4] for t in v])) if v else float("nan")
        if arm in TWO_ARMS:
            row[f"{arm}_sat_recall"] = float(np.mean([t[0] for t in s])) if s else float("nan")
            row[f"{arm}_sat_n"] = len(s)
    return row


def _worker(p):
    return process_file(p)


# --------------------------------------------------------------------------- #
def wmean(rows, key, nkey):
    """Row-count-weighted mean over per-file records (files differ in #rows)."""
    num = den = 0.0
    for r in rows:
        v, n = r.get(key), r.get(nkey, 0)
        if v is None or n == 0 or not np.isfinite(v):
            continue
        num += v * n
        den += n
    return num / den if den else float("nan")


def costrel(rows, arm):
    """Aggregate cost in units of L: mean(C_t) / mean(nv_t) on the same rows."""
    c = wmean(rows, f"{arm}_cost", f"{arm}_n")
    nv = wmean(rows, f"{arm}_nv", f"{arm}_n")
    return c / nv if nv else float("nan")


def main():
    import matplotlib

    matplotlib.use("Agg")
    matplotlib.rcParams.update({
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })
    import matplotlib.pyplot as plt

    global NROWS, MIN_NV
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--rows", type=int, default=NROWS)
    ap.add_argument("--plot-only", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--min-nv", type=int, default=0,
                    help="drop query rows whose causal prefix is shorter than "
                         "this; set to max(KPRIME)+1 for a Pareto plot on a "
                         "single fully matched row sample (no saturated rows)")
    ap.add_argument("--only-length", type=int, default=0,
                    help="restrict to a single prompt length (option A: "
                         "minimises cost dispersion inside the sample)")
    ap.add_argument("--tag", default="",
                    help="suffix for the output json / figures")
    ap.add_argument("--capture-root", type=Path, default=REPO_ROOT / "data/dsv32_diverse_capture")
    ap.add_argument("--output", type=Path, help="raw result path, or input cache for --plot-only")
    ap.add_argument("--figure-dir", type=Path)
    args = ap.parse_args()
    if args.plot_only and args.smoke:
        ap.error("--plot-only and --smoke are mutually exclusive")
    cap = args.capture_root
    out = args.output or (MATCHED_CACHE if args.plot_only else RUN_DIR / "proposals.json")
    fig_dir = args.figure_dir or (FIG if args.plot_only else RUN_DIR / "figures")
    NROWS = args.rows
    MIN_NV = args.min_nv
    if args.tag and not out.stem.endswith(f"_{args.tag}"):
        out = out.with_name(f"{out.stem}_{args.tag}.json")
    if not args.plot_only and out.resolve() == MATCHED_CACHE.resolve():
        ap.error("use a separate --output for raw proposals; rebuild the paper cache with the proposals stage")
    fig_dir.mkdir(parents=True, exist_ok=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    suf = (
        f"_{args.tag}"
        if args.tag
        else ("_matched" if out.stem.endswith("_matched") else "")
    )

    if args.smoke:
        paths = [
            cap / "prompt_books_plen065536" / "layer_010.csa.rank000.pt",
            cap / "prompt_books_plen065536" / "layer_040.csa.rank000.pt",
            cap / "prompt_code_repo_plen032768" / "layer_010.csa.rank000.pt",
            cap / "prompt_books_plen008192" / "layer_010.csa.rank000.pt",
        ]
        rows = []
        for p in paths:
            print(f"== {p.parent.name}/{p.name}", flush=True)
            rows.append(process_file(p, verbose=True))
    elif not args.plot_only:
        paths = sorted(cap.glob("prompt_*/layer_*.csa.rank000.pt"))
        if args.only_length:
            paths = [p for p in paths
                     if p.parent.name.endswith(f"plen{args.only_length:06d}")]
        if not paths:
            ap.error(f"no matching capture files under {cap}")
        print(f"{len(paths)} capture files", flush=True)
        t0 = time.time()
        rows = []
        with Pool(args.workers) as pool:
            for i, rec in enumerate(pool.imap_unordered(_worker, paths,
                                                        chunksize=2)):
                rows.append(rec)
                if (i + 1) % 200 == 0:
                    print(f"[{i+1}/{len(paths)}] {time.time()-t0:.0f}s",
                          flush=True)
        out.write_text(json.dumps({"per_file": rows}))
        print("saved", out)
    else:
        rows = json.loads(out.read_text())["per_file"]

    nv_bar = wmean(rows, "nv_mean", "n_rows")
    if not np.isfinite(nv_bar):
        # The compact release cache drops redundant capture diagnostics but
        # retains the same row-weighted prefix statistic for every arm.
        nv_bar = wmean(rows, "lin1_nv", "lin1_n")
    gt_agree = wmean(rows, "gt_agree", "n_rows")
    if np.isfinite(gt_agree):
        print(f"\nreference-set self-consistency: TopK(production_scores,2048) "
              f"vs production_topk_indices = {gt_agree:.4f}")
    print(f"mean causal prefix over the retained rows: nv = {nv_bar:.0f}")
    print("cost is MEASURED per row (actual nv, actual |Omega_t|) and averaged "
          "over exactly the rows each arm's quality is averaged over.")
    print(f"  Mprod  = mean head-token products per query, millions "
          f"(DSA = {H_I * nv_bar / 1e6:.2f})")
    print(f"  cost/L = mean(C_t) / mean(nv_t)                 (DSA = {H_I:.2f})")
    print("  |Omega| = mean measured candidate-set size (nominal k' in "
          "parentheses); HISA exceeds it via the forced first/last blocks")

    hdr = "|Omega|"
    print(f"\n{'arm':18s} {'Mprod':>8s} {'cost/L':>7s} {'recall':>8s} "
          f"{'IoU':>8s} {hdr:>16s} {'rows':>7s} {'sat.rows':>8s}")
    print("-" * 92)
    available_arms = [
        arm for arm in ARMS
        if sum(r.get(f"{arm}_n", 0) for r in rows) > 0
    ]
    for arm in available_arms:
        rec = wmean(rows, f"{arm}_recall", f"{arm}_n")
        iou = wmean(rows, f"{arm}_iou", f"{arm}_n")
        cab = wmean(rows, f"{arm}_cost", f"{arm}_n")
        crl = costrel(rows, arm)
        nca = wmean(rows, f"{arm}_ncand", f"{arm}_n")
        n = sum(r.get(f"{arm}_n", 0) for r in rows)
        ns = sum(r.get(f"{arm}_sat_n", 0) for r in rows)
        cs_ = f"{cab/1e6:8.2f}" if np.isfinite(cab) else "       -"
        cr_ = f"{crl:7.2f}" if np.isfinite(crl) else "      -"
        if arm in TWO_ARMS and np.isfinite(nca) and nca > 0:
            kp = int(arm.rsplit("_k", 1)[1])
            om_s = f"{nca:8.0f} ({kp})"
        else:
            om_s = f"{'-':>16s}"
        print(f"{arm:18s} {cs_} {cr_} {rec:8.4f} {iou:8.4f} {om_s:>16s} "
              f"{n:7d} {(str(ns) if arm in TWO_ARMS else '-'):>8s}")

    layers = sorted({r["layer"] for r in rows})
    # ---------------- figures ----------------
    def by_layer(arm):
        return [wmean([r for r in rows if r["layer"] == l],
                      f"{arm}_iou", f"{arm}_n") for l in layers]

    main_style = [
        ("lin2_k8192", "#7c3aed", "-", "ours: folded-linear -> 8192 -> 64-head rerank"),
        ("misa2_h8_k8192", "#dc2626", "-", "MISA$^\\dagger$ (h=8, k'=8192)"),
        ("hisa_k8192", "#f59e0b", "-", "HISA (B=128, m=64)"),
        ("lin1", "#7c3aed", "--", "ours: folded-linear single stage"),
        ("misa8", "#dc2626", "--", "MISA (h=8, single stage)"),
        ("misaW8", "#9ca3af", ":", "route by w (MISA abl. a)"),
        ("misaR8", "#4b5563", ":", "route randomly (h=8)"),
    ]

    fig, ax = plt.subplots(figsize=(7.5, 5.2))
    for arm, c, ls, lab in main_style:
        ax.plot(layers, by_layer(arm), ls, color=c, lw=1.7, label=lab)
    ax.set_xlabel("indexer layer")
    ax.set_ylabel("IoU with DSA Top-2048")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, ncol=1, loc="lower left")
    fig.suptitle("MISA / MISA$^\\dagger$ / HISA vs folded Linear Indexer -- "
                 "V3.2 diverse capture", fontsize=10)
    fig.tight_layout()
    fig.savefig(fig_dir / f"fig_misa_baseline{suf}.pdf")
    print("saved", fig_dir / f"fig_misa_baseline{suf}.pdf")

    # Figure 6(b): retrieval versus normalized scoring compute.
    from matplotlib.lines import Line2D
    fig2, ax = plt.subplots(figsize=(6.4, 4.8))

    def tag_for(gi, arm):
        if gi in (0, 2, 4):                     # two-stage arms -> k' in K
            return f"{int(arm.rsplit('_k', 1)[1]) // 1024}K"
        if gi == 3:                             # single-stage MISA -> h
            return "h=" + re.search(r"(\d+)$", arm).group(1)
        return None

    groups = [
        # (label, arms, color, marker, annotation offset)
        ("Linear Indexer + refine",
         [f"lin2_k{kp}" for kp in KPRIME], "#7c3aed", "D", (5, 6)),
        ("Linear Indexer, direct", ["lin1"], "#a78bfa", "v", None),
        ("MISA$^\\dagger$",
         [f"misa2_h8_k{kp}" for kp in KPRIME], "#dc2626", "o", (5, 6)),
        ("MISA", [f"misa{h}" for h in H_ACTIVE], "#f472b6", "s", (-10, 9)),
        ("HISA", [f"hisa_k{kp}" for kp in KPRIME], "#f59e0b", "^", (5, -15)),
    ]
    # default operating points compared in the main text (k' = 8192)
    emph = {f"lin2_k{KPRIME[1]}", f"misa2_h8_k{KPRIME[1]}",
            f"hisa_k{KPRIME[1]}"}
    # per-arm annotation offsets
    off_ovr = {
        f"lin2_k{KPRIME[0]}": (5, 12),          # ours 4K: clear of its line
        f"misa2_h8_k{KPRIME[0]}": (-12, 8),     # MISA-dagger 4K: up-left
        f"hisa_k{KPRIME[0]}": (-14, 13),        # HISA 4K: up-left, clear of
                                                # the MISA single-stage line
        f"hisa_k{KPRIME[1]}": (8, -14),         # HISA 8K: down-right (clear of
                                                # MISA-dagger 4K label)
        f"lin2_k{KPRIME[2]}": (5, 1),           # ours 16K: hug the point so
                                                # the label stays inside the
                                                # top edge
        f"misa2_h8_k{KPRIME[2]}": (5, 1),       # MISA-dagger 16K: same
    }
    for gi, (lab, arms, c, mk, off) in enumerate(groups):
        xs = [costrel(rows, a) for a in arms]
        ys = [wmean(rows, f"{a}_iou", f"{a}_n") for a in arms]
        if len(arms) > 1:
            ax.plot(xs, ys, "-", color=c, lw=1.3, alpha=0.9, zorder=3)
        for a, x, y in zip(arms, xs, ys):
            e = a in emph
            ax.plot([x], [y], mk, color=c, ms=11 if e else 7.5,
                    mec="black" if e else c, mew=1.3 if e else 0.8,
                    zorder=6 if e else 4)
            tag = tag_for(gi, a)
            if tag is not None and np.isfinite(x) and np.isfinite(y):
                ax.annotate(tag, (x, y), fontsize=7.5,
                            xytext=off_ovr.get(a, off),
                            textcoords="offset points", color=c, zorder=7)

    # label the direct single-stage point and connect it to its first refine
    # point (k' = 4K) so the reader reads the family as direct -> +refine
    xd = costrel(rows, "lin1")
    yd = wmean(rows, "lin1_iou", "lin1_n")
    x4 = costrel(rows, f"lin2_k{KPRIME[0]}")
    y4 = wmean(rows, f"lin2_k{KPRIME[0]}_iou", f"lin2_k{KPRIME[0]}_n")
    if all(np.isfinite(v) for v in (xd, yd, x4, y4)):
        ax.plot([xd, x4], [yd, y4], "--", color="#a78bfa", lw=1.0,
                alpha=0.5, zorder=2)
        ax.annotate("direct", (xd, yd), fontsize=7.5, xytext=(7, -12),
                    textcoords="offset points", color="#a78bfa", zorder=7)

    handles = []
    for lab, arms, c, mk, _ in groups:
        any_emph = any(a in emph for a in arms)
        handles.append(Line2D(
            [0], [0], color=c, marker=mk,
            ls="-" if len(arms) > 1 else "none", lw=1.3, ms=8,
            mfc=c, mec="black" if any_emph else c,
            mew=1.2 if any_emph else 0.8, label=lab))

    ax.axvline(H_I, color="0.2", lw=1.0, ls="--", alpha=0.85)
    ax.text(62, 0.40, "Full DSA (64)", ha="right", va="center",
            fontsize=8.5, color="0.25")
    ax.set_xscale("log")
    ax.set_xlim(0.6, 80)
    ax.set_ylim(0.35, 1.01)
    # ax.set_xlabel("Accounted head\u2013token products / L")
    ax.set_xlabel("Indexer scoring compute\n(single-head scan = 1)")
    ax.set_ylabel("IoU with exact DSA Top-2048")
    ax.grid(True, which="major", alpha=0.22, lw=0.6)
    ax.grid(False, which="minor")
    ax.legend(handles=handles, fontsize=8.5, loc="upper left",
              framealpha=0.92)
    fig2.tight_layout()
    fig2.savefig(fig_dir / f"fig_misa_pareto{suf}.pdf")
    print("saved", fig_dir / f"fig_misa_pareto{suf}.pdf")


if __name__ == "__main__":
    main()
