#!/usr/bin/env python3
"""Phase-1 geometry analysis of the trained indexer bilinear form.

Tests the "approximate positive-definiteness on the data manifold" hypothesis:
the trained indexer Q/K bilinear form yields sign-consistent (positive) head
activations on relevant keys, so the ReLU correction term c_j = sum_h w_h*(-x_hj)+
vanishes exactly where scores are high, and the linear fold stays order-preserving.

Arms per capture file:
  trained   : captured q, w, k (post-RoPE, dequantized)
  randq     : q replaced by norm-matched uniform-sphere random directions (w kept)
  randall   : randq + w resampled by global permutation (proxy for random init)

Metrics per file:
  recall@512 of the fold scores vs production exact top-512
  signed z-margin of the bilinear form (pooled and per-head)
  E[c]/std noise ratios, fold-score z, positivity rates (marginal / conditional)

Layer-level aggregates:
  z_signed(delta) decay curves, rope/nope decomposition E[x_rope|d], E[x_nope|d]

Outputs: geometry_metrics.json + figs/*.png (matplotlib Agg, English labels).
"""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

DELTA_EDGES = np.array([0, 16, 64, 256, 1024, 4096, 16384, 65536, 1 << 62])
NB = len(DELTA_EDGES) - 1
TOPK = 512
torch = None


def require_torch():
    """Load PyTorch only for capture-level recomputation."""
    global torch
    if torch is None:
        import torch as torch_module

        torch = torch_module
    return torch


def norm_matched_random(q, gen):
    """Uniform-sphere random directions with per-(row,head) norms preserved."""
    g = torch.randn(q.shape, generator=gen)
    return q.norm(dim=-1, keepdim=True) * g / g.norm(dim=-1, keepdim=True).clamp_min(1e-12)


def topk_recall(fold_scores, gt_topk, valid_mask, k=TOPK):
    """Mean per-row recall: |topk(fold) ∩ gt_topk| / k over rows with >= k valid."""
    r, n = fold_scores.shape
    fs = fold_scores.masked_fill(~valid_mask, float("-inf"))
    top = fs.topk(k, dim=1).indices
    gtm = torch.zeros(r, n, dtype=torch.bool)
    gtm.scatter_(1, gt_topk.clamp_min(0), True)
    hit = gtm.gather(1, top).float().mean(1)
    enough = valid_mask.sum(1) >= k
    return hit[enough].mean().item() if enough.any() else float("nan"), int(enough.sum())


def process_file(path, funnel_rng=None, funnel=False, row_chunk=16):
    require_torch()
    d = torch.load(path, map_location="cpu")
    q = d["q_index_post_rope"].float()
    w = d["index_head_weights"].float()
    k = d["k_index_post_rope_dequant"].float()
    prod = d["production_scores"].float()
    prod_topk = d["production_topk_indices"].long()
    valid = d["valid_entry_count"].long()
    qpos = d["sampled_query_positions"].float()
    entry_pos = d["csa_entry_spans"][:, 1].float()  # newest token covered by entry

    R, H, D = q.shape
    N = k.shape[0]
    kr, kn = k[:, : D // 2].t().contiguous(), k[:, D // 2 :].t().contiguous()
    edges_t = torch.from_numpy(DELTA_EDGES.astype(np.float64))

    # per-head accumulators (pooled over rows and valid keys)
    sum_x = torch.zeros(H)
    sq_x = torch.zeros(H)
    n_all = torch.zeros(H)
    sum_sx = torch.zeros(H)  # sign(w)*x
    sq_sx = torch.zeros(H)
    w_sum = torch.zeros(H)
    w_sq = torch.zeros(H)
    # delta-binned accumulators [H, NB+1] (last col = invalid dump)
    b_sx = torch.zeros(H, NB + 1)
    b_sx2 = torch.zeros(H, NB + 1)
    b_xr = torch.zeros(H, NB + 1)
    b_xn = torch.zeros(H, NB + 1)
    b_n = torch.zeros(NB + 1)
    # positivity counters
    pos_cnt = torch.zeros(H)
    pos_top = torch.zeros(H)
    spos_cnt = torch.zeros(H)
    spos_top = torch.zeros(H)
    pos_cnt_rq = torch.zeros(H)
    pos_top_rq = torch.zeros(H)
    nx_sum = torch.zeros(H)  # E[(-x)+] per head
    nx_sq = torch.zeros(H)   # E[((-x)+)^2] per head
    top_tot = 0
    # structure-only coherence: ||sum_h w_h q_h|| / sum_h ||w_h q_h|| (no s/c involved)
    wq_all = w[:, :, None] * q
    coh_trained = (
        wq_all.sum(1).norm(dim=-1) / wq_all.norm(dim=-1).sum(1).clamp_min(1e-12)
    ).mean().item()
    coh_rq_chunks = []
    # scalar margins
    row_zfold = []
    row_corr_all = []
    row_corr_top = []
    row_resid_all = []
    row_resid_top = []
    row_sc_corr = []
    row_mean_c = []
    row_mean_s = []
    rec = {"trained": [], "randq": [], "randall": []}
    overlap_rec = []
    funnel_tr, funnel_rq = [], []

    gen = torch.Generator().manual_seed(1234)

    jrange = torch.arange(N)
    for r0 in range(0, R, row_chunk):
        r1 = min(r0 + row_chunk, R)
        qc = q[r0:r1]
        wc = w[r0:r1]
        vm = jrange[None, :] < valid[r0:r1, None]  # [r,N]
        # rope/nope split matmuls (same total FLOPs as one full matmul)
        x_r = torch.matmul(qc[..., : D // 2], kr)
        x_n = torch.matmul(qc[..., D // 2 :], kn)
        x = x_r + x_n  # [r,H,N]
        signw = torch.sign(wc)[:, :, None]
        sx = x * signw

        # scores
        qbar = (wc[:, :, None] * qc).sum(1)  # [r,D]
        s_fold = torch.matmul(qbar, k.t())
        s_exact = (wc[:, :, None] * x.clamp_min(0)).sum(1)
        corr = (wc[:, :, None] * (-x).clamp_min(0)).sum(1)  # c_j, exact = fold + c

        # recalls (ground truth = production top-k)
        gt = prod_topk[r0:r1]
        for arm, sf in (("trained", s_fold),):
            rc, _ = topk_recall(sf, gt, vm)
            rec[arm].append(rc)
        q_rnd = norm_matched_random(qc, gen)
        wqr = wc[:, :, None] * q_rnd
        coh_rq_chunks.append(
            (wqr.sum(1).norm(dim=-1) / wqr.norm(dim=-1).sum(1).clamp_min(1e-12)).mean().item()
        )
        sf_rq = torch.matmul(wqr.sum(1), k.t())
        rec["randq"].append(topk_recall(sf_rq, gt, vm)[0])
        w_perm = w.reshape(-1)[torch.randperm(w.numel(), generator=gen)].reshape(w.shape)[
            r0:r1
        ]
        sf_ra = torch.matmul((w_perm[:, :, None] * q_rnd).sum(1), k.t())
        rec["randall"].append(topk_recall(sf_ra, gt, vm)[0])
        # sanity: recomputed exact vs production topk
        overlap_rec.append(topk_recall(s_exact, gt, vm)[0])

        # per-row margins
        for i in range(r1 - r0):
            m = vm[i]
            if m.sum() < TOPK:
                continue
            sj = prod[r0 + i][m].double()
            cj = corr[i][m].double()
            fj = s_fold[i][m].double()
            sd_s = sj.std().clamp_min(1e-12)
            row_zfold.append((fj.mean() / fj.std().clamp_min(1e-12)).item())
            row_corr_all.append((cj.std() / sd_s).item())
            row_mean_c.append((cj.mean() / sd_s).item())
            row_mean_s.append((sj.mean() / sd_s).item())
            sc = ((sj - sj.mean()) * (cj - cj.mean())).mean() / (sj.std() * cj.std()).clamp_min(1e-18)
            row_sc_corr.append(sc.item())
            beta = (((sj - sj.mean()) * (cj - cj.mean())).mean() / sj.var().clamp_min(1e-18)).item()
            resid = cj - (cj.mean() + beta * (sj - sj.mean()))
            row_resid_all.append((resid.std() / sd_s).item())
            top_mask = torch.zeros(N, dtype=torch.bool)
            top_mask[gt[i][gt[i] >= 0]] = True
            tm = top_mask[m]
            if tm.sum() >= 64:
                row_corr_top.append((cj[tm].std() / sd_s).item())
                row_resid_top.append((resid[tm].std() / sd_s).item())

        # delta-bin accumulation via index_add
        delta = (qpos[r0:r1, None] - entry_pos[None, :]).clamp_min(0)
        binid = torch.searchsorted(edges_t, delta.double(), right=True) - 1
        binid = torch.where(vm, binid, torch.full_like(binid, NB))
        flat_bin = binid.reshape(-1)
        r_, h_, n_ = x.shape
        b_n.index_add_(0, flat_bin, torch.ones_like(flat_bin, dtype=torch.float))
        for mat, acc in ((sx, b_sx), (x_r * signw, b_xr), (x_n * signw, b_xn)):
            f = mat.permute(1, 0, 2).reshape(h_, r_ * n_)
            acc.index_add_(1, flat_bin, f)
        f2 = (sx * sx).permute(1, 0, 2).reshape(h_, r_ * n_)
        b_sx2.index_add_(1, flat_bin, f2)

        # pooled per-head moments
        v3 = vm[:, None, :]
        n_all += v3.sum((0, 2)).float()
        sum_x += (x * v3).sum((0, 2))
        sq_x += (x * x * v3).sum((0, 2))
        sum_sx += (sx * v3).sum((0, 2))
        sq_sx += (sx * sx * v3).sum((0, 2))
        w_sum += wc.sum(0)
        w_sq += (wc * wc).sum(0)

        # positivity
        gtm = torch.zeros(r1 - r0, N, dtype=torch.bool)
        gtm.scatter_(1, gt.clamp_min(0), True)
        gtm &= vm
        top_tot += int(gtm.sum())
        pos_cnt += ((x > 0) & v3).sum((0, 2)).float()
        pos_top += ((x > 0) & gtm[:, None, :]).sum((0, 2)).float()
        spos_cnt += ((sx > 0) & v3).sum((0, 2)).float()
        spos_top += ((sx > 0) & gtm[:, None, :]).sum((0, 2)).float()
        x_rq = torch.matmul(q_rnd, k.t())
        pos_cnt_rq += ((x_rq > 0) & v3).sum((0, 2)).float()
        pos_top_rq += ((x_rq > 0) & gtm[:, None, :]).sum((0, 2)).float()
        del x_rq
        nxm = (-x).clamp_min(0)
        nx_sum += (nxm * v3).sum((0, 2))
        nx_sq += (nxm * nxm * v3).sum((0, 2))
        del nxm

        if funnel:
            take_uniform = 256
            for i in range(r1 - r0):
                m = vm[i]
                nv = int(m.sum())
                if nv < TOPK:
                    continue
                idx_v = jrange[m]
                sel_u = idx_v[torch.randperm(nv, generator=gen)[:take_uniform]]
                sel_t = gt[i][gt[i] >= 0]
                for sel, istop in ((sel_u, 0), (sel_t, 1)):
                    sj = prod[r0 + i][sel].double()
                    mu, sd = sj.mean(), sj.std().clamp_min(1e-9)
                    funnel_tr.append(
                        torch.stack(
                            [
                                ((sj - mu) / sd).float(),
                                (corr[i][sel] / sd).float(),
                                torch.full((len(sel),), float(istop)),
                            ],
                            1,
                        )
                    )
                if funnel_rng is not None:  # randq arm: recompute x for random q
                    xq = torch.matmul(q_rnd[i : i + 1], k.t())[0]  # [H,N]
                    cq = (wc[i, :, None] * (-xq).clamp_min(0)).sum(0)
                    sq = (wc[i, :, None] * xq.clamp_min(0)).sum(0)
                    for sel in (sel_u, sel_t):
                        s = sq[sel].double()
                        mu, sd = s.mean(), s.std().clamp_min(1e-9)
                        funnel_rq.append(
                            torch.stack(
                                [((s - mu) / sd).float(), (cq[sel] / sd).float()], 1
                            )
                        )

        del x, sx, x_r, x_n, s_fold, s_exact, corr

    layer = d["layer_prefix"].split(".")[2]
    out = {
        "layer": int(layer),
        "prompt": d["prompt_id"],
        "recall_trained": float(np.nanmean(rec["trained"])),
        "recall_randq": float(np.nanmean(rec["randq"])),
        "recall_randall": float(np.nanmean(rec["randall"])),
        "overlap_recomputed_exact_vs_prod": float(np.nanmean(overlap_rec)),
        "coh_trained": coh_trained,
        "coh_randq": float(np.mean(coh_rq_chunks)),
        "m_zfold": float(np.mean(row_zfold)),
        "m_corr_all": float(np.mean(row_corr_all)),
        "m_corr_top": float(np.mean(row_corr_top)) if row_corr_top else float("nan"),
        "m_resid_all": float(np.mean(row_resid_all)),
        "m_resid_top": float(np.mean(row_resid_top)) if row_resid_top else float("nan"),
        "m_sc_corr": float(np.mean(row_sc_corr)),
        "m_mean_c": float(np.mean(row_mean_c)),
        "m_mean_s": float(np.mean(row_mean_s)),
        "pos_marginal": (pos_cnt / n_all.clamp_min(1)).tolist(),
        "pos_top": (pos_top / max(top_tot, 1)).tolist(),
        "spos_marginal": (spos_cnt / n_all.clamp_min(1)).tolist(),
        "spos_top": (spos_top / max(top_tot, 1)).tolist(),
        "pos_marginal_rq": (pos_cnt_rq / n_all.clamp_min(1)).tolist(),
        "pos_top_rq": (pos_top_rq / max(top_tot, 1)).tolist(),
        "w_mean": (w_sum / R).tolist(),
        "mean_nx": (nx_sum / n_all.clamp_min(1)).tolist(),
        "var_nx": (
            nx_sq / n_all.clamp_min(1) - (nx_sum / n_all.clamp_min(1)) ** 2
        ).clamp_min(0).tolist(),
        "sum_x": sum_x.tolist(),
        "sq_x": sq_x.tolist(),
        "n_all": n_all.tolist(),
        "sum_sx": sum_sx.tolist(),
        "sq_sx": sq_sx.tolist(),
        "b_sx": b_sx[:, :NB].tolist(),
        "b_sx2": b_sx2[:, :NB].tolist(),
        "b_xr": b_xr[:, :NB].tolist(),
        "b_xn": b_xn[:, :NB].tolist(),
        "b_n": b_n[:NB].tolist(),
    }
    ft = torch.cat(funnel_tr) if funnel_tr else None
    fq = torch.cat(funnel_rq) if funnel_rq else None
    return out, ft, fq


def signed_z(sum_sx, sq_sx, n):
    mu = sum_sx / np.maximum(n, 1)
    var = sq_sx / np.maximum(n, 1) - mu * mu
    return mu / np.sqrt(np.maximum(var, 1e-12))


def main():
    ap = argparse.ArgumentParser()
    repo_root = Path(__file__).resolve().parents[2]
    ap.add_argument("--capture-dir", default=str(repo_root / "data/dsv4_64k_capture_pilot_v2"))
    ap.add_argument("--out-json", default=str(repo_root / "results/mechanism/geometry_metrics.json"))
    ap.add_argument("--fig-dir", default=str(repo_root / "figures"))
    ap.add_argument("--funnel-layers", default="12,22,38")
    ap.add_argument("--funnel-prompt", default="prompt_00")
    ap.add_argument("--only-prompt", default=None)
    ap.add_argument("--plot-only", action="store_true")
    args = ap.parse_args()

    fig_dir = Path(args.fig_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)

    if args.plot_only:
        metrics = json.loads(Path(args.out_json).read_text())
        funnel_data = {}
        funnel_path = fig_dir / "funnel_data.npz"
        if funnel_path.is_file():
            cached = np.load(funnel_path)
            for name in cached.files:
                if not name.endswith("_tr"):
                    continue
                layer = int(name.removeprefix("layer_").removesuffix("_tr"))
                rq_name = f"layer_{layer}_rq"
                funnel_data[layer] = (
                    cached[name], cached[rq_name] if rq_name in cached else None
                )
        make_figures(metrics, funnel_data, fig_dir)
        print("figures done", flush=True)
        return

    funnel_layers = {int(v) for v in args.funnel_layers.split(",")}
    paths = sorted(Path(args.capture_dir).glob("prompt_*/layer_*.csa.rank000.pt"))
    if args.only_prompt:
        paths = [p for p in paths if args.only_prompt in str(p)]
    print(f"{len(paths)} capture files", flush=True)

    files = []
    funnel_data = {}
    t0 = time.time()
    for i, p in enumerate(paths):
        layer = int(p.name.split("_")[1].split(".")[0])
        do_funnel = layer in funnel_layers and args.funnel_prompt in str(p)
        stats, ft, fq = process_file(p, funnel_rng=True if do_funnel else None, funnel=do_funnel)
        files.append(stats)
        if do_funnel and ft is not None:
            funnel_data[layer] = (ft.numpy(), fq.numpy() if fq is not None else None)
        if (i + 1) % 10 == 0 or i + 1 == len(paths):
            el = time.time() - t0
            print(f"[{i+1}/{len(paths)}] {el:.0f}s elapsed, eta {el/(i+1)*(len(paths)-i-1):.0f}s", flush=True)

    layers = sorted({f["layer"] for f in files})
    # aggregate delta-binned stats per layer across prompts
    per_layer = {}
    for layer in layers:
        fs = [f for f in files if f["layer"] == layer]
        b_sx = np.sum([np.array(f["b_sx"]) for f in fs], 0)
        b_sx2 = np.sum([np.array(f["b_sx2"]) for f in fs], 0)
        b_xr = np.sum([np.array(f["b_xr"]) for f in fs], 0)
        b_xn = np.sum([np.array(f["b_xn"]) for f in fs], 0)
        b_n = np.sum([np.array(f["b_n"]) for f in fs], 0)
        sum_sx = np.sum([np.array(f["sum_sx"]) for f in fs], 0)
        sq_sx = np.sum([np.array(f["sq_sx"]) for f in fs], 0)
        n_all = np.sum([np.array(f["n_all"]) for f in fs], 0)
        w_mean = np.mean([np.array(f["w_mean"]) for f in fs], 0)
        w_abs = np.abs(w_mean)
        w_abs = w_abs / max(w_abs.sum(), 1e-12)
        z_hb = signed_z(b_sx, b_sx2, b_n[None, :])  # [H,NB]
        z_delta = (w_abs[:, None] * z_hb).sum(0)
        z_pooled_h = signed_z(sum_sx, sq_sx, n_all)
        z_pooled = float((w_abs * z_pooled_h).sum())
        ex_rope = (w_abs[:, None] * (b_xr / np.maximum(b_n[None, :], 1))).sum(0)
        ex_nope = (w_abs[:, None] * (b_xn / np.maximum(b_n[None, :], 1))).sum(0)
        per_layer[layer] = {
            "z_delta": z_delta.tolist(),
            "z_pooled_signed": z_pooled,
            "ex_rope": ex_rope.tolist(),
            "ex_nope": ex_nope.tolist(),
            "b_n": b_n.tolist(),
            "recall_trained": [f["recall_trained"] for f in fs],
            "recall_randq": [f["recall_randq"] for f in fs],
            "recall_randall": [f["recall_randall"] for f in fs],
        }

    # scatter arrays
    def arr(key):
        return np.array([f[key] for f in files], dtype=float)

    scatter = {
        "layer": [f["layer"] for f in files],
        "recall": arr("recall_trained").tolist(),
        "recall_randq": arr("recall_randq").tolist(),
        "m_corr_all": arr("m_corr_all").tolist(),
        "m_corr_top": arr("m_corr_top").tolist(),
        "m_resid_top": arr("m_resid_top").tolist(),
        "m_sc_corr": arr("m_sc_corr").tolist(),
        "m_mean_c": arr("m_mean_c").tolist(),
        "m_zfold": arr("m_zfold").tolist(),
        "coherence": arr("coh_trained").tolist(),
        "coh_randq": arr("coh_randq").tolist(),
        "z_pooled_signed": [
            per_layer[f["layer"]]["z_pooled_signed"] for f in files
        ],
        "spos_marginal": [
            float(np.average(f["spos_marginal"], weights=np.abs(f["w_mean"]) + 1e-12))
            for f in files
        ],
        "spos_top": [
            float(np.average(f["spos_top"], weights=np.abs(f["w_mean"]) + 1e-12))
            for f in files
        ],
    }

    # per-head positivity pooled across everything (layer,head granularity)
    head_points = []
    for f in files:
        wa = np.abs(np.array(f["w_mean"])) + 1e-12
        for h in range(64):
            head_points.append(
                (
                    f["layer"],
                    h,
                    f["spos_marginal"][h],
                    f["spos_top"][h],
                    float(wa[h]),
                    f["pos_marginal"][h],
                    f["pos_top"][h],
                )
            )

    head_points_rq = []
    for f in files:
        wa = np.abs(np.array(f["w_mean"])) + 1e-12
        for h in range(64):
            head_points_rq.append(
                (f["layer"], h, f["pos_marginal_rq"][h], f["pos_top_rq"][h], float(wa[h]))
            )

    # per-head noise budget: w_h^2 * Var((-x_h)+) and its share by head class
    head_noise = []
    for f in files:
        wa = np.abs(np.array(f["w_mean"]))
        for h in range(64):
            head_noise.append(
                (
                    f["layer"],
                    h,
                    float(wa[h]),
                    f["pos_marginal"][h],
                    f["mean_nx"][h],
                    f["var_nx"][h],
                )
            )

    metrics = {
        "config": {
            "capture_dir": args.capture_dir,
            "topk": TOPK,
            "delta_edges": DELTA_EDGES.tolist()[: NB],
            "note": "fold scores recomputed in fp32 from dequant q/k; ground truth = production top-512; captured w includes fp8 q_scale (positive per row/head), sign preserved",
        },
        "files": [
            {k: v for k, v in f.items() if not k.startswith(("b_", "sum_", "sq_", "n_all", "pos_", "spos_", "w_mean", "mean_nx", "var_nx"))}
            for f in files
        ],
        "per_layer": {str(k): v for k, v in per_layer.items()},
        "scatter": scatter,
        "head_positivity": head_points,
        "head_positivity_randq": head_points_rq,
        "head_noise": head_noise,
    }
    Path(args.out_json).write_text(json.dumps(metrics))
    np.savez(
        Path(args.fig_dir) / "funnel_data.npz",
        **{f"layer_{l}_tr": v[0] for l, v in funnel_data.items()},
        **{f"layer_{l}_rq": v[1] for l, v in funnel_data.items() if v[1] is not None},
    )
    print(f"metrics written to {args.out_json}", flush=True)

    make_figures(metrics, funnel_data, Path(args.fig_dir))
    print("figures done", flush=True)


def make_figures(metrics, funnel_data, fig_dir):
    fig_dir.mkdir(parents=True, exist_ok=True)
    edges = np.array(metrics["config"]["delta_edges"] + [1 << 62])
    centers = np.sqrt(edges[:-1].astype(float) * np.clip(edges[1:].astype(float), 1, None))
    centers[0] = 8.0
    per_layer = {int(k): v for k, v in metrics["per_layer"].items()}
    layers = sorted(per_layer)
    cmap = plt.get_cmap("viridis")
    layer_color = {l: cmap(i / max(len(layers) - 1, 1)) for i, l in enumerate(layers)}

    # ---- fig 1: z(delta) + rope/nope decomposition ----
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    ax = axes[0]
    zs = []
    for l in layers:
        z = np.array(per_layer[l]["z_delta"])
        zs.append(z)
        ax.plot(centers[: len(z)], z, color=layer_color[l], lw=0.9, alpha=0.65)
    zm = np.nanmean(np.array(zs), 0)
    ax.plot(centers[: len(zm)], zm, color="black", lw=2.6, label="layer mean")
    ax.axhline(0, color="red", ls="--", lw=1.2, label="random init (z=0)")
    ax.axhline(1, color="gray", ls=":", lw=1)
    ax.set_xscale("log", base=2)
    ax.set_xlabel(r"distance $\delta$ = query pos − key entry end (tokens)")
    ax.set_ylabel(r"signed z-margin  $\mathbb{E}[\mathrm{sign}(w_h)x_h]/\sigma$  ($|w|$-weighted)")
    ax.set_title("Trained bilinear form: positivity margin vs distance")
    ax.legend()
    ax.grid(alpha=0.3)

    ax = axes[1]
    # NOTE: capture-verified layout is [nope (dims 0..63) | rope (dims 64..127)];
    # stored "ex_rope" was computed on dims 0..63 = NOPE, "ex_nope" on 64..127 = ROPE.
    nope = np.nanmean([np.array(per_layer[l]["ex_rope"]) for l in layers], 0)
    rope = np.nanmean([np.array(per_layer[l]["ex_nope"]) for l in layers], 0)
    tot = rope + nope
    for curve, name, c in ((tot, "total $x$", "black"), (rope, "rope part (dims 64..127)", "#2563eb"), (nope, "nope part (dims 0..63)", "#dc2626")):
        n0 = np.abs(curve).max()
        ax.plot(
            centers[: len(curve)],
            curve / n0,
            lw=2,
            color=c,
            label="{} (peak |E[x]|={:.3g})".format(name, n0),
        )
    ax.axhline(0, color="gray", ls=":", lw=1)
    ax.set_xscale("log", base=2)
    ax.set_xlabel(r"distance $\delta$ (tokens)")
    ax.set_ylabel(r"$\mathbb{E}[\mathrm{sign}(w_h)\,x_h\,|\,\delta]$ (self-normalized)")
    ax.set_title("RoPE vs NoPE parts of the signed expected activation")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig_z_delta.png", dpi=170)
    plt.close(fig)

    # ---- fig 2: margin vs recall scatter (126 points) ----
    sc = metrics["scatter"]
    recall = np.array(sc["recall"])
    lay = np.array(sc["layer"])
    # head polarization per file, recovered from head_positivity (ordered as files x 64)
    hp_raw = np.array(metrics["head_positivity"], dtype=float)
    n_files = len(metrics["files"])
    hp4 = hp_raw.reshape(n_files, 64, hp_raw.shape[1])
    p_h = hp4[:, :, 2]
    w_h = hp4[:, :, 4]
    polarization = (np.abs(2.0 * p_h - 1.0) * w_h).sum(1) / np.maximum(w_h.sum(1), 1e-12)
    sc["polarization"] = polarization.tolist()
    cand = [
        ("m_corr_top", r"std$(c)$/std$(s)$ on top-512 keys", True),
        ("m_resid_top", r"residual noise std$(c\!\perp\!s)/std(s)$, top-512", True),
        ("polarization", r"head polarization: $|w|$-weighted $|2p_h-1|$", False),
        ("coherence", r"coherence $\|\sum_h w_h q_h\|/\sum_h\|w_h q_h\|$ (structure-only)", False),
    ]
    fig, axes = plt.subplots(1, len(cand), figsize=(5 * len(cand), 4.6))
    try:
        from scipy.stats import spearmanr as _spr

        spearman = lambda a, b: _spr(a, b).statistic
    except Exception:
        def spearman(a, b):
            ra = np.argsort(np.argsort(a)).astype(float)
            rb = np.argsort(np.argsort(b)).astype(float)
            ra -= ra.mean()
            rb -= rb.mean()
            return float((ra * rb).sum() / np.sqrt((ra * ra).sum() * (rb * rb).sum()))

    for ax, (key, label, invert) in zip(axes, cand):
        xv = np.array(sc[key], dtype=float)
        good = ~np.isnan(xv) & ~np.isnan(recall)
        for l in layers:
            m = good & (lay == l)
            ax.scatter(xv[m], recall[m], s=22, color=layer_color[l], alpha=0.8)
        rho = spearman(xv[good], recall[good])
        ax.set_xlabel(label)
        ax.set_ylabel("fold recall@512")
        ax.set_title(f"Spearman ρ = {rho:.3f}")
        ax.grid(alpha=0.3)
    fig.suptitle("Per (layer, prompt) margin vs fold recall — 126 points, color = layer")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(fig_dir / "fig_margin_scatter.png", dpi=170)
    plt.close(fig)

    # ---- fig 3: positivity — (a) marginal signed positivity hist, (b) marginal vs conditional ----
    hp = np.array(metrics["head_positivity"], dtype=float)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))
    ax = axes[0]
    ax.hist(hp[:, 2], bins=60, alpha=0.75, color="#2563eb", label="trained (per layer,head)")
    ax.axvline(0.5, color="red", ls="--", lw=1.5, label="random (0.5)")
    wm = np.average(hp[:, 2], weights=hp[:, 4])
    ax.axvline(wm, color="black", lw=1.5, label=f"|w|-weighted mean = {wm:.3f}")
    ax.set_xlabel(r"marginal signed positivity  $P(\mathrm{sign}(w_h)\,x_h>0)$")
    ax.set_ylabel("count")
    ax.set_title("Hypothesis (a) check: is the form positive for ARBITRARY keys?")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)
    ax = axes[1]
    sc_size = 3 + 40 * hp[:, 4] / hp[:, 4].max()
    ax.scatter(hp[:, 2], hp[:, 3], s=sc_size, alpha=0.35, color="#0f766e")
    ax.plot([0, 1], [0, 1], ls="--", color="gray", lw=1)
    ax.set_xlabel(r"marginal $P(\mathrm{sign}(w_h)x_h>0)$ over all keys")
    ax.set_ylabel(r"conditional $P(\cdot>0 \mid j \in$ top-512)")
    ax.set_title("Consensus where it matters (size ∝ |w|)")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig_positivity.png", dpi=170)
    plt.close(fig)

    # ---- fig 3b: RAW (unsigned) positivity P(x_hj > 0) — literal PD check ----
    hpr = np.array(metrics["head_positivity_randq"], dtype=float)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))
    ax = axes[0]
    ax.hist(hp[:, 5], bins=60, alpha=0.75, color="#7c3aed", label="trained (per layer,head)")
    ax.hist(hpr[:, 2], bins=60, alpha=0.85, color="#f59e0b", label="rand-q (per layer,head)")
    ax.axvline(0.5, color="red", ls="--", lw=1.5, label="random theory (0.5)")
    wm_u = np.average(hp[:, 5], weights=hp[:, 4])
    wm_r = np.average(hpr[:, 2], weights=hpr[:, 4])
    ax.axvline(wm_u, color="black", lw=1.5, label=f"trained |w|-weighted mean = {wm_u:.3f}")
    ax.axvline(wm_r, color="#b45309", lw=1.5, ls=":", label=f"rand-q weighted mean = {wm_r:.3f}")
    ax.set_xlabel(r"marginal raw positivity  $P(x_{hj}>0)$")
    ax.set_ylabel("count")
    ax.set_title("Literal PD check: is $x_{hj}$ positive for ARBITRARY keys?")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    ax = axes[1]
    ax.scatter(hp[:, 5], hp[:, 6], s=sc_size, alpha=0.35, color="#7c3aed", label="trained")
    ax.scatter(hpr[:, 2], hpr[:, 3], s=14, alpha=0.5, color="#f59e0b", label="rand-q")
    ax.plot([0, 1], [0, 1], ls="--", color="gray", lw=1)
    ax.set_xlabel(r"marginal $P(x_{hj}>0)$ over all keys")
    ax.set_ylabel(r"conditional $P(x_{hj}>0 \mid j \in$ top-512)")
    ax.set_title("Raw positivity on top keys (size ∝ |w|)")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig_positivity_unsigned.png", dpi=170)
    plt.close(fig)

    # ---- fig 4: correction funnel ----
    fl = sorted(funnel_data)
    if fl:
        fig, axes = plt.subplots(2, len(fl), figsize=(5.2 * len(fl), 8.6))
        if len(fl) == 1:
            axes = axes[:, None]
        for col, l in enumerate(fl):
            tr, rq = funnel_data[l]
            for row, (data, name) in enumerate(((tr, "trained"), (rq, "rand-q"))):
                if data is None:
                    continue
                ax = axes[row, col]
                hb = ax.hexbin(data[:, 0], data[:, 1], gridsize=60, bins="log", cmap="inferno")
                ax.axhline(0, color="cyan", ls="--", lw=1)
                ax.set_xlabel(r"exact score $s_j$ (per-row z-score)")
                ax.set_ylabel(r"correction $c_j$ (units of row std)")
                ax.set_title(f"layer {l} — {name}")
        fig.suptitle("ReLU correction vs exact score: fold error vanishes on high-score keys")
        fig.tight_layout(rect=(0, 0, 1, 0.95))
        fig.savefig(fig_dir / "fig_funnel.png", dpi=170)
        plt.close(fig)

    # ---- fig 5: per-layer recall bars (which layers are low?) ----
    fig, ax = plt.subplots(figsize=(11, 4.2))
    x = np.arange(len(layers))
    rt = [np.mean(per_layer[l]["recall_trained"]) for l in layers]
    rq = [np.mean(per_layer[l]["recall_randq"]) for l in layers]
    ra = [np.mean(per_layer[l]["recall_randall"]) for l in layers]
    wd = 0.27
    ax.bar(x - wd, rt, wd, label="trained", color="#0f766e")
    ax.bar(x, rq, wd, label="rand-q", color="#94a3b8")
    ax.bar(x + wd, ra, wd, label="rand-all", color="#cbd5e1")
    ax.set_xticks(x)
    ax.set_xticklabels(layers, rotation=45)
    ax.set_ylabel("fold recall@512")
    ax.set_xlabel("layer")
    ax.set_title("Fold recall by layer: trained vs norm-matched random baselines")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig_layer_recall.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    main()
