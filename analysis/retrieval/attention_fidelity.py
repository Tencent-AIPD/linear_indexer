#!/usr/bin/env python3
"""Offline analysis of attention-mass and attention-output fidelity.

Joins per (prompt, layer):
  layer_XXX.csa.rank000.pt   (indexer capture: fold q/w/k + production top-k)
  layer_XXX.attn.rank000.pt  (core-attention capture: q_main, gathered
                              [compressed|SWA] KV, combined indices, sinks,
                              production attention output)

Definitions (rows = sampled query positions, subsampled to 32/file):
  E    = production exact Top-512 (indexer)
  C_B  = fold (linear) Top-B, B in {512, 1024, 2048, 4096}
  Ê    = exact Top-512 within C_B (refined set)
  a^E  = reference attention weights: softmax over (E ∪ SWA ∪ sink),
         scores = q_main · kv * scale (bf16 recompute)
  a^Ê  = same with Ê replacing E
  M_B  = Σ_{s ∈ E ∩ Ê} a^E_s / Σ_{s ∈ E} a^E_s
         (retained compressed-key mass; unchanged sink/SWA excluded)
  o    = Σ_s a_s · V_s, V = kv[..., :512] (MLA latent), heads concatenated

Arms: full CSA (selected ∪ SWA ∪ sink) and compressed-branch-only
(selected ∪ sink). Smoke mode additionally compares the reference o_exact
against the captured production kernel output (attn_out_prod).

Usage:
  smoke : python attention_fidelity.py --csa-dir <cap> --out <dir> --smoke
  full  : python attention_fidelity.py --csa-dir <cap> --out <dir> --workers 14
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

BUDGETS = (512, 1024, 2048, 4096)
K = 512
ROWS = 32


def _worker_init():
    torch.set_num_threads(3)


def process_pair(csa_path, attn_path):
    cd = torch.load(csa_path, map_location="cpu")
    ad = torch.load(attn_path, map_location="cpu")
    pos_c = cd["sampled_query_positions"]
    pos_a = ad["sampled_query_positions"]
    if not torch.equal(pos_c, pos_a):
        raise RuntimeError(f"row mismatch: {csa_path} vs {attn_path}")

    R = len(pos_c)
    ridx = torch.linspace(0, R - 1, steps=min(ROWS, R)).long().unique()

    # ---- indexer side: fold candidates + exact scores ----
    q = cd["q_index_post_rope"].float()[ridx]
    w = cd["index_head_weights"].float()[ridx]
    k = cd["k_index_post_rope_dequant"].float()
    E = cd["production_topk_indices"].long()[ridx]  # [r,512]
    valid = cd["valid_entry_count"].long()[ridx]
    N = k.shape[0]
    x = torch.einsum("rhd,nd->rhn", q, k)
    mask = torch.arange(N)[None, :] < valid[:, None]
    # Both scores are [r, N]; the valid mask is applied with the 2-D mask to
    # avoid broadcasting an extra singleton dim into the tensors.
    s_fold = (w[:, :, None] * x).sum(1).masked_fill(~mask, float("-inf"))
    # Mask invalid entries in the exact score as well: without this, rows with
    # n_valid < B pull padding positions into the candidate set (fold -inf
    # ties) and their unmasked exact scores evict genuine GT keys in the
    # refinement step, breaking the B-monotonicity of the refined recall.
    s_exact = (w[:, :, None] * x.clamp_min(0)).sum(1).masked_fill(
        ~mask, float("-inf")
    )

    # ---- attention side ----
    qm = ad["q_main"].float()[ridx]            # [r,H,576]
    kv = ad["kv_attn"].float()                 # [M+S,576]
    V = kv[:, :512]                            # latent values
    cc = ad["compressed_count"]
    comb = ad["combined_indices"].long()[ridx]  # [r,L]
    lens = ad["combined_lens"].long()[ridx]
    scale = ad["attention_scale"]
    sink = ad["attention_sink_logits"].float()  # [H]
    prod_out = ad.get("attn_out_prod")
    if prod_out is not None:
        prod_out = prod_out.float()[ridx]

    rows_out = []
    for i in range(len(ridx)):
        L = int(lens[i])
        sel = comb[i, :L]
        kv_sel = kv[sel]                        # [L,576]
        V_sel = V[sel]
        is_compressed = sel < cc
        entry_ids = sel[is_compressed]          # compressed entry ids
        swa_mask = ~is_compressed

        scores = (qm[i] @ kv_sel.T) * scale     # [H,L]

        # exact & refined selected sets in terms of entry ids
        e_ids = E[i][E[i] >= 0]
        n_valid = int(valid[i])
        if n_valid < K:
            continue
        sf = s_fold[i].masked_fill(torch.arange(N) >= n_valid, float("-inf"))
        se = s_exact[i]

        e_mask_sel = torch.zeros(L, dtype=torch.bool)
        # map: entry id -> position(s) in sel (compressed entries unique)
        pos_in_sel = {int(v): j for j, v in enumerate(entry_ids.tolist())}
        e_pos = torch.tensor([pos_in_sel[int(v)] for v in e_ids.tolist()
                              if int(v) in pos_in_sel], dtype=torch.long)

        def softmax_masked(allowed):
            sc = scores.masked_fill(~allowed[None, :], float("-inf"))
            denom = sc.exp().sum(1) + sink.exp()
            return sc.exp() / denom[:, None]

        exact_only = torch.zeros(L, dtype=torch.bool)
        exact_only[e_pos] = True
        rec = {"sink": (1 - softmax_masked(exact_only).sum(1)).mean().item()}
        for B in BUDGETS:
            if B > N:
                continue
            cand = sf.topk(min(B, N)).indices
            outside_cand = torch.ones(N, dtype=torch.bool)
            outside_cand[cand] = False
            se_c = se.masked_fill(outside_cand, float("-inf"))
            hat = se_c.topk(K).indices          # refined set Ê
            inter = [int(v) for v in hat.tolist()
                     if int(v) in pos_in_sel and int(v) in set(e_ids.tolist())]
            set_recall = len(inter) / K

            hat_pos = torch.tensor([pos_in_sel[int(v)] for v in hat.tolist()
                                    if int(v) in pos_in_sel], dtype=torch.long)
            inter_pos = torch.tensor([pos_in_sel[v] for v in inter],
                                     dtype=torch.long)

            for branch in ("full", "compressed"):
                base_allowed = (swa_mask if branch == "full"
                                else torch.zeros(L, dtype=torch.bool))
                allowed_E = base_allowed.clone()
                allowed_E[e_pos] = True
                allowed_H = base_allowed.clone()
                allowed_H[hat_pos] = True
                aE = softmax_masked(allowed_E)
                aH = softmax_masked(allowed_H)

                if len(inter_pos):
                    retained = aE[:, inter_pos].sum(1)
                    exact_key_mass = aE[:, e_pos].sum(1).clamp_min(1e-12)
                    mass = (retained / exact_key_mass).mean().item()
                else:
                    mass = 0.0
                oE = torch.einsum("hl,ld->hd", aE, V_sel)
                oH = torch.einsum("hl,ld->hd", aH, V_sel)
                cos = torch.nn.functional.cosine_similarity(
                    oE.flatten(), oH.flatten(), dim=0).item()
                rel = ((oH - oE).norm()
                       / oE.norm().clamp_min(1e-12)).item()
                rec[f"{branch}/B{B}"] = {
                    "set_recall": set_recall, "mass": mass,
                    "cos": cos, "relerr": rel}

        # smoke: reference o_exact (full branch, B-independent E set) vs prod
        if prod_out is not None:
            allowed_E = swa_mask.clone()
            allowed_E[e_pos] = True
            aE = softmax_masked(allowed_E)
            o_ref = torch.einsum("hl,ld->hd", aE, V_sel)
            rec["_smoke_cos_prod"] = torch.nn.functional.cosine_similarity(
                o_ref.flatten(), prod_out[i].flatten(), dim=0).item()
            rec["_smoke_rel_prod"] = (
                (o_ref.flatten() - prod_out[i].flatten()).norm()
                / prod_out[i].flatten().norm().clamp_min(1e-12)).item()
        rows_out.append(rec)

    # aggregate rows -> per file per (branch, B)
    out = {"queries_sampled": len(ridx), "queries_valid": len(rows_out)}
    if rows_out:
        out["reference_sink_mass"] = float(np.mean([r["sink"] for r in rows_out]))
    for branch in ("full", "compressed"):
        for B in BUDGETS:
            key = f"{branch}/B{B}"
            vals = [r[key] for r in rows_out if key in r]
            if not vals:
                continue
            out[f"{branch}_B{B}_set_recall"] = float(np.mean([v["set_recall"] for v in vals]))
            out[f"{branch}_B{B}_mass"] = float(np.mean([v["mass"] for v in vals]))
            out[f"{branch}_B{B}_cos"] = float(np.mean([v["cos"] for v in vals]))
            out[f"{branch}_B{B}_relerr"] = float(np.mean([v["relerr"] for v in vals]))
            out[f"{branch}_B{B}_cos_p5"] = float(np.percentile([v["cos"] for v in vals], 5))
            out[f"{branch}_B{B}_mass_p5"] = float(np.percentile([v["mass"] for v in vals], 5))
    sp = [r["_smoke_cos_prod"] for r in rows_out if "_smoke_cos_prod" in r]
    sr = [r["_smoke_rel_prod"] for r in rows_out if "_smoke_rel_prod" in r]
    if sp:
        out["smoke_cos_prod"] = float(np.mean(sp))
        out["smoke_rel_prod"] = float(np.mean(sr))
    return out


def _run_task(task):
    csa_path, attn_path, domain, length, layer = task
    m = process_pair(csa_path, attn_path)
    m.update(domain=domain, length=length, layer=layer)
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csa-dir", required=True,
                    help="capture root containing both .csa. and .attn. files")
    ap.add_argument("--out", required=True)
    ap.add_argument("--length", type=int, help="restrict to this context length")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--smoke", action="store_true",
                    help="only first prompt dir; print reference-vs-production "
                         "attention output agreement")
    args = ap.parse_args()
    root = Path(args.csa_dir)
    out_dir = Path(args.out)
    t0 = time.time()

    tasks = []
    for ddir in sorted(p for p in root.iterdir()
                       if p.is_dir() and p.name.startswith("prompt_")):
        body = ddir.name[len("prompt_"):]
        domain, plen = body.rsplit("_plen", 1)
        if args.length is not None and int(plen) != args.length:
            continue
        for csa in sorted(ddir.glob("layer_*.csa.rank000.pt")):
            layer = int(csa.name.split("_")[1].split(".")[0])
            attn = ddir / f"layer_{layer:03d}.attn.rank000.pt"
            if attn.exists():
                tasks.append((csa, attn, domain, int(plen), layer))
        if args.smoke:
            break
    print(f"{len(tasks)} (csa,attn) pairs", flush=True)

    records = []
    if args.workers > 1 and not args.smoke:
        import multiprocessing as mp

        with mp.Pool(args.workers, initializer=_worker_init) as pool:
            for m in pool.imap_unordered(_run_task, tasks, chunksize=2):
                records.append(m)
                if len(records) % 20 == 0:
                    print(f"[{time.time()-t0:7.1f}s] {len(records)}/{len(tasks)}",
                          flush=True)
    else:
        for t in tasks:
            m = _run_task(t)
            records.append(m)
            print(f"L{m['layer']:>3}: "
                  f"full_B2048 mass={m.get('full_B2048_mass', float('nan')):.4f} "
                  f"cos={m.get('full_B2048_cos', float('nan')):.4f} "
                  f"smoke_cos={m.get('smoke_cos_prod', float('nan')):.4f} "
                  f"smoke_rel={m.get('smoke_rel_prod', float('nan')):.4f}",
                  flush=True)

    out_dir.mkdir(parents=True, exist_ok=True)
    all_keys = sorted({k for r in records for k in r})
    with open(out_dir / "attention_fidelity.csv", "w", newline="") as f:
        wri = csv.DictWriter(f, fieldnames=["domain", "length", "layer"]
                             + [k for k in all_keys
                                if k not in ("domain", "length", "layer")])
        wri.writeheader()
        for r in sorted(records, key=lambda r: (r["domain"], r["length"], r["layer"])):
            wri.writerow(r)
    with open(out_dir / "attention_fidelity.json", "w") as f:
        json.dump(records, f)

    if args.smoke:
        c = np.array([r["smoke_cos_prod"] for r in records if "smoke_cos_prod" in r])
        rl = np.array([r["smoke_rel_prod"] for r in records if "smoke_rel_prod" in r])
        print(f"\nSMOKE reference-vs-production: cos mean {c.mean():.5f} "
              f"min {c.min():.5f} | relerr mean {rl.mean():.5f} max {rl.max():.5f}")
        print("(expect cos > 0.99, relerr < 0.02; otherwise the reference "
              "reconstruction is wrong — do NOT launch the full run)")
        return

    # ---- figs: mass & cos vs B/K, per layer ----
    layers = sorted({r["layer"] for r in records})
    bs = [b for b in BUDGETS]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for branch, marker in (("full", "o"), ("compressed", "s")):
        ys = [np.nanmean([r[f"{branch}_B{b}_mass"] for r in records
                          if f"{branch}_B{b}_mass" in r]) for b in bs]
        axes[0].plot([str(b) for b in bs], ys, marker=marker, label=branch)
        ys = [np.nanmean([r[f"{branch}_B{b}_cos"] for r in records
                          if f"{branch}_B{b}_cos" in r]) for b in bs]
        axes[1].plot([str(b) for b in bs], ys, marker=marker, label=branch)
    axes[0].set_title("retained compressed-key mass M_B vs B")
    axes[1].set_title("attention output cos(o_refine, o_exact) vs B")
    for ax in axes:
        ax.set_xlabel("candidate budget B (K=512)")
        ax.legend()
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "attention_fidelity_vs_budget.png", dpi=150)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    b0 = 2048
    ys = [np.nanmean([r[f"full_B{b0}_mass"] for r in records
                      if r["layer"] == l and f"full_B{b0}_mass" in r])
          for l in layers]
    axes[0].plot(layers, ys, "o-", ms=3)
    axes[0].set_title(f"mass vs layer (full CSA, B={b0})")
    ys = [np.nanmean([r[f"full_B{b0}_cos"] for r in records
                      if r["layer"] == l and f"full_B{b0}_cos" in r])
          for l in layers]
    axes[1].plot(layers, ys, "o-", ms=3)
    axes[1].set_title(f"output cos vs layer (full CSA, B={b0})")
    for ax in axes:
        ax.set_xlabel("layer")
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "attention_fidelity_vs_layer.png", dpi=150)

    # printed summary
    print(f"\ndone in {time.time()-t0:.0f}s, {len(records)} files")
    for branch in ("full", "compressed"):
        print(f"--- {branch} ---")
        print(f"{'B':>6} {'n_files':>7} {'set_recall':>10} {'mass':>7} "
              f"{'cos':>7} {'relerr':>8}")
        for b in bs:
            v = [r for r in records if f"{branch}_B{b}_mass" in r]
            if not v:
                continue
            print(f"{b:>6} {len(v):>7} "
                  f"{np.mean([r[f'{branch}_B{b}_set_recall'] for r in v]):>10.4f} "
                  f"{np.mean([r[f'{branch}_B{b}_mass'] for r in v]):>7.4f} "
                  f"{np.mean([r[f'{branch}_B{b}_cos'] for r in v]):>7.4f} "
                  f"{np.mean([r[f'{branch}_B{b}_relerr'] for r in v]):>8.5f}")

    # Common-subset sweep: only files with N >= max(B) contribute to every B,
    # so the columns are directly comparable (no length confound).
    b_max = bs[-1]
    common = [r for r in records if f"full_B{b_max}_mass" in r]
    print(f"\n--- common subset (N>={b_max}, {len(common)} files) ---")
    for branch in ("full", "compressed"):
        print(f"--- {branch} ---")
        print(f"{'B':>6} {'set_recall':>10} {'mass':>7} {'cos':>7} {'relerr':>8}")
        for b in bs:
            v = [r for r in common if f"{branch}_B{b}_mass" in r]
            if not v:
                continue
            print(f"{b:>6} "
                  f"{np.mean([r[f'{branch}_B{b}_set_recall'] for r in v]):>10.4f} "
                  f"{np.mean([r[f'{branch}_B{b}_mass'] for r in v]):>7.4f} "
                  f"{np.mean([r[f'{branch}_B{b}_cos'] for r in v]):>7.4f} "
                  f"{np.mean([r[f'{branch}_B{b}_relerr'] for r in v]):>8.5f}")
    print("->", out_dir)


if __name__ == "__main__":
    main()
