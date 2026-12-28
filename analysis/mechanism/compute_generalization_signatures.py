#!/usr/bin/env python3
"""Mechanism-signature computation for the generalization appendix.

Signatures per capture file (32-row subsample, per-file head labels):
  recall   : direct fold recall@K vs production top-k (K = native width)
  cone     : Pr_s[cos(k_s, mu_k) > 0]
  p_polar  : fraction of heads with p_h < 0.1 or > 0.9
  a_wp     : weight-polarity anti-alignment on PD+ND heads,
             sign(w_tilde_h) == -sign(2 p_h - 1)
  rho      : per-row Spearman(C^PD, C^ND), averaged over rows
  corr_ap  : per-file Pearson corr(a_h, p_h) over 64 heads
  p_h/a_h/w_tilde per head (for group pooling and held-out labeling)

Modes:
  roots    : v4diverse (1260), base (126), v32-64K (732)
  heldout  : frozen-label evaluation on V4 diverse 64K, both directions

Usage:
  python3 compute_generalization_signatures.py roots v4diverse base v32
  python3 compute_generalization_signatures.py heldout
  python3 compute_generalization_signatures.py report
"""

import json
import re
import sys
import time
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA = REPO_ROOT / "data"
ROOTS = {
    "v4diverse": DATA / "dsv4_diverse_capture",
    "v32": DATA / "dsv32_diverse_capture",
    "base": DATA / "dsv4_base_64k_capture",
    "pilot": DATA / "dsv4_64k_capture_pilot_v2",
}
HERE = REPO_ROOT / "results/mechanism"
OUT = HERE / "generalization_signatures.json"
HELDOUT_OUT = HERE / "generalization_heldout.json"
NROWS = 32
CHUNK = 8
WORKERS = 12


def process_file(pth):
    import torch

    torch.set_num_threads(4)
    d = torch.load(pth, map_location="cpu")
    layer = int(re.search(r"layer_(\d+)", pth.name).group(1))
    q = d["q_index_post_rope"].float()
    w = d["index_head_weights"].float()
    k = d["k_index_post_rope_dequant"].float()
    valid = d["valid_entry_count"].long()
    gt = d["production_topk_indices"].long()
    K = gt.shape[1]
    N = k.shape[0]
    R = q.shape[0]
    ridx = torch.linspace(0, R - 1, steps=min(NROWS, R)).long().unique()
    q, w, gt, valid = q[ridx], w[ridx], gt[ridx], valid[ridx]
    R = len(ridx)

    mu = k.mean(0)
    mu_hat = mu / mu.norm()
    cone = float(((k @ mu_hat) > 0).float().mean())

    kt = k.t().contiguous()
    pos = torch.zeros(64)
    a_h = torch.zeros(64)
    tot = 0
    folds, vms, gts = [], [], []
    for r0 in range(0, R, CHUNK):
        rc = slice(r0, r0 + CHUNK)
        x = torch.matmul(q[rc], kt)                      # [r,64,N]
        vm = torch.arange(N)[None, :] < valid[rc, None]
        pos += ((x > 0) & vm[:, None, :]).sum((0, 2)).float()
        tot += int(vm.sum())
        qh = q[rc] / q[rc].norm(dim=-1, keepdim=True).clamp_min(1e-12)
        a_h += (qh @ mu_hat).sum(0)
        folds.append((w[rc][:, :, None] * x).sum(1))
        vms.append(vm)
        gts.append(gt[rc])
        del x
    p_h = (pos / max(tot, 1)).numpy()
    a_h = (a_h / R).numpy()
    w_tilde = (w.mean(0) / w.abs().mean(0).clamp_min(1e-12)).numpy()
    PD = np.where(p_h > 0.9)[0]
    ND = np.where(p_h < 0.1)[0]
    pol = (p_h > 0.9) | (p_h < 0.1)
    p_polar = float(pol.mean())
    a_wp = float((np.sign(w_tilde[pol]) == -np.sign(2 * p_h[pol] - 1)).mean()) \
        if pol.any() else None
    corr_ap_value = float(np.corrcoef(a_h, p_h)[0, 1])
    corr_ap = corr_ap_value if np.isfinite(corr_ap_value) else None

    # fold recall
    rec = []
    for fold, vm, gr in zip(folds, vms, gts):
        fm = fold.masked_fill(~vm, float("-inf"))
        top = fm.topk(min(K, fold.shape[1]), dim=1).indices
        for j in range(fold.shape[0]):
            if int(vm[j].sum()) < K:
                continue
            g = set(int(v) for v in gr[j] if int(v) >= 0)
            rec.append(len(g & set(top[j].tolist())) / K)
    recall = float(np.mean(rec)) if rec else None

    # co-ranking with per-file labels
    rho = []
    if len(PD) and len(ND):
        PDt, NDt = torch.tensor(PD), torch.tensor(ND)
        for r0 in range(0, R, CHUNK):
            rc = slice(r0, r0 + CHUNK)
            x = torch.matmul(q[rc], kt)
            wc = w[rc]
            cp = (x[:, PDt, :] * wc[:, PDt, None]).sum(1)
            cn = (x[:, NDt, :] * wc[:, NDt, None]).sum(1)
            for j in range(cp.shape[0]):
                nv = int(valid[r0 + j])
                if nv < K:
                    continue
                a, b = cp[j, :nv], cn[j, :nv]
                ra = torch.argsort(torch.argsort(a)).float()
                rb = torch.argsort(torch.argsort(b)).float()
                ra, rb = ra - ra.mean(), rb - rb.mean()
                den = ra.norm() * rb.norm()
                if den > 0:
                    rho.append(float((ra * rb).sum() / den))
            del x
    rho = float(np.mean(rho)) if rho else None

    # group info from path
    m2 = re.match(r"prompt_(.+)_plen(\d+)$", pth.parent.name)
    domain, plen = (m2.group(1), int(m2.group(2))) if m2 else (pth.parent.name, 0)
    return {
        "file": pth.name, "layer": layer, "domain": domain, "length": plen,
        "prompt": d.get("prompt_id", pth.parent.name),
        "recall": recall, "cone": cone, "p_polar": p_polar, "a_wp": a_wp,
        "rho": rho, "corr_ap": corr_ap,
        "p_h": p_h.tolist(), "a_h": a_h.tolist(), "w_tilde": w_tilde.tolist(),
    }


def discover(root_key, only_64k=False):
    root = ROOTS[root_key]
    tasks = []
    for pdir in sorted(root.glob("prompt_*")):
        if not pdir.is_dir():
            continue
        if only_64k and "plen065536" not in pdir.name and "_plen" in pdir.name:
            continue
        tasks.extend(sorted(pdir.glob("layer_*.csa.rank000.pt")))
    return tasks


def run_roots(keys, *, fresh=False):
    if not keys or set(keys).difference(ROOTS):
        raise ValueError(f"select capture roots from {list(ROOTS)}")
    all_rows = []
    if OUT.exists() and not fresh:
        all_rows = json.loads(OUT.read_text())
    for key in keys:
        only_64k = key == "v32"
        tasks = discover(key, only_64k=only_64k)
        if not tasks:
            raise FileNotFoundError(ROOTS[key])
        done_files = {r["file"] + r["prompt"] + str(r["layer"]) for r in all_rows
                      if r.get("root") == key}
        tasks = [t for t in tasks
                 if t.name + t.parent.name + str(int(re.search(r"layer_(\d+)", t.name).group(1)))
                 not in done_files]
        if not tasks:
            print(f"[{key}] already complete", flush=True)
            continue
        print(f"[{key}] {len(tasks)} files ...", flush=True)
        t0 = time.time()
        n = 0
        with Pool(WORKERS) as pool:
            for rec in pool.imap_unordered(process_file, tasks, chunksize=4):
                rec["root"] = key
                all_rows.append(rec)
                n += 1
                if n % 100 == 0:
                    print(f"[{key}] {n}/{len(tasks)} {time.time()-t0:.0f}s",
                          flush=True)
        OUT.write_text(json.dumps(all_rows, allow_nan=False))
        print(f"[{key}] done {n} files in {time.time()-t0:.0f}s", flush=True)
    OUT.write_text(json.dumps(all_rows, allow_nan=False))


# ---------------- held-out (frozen labels) ----------------

def process_heldout(args):
    import torch

    pth, Hp, Hn = args
    torch.set_num_threads(4)
    d = torch.load(pth, map_location="cpu")
    q = d["q_index_post_rope"].float()
    w = d["index_head_weights"].float()
    k = d["k_index_post_rope_dequant"].float()
    valid = d["valid_entry_count"].long()
    gt = d["production_topk_indices"].long()
    K = gt.shape[1]
    N = k.shape[0]
    R = q.shape[0]
    ridx = torch.linspace(0, R - 1, steps=min(NROWS, R)).long().unique()
    q, w, valid = q[ridx], w[ridx], valid[ridx]
    R = len(ridx)
    kt = k.t().contiguous()
    PDt, NDt = torch.tensor(Hp), torch.tensor(Hn)
    rho = []
    for r0 in range(0, R, CHUNK):
        rc = slice(r0, r0 + CHUNK)
        x = torch.matmul(q[rc], kt)
        wc = w[rc]
        cp = (x[:, PDt, :] * wc[:, PDt, None]).sum(1)
        cn = (x[:, NDt, :] * wc[:, NDt, None]).sum(1)
        for j in range(cp.shape[0]):
            nv = int(valid[r0 + j])
            if nv < K:
                continue
            a, b = cp[j, :nv], cn[j, :nv]
            ra = torch.argsort(torch.argsort(a)).float()
            rb = torch.argsort(torch.argsort(b)).float()
            ra, rb = ra - ra.mean(), rb - rb.mean()
            den = ra.norm() * rb.norm()
            if den > 0:
                rho.append(float((ra * rb).sum() / den))
        del x
    return float(np.mean(rho)) if rho else None


def run_heldout():
    rows = [r for r in json.loads(OUT.read_text())
            if r["root"] == "v4diverse" and r["length"] == 65536]
    domains = sorted({r["domain"] for r in rows})
    split_a = set(domains[::2])
    print(f"split A: {sorted(split_a)}\nsplit B: {[d for d in domains if d not in split_a]}",
          flush=True)

    def pooled(rows_sel, field):
        acc = defaultdict(list)
        for r in rows_sel:
            for h in range(64):
                acc[(r["layer"], h)].append(r[field][h])
        return {k: float(np.mean(v)) for k, v in acc.items()}

    results = {}
    for name, cal, ev in (("A->B", split_a, set(domains) - split_a),
                          ("B->A", set(domains) - split_a, split_a)):
        rows_cal = [r for r in rows if r["domain"] in cal]
        rows_ev = [r for r in rows if r["domain"] in ev]
        p_cal = pooled(rows_cal, "p_h")
        p_ev = pooled(rows_ev, "p_h")
        w_ev = pooled(rows_ev, "w_tilde")
        keys = sorted(p_cal)
        lab_cal = {k: (0 if p_cal[k] > 0.9 else (2 if p_cal[k] < 0.1 else 1))
                   for k in keys}
        lab_ev = {k: (0 if p_ev[k] > 0.9 else (2 if p_ev[k] < 0.1 else 1))
                  for k in keys}
        agree = float(np.mean([lab_cal[k] == lab_ev[k] for k in keys]))
        pol = [k for k in keys if lab_cal[k] != 1]
        sign_ret = float(np.mean([np.sign(2 * p_cal[k] - 1) ==
                                  np.sign(2 * p_ev[k] - 1) for k in pol]))
        flips = sum(1 for k in keys if {lab_cal[k], lab_ev[k]} == {0, 2})
        # frozen-label A_wp on eval: sign(w_ev) == -sign(polarity_cal)
        awp = float(np.mean([np.sign(w_ev[k]) == -np.sign(2 * p_cal[k] - 1)
                             for k in pol]))
        # frozen-label co-ranking on eval
        Hp = [k[1] for k in keys if lab_cal[k] == 0]
        Hn = [k[1] for k in keys if lab_cal[k] == 2]
        # labels are per (layer, head): co-ranking must use per-layer head sets
        tasks = []
        layer_heads = defaultdict(lambda: ([], []))
        for k in keys:
            layer_heads[k[0]][0].extend([k[1]] if lab_cal[k] == 0 else [])
            layer_heads[k[0]][1].extend([k[1]] if lab_cal[k] == 2 else [])
        root = ROOTS["v4diverse"]
        for r in rows_ev:
            pth = root / r["prompt"] / r["file"]
            hp, hn = layer_heads[r["layer"]]
            if hp and hn:
                tasks.append((pth, hp, hn))
        t0 = time.time()
        with Pool(WORKERS) as pool:
            rhos = pool.map(process_heldout, tasks, chunksize=4)
        valid_rhos = [value for value in rhos
                      if value is not None and np.isfinite(value)]
        rho = float(np.mean(valid_rhos)) if valid_rhos else None
        results[name] = {
            "n_eval_files": len(tasks), "label_agreement": agree,
            "sign_retention_polarized": sign_ret, "pd_nd_flips": flips,
            "a_wp_frozen": awp, "rho_frozen": rho,
            "n_polarized": len(pol),
        }
        rho_text = f"{rho:+.3f}" if rho is not None else "undefined"
        print(f"[heldout {name}] agree {agree:.3f} sign-ret {sign_ret:.3f} "
              f"flips {flips} a_wp {awp:.3f} rho {rho_text} "
              f"({time.time()-t0:.0f}s)", flush=True)
    HELDOUT_OUT.write_text(json.dumps(results, allow_nan=False))
    print("saved", HELDOUT_OUT, flush=True)


def report():
    rows = json.loads(OUT.read_text())
    def agg(sel, field):
        v = [float(r[field]) for r in sel
             if isinstance(r.get(field), (int, float))
             and np.isfinite(r[field])]
        return float(np.mean(v)) if v else float("nan")

    print("\n=== V4 diverse: mechanism vs length (12 domains pooled) ===")
    print(f"{'len':>6s} {'recall':>7s} {'cone':>7s} {'P_pol':>6s} {'A_wp':>6s} {'rho':>7s} {'corr_ap':>8s}")
    for plen in (4096, 8192, 16384, 32768, 65536):
        sel = [r for r in rows if r["root"] == "v4diverse" and r["length"] == plen]
        print(f"{plen:6d} {agg(sel,'recall'):7.3f} {agg(sel,'cone'):7.4f} "
              f"{agg(sel,'p_polar'):6.3f} {agg(sel,'a_wp'):6.3f} "
              f"{agg(sel,'rho'):+7.3f} {agg(sel,'corr_ap'):8.3f}")

    print("\n=== V4 diverse: recall by domain x length ===")
    doms = sorted({r["domain"] for r in rows if r["root"] == "v4diverse"})
    for dom in doms:
        line = " ".join(
            f"{agg([r for r in rows if r['root']=='v4diverse' and r['domain']==dom and r['length']==p], 'recall'):.3f}"
            for p in (4096, 8192, 16384, 32768, 65536))
        print(f"{dom:16s} {line}")

    print("\n=== Base vs 0731 (pilot signatures) ===")
    for key, name in (("base", "Base"),):
        sel = [r for r in rows if r["root"] == key]
        print(f"{name:8s} recall {agg(sel,'recall'):.3f} cone {agg(sel,'cone'):.4f} "
              f"P_pol {agg(sel,'p_polar'):.3f} A_wp {agg(sel,'a_wp'):.3f} "
              f"rho {agg(sel,'rho'):+.3f} corr_ap {agg(sel,'corr_ap'):.3f}")

    print("\n=== V3.2 64K (61 layers x 12 domains) ===")
    sel = [r for r in rows if r["root"] == "v32"]
    print(f"V3.2     recall@2048 {agg(sel,'recall'):.3f} cone {agg(sel,'cone'):.4f} "
          f"P_pol {agg(sel,'p_polar'):.3f} A_wp {agg(sel,'a_wp'):.3f} "
          f"rho {agg(sel,'rho'):+.3f} corr_ap {agg(sel,'corr_ap'):.3f}")

    if HELDOUT_OUT.exists():
        print("\n=== held-out ===")
        print(HELDOUT_OUT.read_text())


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "report"
    if mode == "roots":
        run_roots([k for k in sys.argv[2:] if k != "--fresh"], fresh="--fresh" in sys.argv[2:])
    elif mode == "heldout":
        run_heldout()
    else:
        report()
