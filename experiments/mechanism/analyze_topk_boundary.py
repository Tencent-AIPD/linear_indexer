#!/usr/bin/env python3
"""Frozen V4.1 capture diagnosis: near-ties versus tail-specific errors.

All score gaps are divided by the per-query exact-score standard deviation,
not the signed score mean. Positive affine calibration of L does not change
its Top-K. This analysis is descriptive, not a downstream attention test.
"""
import argparse
import hashlib
import json
import multiprocessing as mp
from pathlib import Path
import re
import time
import torch
from mixed_sign_counterfactual import safe_load, native_mask, recall, avg


def init_worker():
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)


def measure(exact, linear, k):
    exact, linear = exact.double(), linear.double()
    n = len(exact)
    order = exact.argsort(descending=True, stable=True)
    chosen = linear.topk(k, sorted=False).indices
    truth = order[:k]
    isin = torch.zeros(n, dtype=torch.bool)
    isin[truth] = True
    selected = torch.zeros(n, dtype=torch.bool)
    selected[chosen] = True
    missed = truth[~selected[truth]]
    entered = chosen[~isin[chosen]]
    ranks = torch.empty(n, dtype=torch.long)
    ranks[order] = torch.arange(1, n + 1)
    ec, lc = exact-exact.mean(), linear-linear.mean()
    sd = ec.square().mean().sqrt().clamp_min(1e-15)
    beta = (ec@lc)/(lc@lc).clamp_min(1e-30)
    residual = (beta*lc-ec)/sd
    threshold = (exact[order[k-1]]+exact[order[k]])/2
    out = dict(visible_keys=n, recall=recall(chosen, truth),
               score_corr=float(ec@lc/(ec.norm()*lc.norm()).clamp_min(1e-30)),
               affine_slope=float(beta), exact_std=float(sd),
               boundary_gap_sigma=float((exact[order[k-1]]-exact[order[k]])/sd),
               boundary_band_256_sigma=float((exact[order[k-129]]-exact[order[k+127]])/sd),
               set_score_regret_sigma=float((exact[truth].mean()-exact[chosen].mean())/sd),
               residual_rmse_all=float(residual.square().mean().sqrt()),
               residual_rmse_exact_topk=float(residual[truth].square().mean().sqrt()),
               residual_bias_exact_topk=float(residual[truth].mean()),
               linear_topk_in_exact_top2k=float((ranks[chosen]<=2*k).double().mean()),
               linear_topk_in_exact_top4k=float((ranks[chosen]<=4*k).double().mean()),
               swaps=len(missed))
    for eps in [.01, .05, .1]:
        out[f'boundary_count_{eps}_sigma'] = int(((exact-threshold).abs()<=eps*sd).sum())
    if len(missed):
        out.update(swap_gap_sigma=float((exact[missed].mean()-exact[entered].mean())/sd),
                   entered_mean_exact_rank=float(ranks[entered].double().mean()),
                   entered_median_exact_rank=float(ranks[entered].double().median()),
                   entered_within_2k=float((ranks[entered]<=2*k).double().mean()),
                   entered_within_4k=float((ranks[entered]<=4*k).double().mean()),
                   missed_mean_exact_rank=float(ranks[missed].double().mean()),
                   residual_rmse_entered=float(residual[entered].square().mean().sqrt()))
        for eps in [.01,.05,.1]:
            out[f'entered_within_{eps}_sigma_of_threshold'] = float(
                ((threshold-exact[entered])<=eps*sd).double().mean())
    return out


def process(task):
    path, outdir, rows = task
    p = safe_load(path)
    q = p['q_index_post_rope_quant_dequant'].float()
    w = p['index_head_weights_effective'].float()
    keys = p['k_index_post_rope_quant'].float()*p['k_index_scale'].float()[:,None]
    k = p['production_topk_indices'].shape[1]
    records=[]
    for rid in torch.linspace(0,len(q)-1,min(rows,len(q))).long().unique().tolist():
        n=int(p['valid_entry_count'][rid])
        mask=(native_mask(p['candidate_blocks'][rid],n,int(p.get('candidate_block_size') or 8))
              if p['layer_mode']=='reindex' else torch.ones(n,dtype=torch.bool))
        if int(mask.sum())<=k+128:
            continue
        x=q[rid]@keys[:n].T
        exact=(w[rid,:,None]*x.clamp_min(0)).sum(0)
        linear=(w[rid,:,None]*x).sum(0)
        r=measure(exact[mask],linear[mask],k)
        ref=exact.masked_fill(~mask,-float('inf')).topk(k,sorted=False).indices
        chosen=linear.masked_fill(~mask,-float('inf')).topk(k,sorted=False).indices
        r.update(row_index=rid, native_recall=recall(chosen,p['production_topk_indices'][rid]),
                 exact_native_recall=recall(ref,p['production_topk_indices'][rid]))
        records.append(r)
    fields=set().union(*(r.keys() for r in records))-{'row_index'}
    result=dict(prompt=path.parent.name,layer=int(re.search(r'layer_(\d+)',path.name).group(1)),
                layer_mode=p['layer_mode'],rows=len(records),per_query=records,
                means={f:avg(r.get(f) for r in records) for f in sorted(fields)})
    (outdir/(path.parent.name+'__'+path.stem+'.json')).write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    return result


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--capture-root',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--rows',type=int,default=32)
    ap.add_argument('--workers',type=int,default=4)
    args=ap.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    files=sorted(args.capture_root.glob('prompt_*/layer_*.csa2.rank000.pt'))
    if len(files)!=96: raise ValueError(f'Expected 96 capture files, got {len(files)}')
    config={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()}
    config.update(script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),torch_version=torch.__version__)
    (args.out/'run_config.json').write_text(json.dumps(config,indent=2)+'\n')
    results=[]; start=time.time()
    with mp.get_context('spawn').Pool(args.workers,initializer=init_worker) as pool:
        for r in pool.imap_unordered(process,[(p,args.out,args.rows) for p in files]):
            results.append(r)
            print(f"{len(results)}/{len(files)} {r['prompt']} L{r['layer']} {time.time()-start:.1f}s",flush=True)
    layers={}
    for layer in sorted({r['layer'] for r in results}):
        rr=[r for r in results if r['layer']==layer]
        fields=set().union(*(r['means'].keys() for r in rr))
        layers[str(layer)]=dict(files=len(rr),rows=sum(r['rows'] for r in rr),
            means={f:avg(r['means'].get(f) for r in rr) for f in sorted(fields)})
    (args.out/'summary.json').write_text(json.dumps(dict(config=config,layers=layers),indent=2,allow_nan=False)+'\n')


if __name__=='__main__': main()
