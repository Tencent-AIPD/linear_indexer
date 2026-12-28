#!/usr/bin/env python3
"""Test preferential retention of high indexer ranks; NOT attention mass.

Frozen native HSI pools, original Q/K/w. Linear Top512 is held fixed while
reference Top-m varies. Both reconstructed exact and native raw score ranks
are checked. There are no main-attention tensors in these capture payloads.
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

MS=[1,8,16,32,64,128,256,512]
BINS=[(1,16),(17,64),(65,128),(129,256),(257,512)]


def initialize():
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)


def evaluate(task):
    path,out=task; p=safe_load(path)
    q=p['q_index_post_rope_quant_dequant'].float()
    w=p['index_head_weights_effective'].float()
    keys=p['k_index_post_rope_quant'].float()*p['k_index_scale'].float()[:,None]
    rows=[]
    for rid in torch.linspace(0,len(q)-1,min(32,len(q))).long().unique().tolist():
        n=int(p['valid_entry_count'][rid])
        mask=(native_mask(p['candidate_blocks'][rid],n,int(p.get('candidate_block_size') or 8))
              if p['layer_mode']=='reindex' else torch.ones(n,dtype=torch.bool))
        x=q[rid]@keys[:n].T
        exact=(w[rid,:,None]*x.clamp_min(0)).sum(0)
        linear=(w[rid,:,None]*x).sum(0)
        selected=linear.masked_fill(~mask,-float('inf')).topk(512,sorted=False).indices
        picked=torch.zeros(n,dtype=torch.bool);picked[selected]=True
        r=dict(row_index=rid,visible_keys=int(mask.sum()),
            direct_native_recall=recall(selected,p['production_topk_indices'][rid]))
        for name,scores in [('exact',exact),('native_raw',p['production_scores_raw'][rid,:n].float())]:
            ranks=scores.masked_fill(~mask,-float('inf')).topk(512,sorted=True).indices
            covered=picked[ranks]
            for m in MS:
                r[f'{name}_top{m}_retained']=float(covered[:m].double().mean())
                r[f'{name}_top{m}_all_retained']=int(covered[:m].all())
            for lo,hi in BINS:
                r[f'{name}_rank{lo}_{hi}_retained']=float(covered[lo-1:hi].double().mean())
            r[f'{name}_native_top512_agreement']=recall(ranks,p['production_topk_indices'][rid])
        rows.append(r)
    fields=set(rows[0])-{'row_index'}
    d=dict(prompt=path.parent.name,layer=int(re.search(r'layer_(\d+)',path.name).group(1)),
        layer_mode=p['layer_mode'],rows=len(rows),payload_fields=sorted(p.keys()),per_query=rows,
        means={f:avg(r[f] for r in rows) for f in sorted(fields)})
    (out/(path.parent.name+'__'+path.stem+'.json')).write_text(json.dumps(d,indent=2,allow_nan=False)+'\n')
    return d


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--capture-root',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True)
    a=ap.parse_args();a.out.mkdir(parents=True,exist_ok=False)
    files=sorted(a.capture_root.glob('prompt_*/layer_*.csa2.rank000.pt'))
    assert len(files)==96
    config=dict(reference_sizes=MS,rank_bins=BINS,linear_budget=512,query_rows_per_file=32,
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),torch_version=torch.__version__)
    (a.out/'config.json').write_text(json.dumps(config,indent=2)+'\n')
    results=[];start=time.time()
    with mp.get_context('spawn').Pool(4,initializer=initialize) as pool:
        for i,d in enumerate(pool.imap_unordered(evaluate,[(p,a.out) for p in files]),1):
            results.append(d)
            if i%8==0:print(i,96,d['prompt'],d['layer'],round(time.time()-start,1),flush=True)
    layers={}
    for l in sorted({r['layer'] for r in results}):
        rr=[r for r in results if r['layer']==l]
        layers[str(l)]=dict(files=len(rr),queries=sum(r['rows'] for r in rr),
            means={f:avg(r['means'][f] for r in rr) for f in rr[0]['means']},
            per_domain={r['prompt']:r['means'] for r in rr})
    summary=dict(config=config,layers=layers,payload_fields=results[0]['payload_fields'])
    (a.out/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    print('layer '+' '.join('top'+str(m) for m in MS),flush=True)
    for l,r in layers.items():print(l,' '.join(f"{r['means']['exact_top'+str(m)+'_retained']:.6f}" for m in MS),flush=True)


if __name__=='__main__':main()
