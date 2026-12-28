#!/usr/bin/env python3
"""Recompute the five original Appendix-E signatures on matched query subsets.

Preserve original feature definitions: key geometry over captured keys and
head signs / PD-ND co-ranking over all causally visible keys, even for HSI
reindex layers. Query inclusion uses native eligible-pool size N>4096.
Targets are reused from the checked K sweep on those exact query rows.
"""
import argparse
import hashlib
import json
import multiprocessing as mp
from pathlib import Path
import time
import numpy as np
import torch
from mixed_sign_counterfactual import safe_load

FEATURES=['cone','corr_ap','p_polar','a_wp','rho']
TARGETS=['score_corr','recall_K512','recall_K2048','A']


def corr(a,b):
    a,b=a.double(),b.double();a=a-a.mean();b=b-b.mean()
    den=a.norm()*b.norm()
    return float(a@b/den) if den>1e-15 else None


def initialize():
    torch.set_num_threads(2);torch.set_num_interop_threads(1)


def features(q,w,keys,xs,ids):
    mu=keys.mean(0);mu=mu/mu.norm().clamp_min(1e-12)
    cone=float(((keys@mu)>0).float().mean())
    qq=q[ids];ww=w[ids]
    ah=((qq/qq.norm(dim=-1,keepdim=True).clamp_min(1e-12))@mu).mean(0)
    wt=ww.mean(0)/ww.abs().mean(0).clamp_min(1e-12)
    ph=sum((xs[i]>0).sum(1).double() for i in ids)/sum(xs[i].shape[1] for i in ids)
    pd=ph>.9;nd=ph<.1;pol=pd|nd
    rho=[]
    if pd.any() and nd.any():
        for i in ids:
            x=xs[i]
            cp=(w[i,pd,None]*x[pd]).sum(0);cn=(w[i,nd,None]*x[nd]).sum(0)
            # Ordinal double-argsort matches the original Appendix-E convention.
            rp=torch.argsort(torch.argsort(cp)).float();rn=torch.argsort(torch.argsort(cn)).float()
            c=corr(rp,rn)
            if c is not None:rho.append(c)
    return dict(cone=cone,corr_ap=corr(ah,ph.float()),p_polar=float(pol.float().mean()),
        a_wp=float((wt[pol].sign()==-(2*ph[pol]-1).sign()).double().mean()) if pol.any() else None,
        rho=float(np.mean(rho)) if rho else None,
        p_h=ph.tolist(),a_h=ah.tolist(),w_tilde=wt.tolist(),
        pd_heads=int(pd.sum()),nd_heads=int(nd.sum()))


def process(task):
    ds,r,path,sweep,out=task
    d=safe_load(path);is41=ds=='v41'
    q=d['q_index_post_rope_quant_dequant' if is41 else 'q_index_post_rope'].float()
    w=d['index_head_weights_effective' if is41 else 'index_head_weights'].float()
    keys=(d['k_index_post_rope_quant'].float()*d['k_index_scale'].float()[:,None]
          if is41 else d['k_index_post_rope_dequant'].float())
    prior=json.loads(sweep.read_text())
    ridx=[x['row_index'] for x in prior['per_query']]
    xs={i:q[i]@keys[:int(d['valid_entry_count'][i])].T for i in ridx}
    result=dict(dataset=ds,prompt=r['prompt'],layer=r['layer'],scopes={})
    for scope,minimum in [('all_queries',0),('fixed_pool_over4096',4096)]:
        rows=[x for x in prior['per_query'] if x['visible_keys']>minimum]
        ids=[x['row_index'] for x in rows]
        assert ids
        result['scopes'][scope]=dict(rows=len(rows),row_ids=ids,
            features=features(q,w,keys,xs,ids),
            targets={f:float(np.mean([x[f] for x in rows])) for f in TARGETS})
    (out/(ds+'__'+r['prompt']+'__layer_'+str(r['layer'])+'.json')).write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    return result


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--results',type=Path,required=True);ap.add_argument('--out',type=Path,required=True)
    a=ap.parse_args();a.out.mkdir(parents=True,exist_ok=False)
    tasks=[]
    for ds,expected in [('v4diverse',252),('v41',96)]:
        files=sorted((a.results/(ds+'_selective_relu')).glob('prompt*.json'));assert len(files)==expected
        for p in files:
            r=json.loads(p.read_text())
            sweep=a.results/'recall_k_sweep_20261110'/(ds+'__'+r['prompt']+'__layer_'+str(r['layer'])+'.json')
            tasks.append((ds,r,Path(r['path']),sweep,a.out))
    config=dict(features=FEATURES,targets=TARGETS,query_filter='native eligible pool N>4096',
        feature_pool='original all-causal definitions',workers=4,
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),torch_version=torch.__version__)
    (a.out/'config.json').write_text(json.dumps(config,indent=2)+'\n')
    start=time.time();results=[]
    with mp.get_context('spawn').Pool(4,initializer=initialize) as pool:
        for i,r in enumerate(pool.imap_unordered(process,tasks),1):
            results.append(r)
            if i%12==0 or i==len(tasks):print(i,len(tasks),r['dataset'],r['layer'],round(time.time()-start,1),flush=True)
    (a.out/'bundle.json').write_text(json.dumps(dict(config=config,files=results),indent=2,allow_nan=False)+'\n')


if __name__=='__main__':main()
