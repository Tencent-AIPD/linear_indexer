#!/usr/bin/env python3
"""Descriptive recall sweep: enlarge both reference K and linear K.

Frozen baseline operands and native HSI pools. No runtime final-K changes.
The majority-gate feature is unchanged. All rows and a fixed N>4096 subset
are both reported downstream, to disclose trivial candidate-set saturation.
"""
import argparse
import hashlib
import json
import multiprocessing as mp
from pathlib import Path
import time
import torch
from mixed_sign_counterfactual import safe_load, native_mask, recall


KS=[512,1024,2048,4096]


def corr(a,b):
    a=a-a.mean();b=b-b.mean()
    return float((a@b)/(a.norm()*b.norm()).clamp_min(1e-30))


def init():
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)


def process(task):
    ds,prompt,layer,path,out=task
    d=safe_load(path);is41=ds=='v41'
    q=d['q_index_post_rope_quant_dequant' if is41 else 'q_index_post_rope'].float()
    w=d['index_head_weights_effective' if is41 else 'index_head_weights'].float()
    keys=(d['k_index_post_rope_quant'].float()*d['k_index_scale'].float()[:,None]
          if is41 else d['k_index_post_rope_dequant'].float())
    records=[]
    for rid in torch.linspace(0,len(q)-1,min(32,len(q))).long().unique().tolist():
        n=int(d['valid_entry_count'][rid])
        mask=(native_mask(d['candidate_blocks'][rid],n,int(d.get('candidate_block_size') or 8))
              if is41 and d['layer_mode']=='reindex' else torch.ones(n,dtype=torch.bool))
        x=q[rid]@keys[:n].T
        x=x[:,mask]; nn=x.shape[1]
        exact=(w[rid,:,None]*x.clamp_min(0)).sum(0)
        linear=(w[rid,:,None]*x).sum(0)
        xd=x.double();wd=w[rid].double()
        gate=((xd>0).double().mean(1)>=.5).double()
        ld=(wd[:,None]*xd).sum(0)
        gd=((wd*gate)[:,None]*xd).sum(0)
        r=dict(row_index=rid,visible_keys=nn,A=corr(gd,ld),score_corr=corr(exact.double(),linear.double()))
        exact512=exact.topk(512,sorted=False).indices
        for k in KS:
            kk=min(k,nn)
            it=exact.topk(kk,sorted=False).indices
            lt=linear.topk(kk,sorted=False).indices
            r['recall_K'+str(k)]=recall(lt,it)
            r['proposal_B'+str(k)]=recall(lt,exact512)
        records.append(r)
    result=dict(dataset=ds,prompt=prompt,layer=layer,rows=len(records),per_query=records)
    (out/(ds+'__'+prompt+'__layer_'+str(layer)+'.json')).write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    return ds,prompt,layer


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--results',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True)
    a=ap.parse_args();a.out.mkdir(parents=True,exist_ok=False)
    tasks=[]
    for ds,expected in [('v4diverse',252),('v41',96)]:
        files=sorted((a.results/(ds+'_selective_relu')).glob('prompt*.json'))
        assert len(files)==expected
        for p in files:
            r=json.loads(p.read_text())
            tasks.append((ds,r['prompt'],r['layer'],r['path'],a.out))
    (a.out/'config.json').write_text(json.dumps(dict(KS=KS,rows=32,workers=4,
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        torch_version=torch.__version__,reference='reconstructed Exact Indexer'),indent=2)+'\n')
    start=time.time()
    with mp.get_context('spawn').Pool(4,initializer=init) as pool:
        for i,r in enumerate(pool.imap_unordered(process,tasks),1):
            if i%12==0 or i==len(tasks):print(i,len(tasks),r,'seconds',round(time.time()-start,1),flush=True)


if __name__=='__main__':main()
