#!/usr/bin/env python3
"""Frozen-capture replay of source block selection + reindex refinement.

Unlike an end-to-end replacement this holds every layer's Q/K/w fixed.
The source block budget M (native 2048) is distinct from token/entry budget B.
Supports linear source selection and optional exact block reranking, always
returning the native number of source blocks and pinning the newest block.
"""
import argparse
import json
import math
import time
from pathlib import Path

import torch

from mixed_sign_counterfactual import safe_load, avg, native_mask, top, recall


def block_scores(scores, block_size):
    n=len(scores)
    out=torch.full((math.ceil(n/block_size)*block_size,),-float('inf'))
    out[:n]=scores
    bs=out.reshape(-1,block_size).amax(1)
    bs[-1]=float('inf')
    return bs


def source_selection(linear,exact,block_size,m,proposal_blocks):
    lin=block_scores(linear,block_size)
    ex=block_scores(exact,block_size)
    p=lin.topk(min(proposal_blocks,len(lin)),sorted=False).indices
    if proposal_blocks<=m:
        return p
    return p[ex[p].topk(min(m,len(p)),sorted=False).indices]


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--capture-root',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--rows',type=int,default=32)
    ap.add_argument('--threads',type=int,default=4)
    ap.add_argument('--budgets',default='512,1024,2048,4096,8192,16384')
    ap.add_argument('--source-block-proposals',default='2048,4096,8192')
    ap.add_argument('--max-prompts',type=int,default=0)
    ap.add_argument('--resume',action='store_true')
    a=ap.parse_args()
    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    budgets=[int(x) for x in a.budgets.split(',')]
    source_budgets=[int(x) for x in a.source_block_proposals.split(',')]
    prompts=sorted(p for p in a.capture_root.glob('prompt_*') if p.is_dir())
    if a.max_prompts: prompts=prompts[:a.max_prompts]
    a.out.mkdir(parents=True,exist_ok=True)
    config={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()}
    previous=a.out/'run_config.json'
    if a.resume and previous.exists():
        old=json.loads(previous.read_text())
        for field in ['capture_root','rows','budgets','source_block_proposals']:
            if old.get(field)!=config[field]:
                raise ValueError('Incompatible resume protocol: '+field+'; use a new output directory')
    previous.write_text(json.dumps(config,indent=2)+'\n')
    all_rows=[]
    start=time.time()
    for prompt in prompts:
        dest=a.out/(prompt.name+'.json')
        if dest.exists() and a.resume:
            all_rows.extend(json.loads(dest.read_text())['rows'])
            continue
        if dest.exists(): raise FileExistsError(str(dest))
        source_pools={}
        source_sanity=[]
        output=[]
        for path in sorted(prompt.glob('*.csa2.rank000.pt')):
            d=safe_load(path)
            if d['layer_mode'] not in ['candidate_source','reindex']: continue
            ridx=torch.linspace(0,len(d['valid_entry_count'])-1,min(a.rows,len(d['valid_entry_count']))).long().unique()
            q=d['q_index_post_rope_quant_dequant'][ridx].float()
            w=d['index_head_weights_effective'][ridx].float()
            k=d['k_index_post_rope_quant'].float()*d['k_index_scale'].float()[:,None]
            linear=(q*w[:,:,None]).sum(1)@k.T
            for j,rid in enumerate(ridx.tolist()):
                n=int(d['valid_entry_count'][rid])
                position=int(d['sampled_query_positions'][rid])
                bs=int(d.get('candidate_block_size') or 8)
                ex=d['production_scores_raw'][rid,:n].float()
                if not torch.isfinite(ex).all():
                    raise RuntimeError('Expected finite pre-mask logits for every causal key')
                lin=linear[j,:n]
                ref=d['production_topk_indices'][rid]
                ref=ref[(ref>=0)&(ref<n)]
                native_blocks=d['candidate_blocks'][rid]
                if d['layer_mode']=='candidate_source':
                    m=int((native_blocks>=0).sum())
                    if min(source_budgets)<m:
                        raise ValueError('Source proposal count must be >= native M')
                    exact_blocks=block_scores(ex,bs).topk(min(m,math.ceil(n/bs)),sorted=False).indices
                    source_sanity.append(recall(exact_blocks,native_blocks[native_blocks>=0]))
                    source_pools[position]={
                        'source_block_proposal_'+str(b):source_selection(lin,ex,bs,m,b)
                        for b in source_budgets}
                    continue
                fixed=native_mask(native_blocks,n,bs)
                native_sanity=recall(top(ex,fixed,len(ref)),ref)
                if native_sanity<.995:
                    raise RuntimeError('Native Top-K mismatch: '+str(native_sanity))
                pools={'native_source':fixed}
                if position not in source_pools:
                    raise RuntimeError('Missing matching source query')
                pools.update({name:native_mask(blocks,n,bs) for name,blocks in source_pools[position].items()})
                for name,mask in pools.items():
                    coverage=float(mask[ref].float().mean())
                    for b in budgets:
                        proposal=top(lin,mask,b)
                        selected=proposal if b<=len(ref) else proposal[ex[proposal].topk(min(len(ref),len(proposal)),sorted=False).indices]
                        rp,rf=recall(proposal,ref),recall(selected,ref)
                        output.append(dict(prompt=prompt.name,layer=int(d['layer_id']),row_index=rid,
                            query_position=position,source_setting=name,budget=b,
                            pool_entries=int(mask.sum()),pool_coverage=coverage,
                            proposal_recall=rp,final_recall=rf,native_sanity=native_sanity,
                            pool_miss=1-coverage,proposal_miss_within_pool=coverage-rp,
                            rerank_displacement=rp-rf))
            print('{} L{} elapsed={:.1f}s'.format(prompt.name,d['layer_id'],time.time()-start),flush=True)
        if source_sanity and min(source_sanity)<.99:
            raise RuntimeError('Source block-max reconstruction mismatch: '+str(min(source_sanity)))
        result=dict(source_sanity_mean=avg(source_sanity),source_sanity_min=min(source_sanity),rows=output)
        tmp=dest.with_suffix('.json.tmp');tmp.write_text(json.dumps(result,indent=2)+'\n');tmp.replace(dest)
        all_rows.extend(output)
    groups={}
    for r in all_rows:
        key=(r['source_setting'],r['layer'],r['budget'])
        groups.setdefault(key,[]).append(r)
    metrics=['pool_coverage','proposal_recall','final_recall','pool_miss','proposal_miss_within_pool','rerank_displacement']
    summary=[dict(source_setting=key[0],layer=key[1],budget=key[2],queries=len(rs),
                  **{m:avg(r[m] for r in rs) for m in metrics}) for key,rs in sorted(groups.items())]
    (a.out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    for r in summary:
        if r['layer']==24: print(r,flush=True)


if __name__=='__main__': main()
