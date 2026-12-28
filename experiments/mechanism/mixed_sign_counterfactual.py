#!/usr/bin/env python3
"""Selective-ReLU counterfactuals on frozen captures (NOT end-to-end inference).

Uses torch.load(weights_only=True) exclusively; never fall back to unsafe pickle.
Head labels are the saved 32-query Appendix-E per-file labels. This is a
descriptive intervention, not held-out head classification. All heads and weights
remain present; only selected groups have ReLU removed. Ranking is compared to
the reconstructed exact score, with production Top-K agreement reported separately.
"""
import argparse
import hashlib
import json
import os
import re
import time
from pathlib import Path

import numpy as np
import torch


def safe_load(path):
    # Fail closed if the installed PyTorch lacks safe loading.
    return torch.load(str(path), map_location='cpu', weights_only=True, mmap=True)


def avg(v):
    v = [float(x) for x in v if x is not None and np.isfinite(x)]
    return float(np.mean(v)) if v else None


def top(scores, mask, k):
    n = int(mask.sum())
    return scores.masked_fill(~mask, -float('inf')).topk(min(k, n), sorted=False).indices


def recall(indices, reference):
    a, b = set(indices.tolist()), set(reference.tolist())
    return len(a & b) / len(b) if b else float('nan')


def native_mask(blocks, n, block_size):
    mask = torch.zeros(n, dtype=torch.bool)
    for block in blocks.tolist():
        if block >= 0 and block * block_size < n:
            mask[block*block_size:min(n,(block+1)*block_size)] = True
    return mask


def analyze(path, labels, args):
    payload = safe_load(path)
    is41 = args.dataset == 'v41'
    if is41:
        q = payload['q_index_post_rope_quant_dequant'].float()
        w = payload['index_head_weights_effective'].float()
        keys = payload['k_index_post_rope_quant'].float() * payload['k_index_scale'].float()[:,None]
    else:
        q = payload['q_index_post_rope'].float()
        w = payload['index_head_weights'].float()
        keys = payload['k_index_post_rope_dequant'].float()
    counts = payload['valid_entry_count'].long()
    native = payload['production_topk_indices'].long()
    layer = int(re.search(r'layer_(\d+)',path.name).group(1))
    prompt = str(payload.get('prompt_id',path.parent.name))
    label = labels[(prompt,layer)]
    p = torch.tensor(label['p_h'])
    pd, nd = p > .9, p < .1
    mid = ~(pd|nd)
    positions = payload.get('sampled_query_positions')
    row_ids = torch.linspace(0,q.shape[0]-1,min(args.rows,q.shape[0])).long().unique()
    k = native.shape[1]
    rows = []
    valid_retrieval_positive = torch.zeros(len(p),dtype=torch.float64)
    valid_retrieval_count = 0
    # One query at a time keeps 64K-key V4.1 captures memory bounded on CPU.
    for rid in row_ids.tolist():
        n = int(counts[rid])
        mask = (native_mask(payload['candidate_blocks'][rid], n,
                            int(payload.get('candidate_block_size') or 8))
                if is41 and payload['layer_mode']=='reindex'
                else torch.ones(n,dtype=torch.bool))
        if int(mask.sum()) < k:
            continue
        x = q[rid] @ keys[:n].T
        wx = w[rid,:,None] * x
        correction = w[rid,:,None] * (-x).clamp_min(0)  # exact minus linear
        linear = wx.sum(0)
        exact = (w[rid,:,None] * x.clamp_min(0)).sum(0)
        dmid, dpol = correction[mid].sum(0), correction[pd|nd].sum(0)
        identity_error = float((exact-linear-dmid-dpol).abs().max())
        exact_top = top(exact,mask,k)
        native_top = native[rid]
        native_top = native_top[(native_top>=0)&(native_top<n)]
        scores = dict(exact=exact,linear=linear,
                      remove_mid_relu=exact-dmid,
                      remove_polar_relu=exact-dpol,
                      remove_pd_relu=exact-correction[pd].sum(0),
                      remove_nd_relu=exact-correction[nd].sum(0))
        r = dict(row_index=rid,query_position=int(positions[rid]) if positions is not None else None,
                 valid_entries=n,retrieval_entries=int(mask.sum()),
                 exact_native_recall=recall(exact_top,native_top),
                 reconstruction_max_abs=identity_error)
        for name,s in scores.items():
            chosen=top(s,mask,k)
            r[name+'_recall']=recall(chosen,exact_top)
            r[name+'_native_recall']=recall(chosen,native_top)
        for b in args.budgets:
            proposal=top(linear,mask,b)
            r['proposal_recall_B'+str(b)]=recall(proposal,exact_top)
        loss_mid=1-r['remove_mid_relu_recall']
        loss_pol=1-r['remove_polar_relu_recall']
        loss_all=1-r['linear_recall']
        # Exact two-group Shapley decomposition of loss. Negative values allowed.
        r['shapley_loss_mid']=.5*(loss_mid+loss_all-loss_pol)
        r['shapley_loss_polar']=.5*(loss_pol+loss_all-loss_mid)
        r['loss_interaction']=loss_all-loss_mid-loss_pol
        em=dmid[mask]-dmid[mask].mean()
        ep=dpol[mask]-dpol[mask].mean()
        et=em+ep
        ie=exact[mask]-exact[mask].mean()
        r['centered_var_mid']=float(em.square().mean())
        r['centered_var_polar']=float(ep.square().mean())
        r['centered_twice_cov']=float(2*(em*ep).mean())
        r['centered_var_total']=float(et.square().mean())
        r['residual_std_over_exact']=float(et.norm()/ie.norm().clamp_min(1e-12))
        r['residual_exact_pearson']=float((et*ie).sum()/(et.norm()*ie.norm()).clamp_min(1e-12))
        valid_retrieval_positive+=(x[:,mask]>0).sum(1).double()
        valid_retrieval_count+=int(mask.sum())
        rows.append(r)
    p_retrieval=valid_retrieval_positive/max(1,valid_retrieval_count)
    numeric=[f for f in rows[0] if f not in ['query_position','row_index']]
    return dict(path=str(path),prompt=prompt,layer=layer,dataset=args.dataset,
                layer_mode=payload.get('layer_mode','full'),rows=len(rows),
                head_counts=dict(pd=int(pd.sum()),nd=int(nd.sum()),mid=int(mid.sum())),
                label_scope='saved per-file 32-row all-causal-key labels',
                retrieval_pool_polar_fraction=float(((p_retrieval>.9)|(p_retrieval<.1)).float().mean()),
                retrieval_pool_p_h=p_retrieval.tolist(),
                means={f:avg(r[f] for r in rows) for f in numeric},per_query=rows)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--capture-root',type=Path,required=True)
    ap.add_argument('--signatures',type=Path,required=True)
    ap.add_argument('--dataset',choices=['pilot','v4diverse','v41'],required=True)
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--rows',type=int,default=32)
    ap.add_argument('--threads',type=int,default=4)
    ap.add_argument('--max-files',type=int,default=0)
    ap.add_argument('--budgets',default='512,1024,2048,4096,8192')
    ap.add_argument('--resume',action='store_true')
    args=ap.parse_args()
    args.budgets=[int(v) for v in args.budgets.split(',')]
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    records=json.loads(args.signatures.read_text())
    labels={}
    for r in records:
        if args.dataset=='v41':
            labels[(r['prompt_id'],r['layer_id'])]=r
        elif r.get('root')==args.dataset and (args.dataset!='v4diverse' or r['length']==65536):
            labels[(r['prompt'],r['layer'])]=r
    pattern='prompt_*/*.csa2.rank000.pt' if args.dataset=='v41' else 'prompt_*/layer_*.csa.rank000.pt'
    files=sorted(args.capture_root.glob(pattern))
    files=[p for p in files if (p.parent.name,int(re.search(r'layer_(\d+)',p.name).group(1))) in labels]
    if args.max_files:
        files=files[:args.max_files]
    if not files:
        raise RuntimeError('No files matched saved labels; refusing empty experiment')
    args.out.mkdir(parents=True,exist_ok=True)
    config={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()}
    config['torch_version']=torch.__version__
    config['signature_sha256']=hashlib.sha256(args.signatures.read_bytes()).hexdigest()
    previous=args.out/'run_config.json'
    if args.resume and previous.exists():
        old=json.loads(previous.read_text())
        for field in ['capture_root','signature_sha256','dataset','rows','budgets']:
            if old.get(field)!=config[field]:
                raise ValueError('Incompatible resume protocol: '+field+'; use a new output directory')
    (args.out/'run_config.json').write_text(json.dumps(config,indent=2)+'\n')
    start=time.time()
    all_records=[]
    for i,path in enumerate(files):
        output=args.out/(path.parent.name+'__'+path.name.replace('.pt','.json'))
        if output.exists() and args.resume:
            result=json.loads(output.read_text())
        else:
            if output.exists():
                raise FileExistsError('Use a fresh output directory or --resume: '+str(output))
            result=analyze(path,labels,args)
            temp=output.with_suffix('.json.tmp')
            temp.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
            temp.replace(output)
        all_records.append(result)
        print('[{}/{}] {} L{} direct={:.4f} removeMID={:.4f} removePOL={:.4f} elapsed={:.1f}s'.format(
            i+1,len(files),path.parent.name,result['layer'],result['means']['linear_recall'],
            result['means']['remove_mid_relu_recall'],result['means']['remove_polar_relu_recall'],
            time.time()-start),flush=True)
    fields=all_records[0]['means'].keys()
    summary=dict(files=len(all_records),means={f:avg(r['means'][f] for r in all_records) for f in fields},
        mean_head_counts={f:avg(r['head_counts'][f] for r in all_records) for f in ['pd','nd','mid']},
        by_layer={str(l):{f:avg(r['means'][f] for r in all_records if r['layer']==l) for f in fields}
                  for l in sorted({r['layer'] for r in all_records})})
    (args.out/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    print(json.dumps(summary['means'],indent=2),flush=True)


if __name__=='__main__':
    main()
