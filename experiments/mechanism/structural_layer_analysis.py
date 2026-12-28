#!/usr/bin/env python3
"""Head-structure diagnostics, isolated from measured whole-score targets.

Features use q-k products, head weights, signs, and covariance, NOT aggregate
nonlinear scores, Top-K sets, or their errors. Gaussian-gate formulas are explicit
approximations: joint Gaussian preactivations and diagonal nonlinear residual
covariance. They are tested, not assumed to describe the trained distribution.
Safe loading only. Frozen native candidate pools, including V4.1 HSI restrictions.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import time
import torch
from mixed_sign_counterfactual import safe_load, native_mask, top, recall, avg


def ratio(a,b):
    a,b=float(a),float(b)
    return a/b if abs(b)>1e-14 else None


def correlation(a,b):
    a,b=a.double(),b.double()
    a,b=a-a.mean(),b-b.mean()
    return ratio(a@b,a.norm()*b.norm())


def structural_features(x,w,p_label):
    """x: [H, visible keys]. No exact nonlinear aggregate is computed here."""
    x,w,p_label=x.double(),w.double(),p_label.double()
    mu=x.mean(1); xc=x-mu[:,None]
    cov=xc@xc.T/x.shape[1]
    var=cov.diag().clamp_min(0); sd=var.sqrt()
    p=(x>0).double().mean(1)
    energy=w.abs()*sd; mass=energy.sum()
    pd=p_label>.9; nd=p_label<.1; mid=~(pd|nd)
    fullvar=(w@cov@w).clamp_min(0)

    def gated(gate):
        wg=w*gate
        vg=(wg@cov@wg).clamp_min(0)
        cross=wg@cov@w
        alignment=ratio(cross,(vg*fullvar).sqrt())
        return alignment,vg,cross

    result={
        'mid_effective_mass':ratio(energy[mid].sum(),mass),
        'nd_effective_mass':ratio(energy[nd].sum(),mass),
        'pd_effective_mass':ratio(energy[pd].sum(),mass),
        'weighted_sign_instability':ratio((energy*torch.minimum(p,1-p)).sum(),mass),
        'weighted_polar_antialignment':ratio(
            (energy*(pd|nd)*(w.sign()==-(2*p_label-1).sign())).sum(),energy[pd|nd].sum()),
        'fold_covariance_coherence':ratio(fullvar.sqrt(),mass),
    }
    # Minority-side energy: includes frequency AND amplitude, not a head count.
    minority=(x<0)&(p[:,None]>=.5) | (x>0)&(p[:,None]<.5)
    minor_energy=(x.abs()*minority).mean(1)*w.abs()
    abs_mass=(x.abs().mean(1)*w.abs()).sum()
    result['minority_energy_fraction']=ratio(minor_energy.sum(),abs_mass)
    result['mid_minority_energy_fraction']=ratio(minor_energy[mid].sum(),abs_mass)
    wp,wn,wm=w*pd,w*nd,w*mid
    vp=(wp@cov@wp).clamp_min(0); vn=(wn@cov@wn).clamp_min(0)
    vm=(wm@cov@wm).clamp_min(0); pn=wp@cov@wn
    result['pd_nd_linear_corr']=ratio(pn,(vp*vn).sqrt())
    result['nd_pd_std_ratio']=ratio(vn.sqrt(),vp.sqrt())
    result['mid_pd_std_ratio']=ratio(vm.sqrt(),vp.sqrt())
    polarvar=(vp+vn+2*pn).clamp_min(0)
    # I approximately P, L approximately P+N; exact under strictly fixed signs
    # with no MID group. This is not Corr(measured I, measured L).
    result['polar_only_predicted_corr']=ratio(vp+pn,(vp*polarvar).sqrt())
    result['pd_ndmid_linear_corr']=ratio(wp@cov@(wn+wm),(vp*((wn+wm)@cov@(wn+wm)).clamp_min(0)).sqrt())
    for name,gate in [('majority_gate',(p>=.5).double()),
                      ('empirical_gate',p),('frozen_file_gate',p_label)]:
        alignment,vg,_=gated(gate)
        result[name+'_alignment']=alignment
        result[name+'_coherence']=ratio(vg.sqrt(),(energy*gate).sum())

    # For Gaussian X_h, Cov(ReLU(X_h),X_j)=Pr(X_h>0)*Cov(X_h,X_j).
    # Nonzero head means make this a learned-sign extension, not symmetric p=.5.
    z=mu/sd.clamp_min(1e-14)
    phi=torch.exp(-.5*z*z)/math.sqrt(2*math.pi)
    pg=.5*(1+torch.erf(z/math.sqrt(2)))
    mean_relu=sd*phi+mu*pg
    second_relu=(var+mu*mu)*pg+mu*sd*phi
    var_relu=(second_relu-mean_relu*mean_relu).clamp_min(0)
    nonlinear_diag=(var_relu-pg*pg*var).clamp_min(0)
    alignment,vg,cross=gated(pg)
    residual_diag=(w*w*nonlinear_diag).sum()
    result['gaussian_gate_alignment']=alignment
    result['gaussian_diag_predicted_corr']=ratio(cross,((vg+residual_diag)*fullvar).sqrt())
    result['gaussian_diag_residual_ratio']=ratio(residual_diag,vg)
    result['gaussian_gate_probability_mae']=float((p-pg).abs().mean())
    result['gaussian_gate_weighted_probability_mae']=ratio((energy*(p-pg).abs()).sum(),mass)
    return result


def analyze_file(task):
    path,label,dataset,rows,threads,out=task
    path=Path(path); out=Path(out)
    if out.exists(): return dict(path=str(out),cached=True)
    payload=safe_load(path); is41=dataset=='v41'
    q=payload['q_index_post_rope_quant_dequant' if is41 else 'q_index_post_rope'].float()
    w=payload['index_head_weights_effective' if is41 else 'index_head_weights'].float()
    keys=(payload['k_index_post_rope_quant'].float()*payload['k_index_scale'].float()[:,None]
          if is41 else payload['k_index_post_rope_dequant'].float())
    counts=payload['valid_entry_count'].long(); native=payload['production_topk_indices'].long()
    p_label=torch.tensor(label['p_h'])
    result=[]
    for rid in torch.linspace(0,len(q)-1,min(rows,len(q))).long().unique().tolist():
        n=int(counts[rid]); k=native.shape[1]
        mask=(native_mask(payload['candidate_blocks'][rid],n,int(payload.get('candidate_block_size') or 8))
              if is41 and payload['layer_mode']=='reindex' else torch.ones(n,dtype=torch.bool))
        if int(mask.sum())<k: continue
        x=q[rid]@keys[:n].T
        feature=structural_features(x[:,mask],w[rid],p_label)
        # Targets are computed separately, never passed into structural_features.
        linear=(w[rid,:,None]*x).sum(0)
        exact=(w[rid,:,None]*x.clamp_min(0)).sum(0)
        ref=top(exact,mask,k)
        prod=native[rid];prod=prod[(prod>=0)&(prod<n)]
        result.append(dict(row_index=rid,visible_keys=int(mask.sum()),**feature,
            score_corr=correlation(exact[mask],linear[mask]),
            native_recall=recall(top(linear,mask,k),prod),
            reconstructed_recall=recall(top(linear,mask,k),ref),
            exact_native_recall=recall(ref,prod)))
    fields=set().union(*(r.keys() for r in result))-{'row_index'}
    d=dict(dataset=dataset,prompt=path.parent.name,layer=int(re.search(r'layer_(\d+)',path.name).group(1)),
        layer_mode=payload.get('layer_mode','full'),rows=len(result),per_query=result,
        means={f:avg(r.get(f) for r in result) for f in sorted(fields)})
    tmp=out.with_suffix('.tmp');tmp.write_text(json.dumps(d,indent=2,allow_nan=False)+'\n');tmp.replace(out)
    return dict(path=str(out),cached=False,layer=d['layer'],means=d['means'])


def initialize_worker(threads):
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--dataset',choices=['pilot','v4diverse','v41'],required=True)
    ap.add_argument('--capture-root',type=Path,required=True)
    ap.add_argument('--signatures',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--rows',type=int,default=32)
    ap.add_argument('--workers',type=int,default=4)
    ap.add_argument('--threads',type=int,default=2)
    ap.add_argument('--max-files',type=int,default=0)
    ap.add_argument('--resume',action='store_true')
    args=ap.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    sigs=json.loads(args.signatures.read_text());labels={}
    for r in sigs:
        if args.dataset=='v41': labels[(r['prompt_id'],r['layer_id'])]=r
        elif r.get('root')==args.dataset and (args.dataset!='v4diverse' or r['length']==65536):
            labels[(r['prompt'],r['layer'])]=r
    ext='csa2' if args.dataset=='v41' else 'csa'
    config={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()}
    config.update(script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        signatures_sha256=hashlib.sha256(args.signatures.read_bytes()).hexdigest(),torch_version=torch.__version__)
    cfg=args.out/'run_config.json'
    if cfg.exists():
        old=json.loads(cfg.read_text())
        for key in ['script_sha256','signatures_sha256','rows','dataset','capture_root']:
            if old[key]!=config[key]: raise ValueError('Changed protocol: '+key)
        if not args.resume: raise FileExistsError('Use --resume for an unchanged analysis')
    cfg.write_text(json.dumps(config,indent=2)+'\n')
    tasks=[]
    for (prompt,layer),label in sorted(labels.items()):
        path=args.capture_root/prompt/('layer_{:03d}.{}.rank000.pt'.format(layer,ext))
        out=args.out/(prompt+'__'+path.name.replace('.pt','.json'))
        if out.exists() and args.resume: continue
        tasks.append((str(path),label,args.dataset,args.rows,args.threads,str(out)))
    if args.max_files: tasks=tasks[:args.max_files]
    start=time.time()
    # Workers set thread pools once, then reuse the safe loader for each file.
    import multiprocessing as mp
    with mp.get_context('spawn').Pool(args.workers,initializer=initialize_worker,
                                    initargs=(args.threads,)) as pool:
        for i,result in enumerate(pool.imap_unordered(analyze_file,tasks),1):
            print('[{}/{}] {} elapsed={:.1f}s'.format(i,len(tasks),Path(result['path']).name,time.time()-start),flush=True)
    print('Completed',args.dataset,'new_files',len(tasks),flush=True)


if __name__=='__main__': main()
