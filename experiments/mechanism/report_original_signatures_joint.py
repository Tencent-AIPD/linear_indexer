#!/usr/bin/env python3
"""Original-statistic joint OLS versus identical targets and held layers."""
import argparse
import json
from pathlib import Path
import numpy as np
from linear_regression_analysis import aggregate,model_audit

FS=['cone','corr_ap','p_polar','a_wp','rho']
YS=['score_corr','recall_K512','recall_K2048']


def conditioning(rows):
    x=np.array([[r[f] for f in FS] for r in rows]);sd=x.std(0);sd[sd<1e-14]=1
    z=np.column_stack([np.ones(len(x)),(x-x.mean(0))/sd])
    h=z@np.linalg.pinv(z)
    return dict(rank=int(np.linalg.matrix_rank(z)),condition_number=float(np.linalg.cond(z)),
                max_leverage=float(np.diag(h).max()),
                leverage_by_layer={str(r['layer']):float(v) for r,v in zip(rows,np.diag(h))})


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,required=True)
    ap.add_argument('--previous',type=Path,required=True)
    ap.add_argument('--signatures-dir',type=Path)
    a=ap.parse_args()
    signatures=a.signatures_dir or a.previous.parent/'mechanism'
    bundle=json.loads((a.root/'bundle.json').read_text());new=bundle['files']
    previous=json.loads((a.previous/'recall_k_sweep_20261110'/'regressions.json').read_text())
    gen=json.loads((signatures/'generalization_signatures.json').read_text())
    old4={(r['prompt'],r['layer']):r for r in gen if r.get('root')=='v4diverse' and r.get('length')==65536}
    v41=json.loads((signatures/'v41/mechanism_signatures_v41.json').read_text())
    old41={(r['prompt_id'],r['layer_id']):dict(cone=r['c_cone'],corr_ap=r['rho_a_p'],
        p_polar=r['p_pd_nd'],a_wp=r['a_wp'],rho=r['rho_pd_nd']) for r in v41}
    output=dict(features=FS,targets=YS,datasets={},validation={});lines=[]
    for ds,expected,original in [('v4diverse',252,old4),('v41',96,old41)]:
        rr=[r for r in new if r['dataset']==ds];assert len(rr)==expected
        output['validation'][ds]={f:max(abs(r['scopes']['all_queries']['features'][f]-original[r['prompt'],r['layer']][f]) for r in rr) for f in FS}
        output['datasets'][ds]={}
        for scope in ['all_queries','fixed_pool_over4096']:
            records=[]
            for r in rr:
                s=r['scopes'][scope]
                assert all(s['features'][f] is not None and np.isfinite(s['features'][f]) for f in FS),(ds,scope,r['prompt'],r['layer'])
                records.append(dict(layer=r['layer'],prompt=r['prompt'],
                    **{f:s['features'][f] for f in FS},**s['targets']))
            layers=aggregate(records);entry=dict(layers=layers,conditioning=conditioning(layers),targets={})
            lines.append(f'\n{ds} {scope}: {len(layers)} layers, five predictors plus intercept')
            lines.append('conditioning '+json.dumps(entry['conditioning']))
            for y in YS:
                rows=[dict(r,recall=r[y]) for r in layers]
                joint=model_audit(rows,FS,['layer']);alignment=model_audit(rows,['A'],['layer'])
                oldaudit=previous['datasets'][ds][scope]['targets'][y]['audit']
                dy=max(abs(r[y]-next(o['observed'] for o in oldaudit['observations'] if o['layer']==r['layer'])) for r in layers)
                assert dy<1e-12
                assert abs(alignment['leave_one_layer_out']['r2']-oldaudit['leave_one_layer_out']['r2'])<1e-10
                # Independent PRESS identity checks multivariate held-out predictions.
                x=np.array([[r[f] for f in FS] for r in layers]);sd=x.std(0);sd[sd<1e-14]=1
                X=np.column_stack([np.ones(len(x)),(x-x.mean(0))/sd]);Y=np.array([r[y] for r in layers])
                beta=np.linalg.lstsq(X,Y,rcond=None)[0];h=np.diag(X@np.linalg.pinv(X))
                press=Y-(Y-X@beta)/(1-h)
                preds=np.array([r['prediction'] for r in joint['leave_one_layer_out']['predictions']])
                maxpress=float(abs(press-preds).max());assert maxpress<1e-8
                entry['targets'][y]=dict(joint=joint,alignment=alignment,target_match_max_delta=dy,press_check_max_delta=maxpress)
                cv=joint['leave_one_layer_out']
                lines.append(f"{y}: joint held_R2={cv['r2']:.9f}, fit_R2={joint['r2_in_sample']:.6f}, MAE={cv['mae']:.6f}, new_alignment held_R2={alignment['leave_one_layer_out']['r2']:.9f}")
            output['datasets'][ds][scope]=entry
    lines.insert(0,'Original signature full-row reproduction max differences: '+json.dumps(output['validation']))
    (a.root/'joint_regressions.json').write_text(json.dumps(output,indent=2,allow_nan=False)+'\n')
    (a.root/'REPORT.txt').write_text('\n'.join(lines)+'\n')
    print('\n'.join(lines))


if __name__=='__main__':main()
