#!/usr/bin/env python3
"""Report all sweep budgets, including saturation and held-layer error."""
import argparse
import json
from pathlib import Path
import numpy as np
from linear_regression_analysis import aggregate, model_audit


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root',type=Path,required=True)
    ap.add_argument('--previous',type=Path,required=True)
    a=ap.parse_args();result={};checks={};lines=[]
    for ds,num in [('v4diverse',252),('v41',96)]:
        files=[json.loads(p.read_text()) for p in sorted(a.root.glob(ds+'__*.json'))]
        assert len(files)==num
        old=json.loads((a.previous/(ds+'_structure')/'means_bundle.json').read_text())['captures']
        old={(r['prompt'],r['layer']):r['means'] for r in old}
        checks[ds]={}
        for new,prev in [('A','majority_gate_alignment'),('score_corr','score_corr'),('recall_K512','reconstructed_recall')]:
            checks[ds][new]=max(abs(np.mean([q[new] for q in r['per_query']])-old[r['prompt'],r['layer']][prev]) for r in files)
        result[ds]={}
        for scope,minimum in [('all_queries',0),('fixed_pool_over4096',4096)]:
            filemeans=[];allqueries=[]
            for r in files:
                qs=[q for q in r['per_query'] if q['visible_keys']>minimum]
                assert qs
                allqueries.extend(qs)
                fields=set(qs[0])-{'row_index'}
                filemeans.append(dict(layer=r['layer'],prompt=r['prompt'],
                    **{f:float(np.mean([q[f] for q in qs])) for f in fields}))
            layers=aggregate(filemeans)
            entry=dict(files=len(files),queries=len(allqueries),layers=len(layers),targets={})
            lines.append(f'\n{ds} {scope}: {len(allqueries)} queries, {len(layers)} layers')
            lines.append('target mean_recall fit_R2 held_R2 MAE_pp saturated_query_fraction L24_observed L24_prediction')
            for target in ['score_corr']+['recall_K'+str(k) for k in [512,1024,2048,4096]]+['proposal_B'+str(k) for k in [512,1024,2048,4096]]:
                rr=[dict(r,recall=r[target]) for r in layers]
                m=model_audit(rr,['A'],['layer']);y=np.array([r[target] for r in layers]);cv=m['leave_one_layer_out']
                budget=int(target.split('K')[-1]) if 'K' in target else (int(target.split('B')[-1]) if 'B' in target else 0)
                saturation=float(np.mean([q['visible_keys']<=budget for q in allqueries]))
                l24=next((r for r in cv['predictions'] if r['layer']==24),{})
                entry['targets'][target]=dict(audit=m,mean=float(y.mean()),std=float(y.std()),min=float(y.min()),max=float(y.max()),
                    saturated_query_fraction=saturation)
                lines.append(f"{target} {y.mean():.6f} {m['r2_in_sample']:.6f} {cv['r2']:.6f} {100*cv['mae']:.4f} {saturation:.4f} {l24.get('observed',0):.6f} {l24.get('prediction',0):.6f}")
            result[ds][scope]=entry
    lines.insert(0,'Validation maximum per-file mean differences: '+json.dumps(checks))
    out=dict(validation=checks,datasets=result,
             notes=['Exploratory sensitivity analysis; all budgets reported.',
                    'K sweep changes the evaluation reference, not the native final retrieval budget.',
                    'Proposal B retains reconstructed Exact Top512 as reference.',
                    'Each fixed N>4096 subset is identical across budgets within that dataset.',
                    'Unclipped OLS predictions; no layer exclusions or predictor changes.',
                    'R2 compares error with overall target variation; MAE reported alongside it.'])
    (a.root/'regressions.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    (a.root/'REPORT.txt').write_text('\n'.join(lines)+'\n')
    print('\n'.join(lines))


if __name__=='__main__':main()
