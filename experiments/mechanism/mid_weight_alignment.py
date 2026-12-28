#!/usr/bin/env python3
"""Extend Appendix-E A_wp to MID heads using saved 32-query signatures.

This is a per-file head-level majority-sign statistic, NOT the probability
that an individual query-key product has the opposite sign to its weight.
The conditional shuffle expectation controls each group's sign marginals.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np


def group_stats(p, w, mask):
    n=int(mask.sum())
    if not n: return None
    p,w=p[mask],w[mask]
    ps=np.sign(2*p-1); ws=np.sign(w)
    opposite=(ps*ws)<0
    # Exact expectation under uniform within-group permutation of head weights.
    shuffle=float((ps>0).mean()*(ws<0).mean()+(ps<0).mean()*(ws>0).mean())
    return dict(head_instances=n,opposite_count=int(opposite.sum()),
                fraction=float(opposite.mean()),shuffle_expectation=shuffle,
                ambiguous_count=int(((ps==0)|(ws==0)).sum()))


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--signatures',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True)
    a=ap.parse_args()
    rows=[r for r in json.loads(a.signatures.read_text())
          if r.get('root')=='v4diverse' and r.get('length')==65536]
    assert len(rows)==252
    results=[]
    for r in rows:
        p=np.array(r['p_h']);w=np.array(r['w_tilde'])
        groups=dict(PD=p>.9,ND=p<.1,MID=(p>=.1)&(p<=.9),POL=(p>.9)|(p<.1))
        results.append(dict(prompt=r['prompt'],layer=r['layer'],
            groups={g:group_stats(p,w,m) for g,m in groups.items()}))
    summary={}
    for g in ['PD','ND','MID','POL']:
        rr=[r['groups'][g] for r in results if r['groups'][g] is not None]
        summary[g]=dict(files=len(rr),
            macro_fraction=float(np.mean([r['fraction'] for r in rr])),
            macro_shuffle_expectation=float(np.mean([r['shuffle_expectation'] for r in rr])),
            pooled_fraction=sum(r['opposite_count'] for r in rr)/sum(r['head_instances'] for r in rr),
            head_instances=sum(r['head_instances'] for r in rr),
            ambiguous_count=sum(r['ambiguous_count'] for r in rr))
    baseline=float(np.mean([r['a_wp'] for r in rows]))
    assert abs(summary['POL']['macro_fraction']-baseline)<1e-12
    out=dict(files=len(rows),context=65536,query_rows_per_file=32,
        signature_sha256=hashlib.sha256(a.signatures.read_bytes()).hexdigest(),
        definition='sign(mean_query weight) opposite to sign(2*p_h-1)',
        aggregation='head fraction within each file, then unweighted mean over files',
        appendix_POL_crosscheck=baseline,groups=summary,per_file=results)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    print(json.dumps(summary,indent=2))


if __name__=='__main__': main()
