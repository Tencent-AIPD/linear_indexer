#!/usr/bin/env python3
"""OLS recall diagnostics. R^2 is predictive association, NOT causal attribution.

Primary unit: layer mean. Also reports file-level fits with layer/domain grouped
validation. No IID p-values on repeated layer/prompt observations. Intercept in
every model. R_direct is the outcome, never a predictor.
"""
from collections import defaultdict
import numpy as np



def r2(y,p):
    y,p=np.asarray(y,float),np.asarray(p,float)
    den=np.sum((y-y.mean())**2)
    return float(1-np.sum((y-p)**2)/den) if den>1e-20 else None


def fit(x,y):
    x,y=np.asarray(x,float),np.asarray(y,float)
    mu=x.mean(0); sd=x.std(0); sd[sd<1e-14]=1
    design=np.column_stack([np.ones(len(x)),(x-mu)/sd])
    beta,_,rank,_=np.linalg.lstsq(design,y,rcond=None)
    coef=beta[1:]/sd; intercept=float(beta[0]-mu@coef)
    return intercept,coef,int(rank)


def predict(model,x):
    return model[0]+np.asarray(x,float)@model[1]


def finite(v): return v is not None and np.isfinite(v)


def mean(v):
    a=[float(x) for x in v if finite(x)]
    return float(np.mean(a)) if a else None


def aggregate(records):
    grouped=defaultdict(list)
    for r in records: grouped[r['layer']].append(r)
    return [dict(layer=l,files=len(rs),**{f:mean(r.get(f) for r in rs)
            for f in set().union(*(r.keys() for r in rs))-{'layer','domain','prompt'}})
            for l,rs in sorted(grouped.items())]


def model_audit(records,features,groups):
    rows=[r for r in records if all(finite(r.get(f)) for f in features+['recall'])]
    if len(rows)<=len(features)+1: return dict(n=len(rows),error='Insufficient complete rows')
    x=np.array([[r[f] for f in features] for r in rows]); y=np.array([r['recall'] for r in rows])
    model=fit(x,y); pred=predict(model,x)
    result=dict(n=len(rows),dropped=len(records)-len(rows),features=features,
                excluded_observations=[dict(layer=r['layer'],domain=r.get('domain')) for r in records
                    if not all(finite(r.get(f)) for f in features+['recall'])],
                intercept=model[0],coefficients=dict(zip(features,model[1].tolist())),
                design_rank=model[2],r2_in_sample=r2(y,pred),
                pearson_x_y=float(np.corrcoef(x[:,0],y)[0,1]) if len(features)==1 and x[:,0].std()>0 else None,
                observations=[dict(layer=r['layer'],domain=r.get('domain'),observed=float(y[i]),
                    prediction=float(pred[i]),**{f:r[f] for f in features}) for i,r in enumerate(rows)])
    for grouping in groups:
        splits=sorted(set(r[grouping] for r in rows)); cv=np.full(len(rows),np.nan); base=cv.copy()
        for g in splits:
            test=np.array([r[grouping]==g for r in rows]); train=~test
            if train.sum()<=len(features): continue
            cv[test]=predict(fit(x[train],y[train]),x[test]); base[test]=y[train].mean()
        ok=np.isfinite(cv)
        result['leave_one_'+grouping+'_out']=dict(n=int(ok.sum()),r2=r2(y[ok],cv[ok]),
            mae=float(np.abs(y[ok]-cv[ok]).mean()),mean_baseline_r2=r2(y[ok],base[ok]),
            mean_baseline_mae=float(np.abs(y[ok]-base[ok]).mean()),
            predictions=[dict(layer=r['layer'],domain=r.get('domain'),observed=float(y[i]),
                             prediction=float(cv[i]) if ok[i] else None) for i,r in enumerate(rows)])
    return result
