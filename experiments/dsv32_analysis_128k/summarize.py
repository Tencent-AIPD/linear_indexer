"""Aggregate complete results and compare only the 64K slice of old caches."""
import argparse
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

SIGNATURES = ['recall', 'cone', 'corr_ap', 'p_polar', 'a_wp', 'rho']
ARMS = ['lin1', 'misa4', 'misa8', 'misa16'] + [f'{prefix}{b}' for b in (4096,8192,16384)
        for prefix in ('lin2_k','misa2_h8_k','hisa_k')]


def mean(values):
    values = [v for v in values if v is not None and math.isfinite(v)]
    return sum(values)/len(values) if values else None


def signature(rows):
    return {k: mean([r.get(k) for r in rows]) for k in SIGNATURES}


def proposals(rows):
    out = {}
    for arm in ARMS:
        rr = [r for r in rows if not r['methods'][arm]['saturated']]
        if not rr:
            continue
        m = [r['methods'][arm] for r in rr]
        out[arm] = {'rows': len(m), 'saturated_rows': len(rows)-len(m),
                    'recall': mean([v['recall'] for v in m]),
                    'iou': mean([v['iou'] for v in m]),
                    'cost': sum(v['cost'] for v in m)/sum(r['nv'] for r in rr),
                    'mean_nv': mean([r['nv'] for r in rr]),
                    'mean_candidates': mean([v['ncand'] for v in m])}
        if 'proposal_recall' in m[0]:
            out[arm]['proposal_recall'] = mean([v['proposal_recall'] for v in m])
    return out


def old_proposals(rows):
    out = {}
    for arm in ARMS:
        rr = [r for r in rows if r.get(f'{arm}_n',0)>0]
        n = sum(r[f'{arm}_n'] for r in rr)
        def weighted(key):
            return sum(r[f'{arm}_{key}']*r[f'{arm}_n'] for r in rr)/n
        out[arm] = {'rows': n, 'recall': weighted('recall'), 'iou': weighted('iou'),
                    'cost': weighted('cost')/weighted('nv'), 'mean_nv': weighted('nv'),
                    'mean_candidates': weighted('ncand'),
                    'saturated_rows': sum(r.get(f'{arm}_sat_n',0) for r in rr)}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', type=Path, required=True)
    ap.add_argument('--legacy-signatures', type=Path, default=(Path(__file__).resolve().parents[2] / 'results/mechanism/generalization_signatures.json'))
    ap.add_argument('--legacy-proposals', type=Path, default=(Path(__file__).resolve().parents[2] / 'results/baselines/source/misa_baseline_matched.json'))
    a = ap.parse_args()
    completed = json.loads((a.results/'complete.json').read_text())
    files = [json.loads(p.read_text()) for p in sorted((a.results/'per_file').glob('*.json'))]
    assert len(files) == completed['files'] == 732
    mechanisms = [r['mechanism'] for r in files]
    domains = sorted({r['domain'] for r in mechanisms})
    assert len(domains) == 12 and all(sum(r['domain']==d for r in mechanisms)==61 for d in domains)
    rows = []
    for f in files:
        for r in f['proposal_rows']:
            rows.append(dict(r, domain=f['mechanism']['domain'], layer=f['mechanism']['layer']))
            for method in r['methods'].values():
                assert 0 <= method['recall'] <= 1 and 0 <= method['iou'] <= 1
                assert abs(method['iou']-method['recall']/(2-method['recall'])) < 1e-12
                if 'proposal_recall' in method:
                    assert method['recall'] <= method['proposal_recall']+1e-12
    oldsig = [r for r in json.loads(a.legacy_signatures.read_text()) if r['root']=='v32' and r['length']==65536]
    oldprop = [r for r in json.loads(a.legacy_proposals.read_text())['per_file'] if r['length']==65536]
    assert len(oldsig) == len(oldprop) == 732
    groups = {'matched_gt16k': rows, 'long_gt64k': [r for r in rows if r['nv']>65536],
              'late_gt96k': [r for r in rows if r['nv']>98304]}
    bins = [(16384,32768), (32768,65536), (65536,98304), (98304,131072)]
    summary = {
        'protocol': json.loads((a.results/'protocol.json').read_text()),
        'legacy_cache_sha256': {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in (a.legacy_signatures,a.legacy_proposals)},
        'files': len(files), 'domains': domains, 'layers': 61, 'mechanism_rows': 732*32,
        'exact_dsa_reference': {'recall': 1.0, 'iou': 1.0, 'cost': 64.0},
        'row_invariants': 'pass: recall/IoU bounds, equal-K identity, final recall<=proposal coverage',
        'signature_64k': signature(oldsig), 'signature_128k': signature(mechanisms),
        'signature_valid_file_counts': {label: {k: sum(r.get(k) is not None and math.isfinite(r[k]) for r in rr)
                 for k in SIGNATURES} for label,rr in [('64k',oldsig),('128k',mechanisms)]},
        'proposals_64k': old_proposals(oldprop),
        'proposals_128k': {k: proposals(v) for k,v in groups.items()},
        'sanity': {name: {'rows': len(rr),
                    'native_topk_agreement': mean([r['native_topk_agreement'] for r in rr]),
                    'native_topk_min': min(r['native_topk_agreement'] for r in rr),
                    'fp32_exact_agreement': mean([r['fp32_exact_agreement'] for r in rr]),
                    'min_nv': min(r['nv'] for r in rr), 'max_nv': max(r['nv'] for r in rr),
                    'mean_nv': mean([r['nv'] for r in rr])} for name,rr in groups.items()},
        'prefix_bins': {f'{lo//1024}-{hi//1024}K': proposals([r for r in rows if lo<r['nv']<=hi]) for lo,hi in bins},
        'per_layer_128k': {str(l): {'signatures': signature([r for r in mechanisms if r['layer']==l]),
                            'matched': proposals([r for r in rows if r['layer']==l]),
                            'long': proposals([r for r in rows if r['layer']==l and r['nv']>65536])} for l in range(61)},
        'per_layer_64k': {str(l): {'signatures': signature([r for r in oldsig if r['layer']==l]),
                            'matched': old_proposals([r for r in oldprop if r['layer']==l])} for l in range(61)},
        'per_domain_128k': {d: {'signatures': signature([r for r in mechanisms if r['domain']==d]),
                            'matched': proposals([r for r in rows if r['domain']==d]),
                            'long': proposals([r for r in rows if r['domain']==d and r['nv']>65536])} for d in domains},
        'domain_layer_signatures': mechanisms,
        'notes': [
            'Capture manifests record the checkpoint for each length. The archived 64K and 128K captures use DeepSeek-V3.2-Exp.',
            '64K and 128K prompts follow the same domain recipe but are not identical text/prefix extensions. Chunk sizes differ (8192 vs 2048).',
            'Mechanism signatures: original 32-row linspace sample, equal file means, native captured Top-2048 reference.',
            'Proposal comparisons: filter the same 32 sampled rows by visible prefix>16384; reference is Top-2048 of production_scores.',
            'rho_a,p is Pearson; rho_PD,ND is the original ordinal-rank Spearman implementation (ties not averaged).',
            'The mechanism table includes early prefixes. The long and late subsets isolate longer visible prefixes.',
            'Offline replay measures retrieval on exact-model states; downstream accuracy and latency are separate metrics.',
            'This comparison uses 64K captures only; Figure 6(b) combines 32K and 64K captures.',
            'Cost is scoring arithmetic only, not wall-clock latency. HISA is charged for realized candidates, including forced boundary blocks.'
        ]}
    (a.results/'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False))
    text = ['V3.2 family 128K capture analysis', f'Files: {len(files)}, domains: 12, layers: 61',
            'Exact DSA reference: recall=1, IoU=1, normalized scoring cost=64.',
            '\nMechanism signatures (same 32-row/file protocol)', 'length Rdir Ccone rho_ap Ppol Awp rhoPN']
    for key in ('signature_64k','signature_128k'):
        text.append(key+' '+' '.join(f'{summary[key][s]:.6f}' for s in SIGNATURES))
    for label, table in [('64K prompts, visible>16K',summary['proposals_64k'])] + list(summary['proposals_128k'].items()):
        text += ['\n'+label, 'method rows recall IoU normalized_cost']
        for arm, val in table.items():
            text.append(f"{arm:20s} {val['rows']:6d} {val['recall']:.6f} {val['iou']:.6f} {val['cost']:.4f}")
    text += ['\nSanity', json.dumps(summary['sanity'],indent=2), '\nCaveats', *summary['notes']]
    report = '\n'.join(text)+'\n'
    (a.results/'report.txt').write_text(report)
    print(report)


if __name__ == '__main__':
    main()
