"""Offline QSA ground-truth rank buckets and weight-free sign ablations.

Does not modify capture files, import vLLM, or run model inference.
Groups are defined per query over all causally visible blocks (not Top-K).
"""
import argparse
import csv
import hashlib
import itertools
import json
import math
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import check_chunk, verify_prompt, write_json, sha

GROUPS = ('PD', 'ND', 'mixed')
BUDGETS = (512, 1024, 2048, 4096)
BINS = ((0, 32), (32, 64), (64, 128), (128, 256), (256, 512))


def top(scores, count):
    if count == len(scores):
        return np.arange(count)
    return np.argpartition(scores, -count)[-count:]


def corr(a, b):
    a, b = a.astype(np.float64), b.astype(np.float64)
    a, b = a-a.mean(), b-b.mean()
    denom = np.linalg.norm(a)*np.linalg.norm(b)
    return float(a@b/denom) if denom > 0 else None


def std_ratio(a, b):
    den = np.std(b.astype(np.float64))
    return float(np.std(a.astype(np.float64))/den) if den > 0 else None


def row_analysis(x, native, truth, budgets=BUDGETS):
    """x: [heads, visible blocks]; native truth IDs define GT membership."""
    truth = np.asarray(truth, dtype=np.int64)
    if len(truth) != 512 or len(np.unique(truth)) != 512:
        raise ValueError('Expected 512 unique ground-truth blocks')
    # Stable, explicit tie-break for rank buckets: native score descending, ID ascending.
    ordered = truth[np.lexsort((truth, -native[truth]))]
    linear = x.sum(0)
    exact = np.maximum(x, 0).sum(0)
    absolute = np.abs(x).sum(0)
    negative = np.maximum(-x, 0)
    total_negative = negative.sum(0)
    positivity = (x > 0).mean(1)
    masks = (positivity > .9, positivity < .1,
             (positivity >= .1) & (positivity <= .9))
    group_negative = [negative[m].sum(0) for m in masks]
    threshold = np.partition(native, -512)[-512]
    if not np.all(native[truth] >= threshold):
        raise ValueError('Native selected IDs are not tie-valid Top-K')
    reconstructed = top(exact, 512)
    d = dict(reconstruction_recall=float(np.isin(truth, reconstructed).mean()),
             reconstruction_relative_l2=float(np.linalg.norm(exact-native)/max(np.linalg.norm(native), 1e-20)),
             signed_pearson=corr(linear, native), absolute_pearson=corr(absolute, native),
             negative_pearson=corr(total_negative, native),
             negative_centered_std_ratio=std_ratio(total_negative, native),
             gt_rank_boundary_ties=sum(native[ordered[hi-1]] == native[ordered[hi]] for _,hi in BINS[:-1]))
    buckets = []
    for b in budgets:
        proposal = top(linear, min(b, len(native)))
        final = proposal if b == 512 else proposal[top(native[proposal], 512)]
        phit, fhit = np.isin(ordered, proposal), np.isin(ordered, final)
        d[f'recall_B{b}'] = float(fhit.mean())
        for lo, hi in BINS:
            buckets.append(dict(B_blocks=b, rank_low=lo+1, rank_high=hi,
                                gt_count=hi-lo, proposal_hits=int(phit[lo:hi].sum()),
                                final_hits=int(fhit[lo:hi].sum())))
    # Restore ReLU for every subset of sign groups: S_A = L + sum_{g in A} N_g.
    # Non-additive rank effects are apportioned via all 8 subsets, not magnitude shares.
    values = {}
    for bits in itertools.product((0, 1), repeat=3):
        score = linear.copy()
        for g, enabled in enumerate(bits):
            if enabled:
                score += group_negative[g]
        values[bits] = float(np.isin(truth, top(score, 512)).mean())
        d['restore_'+('none' if not any(bits) else '_'.join(g for g,e in zip(GROUPS,bits) if e))] = values[bits]
    for g, name in enumerate(GROUPS):
        d[f'{name}_fraction'] = float(masks[g].mean())
        d[f'{name}_negative_magnitude_share'] = float(group_negative[g].sum()/total_negative.sum()) if total_negative.sum() > 0 else None
        d[f'{name}_negative_centered_std_ratio'] = std_ratio(group_negative[g], native)
        d[f'{name}_negative_pearson'] = corr(group_negative[g], native)
        phi = 0.
        for bits in values:
            if bits[g]:
                continue
            n = sum(bits)
            weight = math.factorial(n)*math.factorial(2-n)/math.factorial(3)
            enabled = tuple(1 if i == g else v for i,v in enumerate(bits))
            phi += weight*(values[enabled]-values[bits])
        d[f'{name}_shapley_recall_gain'] = phi
    d['shapley_sum_residual'] = sum(d[f'{g}_shapley_recall_gain'] for g in GROUPS) - (values[(1,1,1)]-values[(0,0,0)])
    return buckets, d


def aggregate_buckets(rows, keys):
    groups = defaultdict(list)
    for r in rows:
        groups[tuple(r[k] for k in keys)].append(r)
    out = []
    for key, rs in sorted(groups.items()):
        total = sum(r['gt_count'] for r in rs)
        out.append(dict(zip(keys,key), n_query_layers=len(rs), gt_count=total,
                        proposal_recall=sum(r['proposal_hits'] for r in rs)/total,
                        final_recall=sum(r['final_hits'] for r in rs)/total))
    return out


def average_diagnostics(rows, keys):
    groups = defaultdict(list)
    metrics = [k for k in rows[0] if k not in ('domain','layer','position','visible_blocks','prompt_id')]
    for r in rows:
        groups[tuple(r[k] for k in keys)].append(r)
    out = []
    for key, rs in sorted(groups.items()):
        item = dict(zip(keys,key), n_query_layers=len(rs))
        for metric in metrics:
            vals = [r[metric] for r in rs if r[metric] is not None]
            item[metric] = float(np.mean(vals)) if vals else None
        out.append(item)
    return out


def save_csv(path, rows):
    with path.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument('--capture', required=True, type=Path)
    p.add_argument('--output', required=True, type=Path)
    p.add_argument('--device', default='cuda')
    a = p.parse_args()
    if a.output.exists():
        raise FileExistsError(f'Use a fresh output directory: {a.output}')
    import torch
    if hasattr(torch.backends.cuda.matmul, 'fp32_precision'):
        torch.backends.cuda.matmul.fp32_precision = 'ieee'
    else:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.set_float32_matmul_precision('highest')
    manifest = json.loads((a.capture/'manifest.json').read_text())
    markers = sorted(a.capture.glob('*/complete.json'))
    if len(markers) != manifest['expected_prompt_count']:
        raise ValueError('Incomplete capture suite')
    expected_layers = manifest['identity']['model']['layers']
    bucket_rows, diag_rows = [], []
    for marker in markers:
        info = json.loads(marker.read_text())
        if info['layers'] != expected_layers:
            raise ValueError('Layer inventory mismatch')
        files = verify_prompt(marker.parent, info, expected_layers, manifest['run_id'])
        if files != sorted(info['files']):
            raise ValueError('File inventory mismatch')
        for name in files:
            c = torch.load(marker.parent/name, map_location='cpu', weights_only=True)
            check_chunk(c)
            if int(c['visible_blocks'].max()) <= max(BUDGETS):
                continue
            k = c['keys'].to(a.device, dtype=torch.float32)
            for i, position in enumerate(c['positions'].tolist()):
                visible = int(c['visible_blocks'][i])
                if visible <= max(BUDGETS):
                    continue
                x = (c['q'][i].to(a.device, dtype=torch.float32) @ k[:visible].T).cpu().numpy()
                native = c['native_scores'][i,:visible].float().numpy()
                truth = c['native_blocks'][i].long().numpy()
                br, d = row_analysis(x, native, truth)
                meta = dict(prompt_id=info['prompt_id'], domain=info['domain'], layer=c['layer'],
                            position=position, visible_blocks=visible)
                bucket_rows.extend(dict(meta, **r) for r in br)
                diag_rows.append(dict(meta, **d))
        print(f'Finished {info["domain"]}: cumulative {len(diag_rows)} query-layer samples', flush=True)
    if not diag_rows:
        raise ValueError('No nontrivial rows (visible_blocks > 4096)')
    reconstruction = [d['reconstruction_recall'] for d in diag_rows]
    sanity = dict(mean=float(np.mean(reconstruction)), minimum=min(reconstruction),
                  max_relative_l2=max(d['reconstruction_relative_l2'] for d in diag_rows),
                  max_shapley_sum_residual=max(abs(d['shapley_sum_residual']) for d in diag_rows))
    passed = sanity['mean'] >= .99 and sanity['minimum'] >= .97 and sanity['max_relative_l2'] <= 1e-3
    a.output.mkdir(parents=True)
    overall = aggregate_buckets(bucket_rows, ['B_blocks','rank_low','rank_high'])
    diagnostics = average_diagnostics(diag_rows, [])
    save_csv(a.output/'rank_buckets.csv', overall)
    save_csv(a.output/'rank_buckets_by_layer.csv', aggregate_buckets(bucket_rows, ['layer','B_blocks','rank_low','rank_high']))
    save_csv(a.output/'rank_buckets_by_domain.csv', aggregate_buckets(bucket_rows, ['domain','B_blocks','rank_low','rank_high']))
    save_csv(a.output/'per_query_rank_buckets.csv', bucket_rows)
    save_csv(a.output/'sign_by_layer.csv', average_diagnostics(diag_rows, ['layer']))
    save_csv(a.output/'sign_by_domain.csv', average_diagnostics(diag_rows, ['domain']))
    save_csv(a.output/'per_query_sign.csv', diag_rows)
    write_json(a.output/'summary.json', dict(status='passed' if passed else 'INVALID_SANITY',
               capture_run_id=manifest['run_id'], capture_manifest_sha256=sha(a.capture/'manifest.json'),
               analysis_code_sha256=sha(__file__), n_query_layers=len(diag_rows),
               n_prompts=len(markers), selection='visible_blocks > 4096; same rows for every B',
               ground_truth='native Top-512 block IDs, ordered by native score descending; ties by block ID',
               sanity=sanity, rank_buckets=overall, sign_diagnostics=diagnostics,
               notes=['Offline replay measures retrieval on native model states.',
                      'Groups are per-query across visible blocks: PD p>0.9, ND p<0.1, mixed otherwise.',
                      'Restore score for subset A: L + sum_{g in A} sum_{h in g} ReLU(-q_h dot k).',
                      'Shapley values allocate the offline recall gain from restoring all three groups; can be negative.',
                      'Magnitude shares describe score contributions, not causal effects on retrieval errors.',
                      'Rank buckets use score rank, not token position; no attention-mass interpretation.',
                      'FP32 summation/tie handling can differ slightly from original analysis.',
                      'Rows are correlated; the analysis reports descriptive statistics.']))
    print('Sanity:', sanity)
    for r in overall:
        print(f'B={r["B_blocks"]:4d} GT ranks {r["rank_low"]:3d}-{r["rank_high"]:3d}: recall={r["final_recall"]:.6f}')
    print('Sign diagnostics:', json.dumps(diagnostics, indent=2))
    if not passed:
        raise RuntimeError('Native reconstruction failed; rank and sign diagnostics are invalid.')


if __name__ == '__main__':
    main()
