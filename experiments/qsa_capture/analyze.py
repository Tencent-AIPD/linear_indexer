"""Native-vs-reconstructed sanity, linear proposals/refinement, and QSA sign diagnostics.

All budgets B are BLOCK budgets; K=512 blocks (2048 tokens). Refinement uses
captured native nonlinear logits, not a new approximate nonlinear scorer.
This is offline replay on native hidden states, not a downstream intervention.
"""
from __future__ import annotations
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import statistics
from common import check_chunk, verify_prompt, write_json


def overlap(a, b):
    return len(set(a.tolist()) & set(b.tolist()))


def correlation(a, b):
    import torch
    a, b = a.double(), b.double()
    a, b = a-a.mean(), b-b.mean()
    denom = a.norm()*b.norm()
    return float(torch.dot(a,b)/denom) if float(denom) > 0 else None


def analyze_chunk(c, budgets, device='cpu'):
    import torch
    check_chunk(c)
    k = c['keys'].to(device=device, dtype=torch.float32)
    rows, diagnostics = [], []
    for i, position in enumerate(c['positions'].tolist()):
        visible = int(c['visible_blocks'][i])
        q = c['q'][i].to(device=device, dtype=torch.float32)
        keys = k[:visible]
        x = q @ keys.T
        exact = x.relu().sum(0)
        linear = x.sum(0)
        absolute = x.abs().sum(0)
        native = c['native_scores'][i, :visible].to(device)
        truth = c['native_blocks'][i].to(device).long()
        truth = truth[truth >= 0]
        count = len(truth)
        reconstructed = exact.topk(count, sorted=False).indices
        native_retopk = native.topk(count, sorted=False).indices
        threshold = native.topk(count).values[-1]
        # Set overlap alone can penalize arbitrary choices on exact-score ties.
        tie_valid = bool((native[truth] >= threshold).all())
        pos = (x > 0).float().mean(1)
        nd = pos < .1
        pd = pos > .9
        mixed = ~(nd | pd)
        negative = (-x).relu()
        neg_total = negative.sum()
        diagnostic = dict(prompt_id=c['prompt_id'], layer=c['layer'], position=position,
            visible_blocks=visible, native_retopk_recall=overlap(truth,native_retopk)/count,
            native_topk_tie_valid=tie_valid,
            exact_reconstruction_recall=overlap(truth,reconstructed)/count,
            exact_score_relative_l2=float((exact-native).norm()/native.norm().clamp_min(1e-20)),
            signed_score_pearson=correlation(linear,native),
            absolute_score_pearson=correlation(absolute,native),
            head_positivity=pos.tolist(), PD_fraction=float(pd.float().mean()),
            ND_fraction=float(nd.float().mean()), mixed_fraction=float(mixed.float().mean()),
            folded_query_norm_ratio=float(q.sum(0).norm()/q.norm(dim=1).sum().clamp_min(1e-20)),
            mixed_share_of_added_negative_magnitude=float(negative[mixed].sum()/neg_total) if float(neg_total)>0 else None)
        diagnostics.append(diagnostic)
        for budget in budgets:
            used = min(budget, visible)
            proposal = linear.topk(used, sorted=False).indices
            final = proposal if budget == 512 else proposal[native[proposal].topk(count, sorted=False).indices]
            hit = overlap(truth,final)
            proposal_hit = overlap(truth,proposal)
            union = len(truth)+len(final)-hit
            # Always-retained tail can inflate token recall; report blocks first.
            tail = position+1-visible*4
            rows.append(dict(prompt_id=c['prompt_id'], layer=c['layer'], position=position,
                visible_blocks=visible, B_blocks=budget, B_used=used, proposal_clipped=budget>visible,
                proposal_recall=proposal_hit/count, final_recall=hit/count, final_IoU=hit/union,
                token_recall_with_tail=(hit*4+tail)/(count*4+tail),
                exact_reconstruction_recall=diagnostic['exact_reconstruction_recall']))
    return rows, diagnostics


def summarize(rows, keys):
    grouped = defaultdict(list)
    for r in rows:
        grouped[tuple(r[k] for k in keys)].append(r)
    output = []
    for key, group in sorted(grouped.items()):
        item = dict(zip(keys,key))
        item.update(n_rows=len(group), n_prompts=len({r['prompt_id'] for r in group}),
                    n_layers=len({r['layer'] for r in group}))
        for metric in ['proposal_recall','final_recall','final_IoU','token_recall_with_tail','exact_reconstruction_recall']:
            item[metric] = statistics.mean(r[metric] for r in group)
        item['proposal_clipped_rows'] = sum(r['proposal_clipped'] for r in group)
        output.append(item)
    return output


def save_csv(path, rows):
    if not rows:
        return
    with Path(path).open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument('--capture', required=True, type=Path)
    p.add_argument('--output', required=True, type=Path)
    p.add_argument('--device', default='cuda')
    p.add_argument('--budgets', nargs='+', type=int, default=[512,1024,2048,4096])
    p.add_argument('--sanity-mean', type=float, default=.99)
    p.add_argument('--sanity-min', type=float, default=.97)
    p.add_argument('--allow-partial', action='store_true', help='Explicitly analyze fewer than all 12 domains')
    a = p.parse_args()
    if sorted(set(a.budgets)) != a.budgets or a.budgets[0] != 512:
        p.error('Budgets must be distinct, ascending and start at 512 blocks')
    if a.output.exists():
        raise FileExistsError(f'Analysis exists: {a.output}; choose a fresh analysis output')
    import torch
    if hasattr(torch.backends.cuda.matmul, 'fp32_precision'):
        torch.backends.cuda.matmul.fp32_precision = 'ieee'
    else:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.set_float32_matmul_precision('highest')
    manifest = json.loads((a.capture/'manifest.json').read_text())
    markers = sorted(a.capture.glob('*/complete.json'))
    if not markers:
        raise RuntimeError('No complete prompts to analyze')
    if len(markers) != manifest['expected_prompt_count'] and not a.allow_partial:
        raise RuntimeError(f'Only {len(markers)}/{manifest["expected_prompt_count"]} prompts complete; use --allow-partial intentionally')
    rows, diagnostics, inventory = [], [], []
    for marker in markers:
        info = json.loads(marker.read_text())
        files = verify_prompt(marker.parent, info, info['layers'], manifest['run_id'])
        if sorted(files) != sorted(info['files']):
            raise ValueError('Capture inventory changed')
        for name in files:
            chunk = torch.load(marker.parent/name, map_location='cpu', weights_only=True)
            r,d = analyze_chunk(chunk, a.budgets, a.device)
            for item in r+d:
                item['domain'] = info['domain']
            rows.extend(r)
            diagnostics.extend(d)
        inventory.append(info)
        print(f'Analyzed {info["domain"]}: {len(info["query_positions"])} rows x {len(info["layers"])} layers', flush=True)
    a.output.mkdir(parents=True)
    save_csv(a.output/'per_row_recall.csv',rows)
    save_csv(a.output/'per_row_diagnostics.csv',diagnostics)
    common = [r for r in rows if r['visible_blocks'] > max(a.budgets)]
    all_summary = summarize(rows,['B_blocks'])
    matched_summary = summarize(common,['B_blocks'])
    by_layer = summarize(rows,['layer','B_blocks'])
    save_csv(a.output/'by_layer.csv',by_layer)
    save_csv(a.output/'by_layer_nontrivial.csv',summarize(common,['layer','B_blocks']))
    save_csv(a.output/'by_domain.csv',summarize(rows,['domain','B_blocks']))
    sanity = dict(mean=statistics.mean(d['exact_reconstruction_recall'] for d in diagnostics),
                  minimum=min(d['exact_reconstruction_recall'] for d in diagnostics),
                  max_relative_score_l2=max(d['exact_score_relative_l2'] for d in diagnostics),
                  native_tie_valid=all(d['native_topk_tie_valid'] for d in diagnostics),
                  native_retopk_mean=statistics.mean(d['native_retopk_recall'] for d in diagnostics))
    passed = (sanity['native_tie_valid'] and sanity['mean'] >= a.sanity_mean
              and sanity['minimum'] >= a.sanity_min and sanity['max_relative_score_l2'] <= 1e-3)
    write_json(a.output/'summary.json', dict(status='passed' if passed else 'INVALID_SANITY',
               complete_suite=len(markers)==manifest['expected_prompt_count'],
               capture_manifest=manifest, prompts=inventory, budgets_blocks=a.budgets,
               sanity=sanity, all_rows=all_summary, common_nontrivial_rows=matched_summary,
               nontrivial_definition=f'visible_blocks > {max(a.budgets)} for every B',
               notes=['Offline replay measures retrieval on native model states without replacing the live indexer.',
                      'BF16 native indexer operands. Original model weights may separately be BF16/FP8.',
                      'QSA has no dynamic head weights; weight-polarity anti-alignment is not applicable.',
                      'The absolute and fully unsigned components coincide for this weight-free scorer.',
                      'PD/ND diagnostics use per-query positivity across visible blocks and are reported separately from the Table 5 aggregates.',
                      'Rows from the same prompt and layer are correlated and are not treated as independent observations.']))
    print('Native Q/K reconstruction sanity:',sanity,flush=True)
    for label, group in [('all',all_summary),('common_nontrivial',matched_summary)]:
        for r in group:
            print(f'{label:18s} B={r["B_blocks"]:4d} n={r["n_rows"]:5d} proposal={r["proposal_recall"]:.4f} final={r["final_recall"]:.4f} IoU={r["final_IoU"]:.4f}')
    if not passed:
        raise RuntimeError('Native reconstruction failed. Recall is invalid; diagnostics saved.')


if __name__ == '__main__':
    main()
