#!/usr/bin/env python3
"""Aggregate the prespecified all-layer boundary diagnosis and validate targets."""
import argparse
import json
from pathlib import Path


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('root',type=Path)
    ap.add_argument('--previous',type=Path,required=True)
    a=ap.parse_args()
    files=[json.loads(p.read_text()) for p in sorted(a.root.glob('prompt_*.json'))]
    assert len(files)==96
    old=json.loads(a.previous.read_text())['captures']
    old={(r['prompt'],r['layer']):r for r in old}
    max_recall=max(abs(r['means']['native_recall']-old[r['prompt'],r['layer']]['means']['native_recall']) for r in files)
    max_corr=max(abs(r['means']['score_corr']-old[r['prompt'],r['layer']]['means']['score_corr']) for r in files)
    summary=json.loads((a.root/'summary.json').read_text())
    metrics=['native_recall','score_corr','boundary_band_256_sigma','boundary_count_0.1_sigma',
             'swap_gap_sigma','entered_within_2k','entered_within_4k',
             'entered_within_0.1_sigma_of_threshold','entered_mean_exact_rank',
             'set_score_regret_sigma','residual_rmse_all','residual_rmse_exact_topk']
    lines=['V4.1 frozen native-pool boundary diagnosis; 12 domains x 8 layers x 32 queries.',
           f'Validation: max recall delta={max_recall:.12g}; max correlation delta={max_corr:.12g}',
           'Gaps normalized by exact-score population standard deviation per query.',
           'Boundary band = exact rank 384 minus rank 640; count = within +/-0.1 sigma of K=512 cutoff.',
           'Entered = selected by linear Top512 but absent from reconstructed Exact Top512.',
           'Residual uses an all-candidate least-squares affine calibration of linear scores.',
           'Layer means average queries within files, then average 12 files equally.',
           'layer '+ ' '.join(metrics)]
    for l,r in summary['layers'].items():
        m=r['means']
        lines.append(l+' '+' '.join(f'{m[k]:.6f}' for k in metrics))
    domains=sorted({r['prompt'] for r in files})
    lines.append('Per-domain diagnostics:')
    for domain in domains:
        rr={r['layer']:r['means'] for r in files if r['prompt']==domain}
        narrow=min(rr,key=lambda l:rr[l]['boundary_band_256_sigma'])
        worst=min(rr,key=lambda l:rr[l]['native_recall'])
        lines.append(f'{domain}: narrowest boundary layer={narrow}, lowest recall layer={worst}, '
                     f"L24 vs L2 band={rr[24]['boundary_band_256_sigma']:.4f}/{rr[2]['boundary_band_256_sigma']:.4f}")
    lines.append('Boundary statistics describe retrieval associations, not causal effects or downstream attention quality.')
    text='\n'.join(lines)+'\n'
    print(text)
    (a.root/'REPORT.txt').write_text(text)
    (a.root/'validation.json').write_text(json.dumps(dict(max_recall_delta=max_recall,max_corr_delta=max_corr),indent=2)+'\n')


if __name__=='__main__': main()
