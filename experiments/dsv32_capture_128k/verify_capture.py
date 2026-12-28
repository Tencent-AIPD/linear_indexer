"""Validate all 61 DSA layers on CPU, using safe weights-only tensor loading."""
import argparse
import json
from pathlib import Path

from common import atomic_json, load_records, manifest_dataset


def verify_prompt(root, record, progress_callback=None):
    import torch
    directory = Path(root) / record['prompt_id']
    expected = {f'layer_{i:03d}.csa.rank000.pt' for i in range(61)}
    actual = {p.name for p in directory.glob('*.csa.rank000.pt')}
    if actual != expected:
        raise ValueError(f'{directory}: missing={sorted(expected-actual)}, extra={sorted(actual-expected)}')
    positions = torch.tensor(record['query_positions'], dtype=torch.long)
    m = len(positions)
    for layer_number, name in enumerate(sorted(expected), 1):
        p = torch.load(directory/name, map_location='cpu', weights_only=True, mmap=True)
        def check(ok, reason):
            if not ok:
                raise ValueError(f'{directory/name}: {reason}')
        check(p.get('prompt_id') == record['prompt_id'], 'prompt ID mismatch')
        check(p['compress_ratio'] == 1, 'DSA compression ratio must be 1')
        check(torch.equal(p['sampled_query_positions'].long(), positions), 'missing/incorrect sampled positions')
        valid = p['valid_entry_count'].long()
        check(torch.equal(valid, positions + 1), 'DSA visible token counts must equal position+1')
        q, k, w = p['q_index_post_rope'], p['k_index_post_rope_dequant'], p['index_head_weights']
        check(tuple(q.shape) == (m, 64, 128), f'Q shape {q.shape}')
        check(tuple(w.shape) == (m, 64), f'weight shape {w.shape}')
        check(tuple(k.shape) == (int(valid.max()), 128), f'K shape {k.shape}')
        check(bool(torch.isfinite(q).all() and torch.isfinite(k).all() and torch.isfinite(w).all()), 'non-finite operands')
        idx, scores = p['production_topk_indices'].long(), p['production_scores']
        check(tuple(idx.shape) == (m, 2048), f'Top-K shape {idx.shape}')
        check(tuple(scores.shape) == (m, len(k)), f'score shape {scores.shape}')
        for row, count in enumerate(valid.tolist()):
            selected = idx[row]
            check(bool(((selected >= 0) & (selected < count)).all()), f'noncausal/padded Top-K row {row}')
            check(len(torch.unique(selected)) == 2048, f'duplicate Top-K row {row}')
            check(bool(torch.isfinite(scores[row, :count]).all()), f'non-finite valid scores row {row}')
            check(bool(torch.isneginf(scores[row, count:]).all()), f'unmasked future scores row {row}')
        del p, q, k, w, idx, scores
        if progress_callback is not None:
            progress_callback(layer_number, 61)
    return {'prompt_id': record['prompt_id'], 'layers': 61, 'queries_per_layer': m,
            'max_visible_tokens': int(positions.max()) + 1, 'status': 'verified'}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--capture-dir', type=Path, required=True)
    a = ap.parse_args()
    manifest = json.loads((a.capture_dir/'manifest.json').read_text())
    records = load_records(manifest_dataset(manifest, a.capture_dir), manifest.get('max_prompts'))
    results = [verify_prompt(a.capture_dir, r) for r in records]
    atomic_json(a.capture_dir/'verification.json', {'prompts': results, 'status': 'verified'})
    print(f'PASS: {len(results)} prompts, {len(results)*61} complete DSA layer files')


if __name__ == '__main__':
    main()
