"""Offline 128K extension of the paper's 64K mechanism and proposal analyses.

Offline retrieval analysis on read-only captures.
Each file is staged on node-local scratch, processed, then the temporary copy
is removed. Compact per-file results permit resume without re-reading tensors.
"""
import argparse
import hashlib
import sys
import json
import os
import re
import shutil
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
BUDGETS = (4096, 8192, 16384)
K = 2048


sys.path.insert(0, str(HERE.parents[1]))
from analysis.mechanism import compute_generalization_signatures as signatures
from analysis.retrieval import analyze_misa_baseline as baseline

baseline.require_torch()


def atomic(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, indent=1, allow_nan=False))
    tmp.replace(path)


def safe_mechanism(path):
    original = torch.load
    def load(*args, **kwargs):
        kwargs.update(weights_only=True, mmap=True)
        return original(*args, **kwargs)
    with patch.object(torch, 'load', load):
        return signatures.process_file(path)


def metrics(sel, ref):
    ids = set(sel.tolist())
    inter = len(ids & ref)
    return {'recall': inter/K, 'iou': inter/len(ids | ref)}


def proposal_rows(path):
    """Reuse original MISA/HISA functions and exactly its scoring/selection rules.

    Omit router ablations; compute shared head products once per row. Reranking
    uses captured production scores, as in Fig 6(b), NOT FP32 recomputation.
    """
    torch.set_num_threads(4)
    d = torch.load(path, map_location='cpu', weights_only=True, mmap=True)
    q, w = d['q_index_post_rope'].float(), d['index_head_weights'].float()
    k = d['k_index_post_rope_dequant'].float()
    valid = d['valid_entry_count'].long()
    indices = torch.linspace(0, len(q)-1, min(32, len(q))).long().unique()
    cs = torch.zeros(len(k)+1, k.shape[1], dtype=torch.float64)
    cs[1:] = torch.cumsum(k.double(), 0)
    rows = []
    for ri in indices.tolist():
        nv = int(valid[ri])
        if nv < 16385:
            continue
        S = d['production_scores'][ri, :nv].float()
        ref = set(baseline.topk_set(S, K).tolist())
        native = set(d['production_topk_indices'][ri].tolist())
        qh, wh, kv = q[ri], w[ri], k[:nv]
        x = qh @ kv.T
        relu = torch.relu(x)
        rec = {'row_index': ri, 'nv': nv, 'native_topk_agreement': len(ref & native)/K,
               'fp32_exact_agreement': metrics(baseline.topk_set((wh[:, None]*relu).sum(0), K), ref)['recall'],
               'methods': {}}
        def add(name, sel, candidates=None):
            ncand = candidates.numel() if candidates is not None else 0
            result = metrics(sel, ref)
            result.update(cost=baseline.row_cost(name, nv, ncand), ncand=ncand,
                          saturated=bool(ncand and nv <= ncand))
            if candidates is not None:
                result['proposal_recall'] = len(set(candidates.tolist()) & ref)/K
            rec['methods'][name] = result
        linear = kv @ (wh[:, None]*qh).sum(0)
        add('lin1', baseline.topk_set(linear, K))
        kb, _, _ = baseline.block_pool(cs, nv, 1024)
        importance = (wh[:, None]*torch.relu(qh @ kb.T)).abs().mean(1)
        head_order = torch.argsort(importance, descending=True)
        routed = {}
        for h in (4, 8, 16):
            hh = head_order[:h].sort().values
            routed[h] = (wh[hh, None]*relu[hh]).sum(0)
            add(f'misa{h}', baseline.topk_set(routed[h], K))
        pooled, starts, ends = baseline.block_pool(cs, nv, 128)
        block_scores = (wh[:, None]*torch.relu(qh @ pooled.T)).sum(0)
        for b in BUDGETS:
            for name, score in ((f'lin2_k{b}', linear), (f'misa2_h8_k{b}', routed[8])):
                cand = baseline.topk_set(score, b)
                add(name, baseline.rerank_exact(cand, S, K), cand)
            blocks = baseline.topk_set(block_scores, b//128)
            blocks = torch.unique(torch.cat([blocks, torch.tensor([0, len(block_scores)-1])]))
            cand = torch.cat([torch.arange(int(starts[i]), int(ends[i])) for i in blocks.tolist()])
            add(f'hisa_k{b}', baseline.rerank_exact(cand, S, K), cand)
        rows.append(rec)
    return rows


def task(args):
    source, out, scratch = map(Path, args)
    stat = source.stat()
    source_info = {'path': str(source), 'bytes': stat.st_size, 'mtime_ns': stat.st_mtime_ns}
    if out.exists():
        old = json.loads(out.read_text())
        if old['source'] != source_info:
            raise ValueError(f'Source changed: {source}')
        return str(out), 'cached'
    start = time.monotonic()
    with tempfile.TemporaryDirectory(prefix='v32-file-', dir=scratch) as tmp:
        local = Path(tmp)/source.parent.name/source.name
        local.parent.mkdir()
        shutil.copy2(source, local)
        if local.stat().st_size != stat.st_size:
            raise IOError('Incomplete stage')
        mechanism = safe_mechanism(local)
        rows = proposal_rows(local)
    atomic(out, {'source': source_info, 'mechanism': mechanism,
                 'proposal_rows': rows, 'seconds': time.monotonic()-start})
    return str(out), f'{time.monotonic()-start:.1f}s'


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--capture-root', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--scratch', type=Path, required=True)
    ap.add_argument('--workers', type=int, default=6)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--length', type=int, default=131072)
    a = ap.parse_args()
    a.scratch.mkdir(parents=True, exist_ok=True)
    paths = sorted(a.capture_root.glob(f'prompt_*_plen{a.length:06d}/layer_*.csa.rank000.pt'))
    if not paths:
        raise ValueError('No capture files found')
    if a.limit:
        paths = paths[:a.limit]
    else:
        prompts = {p.parent for p in paths}
        assert len(prompts) == 12 and len(paths) == 732, (len(prompts), len(paths))
        for prompt in prompts:
            assert {int(re.search(r'layer_(\d+)', p.name)[1]) for p in paths if p.parent == prompt} == set(range(61))
    protocol = {'capture_root': str(a.capture_root), 'files': len(paths), 'rows_per_file': 32,
                'mechanism': 'Original 64K process_file, all 32 linspace rows, per-file mean; Pearson a,p and ordinal Spearman PD,ND',
                'proposals': 'Same 32 rows, nv>=16385, original Fig6(b) FP32 stage1 + captured production-score reranking',
                'cost': 'mean head-token products / mean visible prefix; not latency',
                'script_sha256': {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__), Path(signatures.__file__), Path(baseline.__file__)]}}
    if (a.out/'protocol.json').exists() and json.loads((a.out/'protocol.json').read_text()) != protocol:
        raise ValueError('Protocol changed; use a new output directory')
    atomic(a.out/'protocol.json', protocol)
    tasks = [(p, a.out/'per_file'/f'{p.parent.name}__{p.stem}.json', a.scratch) for p in paths]
    print(f'Analyzing {len(paths)} files, {a.workers} CPU workers, local scratch {a.scratch}', flush=True)
    start = time.monotonic()
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        jobs = [pool.submit(task, t) for t in tasks]
        for i, job in enumerate(as_completed(jobs), 1):
            name, duration = job.result()
            if i <= 6 or i % 12 == 0 or i == len(jobs):
                print(f'[{i}/{len(jobs)}] elapsed {time.monotonic()-start:.0f}s | {Path(name).name} | {duration}', flush=True)
    atomic(a.out/'complete.json', {'files': len(paths), 'elapsed_seconds': time.monotonic()-start})


if __name__ == '__main__':
    main()
