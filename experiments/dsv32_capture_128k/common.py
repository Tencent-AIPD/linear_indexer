"""Shared, dependency-light validation and provenance helpers."""
import hashlib
import json
import os
import re
from pathlib import Path

LENGTH = 131072
DOMAINS = ('books', 'papers', 'meetings', 'news', 'wiki_qa', 'gov_report',
           'dialogue', 'zh_qa', 'zh_legal', 'code_completion', 'code_repo', 'math')


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def atomic_json(path, obj):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    with tmp.open('w') as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


def load_records(path, max_prompts=None):
    records = []
    seen = set()
    with Path(path).open() as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            pid = r['prompt_id']
            if not re.fullmatch(r'prompt_[a-z_]+_plen131072', pid) or pid in seen:
                raise ValueError(f'Unsafe or duplicate prompt_id: {pid}')
            seen.add(pid)
            ids, pos = r['prompt_token_ids'], r['query_positions']
            if r['length'] != LENGTH or len(ids) != LENGTH:
                raise ValueError(f'{pid}: expected exactly {LENGTH} real input tokens')
            if not all(type(t) is int and t >= 0 for t in ids):
                raise ValueError(f'{pid}: invalid token IDs')
            if (not pos or not all(type(p) is int for p in pos)
                    or pos != sorted(set(pos)) or pos[0] < 2047 or pos[-1] >= LENGTH):
                raise ValueError(f'{pid}: invalid query positions')
            records.append(r)
    if not records:
        raise ValueError('Dataset is empty')
    if max_prompts is not None:
        if max_prompts < 1:
            raise ValueError('max_prompts must be positive')
        records = records[:max_prompts]
    return records


def model_config(model):
    path = Path(model) / 'config.json'
    cfg = json.loads(path.read_text())
    required = {'num_hidden_layers': 61, 'index_n_heads': 64,
                'index_head_dim': 128, 'index_topk': 2048, 'kv_lora_rank': 512}
    for key, value in required.items():
        if cfg.get(key) != value:
            raise ValueError(f'Model {key}={cfg.get(key)}, expected {value}')
    if cfg.get('max_position_embeddings', 0) < LENGTH + 1:
        raise ValueError('Model config cannot accommodate 128K input + 1 output token')
    if cfg.get('quantization_config', {}).get('quant_method') != 'fp8':
        raise ValueError('This 8-H20 launcher requires the existing FP8 checkpoint')
    return cfg


def manifest_dataset(manifest, capture_dir):
    """Find the dataset after exporting a run without rewriting its provenance."""
    original = Path(manifest['dataset'])
    exported = Path(capture_dir).parent/'data'/original.name
    for path in (exported, original):
        if path.is_file() and sha256(path) == manifest['dataset_sha256']:
            return path
    raise FileNotFoundError('No matching original/exported dataset found')
