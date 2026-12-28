"""Dependency-light configuration, provenance, and result helpers."""
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BASE = ROOT.parents[1]
REFERENCE_BENCHMARK = BASE / "benchmarks/dsv32/benchmark_all.py"


def source_hashes():
    # Both launchers use these selectors; include each distinct worker hook.
    files = [REFERENCE_BENCHMARK, *ROOT.rglob("*.py"), *(ROOT.parent / "dsv32_ttft").glob("*.py")]
    return {str(p.relative_to(BASE)): sha(p) for p in files}

DEFAULT_METHODS = ('exact_dsa', 'misa_h8', 'hisa_b128_m64',
                   'linear_direct_b2048', 'linear_refined_b8192')
RULER_FILES = ('niah_single_1', 'niah_single_2', 'niah_single_3',
               'niah_multikey_1', 'niah_multikey_2', 'niah_multikey_3',
               'niah_multiquery', 'niah_multivalue', 'vt', 'cwe', 'fwe',
               'qa_squad', 'qa_hotpot')
INPUT_LIMIT = 131072
MODEL_WINDOW = INPUT_LIMIT + 512


def gpu_check_name(method, rows, misa_profile='causal', hisa_profile='tiled'):
    if misa_profile not in ('causal','table10') or hisa_profile not in ('tiled','table10'):
        raise ValueError('Invalid selector profile')
    whole = ((method == 'misa_h8' and misa_profile == 'table10') or
             (method == 'hisa_b128_m64' and hisa_profile == 'table10'))
    return f'{method}_rows{rows}{"_table10" if whole else ""}.json'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def atomic_json(path, obj):
    path = Path(path)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + '\n')
    tmp.replace(path)


def fingerprint(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def source_paths():
    return {
        'vllm': Path(os.getenv('VLLM_REPO', BASE/'third_party/vllm')),
        'linear': Path(os.getenv('LINEAR_SRC', BASE/'runtime')),
        'misa': Path(os.getenv('MISA_SRC', BASE/'third_party/transarch/MISA_preprint/misa_vllm_patch_1stage/misa_vllm_patch')),
        'hisa': Path(os.getenv('HISA_SRC', BASE/'third_party/tilelang/examples/dsa_hisa')),
        'harness': Path(os.getenv('HARNESS', BASE/'third_party/lm-evaluation-harness')),
    }


def validate_model(model):
    cfg = json.loads((Path(model)/'config.json').read_text())
    expected = {'num_hidden_layers': 61, 'index_n_heads': 64,
                'index_head_dim': 128, 'index_topk': 2048, 'kv_lora_rank': 512}
    for key, val in expected.items():
        if cfg.get(key) != val:
            raise ValueError(f'{key}={cfg.get(key)}; expected V3.2 value {val}')
    if cfg.get('max_position_embeddings', 0) < MODEL_WINDOW:
        raise ValueError(f'Model must support {MODEL_WINDOW} tokens including generation; no RoPE override is applied')
    if cfg.get('quantization_config', {}).get('quant_method') != 'fp8':
        raise ValueError('Use the FP8 V3.2 checkpoint for this H20 launcher')
    return cfg


def task_hashes(harness):
    return {str(p.relative_to(harness)): sha(p)
            for folder in ['longbench2', 'ruler']
            for p in sorted((harness/'lm_eval/tasks'/folder).iterdir())
            if p.suffix in ('.py', '.yaml') or p.name == '_longbench_common_yaml'}


def load_reference():
    import importlib.util
    spec = importlib.util.spec_from_file_location('_dsv32_reference_benchmark', REFERENCE_BENCHMARK)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def summary(records):
    from collections import defaultdict
    groups = defaultdict(list)
    for r in records:
        groups[(r['benchmark'], r['task'], r['length_label'])].append(r)
    out = {}
    ruler = defaultdict(list)
    for (benchmark, task, length), rows in sorted(groups.items()):
        score = sum(r['score'] for r in rows)/len(rows)
        out[f'{benchmark}/{task}/{length}'] = {
            'n': len(rows), 'score': score,
            'length_finish_rate': sum(r['finish_reason'] == 'length' for r in rows)/len(rows),
            'empty_rate': sum(not r['text'].strip() for r in rows)/len(rows),
            'extract_fail_rate': sum(r.get('extract_fail', 0) for r in rows)/len(rows)}
        if benchmark == 'ruler':
            ruler[length].append(score)
    for length, scores in ruler.items():
        out[f'ruler/macro/{length}'] = {'tasks': len(scores), 'score': sum(scores)/len(scores)}
    return out
