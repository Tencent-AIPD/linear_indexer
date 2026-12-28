"""Contracts shared by the QSA capture and offline analysis."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path

VLLM_VERSION = '0.33.0'
SOURCE_HASHES = {
    'models/qwen4_exp/nvidia/indexer_qsa.py': '5ec55e6f17cc8f8b5bae9cb1b1032fed2d214eb7428252938ada00fc1aee0832',
    'models/qwen4_exp/nvidia/ops/qsa_indexer.py': '8ee084541582f1ab597481342e8b9652b7e6d651515a698a0f8aee6e1401ec04',
}


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False))
    tmp.replace(path)


def source_hashes():
    return {p.name: sha(p) for p in sorted(Path(__file__).parent.glob('*.py'))}


def model_info(model):
    path = Path(model)
    cfg = json.loads((path / 'config.json').read_text())
    text = cfg.get('text_config', cfg)
    if cfg.get('model_type') != 'qwen4_exp':
        raise ValueError(f'Expected Qwen3.8-Flash-Next qwen4_exp config, got {cfg.get("model_type")}')
    expected = dict(indexer_n_heads=4, indexer_kv_heads=1, indexer_head_dim=128,
                    indexer_budget=2048, indexer_compress_ratio=4)
    for key, value in expected.items():
        if text.get(key) != value:
            raise ValueError(f'Unexpected {key}: {text.get(key)} != {value}; review capture contract')
    layers = [i for i, kind in enumerate(text['layer_types']) if kind == 'full_attention']
    if layers != list(range(3, 48, 4)):
        raise ValueError(f'Unexpected QSA layers: {layers}')
    files = ['config.json', 'generation_config.json', 'tokenizer.json',
             'tokenizer_config.json', 'chat_template.jinja', 'model.safetensors.index.json']
    return dict(model=str(path.resolve()), **expected, layers=layers,
                vocab_size=text['vocab_size'],
                quantization=cfg.get('quantization_config', text.get('quantization_config')),
                files={n: sha(path/n) for n in files if (path/n).is_file()})


def runtime_info():
    import importlib.metadata as md
    import vllm
    root = Path(vllm.__file__).parent
    if md.version('vllm') != VLLM_VERSION:
        raise RuntimeError(f'Use the isolated vllm=={VLLM_VERSION} environment, not {md.version("vllm")}')
    actual = {name: sha(root/name) for name in SOURCE_HASHES}
    if actual != SOURCE_HASHES:
        raise RuntimeError(f'QSA source differs from reviewed v{VLLM_VERSION}; refusing an unverified hook: {actual}')
    return dict(vllm=md.version('vllm'), torch=md.version('torch'),
                transformers=md.version('transformers'), sources=actual, root=str(root))


def check_chunk(c):
    """Structural/causal validation; real kernel numerical checks are separate."""
    import torch
    q, k, p, v = c['q'], c['keys'], c['positions'], c['visible_blocks']
    if q.ndim != 3 or q.shape[1:] != (4, 128) or k.ndim != 2 or k.shape[1] != 128:
        raise ValueError('Unexpected Q/K shape')
    if len(p) != len(q) or not torch.equal(v, (p + 1)//4):
        raise ValueError('Incorrect causal block visibility')
    if c['token_topk'] != 2048 or c['compress_ratio'] != 4:
        raise ValueError('Wrong block/token budget')
    if int(v.max()) != len(k) or len(p.unique()) != len(p):
        raise ValueError('Invalid keys or duplicate query positions')
    if c['native_scores'].shape != (len(q), len(k)):
        raise ValueError('Native score shape mismatch')
    if c['native_blocks'].shape != (len(q), 512) or c['native_tokens'].shape != (len(q), 2052):
        raise ValueError('Native packed selection shape mismatch')
    for i, visible in enumerate(v.tolist()):
        ids = c['native_blocks'][i]
        ids = ids[ids >= 0].long()
        if len(ids) != min(512, visible) or len(ids.unique()) != len(ids) or (ids >= visible).any():
            raise ValueError('Invalid native block IDs')
        if not torch.isfinite(c['native_scores'][i, :visible]).all():
            raise ValueError('Nonfinite visible native scores')
        expanded = (ids[:, None]*4 + torch.arange(4)).flatten()
        tail = torch.arange(visible*4, int(p[i])+1)
        expected = torch.cat([expanded, tail]).sort().values
        packed = c['native_tokens'][i]
        count = int(packed[-1])
        actual = packed[:-1][packed[:-1] >= 0].long().sort().values
        if count != len(actual) or not torch.equal(actual, expected):
            raise ValueError('Native expansion/tail/count-column check failed')


def verify_prompt(root, record, layers, run_id):
    import torch
    root = Path(root)
    expected = sorted(record['query_positions'])
    files = sorted(root.glob('*.pt'))
    by_layer = {layer: [] for layer in layers}
    for path in files:
        c = torch.load(path, map_location='cpu', weights_only=True)
        check_chunk(c)
        if c['run_id'] != run_id or c['prompt_id'] != record['prompt_id'] or c['layer'] not in by_layer:
            raise ValueError(f'Capture provenance mismatch: {path}')
        by_layer[c['layer']].extend(c['positions'].tolist())
    for layer, positions in by_layer.items():
        if sorted(positions) != expected:
            raise ValueError(f'{record["prompt_id"]} layer {layer}: expected {len(expected)} distinct queries, found {len(positions)}')
    return [p.name for p in files]
