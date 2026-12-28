"""Dedicated single-request V3.2 family 128K capture; no model/source patches."""
import argparse
import datetime
import json
import os
import re
import subprocess
import traceback
from pathlib import Path

from common import LENGTH, atomic_json, load_records, model_config, sha256


def source_checks(repo):
    needed = {
        'vllm/model_executor/models/deepseek_v2.py': ['capture_v32_indexer_queries'],
        'vllm/model_executor/layers/sparse_attn_indexer.py': ['capture_csa_prefill_chunk', 'VLLM_CAPTURE_COMPRESS_RATIO'],
        'vllm/models/deepseek_v4/research_capture.py': ['VLLM_DSV4_CAPTURE_CONTROL', 'csa_completed', 'compress_ratio'],
        'vllm/envs.py': ['VLLM_SPARSE_INDEXER_MAX_LOGITS_MB'],
    }
    hashes = {}
    for rel, markers in needed.items():
        p = repo / rel
        text = p.read_text()
        if any(s not in text for s in markers):
            raise RuntimeError(f'Required old capture hook missing in {p}; do not switch to an unpatched vLLM wheel')
        hashes[rel] = sha256(p)
    return hashes


def preflight(a):
    cfg = model_config(a.model)
    hashes = source_checks(a.vllm_repo)
    import torch
    import vllm
    version = re.match(r'(\d+)\.(\d+)', torch.__version__)
    if not version or tuple(map(int, version.groups())) < (2, 6):
        raise RuntimeError('Use PyTorch >=2.6 for safe capture-file verification')
    loaded = Path(vllm.__file__).resolve()
    expected = (a.vllm_repo/'vllm').resolve()
    if expected not in loaded.parents:
        raise RuntimeError(f'Wrong vLLM loaded: {loaded}; expected {expected}')
    if not torch.cuda.is_available() or torch.cuda.device_count() < a.tp:
        raise RuntimeError(f'Need {a.tp} visible CUDA devices in the existing H20 environment')
    # Do not call get_device_properties here: it initializes the driver's
    # CUDA context before spawning the memory-constrained vLLM workers.
    try:
        gpu_info = subprocess.check_output(
            ['nvidia-smi', '--query-gpu=index,name,memory.total,memory.free', '--format=csv,noheader'],
            text=True, timeout=20).strip()
    except (OSError, subprocess.SubprocessError):
        gpu_info = 'nvidia-smi unavailable'
    if not 0.80 <= a.gpu_memory_utilization <= 0.98:
        raise ValueError('GPU_MEMORY_UTILIZATION must be in [0.80,0.98]')
    if not 128 <= a.chunk <= 8192:
        raise ValueError('PREFILL_CHUNK must be in [128,8192]')
    try:
        rev = subprocess.check_output(['git','-C',str(a.vllm_repo),'rev-parse','HEAD'], text=True).strip()
    except subprocess.CalledProcessError:
        rev = None
    return {'torch': torch.__version__, 'cuda': torch.version.cuda,
            'vllm': getattr(vllm, '__version__', 'unknown'), 'vllm_file': str(loaded),
            'vllm_commit': rev, 'source_hashes': hashes, 'physical_gpu_inventory': gpu_info,
            'cuda_visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES', 'unset'),
            'worker_multiproc_method': os.environ.get('VLLM_WORKER_MULTIPROC_METHOD'),
            'model_config_sha256': sha256(Path(a.model)/'config.json'),
            'model_architecture': cfg.get('architectures'),
            'checkpoint_note': f"Capture checkpoint: {Path(a.model).resolve()}"}


def control(path, record=None, output=None):
    atomic_json(path, {'enabled': record is not None,
                      'output_dir': str(output.resolve()) if output else None,
                      'prompt_id': record['prompt_id'] if record else '',
                      'query_positions': record['query_positions'] if record else [],
                      'capture_hca': False, 'capture_attn': False})


def collect(a, runtime):
    records = load_records(a.dataset, a.max_prompts)
    build_manifest = json.loads(a.dataset.with_suffix('.manifest.json').read_text())
    if (build_manifest['dataset_sha256'] != sha256(a.dataset)
            or build_manifest['config_sha256'] != runtime['model_config_sha256']
            or build_manifest['model'] != str(Path(a.model).resolve())):
        raise ValueError('Dataset/model provenance mismatch; rebuild in a fresh OUT')
    # Refuse to overwrite any completed/partial captures. The shell launcher
    # assigns a fresh timestamped directory to every invocation.
    a.output_dir.mkdir(parents=True, exist_ok=True)
    if any(a.output_dir.iterdir()):
        raise FileExistsError(f'Capture directory is not empty: {a.output_dir}')
    path = a.output_dir/'capture_control.json'
    control(path)
    os.environ['VLLM_DSV4_CAPTURE_CONTROL'] = str(path.resolve())
    engine_args = {
        'model': a.model, 'skip_tokenizer_init': True,
        'tensor_parallel_size': a.tp, 'gpu_memory_utilization': a.gpu_memory_utilization,
        'kv_cache_dtype': 'fp8_ds_mla', 'max_model_len': LENGTH+1,
        'max_num_batched_tokens': a.chunk, 'max_num_seqs': 1,
        'enable_chunked_prefill': True, 'enable_prefix_caching': False,
        'enforce_eager': True, 'seed': 0, 'disable_log_stats': False,
    }
    manifest = {'schema_version': 1, 'status': 'initializing', 'model': a.model,
                'dataset': str(a.dataset.resolve()), 'dataset_sha256': sha256(a.dataset),
                'max_prompts': a.max_prompts, 'input_length': LENGTH,
                'tensor_parallel_size': a.tp, 'kv_cache_dtype': 'fp8_ds_mla',
                'capture_hca': False, 'capture_attn': False, 'engine_args': engine_args,
                'runtime': runtime, 'prompts': [], 'verified_prompts': [],
                'requested_prompts': [r['prompt_id'] for r in records],
                'capture_mode': 'eager, batch_size=1, chunked prefill; original hook-accumulated capture',
                'sampling_note': 'One generated token; only prefill queries are captured. Legacy 128-row sampling unchanged.',
                'indexer_logits_limit_MB': os.environ['VLLM_SPARSE_INDEXER_MAX_LOGITS_MB'],
                'started_at': datetime.datetime.now(datetime.timezone.utc).isoformat()}
    manifest_path = a.output_dir/'manifest.json'
    atomic_json(manifest_path, manifest)
    try:
        from vllm import LLM, SamplingParams
        from verify_capture import verify_prompt
        from progress import CaptureProgress, verify_progress
        print('Engine arguments:', json.dumps(engine_args, indent=2), flush=True)
        llm = LLM(**engine_args)
        # No extra 128K warm-up: capture is not a latency benchmark.
        for prompt_number, r in enumerate(records, 1):
            manifest.update(status='capturing', current_prompt=r['prompt_id'])
            atomic_json(manifest_path, manifest)
            print(f"Capturing {r['prompt_id']} ({len(r['query_positions'])} query rows)", flush=True)
            control(path, r, a.output_dir)
            try:
                label = f'{prompt_number}/{len(records)} {r["prompt_id"]}'
                with CaptureProgress(a.output_dir, r, label, a.progress_interval):
                    llm.generate([{'prompt_token_ids': r['prompt_token_ids']}],
                                 SamplingParams(temperature=0, ignore_eos=True, max_tokens=1, detokenize=False),
                                 use_tqdm=False)
            finally:
                control(path)
            manifest['prompts'].append(r['prompt_id'])
            manifest['status'] = 'verifying'
            atomic_json(manifest_path, manifest)
            manifest['verified_prompts'].append(verify_prompt(a.output_dir, r, verify_progress(label)))
            atomic_json(manifest_path, manifest)
            print(f"Verified 61 layers for {r['prompt_id']}", flush=True)
        manifest.update(status='complete', current_prompt=None)
        atomic_json(a.output_dir/'verification.json', {'status': 'verified', 'prompts': manifest['verified_prompts']})
    except BaseException:
        manifest.update(status='failed', error=traceback.format_exc())
        raise
    finally:
        control(path)
        manifest['finished_at'] = datetime.datetime.now(datetime.timezone.utc).isoformat()
        atomic_json(manifest_path, manifest)
    print(f'COMPLETE: {a.output_dir.resolve()}', flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--model', default=str(Path(__file__).resolve().parents[2] / 'models/DeepSeek-V3.2'))
    ap.add_argument('--vllm-repo', type=Path, default=(Path(__file__).resolve().parents[2] / 'third_party/vllm'))
    ap.add_argument('--dataset', type=Path)
    ap.add_argument('--output-dir', type=Path)
    ap.add_argument('--tp', type=int, default=8, choices=[8])
    ap.add_argument('--chunk', type=int, default=2048)
    ap.add_argument('--gpu-memory-utilization', type=float, default=.94)
    ap.add_argument('--max-prompts', type=int)
    ap.add_argument('--progress-interval', type=float, default=10,
                    help='Read-only progress refresh in seconds; 0 disables automatic display')
    ap.add_argument('--check-only', action='store_true')
    a = ap.parse_args()
    # Must be set before importing vLLM/worker modules, including in check mode.
    os.environ['VLLM_PLUGINS'] = ''
    os.environ['VLLM_CAPTURE_COMPRESS_RATIO'] = '1'
    os.environ.setdefault('VLLM_WORKER_MULTIPROC_METHOD', 'spawn')
    os.environ.setdefault('VLLM_SPARSE_INDEXER_MAX_LOGITS_MB', '256')
    runtime = preflight(a)
    print(json.dumps(runtime, indent=2), flush=True)
    if not a.check_only:
        if a.dataset is None or a.output_dir is None:
            ap.error('--dataset and --output-dir are required for capture')
        collect(a, runtime)


if __name__ == '__main__':
    main()
