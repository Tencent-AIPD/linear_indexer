"""Collect read-only QSA operands and production selections from an unmodified model."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from common import model_info, runtime_info, sha, source_hashes, verify_prompt, write_json


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument('--model', required=True)
    p.add_argument('--dataset', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--tp', type=int, default=8)
    p.add_argument('--chunk', type=int, default=8192)
    p.add_argument('--memory', type=float, default=.85)
    p.add_argument('--max-prompts', type=int, default=12)
    p.add_argument('--smoke', action='store_true')
    p.add_argument('--engine-args-json', default='{}')
    a = p.parse_args()
    if a.chunk < 256 or a.chunk % 128:
        p.error('--chunk must be a positive multiple of 128, at least 256')
    if os.environ.get('QSA_CAPTURE_ENABLE') != '1':
        raise RuntimeError('Use run_qsa.sh so worker hooks are installed before import')
    runtime, info = runtime_info(), model_info(a.model)
    dataset_manifest = json.loads(a.dataset.with_suffix('.manifest.json').read_text())
    if dataset_manifest['dataset_sha256'] != sha(a.dataset) or dataset_manifest['model'] != info:
        raise RuntimeError('Dataset/model provenance mismatch; build with this Qwen tokenizer')
    records = [json.loads(line) for line in a.dataset.read_text().splitlines() if line.strip()][:a.max_prompts]
    if not records or a.max_prompts < 1:
        raise ValueError('No prompts')
    for r in records:
        if len(r['prompt_token_ids']) != r['length'] or max(r['prompt_token_ids']) >= info['vocab_size']:
            raise ValueError('Invalid dataset tokens')
    if a.smoke:
        a.chunk = min(a.chunk, 4096)
        records = records[:1]
        records[0] = dict(records[0], prompt_token_ids=records[0]['prompt_token_ids'][:8192], length=8192,
                          query_positions=[2047, 4094, 4095, 4096, 6143, 8190, 8191])
    args = dict(model=a.model, dtype='bfloat16', tensor_parallel_size=a.tp,
                enable_expert_parallel=True, kernel_config={'moe_backend': 'triton'},
                engram_config={'cpu_offload': True}, language_model_only=True,
                max_model_len=max(r['length'] for r in records)+1,
                # Capacity follows the official QSA/GDN recipe; generate() below
                # still submits exactly one request and the hook enforces this.
                max_num_batched_tokens=a.chunk, max_num_seqs=256,
                gpu_memory_utilization=a.memory, kv_cache_dtype='auto',
                enable_chunked_prefill=True, enable_prefix_caching=False,
                enforce_eager=True, skip_tokenizer_init=False, seed=0,
                trust_remote_code=False, attention_config={'indexer_kv_dtype': 'bf16'})
    extra = json.loads(a.engine_args_json)
    protected = {'model', 'max_model_len', 'max_num_seqs', 'max_num_batched_tokens',
                 'attention_config', 'enforce_eager', 'enable_prefix_caching', 'skip_tokenizer_init',
                 'speculative_config', 'dtype', 'enable_chunked_prefill', 'language_model_only'}
    if protected & extra.keys():
        raise ValueError(f'Cannot override capture invariants: {protected & extra.keys()}')
    args.update(extra)
    identity = dict(runtime=runtime, model=info, dataset_sha256=sha(a.dataset),
                    code=source_hashes(), engine_args=args, smoke=a.smoke,
                    protocol='BF16 indexer; rank0 replicated 4 heads; teacher-forced corpus prefill with native retrieval; capture only')
    run_id = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    a.output.mkdir(parents=True, exist_ok=True)
    # One live writer per capture output. Stale lock is left on abrupt termination.
    lock = a.output/'capture.lock'
    fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    os.write(fd, f'pid={os.getpid()}\n'.encode())
    os.close(fd)
    control = (a.output/'control.json').resolve()
    try:
        manifest_path = a.output/'manifest.json'
        if manifest_path.exists():
            existing = json.loads(manifest_path.read_text())
            if existing['run_id'] != run_id:
                raise ValueError('Capture signature changed; use a fresh output directory')
        else:
            write_json(manifest_path, dict(run_id=run_id, identity=identity,
                                          expected_prompt_count=1 if a.smoke else 12))
        pending = []
        for r in records:
            marker = a.output/r['prompt_id']/'complete.json'
            if marker.exists():
                verify_prompt(marker.parent, r, info['layers'], run_id)
                print(f'Already complete: {r["prompt_id"]}', flush=True)
            else:
                if list((a.output/r['prompt_id']).glob('*.pt')):
                    raise RuntimeError(f'Partial prompt found: {r["prompt_id"]}; preserve it and use a fresh output directory')
                pending.append(r)
        if not pending:
            print('All requested captures already complete')
            return
        write_json(control, {'enabled': False})
        os.environ['QSA_CAPTURE_CONTROL'] = str(control)
        from vllm import LLM, SamplingParams
        print(json.dumps(args, indent=2), flush=True)
        llm = LLM(**args)
        for r in pending:
            print(f'Capturing {r["prompt_id"]}, {r["length"]} tokens', flush=True)
            write_json(control, dict(enabled=True, run_id=run_id, output=str(a.output.resolve()),
                                    prompt_id=r['prompt_id'], query_positions=r['query_positions']))
            try:
                llm.generate([{'prompt_token_ids': r['prompt_token_ids']}],
                             SamplingParams(temperature=0, max_tokens=1, ignore_eos=True, detokenize=False), use_tqdm=False)
            finally:
                write_json(control, {'enabled': False})
            files = verify_prompt(a.output/r['prompt_id'], r, info['layers'], run_id)
            write_json(a.output/r['prompt_id']/'complete.json', dict(run_id=run_id, domain=r['domain'],
                       prompt_id=r['prompt_id'], length=r['length'], query_positions=r['query_positions'],
                       layers=info['layers'], files=files))
            print(f'CAPTURE PASSED: {len(info["layers"])} layers x {len(r["query_positions"])} rows', flush=True)
        print('All requested captures complete', flush=True)
    finally:
        write_json(control, {'enabled': False})
        lock.unlink()


if __name__ == '__main__':
    main()
