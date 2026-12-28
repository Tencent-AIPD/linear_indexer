"""Sequential, resumable V3.2 downstream evaluation with frozen token inputs."""
import argparse
import datetime
import json
import os
import sys
import time
from pathlib import Path

from common import (MODEL_WINDOW, ROOT, atomic_json, fingerprint, load_reference, REFERENCE_BENCHMARK,
                    sha, source_paths, summary, task_hashes, validate_model)
from official_prompt import encoding_provenance, validate_official_checkpoint, validate_tokenizer
from online_indexer import SCOPE
from prefill_indexer import METHODS


def runtime_provenance(a):
    paths = source_paths()
    cfg = validate_official_checkpoint(a.model)
    hashes = {}
    for name, directory in [('code',ROOT), ('linear',paths['linear']),
                            ('misa',paths['misa']), ('hisa',paths['hisa'])]:
        for p in sorted(directory.glob('*.py')):
            hashes[f'{name}/{p.name}'] = sha(p)
    for rel in ('vllm/model_executor/layers/sparse_attn_indexer.py',
                'vllm/model_executor/models/deepseek_v2.py'):
        hashes[rel] = sha(paths['vllm']/rel)
    hashes['benchmarks/dsv32/benchmark_all.py'] = sha(REFERENCE_BENCHMARK)
    return {'model':str(Path(a.model).resolve()),'model_config':cfg,
            'encoding':encoding_provenance(),
            'model_config_sha256':sha(Path(a.model)/'config.json'),
            'method':a.method,'repeat':a.repeat,'tp':a.tp,'chunk':a.chunk,
            'memory_utilization':a.memory,'dataset_sha256':sha(a.dataset),
            'code_hashes':hashes,'scope':SCOPE,'decode_method':'exact_dsa',
            'misa_partial_block':'official global-block mean, matching TTFT table10 profile',
            'misa_profile':'table10','hisa_profile':'table10',
            'selector_query_policy':'whole_prefill for MISA/HISA; fixed 512-row tiles for Linear',
            'max_model_len':MODEL_WINDOW,'prefix_caching':False,
            'sampling':{'temperature':0,'seed':0,'task_budgets':True,'stop_token_ids':[1]},
            'benchmark_filter':a.benchmark,'length_filter':a.length_label,
            'limit':a.limit,'smoke':a.smoke,'indexer_rows':512}


def verify_hooks(stats_dir, method, tp):
    records = [json.loads(p.read_text()) for p in stats_dir.glob('worker_*.json')]
    active = [r for r in records if r['layers']]
    if len(active) != tp:
        raise RuntimeError(f'Expected {tp} active TP worker hook reports, got {len(active)}')
    for r in active:
        if r['method'] != method or len(r['layers']) != 61:
            raise RuntimeError(f'Wrong method/layer coverage: {r}')
        if (r.get('scope') != SCOPE or r.get('decode_method') != 'exact_dsa'
                or r.get('misa_pooling') != 'official_global_block_mean'):
            raise RuntimeError('Wrong prefill-only scope, decode or MISA pooling')
        for counts in r['layers'].values():
            pre = 'native_prefill' if method == 'exact_dsa' else 'custom_prefill'
            other = 'custom_prefill' if method == 'exact_dsa' else 'native_prefill'
            if (not counts.get('prefill') or not counts.get('decode')
                    or counts.get(pre,0) != counts['prefill']
                    or counts.get('native_decode',0) != counts['decode']
                    or counts.get('custom_decode') != 0 or counts.get(other) != 0):
                raise RuntimeError('Expected requested prefill method and exclusively native DSA decode')
    return {'workers':len(active),'layers_per_worker':61,'scope':SCOPE,
            'prefill_method':method,'decode_method':'exact_dsa'}


def iter_records(path):
    with path.open() as f:
        for line in f:
            record = json.loads(line)
            expected = record.pop('record_sha256')
            if fingerprint(record) != expected:
                raise ValueError(f'Dataset record hash mismatch: {record.get("id")}')
            record['record_sha256'] = expected
            yield record


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--model', required=True)
    ap.add_argument('--dataset', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--method', choices=METHODS, required=True)
    ap.add_argument('--checks',type=Path,required=True)
    ap.add_argument('--tp',type=int,choices=[8,16],default=8)
    ap.add_argument('--chunk',type=int,default=2048)
    ap.add_argument('--memory',type=float,default=.92)
    ap.add_argument('--repeat',type=int,default=1)
    ap.add_argument('--limit',type=int)
    ap.add_argument('--benchmark',choices=['longbench2','ruler'])
    ap.add_argument('--length-label',type=int,choices=[65536,131072])
    ap.add_argument('--smoke',action='store_true')
    ap.add_argument('--check-only',action='store_true')
    a = ap.parse_args()
    if a.limit is not None and a.limit < 1:
        ap.error('--limit must be positive')
    if a.chunk != 2048:
        ap.error('This TTFT-matched quality experiment requires a 2048-token prefill chunk')
    if os.environ.get('MISA_PROFILE') != 'table10' or os.environ.get('HISA_PROFILE') != 'table10':
        ap.error('Use run_eval.sh: both selector profiles must be table10')
    if not 128 <= a.chunk <= 8192 or not .8 <= a.memory <= .98:
        ap.error('Require chunk in [128,8192] and memory utilization in [.8,.98]')
    if os.environ.get('DSV32_EVAL_ENABLE') != '1' or os.environ.get('DSV32_EVAL_METHOD') != a.method:
        raise RuntimeError('Use run_eval.sh so hooks are installed before vLLM import')
    paths = source_paths()
    sys.path.insert(0,str(paths['harness']))
    manifest = json.loads(a.dataset.with_suffix('.manifest.json').read_text())
    if manifest['provenance'].get('encoding') != encoding_provenance():
        raise ValueError('Not a matching official V3.2 dataset; rebuild in a fresh OUT')
    if manifest['sha256'] != sha(a.dataset):
        raise ValueError('Frozen dataset hash mismatch')
    if manifest['provenance']['task_hashes'] != task_hashes(paths['harness']):
        raise ValueError('Harness changed since dataset creation; use the matching revision')
    if manifest['provenance']['config_sha256'] != sha(Path(a.model)/'config.json') or manifest['provenance']['model'] != str(Path(a.model).resolve()):
        raise ValueError('Dataset was prepared for a different model; rebuild separately')
    for name, expected in manifest['provenance']['tokenizer_files'].items():
        if sha(Path(a.model)/name) != expected:
            raise ValueError(f'Tokenizer file changed since dataset creation: {name}')
    settings = runtime_provenance(a)
    import torch
    import vllm
    if paths['vllm'].resolve() not in Path(vllm.__file__).resolve().parents:
        raise RuntimeError(f'Wrong vLLM import: {vllm.__file__}')
    if not torch.cuda.is_available() or torch.cuda.device_count() < a.tp:
        raise RuntimeError(f'Requires {a.tp} CUDA GPUs; run on the H20 machine')
    from common import gpu_check_name
    from check_gpu import source_signature
    check = json.loads((a.checks/gpu_check_name(a.method,512,'table10','table10')).read_text())
    if (check.get('status') != 'passed' or check.get('method') != a.method
            or check.get('source_signature') != source_signature()
            or check.get('torch') != torch.__version__
            or (a.method == 'misa_h8' and check.get('misa_profile') != 'table10')
            or (a.method == 'hisa_b128_m64' and check.get('hisa_profile') != 'table10')):
        raise RuntimeError('Missing/current selector certificate; run gpu-check in this folder')
    settings.update(torch=torch.__version__, cuda=torch.version.cuda,
                    vllm=getattr(vllm,'__version__','unknown'))
    print(json.dumps(settings,indent=2),flush=True)
    if a.check_only:
        return
    a.output.mkdir(parents=True,exist_ok=True)
    signature = fingerprint(settings)
    manifest_path = a.output/'manifest.json'
    if manifest_path.exists():
        saved = json.loads(manifest_path.read_text())
        if saved['signature'] != signature:
            raise ValueError('Resume configuration differs; choose a fresh OUT')
    elif any(a.output.iterdir()):
        raise ValueError('Output has files but no matching manifest')
    run_manifest = {'signature':signature,'settings':settings,'status':'initializing',
                    'dataset_counts':manifest['counts'], 'started_at':datetime.datetime.now(datetime.timezone.utc).isoformat()}
    atomic_json(manifest_path,run_manifest)
    records_dir = a.output/'records'
    records_dir.mkdir(exist_ok=True)
    attempt = a.output/f'hooks_{time.time_ns()}'
    attempt.mkdir()
    os.environ['DSV32_EVAL_STATS'] = str(attempt.resolve())
    from vllm import LLM, SamplingParams
    from lm_eval.tasks.longbench2 import utils as lb
    from lm_eval.tasks.ruler import common_utils as ruler
    engine_args = dict(model=a.model,skip_tokenizer_init=True,tensor_parallel_size=a.tp,
                       kv_cache_dtype='fp8_ds_mla',max_model_len=MODEL_WINDOW,
                       max_num_seqs=1,max_num_batched_tokens=a.chunk,
                       enable_chunked_prefill=True,enable_prefix_caching=False,
                       enforce_eager=True,gpu_memory_utilization=a.memory,seed=0)
    llm = LLM(**engine_args)
    # Force >B prefill and >=1 decode step. A refined-arm smoke shorter than
    # B would exercise only the mathematically exact full-proposal shortcut.
    # Copy real token IDs solely for a discarded path check; never score it.
    first = next(iter_records(a.dataset))
    spec = load_reference().METHOD_SPECS[a.method]
    check_length = max(4096, int(spec.get('budget',2048))+1024)
    check_ids = (first['prompt_token_ids']*max(1,math_ceil(check_length,len(first['prompt_token_ids']))))[:check_length]
    run_manifest['discarded_path_check_input_tokens'] = check_length
    llm.generate([{'prompt_token_ids':check_ids}],SamplingParams(temperature=0,max_tokens=2,ignore_eos=True,detokenize=False),use_tqdm=False)
    run_manifest['hook_check'] = verify_hooks(attempt,a.method,a.tp)
    atomic_json(manifest_path,run_manifest)
    if a.smoke:
        run_manifest['status'] = 'smoke_passed'
        atomic_json(manifest_path,run_manifest)
        print('SMOKE PASSED: all 61 layers on all ranks used requested prefill and native exact DSA decode',flush=True)
        return
    # Decode explicitly using the dataset tokenizer, with no second chat render.
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(a.model,trust_remote_code=True)
    validate_tokenizer(tokenizer)
    completed = []
    for number, record in enumerate(iter_records(a.dataset)):
        if a.benchmark and record['benchmark'] != a.benchmark:
            continue
        if a.length_label and record['length_label'] != a.length_label:
            continue
        if a.limit is not None and len(completed) >= a.limit:
            break
        path = records_dir/f'{number:05d}.json'
        if path.exists():
            result = json.loads(path.read_text())
            if result['record_sha256'] != record['record_sha256'] or result['run_signature'] != signature:
                raise ValueError(f'Wrong cached sample {path}')
            completed.append(result)
            continue
        print(f'[{number+1}/{manifest["count"]}] {a.method} {record["id"]} input={record["input_tokens"]}',flush=True)
        start = time.monotonic()
        output = llm.generate([{'prompt_token_ids':record['prompt_token_ids']}],
                              SamplingParams(temperature=0,max_tokens=record['max_tokens'],seed=0,
                                             stop_token_ids=[1],detokenize=False),
                              use_tqdm=False)[0].outputs[0]
        text = tokenizer.decode(output.token_ids,skip_special_tokens=True)
        result = {k:record[k] for k in ('id','benchmark','task','length_label','record_sha256','input_tokens','max_tokens')}
        result.update(run_signature=signature,text=text,output_token_ids=list(output.token_ids),
                      finish_reason=output.finish_reason,stop_reason=output.stop_reason,
                      elapsed_seconds=time.monotonic()-start)
        if record['metric'] == 'longbench2':
            metrics = lb.process_generated_answer({'answer':record['target']},[text])
            result.update(score=metrics['acc'],extract_fail=metrics['extract_fail'])
        else:
            pred = ruler.postprocess_pred([text])
            scorer = ruler.string_match_part if record['metric'] == 'part' else ruler.string_match_all
            result['score'] = scorer(pred,[record['target']])
        atomic_json(path,result)
        completed.append(result)
        atomic_json(a.output/'summary.json',summary(completed))
        print(f'Completed {record["id"]}: {result["elapsed_seconds"]:.2f}s, '
              f'output_tokens={len(output.token_ids)}, score={result["score"]}, '
              f'finish={output.finish_reason}', flush=True)
    if not completed:
        raise ValueError('No examples matched evaluation filters')
    run_manifest['hook_check'] = verify_hooks(attempt,a.method,a.tp)
    atomic_json(a.output/'summary.json',summary(completed))
    full_run = a.limit is None and a.benchmark is None and a.length_label is None
    run_manifest.update(status='complete' if full_run else 'limited_complete',completed=len(completed))
    atomic_json(manifest_path,run_manifest)
    print(json.dumps(summary(completed),indent=2),flush=True)


def math_ceil(a,b):
    return (a+b-1)//b


if __name__ == '__main__':
    main()
