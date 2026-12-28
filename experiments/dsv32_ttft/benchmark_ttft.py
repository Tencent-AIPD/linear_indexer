"""Sequential local HTTP TTFT benchmark, adapted from the V4 measurement protocol.

No credentials, no external server, no pkill. Only the server process group
created by this invocation is shut down. Every request generates exactly one
token; the timer stops on the first nonempty streamed text, matching the V4 client.
"""
import argparse
import http.client
import json
import os
from pathlib import Path
import signal
import socket
import statistics
import subprocess
import sys
import time

# Keep TTFT hooks first; share selectors and validation with downstream evaluation.
SHARED = Path(__file__).resolve().parents[1] / "dsv32_downstream_prefill"
sys.path.insert(1, str(SHARED))
from common import source_hashes, atomic_json, fingerprint, sha, source_paths, gpu_check_name
from official_prompt import validate_official_checkpoint

METHODS = ('exact_dsa', 'misa_h8', 'hisa_b128_m64', 'linear_direct_b2048')


def runtime_env(mode):
    # V4 auto-enabled this for its architecture. V3.2 needs it explicitly.
    return {'VLLM_USE_BREAKABLE_CUDAGRAPH':'1' if mode in ('v4_graph','prefill_graph') else '0'}


def make_prompt(base, number):
    # BOS + 12-token nonce; first cache block differs for every request.
    # Same number -> byte-identical token input for every method.
    if len(base) < 14 or number < 0 or number >= 32**12:
        raise ValueError('Invalid prompt/nonce')
    nonce = []
    for _ in range(12):
        nonce.append(100 + number % 32)
        number //= 32
    return [0] + nonce + base[13:]


def prepare_prompts(dataset, model, lengths):
    manifest = json.loads(dataset.with_suffix('.manifest.json').read_text())
    dataset_sha = sha(dataset)
    if manifest['sha256'] != dataset_sha:
        raise ValueError('Dataset manifest hash mismatch')
    prov = manifest['provenance']
    if prov['model'] != str(model.resolve()) or prov['config_sha256'] != sha(model/'config.json'):
        raise ValueError('Dataset is not from this official V3.2 checkpoint')
    for filename, expected in prov['tokenizer_files'].items():
        if sha(model/filename) != expected:
            raise ValueError(f'Tokenizer mismatch: {filename}')
    bank = []
    with dataset.open() as f:
        for line in f:
            record = json.loads(line)
            if record['benchmark'] != 'longbench2':
                continue
            expected = record.pop('record_sha256')
            if fingerprint(record) != expected:
                raise ValueError(f'Corrupt record {record["id"]}')
            bank.append((record['id'], record['prompt_token_ids']))
    bank.sort(key=lambda item: (-len(item[1]), item[0]))
    prompts = {}
    for length in lengths:
        ids, sources = [], []
        for ident, tokens in bank:
            take = min(length-len(ids), len(tokens))
            ids.extend(tokens[:take])
            sources.append({'id':ident, 'tokens_taken':take})
            if len(ids) == length:
                break
        if len(ids) != length:
            raise ValueError(f'Insufficient real input tokens for {length}; no repetition fallback')
        prompts[length] = {'ids':ids, 'sources':sources,
                           'concatenated':len(sources)>1}
    return prompts, dataset_sha


def stream_ttft(port, served, ids, timeout=1800):
    payload = json.dumps(dict(model=served, prompt=ids, max_tokens=1,
                              temperature=0, seed=0, ignore_eos=True,
                              add_special_tokens=False, stream=True,
                              stream_options={'include_usage':True})).encode()
    conn = http.client.HTTPConnection('127.0.0.1', port, timeout=timeout)
    first = None
    pieces, usage, done = [], None, False
    started = time.perf_counter()
    try:
        conn.request('POST', '/v1/completions', body=payload,
                     headers={'Content-Type':'application/json'})
        response = conn.getresponse()
        if response.status != 200:
            raise RuntimeError(f'HTTP {response.status}: {response.read(8192)!r}')
        while True:
            line = response.readline()
            if not line:
                break
            if not line.startswith(b'data:'):
                continue
            data = line[5:].strip()
            if data == b'[DONE]':
                done = True
                break
            event = json.loads(data)
            if 'error' in event:
                raise RuntimeError(event['error'])
            for choice in event.get('choices', []):
                delta = choice.get('text') or ''
                if delta:
                    if first is None:
                        first = time.perf_counter()
                    pieces.append(delta)
            if event.get('usage'):
                usage = event['usage']
        elapsed = time.perf_counter()-started
    finally:
        conn.close()
    if not done or first is None:
        raise RuntimeError(f'Incomplete text stream: done={done}, text={pieces}')
    if not usage or usage['completion_tokens'] != 1 or usage['prompt_tokens'] != len(ids):
        raise RuntimeError(f'Token-count mismatch: {usage}, expected input {len(ids)}')
    cached = (usage.get('prompt_tokens_details') or {}).get('cached_tokens', 0)
    if cached:
        raise RuntimeError(f'Unexpected prefix cache hit: {cached} tokens')
    return {'ttft_ms':1000*(first-started), 'request_ms':1000*elapsed,
            'text':''.join(pieces), 'usage':usage, 'input_sha256':fingerprint(ids)}


def compilation_config(mode, graph_max_size=64):
    if mode == 'prefill_graph':
        # Independent experiment: no dense ladder of intermediate capture sizes.
        return {'mode':0, 'cudagraph_mode':'FULL_AND_PIECEWISE',
                'cudagraph_num_of_warmups':1,
                'cudagraph_capture_sizes':[1,2048],
                'max_cudagraph_capture_size':2048}
    if mode == 'v4_graph':
        if graph_max_size not in (1,2,4,8,16,32,64,128,256,512):
            raise ValueError(f'Unsupported graph ceiling: {graph_max_size}')
        sizes = [1,2,4]+list(range(8,257,8))+list(range(272,513,16))
        return {'mode':0, 'cudagraph_mode':'FULL_AND_PIECEWISE',
                'cudagraph_num_of_warmups':1,
                'cudagraph_capture_sizes':[size for size in sizes if size <= graph_max_size],
                'max_cudagraph_capture_size':graph_max_size}
    if mode == 'decode_graph':
        return {'mode':0, 'cudagraph_mode':'FULL_DECODE_ONLY',
                'cudagraph_capture_sizes':[1], 'max_cudagraph_capture_size':1}
    if mode != 'eager':
        raise ValueError(mode)
    return None


def server_command(a, served):
    if a.execution == 'prefill_graph' and a.chunk != 2048:
        raise ValueError('prefill_graph requires PREFILL_CHUNK=2048')
    command = [sys.executable, '-m', 'vllm.entrypoints.openai.api_server',
               '--host','127.0.0.1', '--port',str(a.port), '--model',str(a.model),
               '--served-model-name',served, '--tensor-parallel-size',str(a.tp),
               '--kv-cache-dtype','fp8_ds_mla', '--max-model-len',str(max(a.lengths)+512),
               '--max-num-seqs','1', '--max-num-batched-tokens',str(a.chunk),
               '--enable-chunked-prefill', '--gpu-memory-utilization',str(a.memory),
               '--seed','0', '--generation-config','vllm', '--no-enable-log-requests',
               '--enable-prefix-caching' if a.prefix_cache else '--no-enable-prefix-caching']
    if a.execution == 'eager':
        command.append('--enforce-eager')
    else:
        command += ['--compilation-config', json.dumps(compilation_config(a.execution, a.graph_max_size))]
    return command


def require_free_port(port):
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', port))


def wait_ready(proc, port, served, deadline_seconds):
    deadline = time.monotonic()+deadline_seconds
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f'Server exited {proc.returncode}; inspect server.log')
        conn = http.client.HTTPConnection('127.0.0.1', port, timeout=3)
        try:
            conn.request('GET','/v1/models')
            response = conn.getresponse()
            data = json.loads(response.read())
            if response.status == 200:
                if [x['id'] for x in data.get('data', [])] != [served]:
                    raise RuntimeError('Unexpected server identity on benchmark port')
                return
        except (OSError, http.client.HTTPException, json.JSONDecodeError):
            pass
        finally:
            conn.close()
        time.sleep(2)
    raise TimeoutError('Server startup timed out; inspect server.log')


def stop_server(proc):
    # start_new_session=True ensures this is our own group, not another user's server.
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        proc.wait(timeout=45)
    except subprocess.TimeoutExpired:
        pass
    # The parent may exit before all workers; terminate only this owned group.
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    proc.wait(timeout=15)


def verify_hooks(directory, method, tp, length=None, chunk=None, indexer_rows=None,
                 require_prefill_graph=False, misa_profile='causal', hisa_profile='tiled'):
    records = [json.loads(p.read_text()) for p in directory.glob('worker_*.json')]
    if len(records) != tp:
        raise RuntimeError(f'Expected {tp} TP coverage records, found {len(records)}')
    for record in records:
        if record['method'] != method or len(record['prefill_layers']) != 61:
            raise RuntimeError(f'Incomplete prefill hook coverage: {record}')
        if length is not None:
            expected = min(chunk, length % chunk or chunk)
            if record.get('prefill_rows_by_key_length', {}).get(str(length)) != [expected]:
                raise RuntimeError(f'Unexpected actual prefill chunk at {length}: {record}')
            if record.get('indexer_rows') != indexer_rows:
                raise RuntimeError(f'Wrong selector tile: {record}')
            table10 = method == 'misa_h8' and misa_profile == 'table10'
            whole_hisa = method == 'hisa_b128_m64' and hisa_profile == 'table10'
            if method == 'hisa_b128_m64' and record.get('hisa_profile','tiled') != hisa_profile:
                raise RuntimeError(f'Wrong HISA query profile: {record}')
            expected_pooling = 'official_global_block_mean' if table10 else 'causal_visible_prefix_mean'
            if record.get('misa_pooling') != expected_pooling:
                raise RuntimeError(f'Wrong MISA boundary semantics: {record}')
            if (table10 or whole_hisa) and (record.get('selector_query_policy') != 'whole_prefill'
                            or record.get('selector_rows_by_key_length',{}).get(str(length)) != [expected]):
                raise RuntimeError(f'{method} incomplete whole-prefill query coverage: {record}')
            if require_prefill_graph:
                modes = record.get('runtime_modes_by_key_length', {}).get(str(length), [])
                if modes != ['PIECEWISE']:
                    raise RuntimeError(f'Expected PIECEWISE dispatch for 2048-token prefill '
                                       f'at {length}; observed {modes}')
    return {'workers':len(records), 'prefill_layers_per_worker':61, 'decode':'native DSA'}


def verify_execution(log_path, mode):
    log = log_path.read_text(errors='replace')
    if mode in ('v4_graph','prefill_graph'):
        required = ('FULL_AND_PIECEWISE', 'VLLM_USE_BREAKABLE_CUDAGRAPH',
                    'Capturing CUDA graphs (mixed prefill-decode, PIECEWISE)',
                    'Capturing CUDA graphs (decode, FULL)', 'Graph capturing finished')
        if not all(marker in log for marker in required):
            raise RuntimeError('Server log lacks the required mixed and decode CUDA graph markers')
    elif mode == 'decode_graph':
        if 'FULL_DECODE_ONLY' not in log or 'Graph capturing finished' not in log:
            raise RuntimeError('Server log lacks the required decode-only CUDA graph markers')
    elif 'enforce_eager=True' not in log and 'Enforce eager set' not in log:
        raise RuntimeError('Server log lacks the eager execution marker')
    return {'requested':mode, 'startup_log_confirmed':True}


def summarize(results):
    out = {}
    for method, result in results.items():
        out[method] = {}
        for length, trials in result['measurements'].items():
            times = [r['ttft_ms'] for r in trials]
            out[method][length] = {'median_ttft_ms':statistics.median(times),
                                   'min_ms':min(times), 'max_ms':max(times), 'trials':len(times)}
    if 'exact_dsa' in out:
        for method in out:
            for length, row in out[method].items():
                base = out['exact_dsa'][length]['median_ttft_ms']
                # Fail if input identities differ, even when aggregate timing looks sensible.
                assert [x['input_sha256'] for x in results[method]['measurements'][length]] == [
                    x['input_sha256'] for x in results['exact_dsa']['measurements'][length]]
                row['speedup'] = base/row['median_ttft_ms']
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--model',type=Path,required=True)
    ap.add_argument('--dataset',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--methods',nargs='+',choices=METHODS,default=list(METHODS))
    ap.add_argument('--lengths',nargs='+',type=int,default=[32768,65536,131072])
    ap.add_argument('--trials',type=int,default=3)
    ap.add_argument('--warmups',type=int,default=2)
    ap.add_argument('--tp',type=int,choices=[8,16],default=8)
    ap.add_argument('--chunk',type=int,default=8192)
    ap.add_argument('--indexer-rows',type=int,default=512)
    ap.add_argument('--misa-profile',choices=['causal','table10'],default='causal')
    ap.add_argument('--hisa-profile',choices=['tiled','table10'],default='tiled')
    ap.add_argument('--misa-table10-max-logits-mb',type=int,default=1024)
    ap.add_argument('--memory',type=float,default=.95)
    ap.add_argument('--port',type=int,default=8016)
    ap.add_argument('--startup-timeout',type=int,default=7200)
    ap.add_argument('--execution',choices=['v4_graph','prefill_graph','eager','decode_graph'],default='v4_graph')
    ap.add_argument('--graph-max-size',type=int,choices=[1,2,4,8,16,32,64,128,256,512],default=64)
    ap.add_argument('--prefix-cache',action=argparse.BooleanOptionalAction,default=False)
    ap.add_argument('--prepare-only',action='store_true')
    ap.add_argument('--checks',type=Path,required=True)
    a = ap.parse_args()
    if a.execution == 'prefill_graph':
        if a.chunk != 2048:
            ap.error('prefill_graph requires --chunk 2048 (PREFILL_CHUNK=2048)')
        a.graph_max_size = 2048  # Fixed sparse capture list; GRAPH_MAX_SIZE does not apply.
    if a.warmups < 1 or a.trials < 1 or len(a.methods) != len(set(a.methods)):
        ap.error('Require positive warmup/trials and unique methods')
    if len(set(a.lengths)) != len(a.lengths) or any(n < 4096 or n > 131072 or n % 2048 for n in a.lengths):
        ap.error('Lengths must be unique multiples of 2048 in [4096,131072]')
    if not 128 <= a.chunk <= 8192 or a.chunk % 128 or not 32 <= a.indexer_rows <= 1024 or a.indexer_rows % 32:
        ap.error('Invalid chunk or indexer row tile')
    if not .8 <= a.memory <= .98:
        ap.error('Memory utilization outside [.8,.98]')
    if a.misa_table10_max_logits_mb <= 0:
        ap.error('MISA logits cap must be positive')
    if a.misa_profile == 'table10' and 'misa_h8' in a.methods:
        required = a.chunk * max(a.lengths) * 4
        if required > a.misa_table10_max_logits_mb*1024*1024:
            ap.error('Whole-prefill MISA logits exceed MISA_TABLE10_MAX_LOGITS_MB; '
                     'reduce the chunk size or increase the cap')
    logits_mb = int(os.environ.get('VLLM_SPARSE_INDEXER_MAX_LOGITS_MB','256'))
    if logits_mb < 1:
        ap.error('Logits budget must be positive')
    print(f'Query chunk={a.chunk}, selector tile={a.indexer_rows}; '
          f'logits workspace={logits_mb} MiB per GPU (+512 MiB adapter reserve). '
          'Serving chunk and kernel query tile are separate settings.', flush=True)
    print(f'Graph configuration: {compilation_config(a.execution, a.graph_max_size)}', flush=True)
    print(f'MISA profile={a.misa_profile}; table10 means original pooling and whole-prefill '
          f'query calls sized by the serving chunk.', flush=True)
    if a.misa_profile == 'table10' and 'misa_h8' in a.methods:
        print(f'MISA overrides selector tile/native subchunks: up to {a.chunk} actual queries '
              f'per scorer call; dense-logits cap={a.misa_table10_max_logits_mb} MiB. '
              'HISA tiling is controlled separately by HISA_PROFILE.', flush=True)
    if a.hisa_profile == 'table10' and 'hisa_b128_m64' in a.methods:
        print(f'HISA profile=table10: up to {a.chunk} actual queries per scorer call; '
              'unchanged official pooling, block=128, m=64, B=8192 and final Top-2048. '
              'No artificial padding to 8192 queries.', flush=True)
    validate_official_checkpoint(a.model)
    if not a.prepare_only:
        from check_gpu import source_signature
        import torch
        import vllm
        signature = source_signature()
        for method in a.methods:
            check = json.loads((a.checks/gpu_check_name(method,a.indexer_rows,a.misa_profile,a.hisa_profile)).read_text())
            if (check.get('status') != 'passed' or check.get('method') != method
                    or check.get('source_signature') != signature
                    or check.get('torch') != torch.__version__):
                raise ValueError(f'Missing/current GPU correctness check for {method}; run gpu-check first')
            if method == 'misa_h8' and check.get('misa_profile','causal') != a.misa_profile:
                raise ValueError('GPU correctness check uses a different MISA profile')
            if method == 'hisa_b128_m64' and check.get('hisa_profile','tiled') != a.hisa_profile:
                raise ValueError('GPU correctness check uses a different HISA profile')
        if source_paths()['vllm'].resolve() not in Path(vllm.__file__).resolve().parents:
            raise RuntimeError(f'Wrong vLLM import: {vllm.__file__}')
    a.output.mkdir(parents=True, exist_ok=False)  # Never overwrite or blend previous runs.
    prompts, dataset_sha = prepare_prompts(a.dataset, a.model, a.lengths)
    paths = source_paths()
    hashes = source_hashes()
    for group in ('linear','misa','hisa'):
        hashes.update({f'{group}/{p.name}':sha(p) for p in paths[group].glob('*.py')})
    for name in ('model_executor/layers/sparse_attn_indexer.py','config/compilation.py',
                 'v1/attention/backends/mla/indexer.py', 'compilation/breakable_cudagraph.py',
                 'v1/cudagraph_dispatcher.py'):
        hashes[f'vllm/{name}'] = sha(paths['vllm']/'vllm'/name)
    settings = {k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()}
    settings.update(dataset_sha256=dataset_sha, model_config_sha256=sha(a.model/'config.json'),
                    source_hashes=hashes, scope='prefill only; native DSA decode for all methods',
                    timing='HTTP request submission to first nonempty streamed text; max_tokens=1 (V4 client boundary)',
                    prefill_execution=('Experimental [1,2048] breakable graph; indexer stays eager; '
                                       'require PIECEWISE dispatch for actual prefill requests'
                                       if a.execution == 'prefill_graph' else
                                       f'V4-style dispatch: chunks >{a.graph_max_size} run outside graph replay; see hooks for actual modes'
                                       if a.execution == 'v4_graph' else 'eager'),
                    effective_compilation_config=compilation_config(a.execution, a.graph_max_size),
                    graph_ceiling_matches_v4=(a.execution == 'v4_graph' and a.graph_max_size == 512),
                    torch_compile=False, runtime_env=runtime_env(a.execution),
                    misa_pooling=('official_global_block_mean' if a.misa_profile == 'table10' else 'causal_visible_prefix_mean'),
                    quality_scoring_semantics=('MISA Table-10 global block pooling'
                                               if a.misa_profile == 'table10' else 'MISA causal visible-prefix pooling'),
                    hisa_scoring_semantics='unchanged official global block pooling and block/token Top-K',
                    hisa_query_policy='whole_prefill' if a.hisa_profile == 'table10' else 'fixed_tile',
                    reference_protocol='V4 Table 11; 20260917_152841 serving log',
                    logits_workspace_mb=logits_mb,
                    cache_env={k:os.environ.get(k) for k in ('TRITON_CACHE_DIR','VLLM_CACHE_ROOT','DG_JIT_CACHE_DIR','TMPDIR')})
    if not a.prepare_only:
        settings.update(torch=torch.__version__, cuda=torch.version.cuda, vllm=vllm.__version__)
        gpu = subprocess.run(['nvidia-smi','--query-gpu=index,name,driver_version,memory.total,memory.used,utilization.gpu',
                              '--format=csv'], capture_output=True,text=True,check=True)
        settings['gpu_snapshot_before_run'] = gpu.stdout
    atomic_json(a.output/'settings.json', settings)
    atomic_json(a.output/'prompts.json', prompts)
    if a.prepare_only:
        print(f'PREPARED: {a.output}', flush=True)
        return
    results = {}
    for method in a.methods:
        require_free_port(a.port)
        folder = a.output/method
        folder.mkdir()
        stats = folder/'hooks'
        stats.mkdir()
        served = f'dsv32-ttft-{method}-{a.output.name}'
        command = server_command(a, served)
        atomic_json(folder/'command.json', command)
        env = os.environ.copy()
        env.update(runtime_env(a.execution))
        env.update(MISA_PROFILE=a.misa_profile, HISA_PROFILE=a.hisa_profile,
                   MISA_TABLE10_MAX_LOGITS_MB=str(a.misa_table10_max_logits_mb))
        env.update(DSV32_TTFT_ENABLE='1', DSV32_TTFT_METHOD=method,
                   DSV32_TTFT_STATS=str(stats.resolve()), INDEXER_ROWS=str(a.indexer_rows),
                   VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=str(logits_mb),
                   DSV32_TTFT_MAX_LEN=str(max(a.lengths)+512))
        row = {'method':method, 'status':'running', 'warmups':{}, 'measurements':{}}
        atomic_json(folder/'result.json', row)
        proc = None
        try:
            with (folder/'server.log').open('w') as log:
                proc = subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT,
                                        start_new_session=True)
                print(f'START {method}; server log: {folder / "server.log"}', flush=True)
                wait_ready(proc, a.port, served, a.startup_timeout)
                row['execution_check'] = verify_execution(folder/'server.log', a.execution)
                for index, length in enumerate(a.lengths):
                    row['warmups'][str(length)] = []
                    row['measurements'][str(length)] = []
                    for trial in range(a.warmups+a.trials):
                        ids = make_prompt(prompts[length]['ids'], index*(a.warmups+a.trials)+trial+1)
                        warm = trial < a.warmups
                        print(f'{method} length={length} {"warmup" if warm else "timing"} trial={trial+1}', flush=True)
                        measurement = stream_ttft(a.port, served, ids)
                        row['warmups' if warm else 'measurements'][str(length)].append(measurement)
                        atomic_json(folder/'result.json', row)
                        print(f'  TTFT={measurement["ttft_ms"]:.2f} ms', flush=True)
                        if trial == a.warmups-1 or a.execution == 'prefill_graph':
                            row['hook_check'] = verify_hooks(stats,method,a.tp,length,a.chunk,a.indexer_rows,
                                                            require_prefill_graph=a.execution == 'prefill_graph',
                                                            misa_profile=a.misa_profile,
                                                            hisa_profile=a.hisa_profile)
                row['status'] = 'complete'
        except BaseException as error:
            row['status'] = 'failed'
            row['error'] = repr(error)
            raise
        finally:
            if proc is not None:
                stop_server(proc)
                row['server_returncode_after_shutdown'] = proc.returncode
            atomic_json(folder/'result.json', row)
        results[method] = row
        summary = summarize(results)
        atomic_json(a.output/'summary.json', summary)
        print(json.dumps(summary, indent=2), flush=True)
    print(f'COMPLETE: {a.output / "summary.json"}', flush=True)


if __name__ == '__main__':
    def terminate(signum, frame):
        raise KeyboardInterrupt(f'Received signal {signum}')
    signal.signal(signal.SIGTERM, terminate)
    main()
