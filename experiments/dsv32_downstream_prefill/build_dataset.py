"""Freeze shared tokenized inputs once; never truncate benchmark contexts."""
import argparse
import importlib
import json
import os
import random
import sys
import tempfile
from collections.abc import Mapping
from numbers import Integral
from pathlib import Path

from common import (INPUT_LIMIT, MODEL_WINDOW, RULER_FILES, atomic_json,
                    fingerprint, sha, source_paths, task_hashes, validate_model)
from official_prompt import (encoding_provenance, render_prompt,
                             validate_official_checkpoint, validate_tokenizer)


def load_yaml(path):
    import yaml
    class Loader(yaml.SafeLoader):
        pass
    Loader.add_constructor('!function', lambda loader, node: loader.construct_scalar(node))
    obj = yaml.load(path.read_text(), Loader=Loader)
    includes = obj.pop('include', [])
    if isinstance(includes, str):
        includes = [includes]
    base = {}
    for name in includes:
        base.update(load_yaml(path.parent/name))
    base.update(obj)
    return base


def tokenized(tokenizer, text):
    # The pinned official encoder includes BOS and the non-thinking suffix.
    # Do not apply a Jinja template or add a second BOS/EOS.
    ids = tokenizer.encode(render_prompt(text), add_special_tokens=False)
    # Some tokenizer implementations return BatchEncoding despite this flag.
    # Normalize before both length checks and JSON hashing/serialization.
    if isinstance(ids, Mapping):
        ids = ids['input_ids']
    if hasattr(ids, 'tolist'):
        ids = ids.tolist()
    if isinstance(ids, (list, tuple)) and len(ids) == 1 and isinstance(ids[0], (list, tuple)):
        ids = ids[0]
    if not isinstance(ids, (list, tuple)) or not ids:
        raise ValueError('Expected nonempty token IDs for a single rendered prompt')
    if any(isinstance(i, bool) or not isinstance(i, Integral) or i < 0 for i in ids):
        raise ValueError('Expected a flat sequence of nonnegative integer token IDs')
    return [int(i) for i in ids]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--model', required=True)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--samples', type=int, default=50)
    ap.add_argument('--benchmarks', nargs='+', choices=['longbench2','ruler'], default=['longbench2','ruler'])
    ap.add_argument('--ruler-tasks', nargs='+', choices=RULER_FILES, default=list(RULER_FILES))
    ap.add_argument('--lengths', nargs='+', type=int, choices=[65536,131072], default=[65536,131072])
    a = ap.parse_args()
    if a.samples < 1:
        ap.error('--samples must be positive')
    validate_official_checkpoint(a.model)
    harness = source_paths()['harness']
    sys.path.insert(0, str(harness))
    os.environ['RULER_NUM_SAMPLES'] = str(a.samples)
    os.environ['RULER_UPSTREAM_PART_METRIC'] = '1'
    os.environ['TOKENIZERS_PARALLELISM'] = 'false'
    import numpy as np
    from transformers import AutoTokenizer
    from jinja2 import Template
    random.seed(0)
    np.random.seed(0)
    tokenizer = AutoTokenizer.from_pretrained(a.model, trust_remote_code=True)
    prompt_sanity = validate_tokenizer(tokenizer)
    print('Official V3.2 non-thinking encoding verified', flush=True)
    model_path = Path(a.model)
    lb2_configs, lb2_source = {}, None
    if 'longbench2' in a.benchmarks:
        from lb2_data import configurations, source_manifest
        lb2_configs = configurations(harness/'lm_eval/tasks/longbench2', load_yaml)
        lb2_source = source_manifest(lb2_configs)
    provenance = {
        'model': str(model_path.resolve()), 'config_sha256':sha(model_path/'config.json'),
        'tokenizer_files': {p.name:sha(p) for p in sorted(model_path.iterdir())
                            if p.is_file() and (p.name.startswith('tokenizer') or p.name in ('special_tokens_map.json','chat_template.jinja','generation_config.json'))},
        'task_hashes':task_hashes(harness), 'benchmarks':a.benchmarks,
        'ruler_tasks':a.ruler_tasks, 'lengths':a.lengths, 'ruler_samples':a.samples,
        'input_limit':INPUT_LIMIT, 'model_window':MODEL_WINDOW,
        'encoding':encoding_provenance(), 'prompt_sanity':prompt_sanity,
        'longbench2_max_tokens':512, 'vt_max_tokens':128, 'seed':0,
        'longbench2_source':lb2_source,
        'protocol':'Fully rendered input <=128K; no truncation; reserve output separately. RULER lengths are nominal task lengths.'}
    a.output.parent.mkdir(parents=True, exist_ok=True)
    import fcntl
    build_lock = a.output.with_suffix('.build.lock').open('a')
    fcntl.flock(build_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    manifest_path = a.output.with_suffix('.manifest.json')
    if a.output.exists() or manifest_path.exists():
        old = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
        if old.get('provenance') == provenance and a.output.exists() and old.get('sha256') == sha(a.output):
            print(f'Reusing verified frozen dataset: {a.output}', flush=True)
            return
        raise FileExistsError('Dataset/config differs or incomplete output; choose a fresh --output, never overwrite')
    counts, exclusions = {}, []
    count = 0
    with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=a.output.parent,
                                     prefix=a.output.name+'.', suffix='.building', delete=False) as stream:
        tmp = Path(stream.name)
        def emit(benchmark, task, length, index, text, target, generation, metric, source=None):
            nonlocal count
            ids = tokenized(tokenizer, text)
            if len(ids) > INPUT_LIMIT:
                if benchmark != 'longbench2':
                    raise ValueError(f'{task}/{length}/{index}: rendered input={len(ids)} exceeds the 128K RULER input limit')
                exclusions.append({'index':index,'input_tokens':len(ids),'source':source})
                return
            if not ids or len(ids)+generation > MODEL_WINDOW:
                raise ValueError('Invalid input/generation window')
            record = {'id':f'{benchmark}/{task}/{length}/{index:04d}',
                      'benchmark':benchmark,'task':task,'length_label':length,
                      'prompt_token_ids':ids,'input_tokens':len(ids),'max_tokens':generation,
                      'target':target,'metric':metric}
            if source is not None:
                record['source'] = source
            record['record_sha256'] = fingerprint(record)
            stream.write(json.dumps(record, ensure_ascii=False)+'\n')
            count += 1
            key = f'{benchmark}/{task}/{length}'
            counts[key] = counts.get(key,0)+1
            if count % 10 == 0:
                stream.flush()
                print(f'Prepared {count} examples; last={record["id"]}', flush=True)

        if 'longbench2' in a.benchmarks:
            from lb2_data import iter_documents
            templates = {name:Template(cfg['doc_to_text']) for name,cfg in lb2_configs.items()}
            for index, (name, doc) in enumerate(iter_documents(lb2_configs,lb2_source)):
                emit('longbench2','longbench2',INPUT_LIMIT,index,templates[name].render(**doc),
                     doc['answer'],512,'longbench2',{'config':name,'example_id':doc['_id']})
        if 'ruler' in a.benchmarks:
            for task in a.ruler_tasks:
                cfg = load_yaml(harness/'lm_eval/tasks/ruler'/f'{task}.yaml')
                module, name = cfg['custom_dataset'].rsplit('.',1)
                factory = getattr(importlib.import_module('lm_eval.tasks.ruler.'+module), name)
                template = Template(cfg['doc_to_text'])
                metric = 'part' if cfg['process_results'].endswith('process_results_part') else 'all'
                gen = 128 if task == 'vt' else int(cfg['generation_kwargs']['max_gen_toks'])
                for length in a.lengths:
                    print(f'Generating {task} at {length}: {a.samples} examples', flush=True)
                    dataset = factory(tokenizer=a.model,max_seq_lengths=[length])[cfg['test_split']]
                    if len(dataset) != a.samples:
                        raise ValueError(f'{task}: expected {a.samples}, got {len(dataset)}')
                    for index, doc in enumerate(dataset):
                        emit('ruler',cfg['task'],length,index,template.render(**doc),doc['outputs'],gen,metric)
                    del dataset
    if count == 0:
        raise ValueError('No examples survived filtering')
    tmp.replace(a.output)
    atomic_json(manifest_path, {'provenance':provenance,'sha256':sha(a.output),
                               'count':count,'counts':counts,'longbench2_exclusions':exclusions})
    print(json.dumps({'output':str(a.output),'counts':counts,'excluded_lb2':len(exclusions)}, indent=2))


if __name__ == '__main__':
    main()
