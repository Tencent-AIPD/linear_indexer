"""Load all LongBench-v2 configs, preferring the host-local pinned snapshot."""
import json
import os
from pathlib import Path

from common import BASE, sha

REVISION = '380536fcbe7aac4a1d3e3b6502c2abd612399231'
DEFAULT_SNAPSHOT = BASE/'.cache/huggingface/hub/datasets--recursal--longbench-v2/snapshots'/REVISION


def hub_roots():
    home = Path(os.getenv('HF_HOME', str(Path.home()/'.cache/huggingface')))
    candidates = [Path(os.getenv('HF_HUB_CACHE', os.getenv('HUGGINGFACE_HUB_CACHE', str(home/'hub')))),
                  Path.home()/'.cache/huggingface/hub', BASE/'.cache/huggingface/hub']
    return list(dict.fromkeys(candidates))


def select_snapshot(configs):
    explicit = os.getenv('LONGBENCH2_SNAPSHOT')
    candidates = [Path(explicit)] if explicit else [
        root/'datasets--recursal--longbench-v2/snapshots'/REVISION for root in hub_roots()]
    for root in candidates:
        if all(any(p.is_file() for p in (root/'data'/name).glob('train-*.parquet')) for name in configs):
            return root
    raise FileNotFoundError('No complete pinned LongBench-v2 snapshot found. Checked: '
                            + ', '.join(map(str, candidates))
                            + '. Set LONGBENCH2_SNAPSHOT to a complete snapshot (including blob targets).')


def configurations(task_dir, read_yaml):
    configs = {}
    for path in sorted(Path(task_dir).glob('*.yaml')):
        cfg = read_yaml(path)
        name = cfg.get('dataset_name')
        if not name:
            continue
        if name in configs:
            raise ValueError(f'Duplicate LongBench-v2 config: {name}')
        if cfg.get('dataset_path') != 'recursal/longbench-v2' or cfg.get('test_split') != 'train':
            raise ValueError(f'Unexpected LongBench-v2 task source: {path}')
        configs[name] = cfg
    if len(configs) != 20:
        raise ValueError(f'Expected all 20 LongBench-v2 configs, found {len(configs)}')
    return dict(sorted(configs.items()))


def source_manifest(configs):
    mode = os.getenv('LONGBENCH2_SOURCE', 'local')
    if mode == 'hf':
        return {'mode':'hf','dataset':'recursal/longbench-v2','revision':REVISION,
                'configs':list(configs),'expected_rows':503}
    if mode != 'local':
        raise ValueError('LONGBENCH2_SOURCE must be local or hf')
    root = select_snapshot(configs)
    print(f'LongBench-v2 snapshot: {root}', flush=True)
    files = {}
    for name in configs:
        parts = sorted((root/'data'/name).glob('train-*.parquet'))
        if not parts:
            raise FileNotFoundError(f'Missing local LongBench-v2 config {name}: {root}. '
                                    'Set LONGBENCH2_SNAPSHOT to the full cached snapshot; '
                                    'use LONGBENCH2_SOURCE=hf only if downloads are desired.')
        files[name] = [{'path':str(p.resolve()),'sha256':sha(p)} for p in parts]
    return {'mode':'local_parquet','snapshot':str(root.resolve()),'files':files,
            'configs':list(configs),'expected_rows':503}


def iter_documents(configs, source):
    seen = set()
    total = 0
    for name in configs:
        print(f'Loading LongBench-v2/{name} ({source["mode"]})', flush=True)
        if source['mode'] == 'local_parquet':
            # Read the raw snapshot directly: no Hub metadata/network request,
            # no reuse of previously token-length-filtered Arrow caches.
            import pyarrow.parquet as pq
            def local_rows():
                for entry in source['files'][name]:
                    parquet = pq.ParquetFile(entry['path'])
                    for batch in parquet.iter_batches(batch_size=8):
                        yield from batch.to_pylist()
            rows = local_rows()
        else:
            import datasets
            rows = datasets.load_dataset('recursal/longbench-v2', name,
                                         split='train', revision=source['revision'])
        subset_rows = 0
        for doc in rows:
            key = doc.get('_id')
            if key is None or key in seen:
                raise ValueError(f'Missing/duplicate LongBench-v2 example ID: {key}')
            seen.add(key)
            if not all(k in doc for k in ('context','question','choices','answer')) or len(doc['choices']) != 4:
                raise ValueError(f'Malformed LongBench-v2 example: {key}')
            total += 1
            subset_rows += 1
            yield name, doc
        if subset_rows == 0:
            raise ValueError(f'Empty LongBench-v2 config: {name}')
    if total != source['expected_rows']:
        raise ValueError(f'Expected 503 raw LongBench-v2 examples, got {total}; refusing incomplete evaluation')


def main():
    from build_dataset import load_yaml
    from common import source_paths
    configs = configurations(source_paths()['harness']/'lm_eval/tasks/longbench2',load_yaml)
    source = source_manifest(configs)
    counts = dict.fromkeys(configs,0)
    for name, _ in iter_documents(configs,source):
        counts[name] += 1
    print(json.dumps({'mode':source['mode'],'counts':counts,'raw_total':sum(counts.values())},indent=2))


if __name__ == '__main__':
    main()
