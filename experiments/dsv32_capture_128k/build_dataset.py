"""Build real 128K prompts using the original diverse-capture source recipe."""
import argparse
import sys
import json
import zipfile
import zlib
from pathlib import Path

from common import DOMAINS, LENGTH, atomic_json, load_records, model_config, sha256


sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from integrations.vllm.overlay.benchmarks import build_dsv4_diverse_capture_dataset as builder


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--model', required=True)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--domains', default=','.join(DOMAINS))
    ap.add_argument('--queries', type=int, default=128)
    ap.add_argument('--seed', type=int, default=20260810)
    ap.add_argument('--longbench-zip', type=Path, default=(Path(__file__).resolve().parents[2] / 'data/longbench_data.zip'))
    ap.add_argument('--math-dir', type=Path, default=(Path(__file__).resolve().parents[2] / 'data/math_hendrycks'))
    a = ap.parse_args()
    model_config(a.model)
    domains = a.domains.split(',')
    if not domains or len(set(domains)) != len(domains) or set(domains) - set(DOMAINS):
        raise ValueError(f'Choose distinct domains from {DOMAINS}')
    if not 2 <= a.queries <= 1024:
        raise ValueError('queries must be in [2,1024]')
    source = Path(builder.__file__)
    archive_hash = sha256(a.longbench_zip)
    spec_manifest = {'model': str(Path(a.model).resolve()),
                     'config_sha256': sha256(Path(a.model)/'config.json'),
                     'length': LENGTH, 'domains': sorted(domains), 'queries': a.queries,
                     'seed': a.seed, 'source_builder_sha256': sha256(source),
                     'longbench_sha256': archive_hash,
                     'math_files': {str(p): sha256(p) for p in sorted(a.math_dir.glob('*/*.parquet'))} if 'math' in domains else {},
                     'tokenizer_files': {p.name: sha256(p) for p in sorted(Path(a.model).glob('*token*')) if p.is_file()}}
    if a.output.exists():
        manifest_path = a.output.with_suffix('.manifest.json')
        saved = json.loads(manifest_path.read_text())
        if any(saved.get(k) != v for k, v in spec_manifest.items()) or saved['dataset_sha256'] != sha256(a.output):
            raise ValueError('Existing dataset/protocol differs; use a fresh OUT rather than overwrite it')
        load_records(a.output)
        print(f'Reusing verified dataset: {a.output}')
        return
    # Preserve the original per-domain seed, formatting, tokenizer and position
    # sampler. Do NOT repeat the old 64K IDs or add synthetic padding.
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(a.model, trust_remote_code=True, local_files_only=True)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    tmp = a.output.with_suffix('.building.jsonl')
    if tmp.exists():
        raise FileExistsError(f'Unfinished build exists: {tmp}; use a fresh OUT')
    with zipfile.ZipFile(a.longbench_zip) as archive, tmp.open('x') as out:
        for domain in sorted(domains):
            if domain == 'math':
                records = builder._load_math_records(a.math_dir)
                instruction = 'Solve the following competition mathematics problems.'
            else:
                task, instruction = builder.LONGBENCH_DOMAINS[domain]
                records = builder._load_longbench_records(archive, task)
            seed = a.seed + zlib.crc32(domain.encode()) % 10000 + LENGTH
            ids, used = builder._build_prompt(tokenizer, domain, instruction, records, LENGTH, seed)
            r = {'prompt_id': f'prompt_{domain}_plen{LENGTH:06d}',
                 'kind': f'diverse_{domain}', 'length': LENGTH,
                 'query_positions': builder._query_positions(LENGTH, a.queries, seed + 7),
                 'prompt_token_ids': ids,
                 'provenance': {'domain': domain, 'source_records_used': used,
                                'longbench_sha256': archive_hash if domain != 'math' else None,
                                'math_source': 'EleutherAI/hendrycks_math (HF parquet mirror)' if domain == 'math' else None,
                                'seed': seed, 'builder_sha256': sha256(source)}}
            out.write(json.dumps(r, ensure_ascii=False) + '\n')
            print(f"Built {r['prompt_id']}: {len(ids)} tokens, {used} source records", flush=True)
    load_records(tmp)
    if a.output.exists():
        if sha256(a.output) != sha256(tmp):
            raise FileExistsError(f'{a.output} differs from rebuilt data; use a fresh OUT. New file: {tmp}')
        tmp.unlink()  # Only our identical temporary build; original dataset unchanged.
    else:
        tmp.replace(a.output)
    manifest = {**spec_manifest, 'dataset_sha256': sha256(a.output),
                'sampling': 'Unchanged legacy sampler: half broad prefix coverage, half dense early-prefix band; no new tail-only rule.',
                'note': 'Native V3.2 tokenizer; concatenated source records without synthetic repetition/padding. New 128K domain prompts, not identical 64K prefixes.'}
    atomic_json(a.output.with_suffix('.manifest.json'), manifest)
    print(f'Dataset ready: {a.output}')


if __name__ == '__main__':
    main()
