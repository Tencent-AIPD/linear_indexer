"""Same source ordering as V4.1; independently tokenized to exactly 64K by Qwen."""
import argparse
import sys
import json
from pathlib import Path
import zipfile
import zlib
from common import model_info, sha, write_json
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from capture.dsv41 import build_v41_12domain_64k as packing
from capture.dsv41.build_v41_12domain_64k import (
    DOMAINS, TARGET_LENGTH, build_prompt, load_longbench, load_math, query_positions,
)


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument('--model', required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--longbench-zip', type=Path, default=(Path(__file__).resolve().parents[2] / 'data/longbench_data.zip'))
    p.add_argument('--math-dir', type=Path, default=(Path(__file__).resolve().parents[2] / 'data/math_hendrycks'))
    p.add_argument('--queries', type=int, default=128)
    p.add_argument('--seed', type=int, default=20260810)
    a = p.parse_args()
    if not 2 <= a.queries <= 512:
        p.error('--queries must be between 2 and 512')
    if a.output.exists():
        raise FileExistsError(f'Dataset exists: {a.output}; reuse it or select a fresh OUT')
    info = model_info(a.model)
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(a.model, local_files_only=True, trust_remote_code=False)
    source = dict(packing_sha256=sha(Path(packing.__file__)),
                  longbench_zip_sha256=sha(a.longbench_zip),
                  math_parquet_sha256={str(x.relative_to(a.math_dir)): sha(x) for x in sorted(a.math_dir.glob('*/*.parquet'))})
    if not source['math_parquet_sha256']:
        raise FileNotFoundError(f'No math parquet under {a.math_dir}')
    a.output.parent.mkdir(parents=True, exist_ok=True)
    tmp = a.output.with_suffix('.tmp')
    with zipfile.ZipFile(a.longbench_zip) as archive, tmp.open('w') as f:
        for domain in list(DOMAINS) + ['math']:
            if domain == 'math':
                records, instruction = load_math(a.math_dir), 'Solve the following competition mathematics problems.'
            else:
                task, instruction = DOMAINS[domain]
                records = load_longbench(archive, task)
            seed = a.seed + zlib.crc32(domain.encode()) % 10000 + TARGET_LENGTH
            ids, used = build_prompt(tokenizer, domain, instruction, records, seed)
            record = dict(prompt_id=f'prompt_{domain}_plen{TARGET_LENGTH:06d}', domain=domain,
                          length=len(ids), prompt_token_ids=ids,
                          query_positions=query_positions(len(ids), a.queries, seed+7),
                          source_records_used=used)
            f.write(json.dumps(record, ensure_ascii=False)+'\n')
            print(f'Built {domain}: {len(ids)} Qwen tokens, {used} source records', flush=True)
    tmp.replace(a.output)
    write_json(a.output.with_suffix('.manifest.json'), dict(model=info, source=source,
               dataset_sha256=sha(a.output), seed=a.seed, queries=a.queries,
               protocol='Raw corpus prefill, no chat template; source order matched, tokenizer and 64K text boundary differ from DeepSeek.'))


if __name__ == '__main__':
    main()
