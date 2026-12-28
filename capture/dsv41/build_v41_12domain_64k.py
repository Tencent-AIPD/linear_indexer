#!/usr/bin/env python3
"""Build the matched 12-domain 64K prompt suite with the V4.1 tokenizer."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import zlib
import zipfile
from pathlib import Path


TARGET_LENGTH = 65_536
MIN_POSITION = 2_047
REPO_ROOT = Path(__file__).resolve().parents[2]
DOMAINS = {
    "books": ("narrativeqa", "Read the following narrative documents and their questions."),
    "papers": ("qasper", "Read the following research papers and their questions."),
    "meetings": ("qmsum", "Read the following meeting transcripts and summarization queries."),
    "news": ("multi_news_e", "Read the following clusters of news articles."),
    "wiki_qa": ("hotpotqa_e", "Read the following multi-document question-answering contexts."),
    "gov_report": ("gov_report_e", "Read the following government and technical reports."),
    "dialogue": ("samsum_e", "Read the following dialogue transcripts and summarization queries."),
    "zh_qa": ("dureader", "阅读以下中文文档及其问题。"),
    "zh_legal": ("lsht", "阅读以下中文法律案件文书。"),
    "code_completion": ("lcc_e", "Read the following code completion contexts."),
    "code_repo": ("repobench-p", "Read the following cross-file repository code contexts."),
}


def query_positions(length: int, count: int, seed: int) -> list[int]:
    """Use the same deterministic position sampler as the V4 capture suite."""
    rng = random.Random(seed)
    n_max = length // 4
    half = count // 2
    broad = [512 + (n_max - 512) * (i + 0.5) / half for i in range(half)]
    band = [
        1024 + (min(8192, n_max) - 1024) * (i + 0.5) / (count - half)
        for i in range(count - half)
    ]
    positions: set[int] = set()
    for entry in broad + band:
        position = 4 * round(entry) + rng.choice((-1, 0, 1))
        positions.add(min(length - 1, max(MIN_POSITION, position)))
    while len(positions) < count:
        positions.add(rng.randrange(MIN_POSITION, length))
    return sorted(positions)[:count]


def load_longbench(archive: zipfile.ZipFile, task: str) -> list[dict]:
    member = f"data/{task}.jsonl"
    if member not in archive.namelist():
        raise FileNotFoundError(f"{member} is absent from {archive.filename}")
    records = []
    with archive.open(member) as source:
        for raw in source:
            if raw.strip():
                record = json.loads(raw)
                if isinstance(record.get("context"), str) and record["context"].strip():
                    records.append(record)
    return records


def load_math(directory: Path) -> list[dict]:
    import pyarrow.parquet as pq

    records = []
    for path in sorted(directory.glob("*/*.parquet")):
        table = pq.read_table(path)
        for index, (problem, solution, level, problem_type) in enumerate(
            zip(
                table.column("problem").to_pylist(),
                table.column("solution").to_pylist(),
                table.column("level").to_pylist(),
                table.column("type").to_pylist(),
            )
        ):
            records.append(
                {
                    "context": str(problem),
                    "input": str(solution),
                    "_id": f"{path.parent.name}/{path.stem}/{index}",
                    "level": str(level),
                    "type": str(problem_type),
                }
            )
    return records


def format_record(domain: str, record: dict, ordinal: int) -> str:
    source_id = str(record.get("_id") or record.get("id") or ordinal)
    context = str(record["context"]).strip()
    query = str(record.get("input") or "").strip()
    if domain == "math":
        return (
            f'\n<math_problem source_dataset="hendrycks_math" source_id="{source_id}" '
            f'level="{record.get("level")}" type="{record.get("type")}">\n'
            f"{context}\n<solution>\n{query}\n</solution>\n</math_problem>\n"
        )
    if domain.startswith("code"):
        return (
            f'\n<repository_sample source_dataset="LongBench/{domain}" '
            f'source_id="{source_id}">\n{context}\n'
            f"<completion_query>\n{query}\n</completion_query>\n"
            "</repository_sample>\n"
        )
    return (
        f'\n<document source_dataset="LongBench/{domain}" source_id="{source_id}">\n'
        f"{context}\n<source_query>\n{query}\n</source_query>\n</document>\n"
    )


def encode_capped(tokenizer, text: str, max_tokens: int) -> list[int]:
    if len(text) <= max_tokens * 8:
        return tokenizer.encode(text, add_special_tokens=False)
    ids = tokenizer.encode(text[: max_tokens * 8], add_special_tokens=False)
    if len(ids) - 256 >= max_tokens:
        return ids[:-256]
    return tokenizer.encode(text, add_special_tokens=False)


def build_prompt(
    tokenizer,
    domain: str,
    instruction: str,
    records: list[dict],
    seed: int,
) -> tuple[list[int], int]:
    rng = random.Random(seed)
    order = list(range(len(records)))
    rng.shuffle(order)
    bos = getattr(tokenizer, "bos_token_id", None)
    header = (
        "This prompt contains unmodified human-authored source text selected "
        f"from the {domain} domain. {instruction}\n"
    )
    ids = ([int(bos)] if bos is not None else []) + tokenizer.encode(
        header, add_special_tokens=False
    )
    used = 0
    for index in order:
        remaining = TARGET_LENGTH - len(ids)
        if remaining <= 0:
            break
        segment = encode_capped(
            tokenizer, format_record(domain, records[index], index), remaining
        )
        if segment:
            ids.extend(segment[:remaining])
            used += 1
    if len(ids) != TARGET_LENGTH:
        raise ValueError(
            f"{domain}: only {len(ids):,} tokens available; need {TARGET_LENGTH:,}"
        )
    return ids, used


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="V4.1 model/tokenizer path")
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO_ROOT / "data" / "dsv41_diverse_capture_eq64k.jsonl",
    )
    parser.add_argument(
        "--longbench-zip",
        type=Path,
        default=REPO_ROOT / "data" / "longbench_data.zip",
    )
    parser.add_argument(
        "--math-dir",
        type=Path,
        default=REPO_ROOT / "data" / "math_hendrycks",
    )
    parser.add_argument("--queries", type=int, default=128)
    parser.add_argument("--seed", type=int, default=20260810)
    parser.add_argument("--allow-download", action="store_true")
    args = parser.parse_args()

    from vllm.tokenizers.registry import get_tokenizer

    if not Path(args.model).exists() and not args.allow_download:
        raise FileNotFoundError(
            f"Model is not local: {args.model}. Pass --allow-download intentionally."
        )
    tokenizer = get_tokenizer(
        args.model,
        tokenizer_mode="deepseek_v41",
        trust_remote_code=True,
    )
    zip_sha = hashlib.sha256(args.longbench_zip.read_bytes()).hexdigest()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    loaded: dict[str, list[dict]] = {}
    with zipfile.ZipFile(args.longbench_zip) as archive, temporary.open(
        "w", encoding="utf-8"
    ) as output:
        for domain in list(DOMAINS) + ["math"]:
            if domain == "math":
                records = load_math(args.math_dir)
                instruction = "Solve the following competition mathematics problems."
            else:
                task, instruction = DOMAINS[domain]
                records = load_longbench(archive, task)
            loaded[domain] = records
            seed = args.seed + zlib.crc32(domain.encode()) % 10000 + TARGET_LENGTH
            token_ids, used = build_prompt(
                tokenizer, domain, instruction, records, seed
            )
            record = {
                "prompt_id": f"prompt_{domain}_plen{TARGET_LENGTH:06d}",
                "kind": f"diverse_{domain}",
                "length": TARGET_LENGTH,
                "query_positions": query_positions(
                    TARGET_LENGTH, args.queries, seed + 7
                ),
                "prompt_token_ids": token_ids,
                "provenance": {
                    "domain": domain,
                    "source_records_used": used,
                    "tokenizer": str(args.model),
                    "longbench_sha256": None if domain == "math" else zip_sha,
                    "math_source": (
                        "EleutherAI/hendrycks_math (HF parquet mirror)"
                        if domain == "math"
                        else None
                    ),
                },
            }
            output.write(json.dumps(record, ensure_ascii=False) + "\n")
            print(f"built {record['prompt_id']} from {used} records", flush=True)
    temporary.replace(args.output)
    print(f"Wrote 12 prompts to {args.output.resolve()}")


if __name__ == "__main__":
    main()
