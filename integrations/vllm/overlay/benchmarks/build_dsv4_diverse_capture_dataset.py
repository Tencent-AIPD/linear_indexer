# SPDX-License-Identifier: Apache-2.0
"""Build a multi-domain, multi-length DSv4 capture dataset.

Domains (12): books / papers / meetings / news / wiki_qa / gov_report /
dialogue / zh_qa / zh_legal / code_completion / code_repo / math.
All text is human-authored source data: LongBench tasks from the local
official data.zip plus the Hendrycks MATH dataset (parquet mirror).

Lengths: {4K, 8K, 16K, 32K, 64K} for every domain, matching the capture suite
used by the paper. Query positions are sampled in CSA-entry space
(n = (position+1)//4): uniform over [512, length//4] with the
dispatch-threshold band [1024, 8192] densified.

Tokenization uses the official DeepSeek-V4-Flash-0731 tokenizer, verified to
bit-exactly reproduce the production 64K capture dataset.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import zlib
import zipfile
from pathlib import Path

MIN_POSITION = 2047  # n >= 512 truth entries

# domain -> (source, member/subject, instruction)
LONGBENCH_DOMAINS = {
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

BASE_LENGTHS = (4096, 8192, 16384, 32768, 65536)


def _query_positions(length: int, count: int, seed: int) -> list[int]:
    rng = random.Random(seed)
    n_max = length // 4
    if n_max < 512:
        raise ValueError(f"length {length} gives n_max={n_max} < 512")
    half = count // 2
    band_a = [512 + (n_max - 512) * (i + 0.5) / half for i in range(half)]
    hi = min(8192, n_max)
    lo = 1024 if hi > 1024 else 512
    band_b = [lo + (hi - lo) * (i + 0.5) / (count - half) for i in range(count - half)]
    positions = set()
    for n in band_a + band_b:
        p = 4 * round(n) + rng.choice((-1, 0, 1))
        positions.add(min(length - 1, max(MIN_POSITION, p)))
    while len(positions) < min(count, length - MIN_POSITION):
        positions.add(rng.randrange(MIN_POSITION, length))
    return sorted(positions)[:count]


def _load_longbench_records(archive: zipfile.ZipFile, task: str) -> list[dict]:
    member = f"data/{task}.jsonl"
    if member not in archive.namelist():
        raise FileNotFoundError(f"{member} not in LongBench archive")
    records = []
    with archive.open(member) as binary:
        for raw in binary:
            if not raw.strip():
                continue
            record = json.loads(raw)
            if isinstance(record.get("context"), str) and record["context"].strip():
                records.append(record)
    return records


def _load_math_records(math_dir: Path) -> list[dict]:
    import pyarrow.parquet as pq

    records = []
    for path in sorted(math_dir.glob("*/*.parquet")):
        table = pq.read_table(path)
        subject = path.parent.name
        split = path.stem
        for i, (problem, solution, level, ptype) in enumerate(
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
                    "_id": f"{subject}/{split}/{i}",
                    "level": str(level),
                    "type": str(ptype),
                }
            )
    return records


def _format_record(domain: str, record: dict, ordinal: int) -> str:
    source_id = str(record.get("_id") or record.get("id") or ordinal)
    context = str(record["context"]).strip()
    query = str(record.get("input") or "").strip()
    if domain == "math":
        return (
            f"\n<math_problem source_dataset=\"hendrycks_math\" "
            f"source_id=\"{source_id}\" level=\"{record.get('level')}\" "
            f"type=\"{record.get('type')}\">\n{context}\n"
            f"<solution>\n{query}\n</solution>\n</math_problem>\n"
        )
    if domain.startswith("code"):
        return (
            f"\n<repository_sample source_dataset=\"LongBench/{domain}\" "
            f"source_id=\"{source_id}\">\n{context}\n"
            f"<completion_query>\n{query}\n</completion_query>\n"
            "</repository_sample>\n"
        )
    return (
        f"\n<document source_dataset=\"LongBench/{domain}\" "
        f"source_id=\"{source_id}\">\n{context}\n"
        f"<source_query>\n{query}\n</source_query>\n"
        "</document>\n"
    )


def _encode_capped(tokenizer, text: str, max_tokens: int) -> list[int]:
    """Encode text, avoiding full tokenization of huge records.

    BPE merges are local, so tokens far from the character cut are identical
    to full-text tokenization. We encode an 8x-char prefix and only trust the
    result 256 tokens short of the cut; otherwise we fall back to the exact
    full encode.
    """
    if len(text) <= max_tokens * 8:
        return tokenizer.encode(text, add_special_tokens=False)
    ids = tokenizer.encode(text[: max_tokens * 8], add_special_tokens=False)
    if len(ids) - 256 >= max_tokens:
        return ids[:-256]
    return tokenizer.encode(text, add_special_tokens=False)


def _build_prompt(
    tokenizer, domain: str, instruction: str, records: list[dict],
    target: int, seed: int,
) -> tuple[list[int], int]:
    rng = random.Random(seed)
    order = list(range(len(records)))
    rng.shuffle(order)
    bos = getattr(tokenizer, "bos_token_id", None)
    header = (
        "This prompt contains unmodified human-authored source text selected "
        f"from the {domain} domain. {instruction}\n"
    )
    token_ids = ([int(bos)] if bos is not None else []) + tokenizer.encode(
        header, add_special_tokens=False
    )
    used = 0
    for index in order:
        remaining = target - len(token_ids)
        if remaining <= 0:
            break
        segment_ids = _encode_capped(
            tokenizer,
            _format_record(domain, records[index], index),
            remaining,
        )
        if not segment_ids:
            continue
        token_ids.extend(segment_ids[:remaining])
        used += 1
    if len(token_ids) < target:
        raise ValueError(
            f"domain {domain}: only {len(token_ids):,} tokens available, "
            f"short of target {target:,}"
        )
    return token_ids, used


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Tokenizer path.")
    parser.add_argument(
        "--output",
        type=Path,
        help="Output JSONL (defaults to a separate file for --ttft).",
    )
    parser.add_argument(
        "--longbench-zip",
        type=Path,
        default=Path("data/longbench_data.zip"),
    )
    parser.add_argument(
        "--math-dir",
        type=Path,
        default=Path("data/math_hendrycks"),
    )
    parser.add_argument(
        "--ttft", action="store_true",
        help="Build only the five 16K–256K books prompts for V4 prefill.",
    )
    parser.add_argument("--queries", type=int, default=128)
    parser.add_argument("--seed", type=int, default=20260810)
    args = parser.parse_args()

    if args.output is None:
        args.output = Path("data/dsv4_ttft.jsonl" if args.ttft else "data/dsv4_diverse_capture.jsonl")

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        args.model, trust_remote_code=True, local_files_only=True
    )
    zip_sha = hashlib.sha256(args.longbench_zip.read_bytes()).hexdigest()

    if args.ttft:
        plan = [("books", n) for n in (16384, 32768, 65536, 131072, 262144)]
    else:
        domains = sorted([*LONGBENCH_DOMAINS, "math"])
        plan = [(domain, n) for n in BASE_LENGTHS for domain in domains]

    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    total = 0
    with zipfile.ZipFile(args.longbench_zip) as archive, temporary.open(
        "w", encoding="utf-8"
    ) as output:
        domain_records: dict[str, list[dict]] = {}
        for domain, length in plan:
            if domain not in domain_records:
                if domain == "math":
                    domain_records[domain] = _load_math_records(args.math_dir)
                else:
                    member = LONGBENCH_DOMAINS[domain][0]
                    domain_records[domain] = _load_longbench_records(
                        archive, member
                    )
            instruction = (
                "Solve the following competition mathematics problems."
                if domain == "math"
                else LONGBENCH_DOMAINS[domain][1]
            )
            seed = args.seed + zlib.crc32(domain.encode()) % 10000 + length
            token_ids, used = _build_prompt(
                tokenizer, domain, instruction, domain_records[domain],
                length, seed,
            )
            record = {
                "prompt_id": f"prompt_{domain}_plen{length:06d}",
                "kind": f"diverse_{domain}",
                "length": length,
                "query_positions": _query_positions(
                    length, args.queries, seed + 7
                ),
                "prompt_token_ids": token_ids,
                "provenance": {
                    "domain": domain,
                    "source_records_used": used,
                    "longbench_sha256": (
                        None if domain == "math" else zip_sha
                    ),
                    "math_source": (
                        "EleutherAI/hendrycks_math (HF parquet mirror)"
                        if domain == "math"
                        else None
                    ),
                },
            }
            output.write(json.dumps(record, ensure_ascii=False) + "\n")
            total += 1
            print(
                f"built {record['prompt_id']}: {length:,} tokens "
                f"from {used} source records",
                flush=True,
            )
    temporary.replace(args.output)
    print(f"Wrote {total} prompts to {args.output.resolve()}")


if __name__ == "__main__":
    main()
