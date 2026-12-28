# SPDX-License-Identifier: Apache-2.0
"""Build tokenized 64K prompts from real LongBench documents.

The script downloads the official LongBench ``data.zip`` and concatenates
complete records from one task until each prompt reaches the requested token
length. It never repeats text or creates synthetic filler; only the final real
record may be token-truncated at the target boundary.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import shutil
import sys
import urllib.error
import urllib.request
import zipfile
from pathlib import Path
from typing import Any, Iterable

LONG_BENCH_URLS = (
    "https://huggingface.co/datasets/ZAI-ORG/LongBench/resolve/main/data.zip",
    "https://huggingface.co/datasets/THUDM/LongBench/resolve/main/data.zip",
)

# All six are derived from established, human-authored datasets. Synthetic
# LongBench tasks such as passage_retrieval and passage_count are excluded.
DEFAULT_TASKS = (
    "narrativeqa",      # books / movie scripts and human questions
    "qasper",           # research papers and human questions
    "qmsum",            # real meeting transcripts
    "multi_news",       # news clusters
    "hotpotqa",         # multi-document Wikipedia QA
    "repobench-p",      # real cross-file repository code
)

TASK_INSTRUCTIONS = {
    "narrativeqa": "Read the following narrative documents and their questions.",
    "qasper": "Read the following research papers and their questions.",
    "qmsum": "Read the following meeting transcripts and summarization queries.",
    "multi_news": "Read the following clusters of news articles.",
    "hotpotqa": "Read the following multi-document question-answering contexts.",
    "repobench-p": "Read the following cross-file repository code contexts.",
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _download(urls: Iterable[str], destination: Path) -> str:
    destination.parent.mkdir(parents=True, exist_ok=True)
    errors = []
    for url in urls:
        temporary = destination.with_suffix(destination.suffix + ".part")
        try:
            print(f"Downloading real LongBench data from {url}")
            request = urllib.request.Request(
                url,
                headers={"User-Agent": "dsv4-long-context-research/1.0"},
            )
            with urllib.request.urlopen(request, timeout=120) as response:
                total = int(response.headers.get("Content-Length", "0"))
                downloaded = 0
                with temporary.open("wb") as output:
                    while True:
                        chunk = response.read(8 * 1024 * 1024)
                        if not chunk:
                            break
                        output.write(chunk)
                        downloaded += len(chunk)
                        if total:
                            print(
                                f"\rDownloaded {downloaded / 2**20:.1f}/"
                                f"{total / 2**20:.1f} MiB",
                                end="",
                                flush=True,
                            )
            print()
            if not zipfile.is_zipfile(temporary):
                raise ValueError("downloaded file is not a ZIP archive")
            temporary.replace(destination)
            return url
        except (OSError, urllib.error.URLError, ValueError) as error:
            errors.append(f"{url}: {error}")
            temporary.unlink(missing_ok=True)
    raise RuntimeError("Unable to download LongBench:\n" + "\n".join(errors))


def _prepare_archive(cache_path: Path, force_download: bool) -> tuple[Path, str]:
    if force_download:
        cache_path.unlink(missing_ok=True)
    if cache_path.exists():
        if not zipfile.is_zipfile(cache_path):
            raise ValueError(f"Cached file is not a valid ZIP archive: {cache_path}")
        return cache_path, "existing-cache"
    source_url = _download(LONG_BENCH_URLS, cache_path)
    return cache_path, source_url


def _find_member(archive: zipfile.ZipFile, task: str) -> str:
    suffix = f"/{task}.jsonl"
    matches = [
        name
        for name in archive.namelist()
        if name == f"{task}.jsonl" or name.endswith(suffix)
    ]
    if len(matches) != 1:
        raise FileNotFoundError(
            f"Expected one {task}.jsonl in LongBench archive, found {matches}"
        )
    return matches[0]


def _load_records(archive: zipfile.ZipFile, task: str) -> list[dict[str, Any]]:
    member = _find_member(archive, task)
    records = []
    with archive.open(member) as binary:
        for line_number, raw_line in enumerate(binary, start=1):
            if not raw_line.strip():
                continue
            try:
                record = json.loads(raw_line)
            except json.JSONDecodeError as error:
                raise ValueError(f"Invalid JSON in {member}:{line_number}") from error
            context = record.get("context")
            if isinstance(context, str) and context.strip():
                records.append(record)
    if not records:
        raise ValueError(f"No usable records found for LongBench task {task}")
    return records


def _record_id(record: dict[str, Any], fallback: int) -> str:
    return str(record.get("_id") or record.get("id") or fallback)


def _format_record(task: str, record: dict[str, Any], ordinal: int) -> str:
    source_id = _record_id(record, ordinal)
    context = str(record["context"]).strip()
    query = str(record.get("input") or "").strip()
    if task == "repobench-p":
        return (
            f"\n<repository_sample source_dataset=\"LongBench/{task}\" "
            f"source_id=\"{source_id}\">\n{context}\n"
            f"<completion_query>\n{query}\n</completion_query>\n"
            "</repository_sample>\n"
        )
    return (
        f"\n<document source_dataset=\"LongBench/{task}\" "
        f"source_id=\"{source_id}\">\n{context}\n"
        f"<source_query>\n{query}\n</source_query>\n"
        "</document>\n"
    )


def _bos_ids(tokenizer: Any) -> list[int]:
    bos_token_id = getattr(tokenizer, "bos_token_id", None)
    return [int(bos_token_id)] if bos_token_id is not None else []


def _build_real_prompt(
    tokenizer: Any,
    task: str,
    records: list[dict[str, Any]],
    target: int,
    seed: int,
) -> tuple[list[int], list[dict[str, Any]]]:
    rng = random.Random(seed)
    order = list(range(len(records)))
    rng.shuffle(order)

    header = (
        "This prompt contains unmodified human-authored source text selected "
        f"from the LongBench {task} task. {TASK_INSTRUCTIONS.get(task, '')}\n"
    )
    token_ids = _bos_ids(tokenizer) + tokenizer.encode(
        header, add_special_tokens=False
    )
    provenance = []

    for index in order:
        record = records[index]
        text = _format_record(task, record, index)
        segment_ids = tokenizer.encode(text, add_special_tokens=False)
        if not segment_ids:
            continue
        start = len(token_ids)
        remaining = target - start
        if remaining <= 0:
            break
        take = min(remaining, len(segment_ids))
        token_ids.extend(segment_ids[:take])
        provenance.append(
            {
                "source_dataset": f"LongBench/{task}",
                "source_id": _record_id(record, index),
                "token_start": start,
                "token_end": len(token_ids),
                "source_record_truncated": take < len(segment_ids),
                "original_longbench_length": record.get("length"),
                "language": record.get("language"),
            }
        )
        if len(token_ids) == target:
            break

    if len(token_ids) < target:
        raise ValueError(
            f"LongBench/{task} provided only {len(token_ids):,} unique tokens, "
            f"short of target {target:,}. No source text was repeated."
        )
    return token_ids, provenance


def _query_positions(length: int, count: int, seed: int) -> list[int]:
    if count < 16 or count % 4:
        raise ValueError("query count must be >=16 and divisible by 4")
    rng = random.Random(seed)
    n = count // 4
    lower = length // 2
    uniform = [lower + (length - lower - 1) * (i + 1) // (n + 1) for i in range(n)]
    tail_start = max(lower, length - 8192)
    tail = [
        tail_start + (length - tail_start - 1) * (i + 1) // (n + 1)
        for i in range(n)
    ]
    hca_blocks = rng.sample(range(lower // 128 + 1, length // 128), n)
    hca = [
        min(length - 1, block * 128 + rng.choice((-1, 0, 1)))
        for block in hca_blocks
    ]
    csa_blocks = rng.sample(range(lower // 4 + 1, length // 4), n)
    csa = [
        min(length - 1, block * 4 + rng.choice((-1, 0, 1)))
        for block in csa_blocks
    ]
    positions = sorted(set(uniform + tail + hca + csa))
    while len(positions) < count:
        positions.append(rng.randrange(lower, length))
        positions = sorted(set(positions))
    return positions[:count]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/dsv4_64k_capture.jsonl"),
    )
    parser.add_argument(
        "--cache-path",
        type=Path,
        default=Path("data/longbench_data.zip"),
        help="Local cache for the official 114 MiB LongBench data.zip.",
    )
    parser.add_argument(
        "--tasks",
        default=",".join(DEFAULT_TASKS),
        help="Comma-separated LongBench tasks; one 64K prompt is built per task.",
    )
    parser.add_argument("--length", type=int, default=65536)
    parser.add_argument("--queries", type=int, default=128)
    parser.add_argument("--seed", type=int, default=20260805)
    parser.add_argument("--force-download", action="store_true")
    parser.add_argument(
        "--local-files-only",
        action="store_true",
        help="Do not download; require --cache-path to exist.",
    )
    args = parser.parse_args()

    tasks = tuple(task.strip() for task in args.tasks.split(",") if task.strip())
    if not tasks:
        raise ValueError("--tasks must contain at least one LongBench task")
    if args.local_files_only and not args.cache_path.exists():
        raise FileNotFoundError(
            f"--local-files-only was set but cache does not exist: {args.cache_path}"
        )
    if args.local_files_only:
        archive_path, source_url = args.cache_path, "existing-cache"
        if not zipfile.is_zipfile(archive_path):
            raise ValueError(f"Invalid LongBench ZIP: {archive_path}")
    else:
        archive_path, source_url = _prepare_archive(
            args.cache_path, args.force_download
        )

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        args.model, trust_remote_code=True, local_files_only=True
    )
    archive_sha256 = _sha256(archive_path)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary_output = args.output.with_suffix(args.output.suffix + ".tmp")

    with zipfile.ZipFile(archive_path) as archive, temporary_output.open(
        "w", encoding="utf-8"
    ) as output:
        for task_index, task in enumerate(tasks):
            records = _load_records(archive, task)
            token_ids, provenance = _build_real_prompt(
                tokenizer,
                task,
                records,
                args.length,
                args.seed + task_index,
            )
            record = {
                "prompt_id": f"prompt_{task_index:02d}_longbench_{task}",
                "kind": f"longbench_{task}",
                "length": args.length,
                "query_positions": _query_positions(
                    args.length, args.queries, args.seed + task_index
                ),
                "prompt_token_ids": token_ids,
                "provenance": provenance,
                "source_archive": str(archive_path.resolve()),
                "source_archive_sha256": archive_sha256,
                "source_url": source_url,
                "construction": (
                    "Distinct shuffled LongBench records concatenated without "
                    "repetition; only the final source record may be truncated."
                ),
            }
            output.write(json.dumps(record, ensure_ascii=False) + "\n")
            print(
                f"Built {record['prompt_id']}: {len(token_ids):,} tokens from "
                f"{len(provenance)} real source records"
            )

    shutil.move(str(temporary_output), str(args.output))
    print(f"Wrote {len(tasks)} real-text prompts to {args.output.resolve()}")
    print(f"LongBench archive SHA256: {archive_sha256}")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("Interrupted", file=sys.stderr)
        raise SystemExit(130)
