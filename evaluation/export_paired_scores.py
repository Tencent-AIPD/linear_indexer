#!/usr/bin/env python3
"""Export compact, text-free evaluation records from lm-eval sample logs.

The source ``samples_*.jsonl`` files embed prompts and model responses and can
be tens of gigabytes.  This script retains only the fields needed to reproduce
the paper's means and paired bootstrap confidence intervals.
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import re
from pathlib import Path
from typing import Any, Iterable


STAMP_RE = re.compile(r"_(\d{4}-\d{2}-\d{2}T[\d.-]+)\.jsonl$")


def latest_files(run_dir: Path) -> list[Path]:
    paths = [Path(p) for p in glob.glob(str(run_dir / "**/samples_*.jsonl"), recursive=True)]
    stamps = {
        match.group(1)
        for path in paths
        if (match := STAMP_RE.search(path.name)) is not None
    }
    if not stamps:
        return []
    stamp = max(stamps)
    return sorted(path for path in paths if f"_{stamp}.jsonl" in path.name)


def discover_runs(root: Path) -> list[tuple[str, int, Path]]:
    runs: list[tuple[str, int, Path]] = []
    for path in sorted(root.iterdir()):
        match = re.fullmatch(r"(.+)-r(\d+)", path.name)
        if path.is_dir() and match and latest_files(path):
            runs.append((match.group(1), int(match.group(2)), path))
    return runs


def stable_id(obj: dict[str, Any]) -> str:
    for key in ("doc_hash", "prompt_hash", "target_hash"):
        value = obj.get(key)
        if value:
            return str(value)
    doc = obj.get("doc", {})
    value = doc.get("_id") or doc.get("index") or obj.get("doc_id")
    if value is None:
        raise ValueError("missing sample identifier")
    payload = json.dumps(value, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def task_from_path(path: Path) -> str:
    match = STAMP_RE.search(path.name)
    if match is None:
        raise ValueError(f"cannot parse sample filename: {path}")
    stem = path.name[len("samples_") : match.start()]
    return stem.removesuffix("_")


def ruler_records(root: Path, *, vt_only: bool) -> Iterable[dict[str, Any]]:
    for arm, repeat, run_dir in discover_runs(root):
        for path in latest_files(run_dir):
            task = task_from_path(path)
            if (task == "ruler_vt") != vt_only:
                continue
            with path.open(encoding="utf-8") as handle:
                for line in handle:
                    obj = json.loads(line)
                    length = int(obj.get("doc", {}).get("max_length", 0))
                    score = next(
                        (
                            float(value)
                            for key, value in obj.items()
                            if key.isdigit() and float(value) != -1.0
                        ),
                        None,
                    )
                    if not length or score is None:
                        continue
                    yield {
                        "benchmark": "ruler",
                        "task": task,
                        "length": length,
                        "id": stable_id(obj),
                        "arm": arm,
                        "repeat": repeat,
                        "score": score,
                    }


def longbench_records(root: Path) -> Iterable[dict[str, Any]]:
    for arm, repeat, run_dir in discover_runs(root):
        for path in latest_files(run_dir):
            task = task_from_path(path).removeprefix("longbench2_")
            with path.open(encoding="utf-8") as handle:
                for line in handle:
                    obj = json.loads(line)
                    yield {
                        "benchmark": "longbench2",
                        "task": task,
                        "id": stable_id(obj),
                        "arm": arm,
                        "repeat": repeat,
                        "score": float(obj["acc"]),
                        "extract_fail": int(obj.get("extract_fail", 0)),
                    }


def write_jsonl(path: Path, records: Iterable[dict[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, sort_keys=True, separators=(",", ":")) + "\n")
            count += 1
    return count


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ruler-root", type=Path, required=True)
    parser.add_argument("--ruler-vt-root", type=Path, required=True)
    parser.add_argument("--longbench-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    ruler_out = args.output_dir / "ruler_paired_scores.jsonl"
    longbench_out = args.output_dir / "longbench2_paired_scores.jsonl"
    if __package__:
        from .aggregate_downstream import collapse_repeats
    else:
        from aggregate_downstream import collapse_repeats

    ruler = (
        list(ruler_records(args.ruler_root, vt_only=False))
        + list(ruler_records(args.ruler_vt_root, vt_only=True))
    )
    longbench = list(longbench_records(args.longbench_root))
    collapse_repeats(ruler, "ruler")
    collapse_repeats(longbench, "longbench2")
    ruler_n = write_jsonl(ruler_out, ruler)
    longbench_n = write_jsonl(longbench_out, longbench)
    print(f"wrote {ruler_n} records to {ruler_out}")
    print(f"wrote {longbench_n} records to {longbench_out}")


if __name__ == "__main__":
    main()
