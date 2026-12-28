#!/usr/bin/env python3
"""Check that the paper's small lm-eval task patch is installed correctly."""

from __future__ import annotations

import argparse
import re
import subprocess
from pathlib import Path


EXPECTED_COMMIT = "8a07e1110d060de48cfc7a9a7987b7659060b60b"
PAPER_LENGTHS = (32768, 65536, 131072, 262144)


def read(path: Path) -> str:
    if not path.is_file():
        raise SystemExit(f"missing required task file: {path}")
    return path.read_text(encoding="utf-8")


def require(condition: bool, message: str) -> None:
    if not condition:
        raise SystemExit(f"task setup check failed: {message}")


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--harness",
        type=Path,
        default=repo_root / "third_party/lm-evaluation-harness",
    )
    parser.add_argument(
        "--skip-version-check",
        action="store_true",
        help="validate copied task files that are not inside their original git checkout",
    )
    args = parser.parse_args()
    harness = args.harness.resolve()

    if args.skip_version_check:
        commit = EXPECTED_COMMIT
    else:
        commit = subprocess.run(
            ["git", "-C", str(harness), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        require(
            commit == EXPECTED_COMMIT,
            f"expected lm-eval {EXPECTED_COMMIT}, got {commit}",
        )

    manager = read(harness / "lm_eval/tasks/manager.py")
    factory = read(harness / "lm_eval/tasks/_factory.py")
    require("LM_EVAL_INCLUDE_DEFAULT_TASKS" in manager, "custom-task isolation hook missing")
    require("LM_EVAL_SKIP_EMPTY_TASKS" in factory, "empty-task guard missing")

    ruler = harness / "lm_eval/tasks/ruler"
    niah = read(ruler / "niah_single_1.yaml")
    common = read(ruler / "common_utils.py")
    group = read(ruler / "ruler.yaml")
    require('doc_to_text: "{{input}} {{gen_prefix}}"' in niah, "RULER prompt fix missing")
    require(not re.search(r"(?m)^\s*gen_prefix\s*:", niah), "legacy RULER gen_prefix remains")
    require("RULER_NUM_SAMPLES" in common, "matched RULER sample-count hook missing")
    require("RULER_UPSTREAM_PART_METRIC" in common, "RULER metric fix missing")
    for length in PAPER_LENGTHS:
        require(f'- metric: "{length}"' in group, f"RULER group omits {length}")

    longbench = harness / "lm_eval/tasks/longbench2"
    lb_yaml = read(longbench / "_longbench_common_yaml")
    lb_utils = read(longbench / "utils.py")
    require("output_type: generate_until" in lb_yaml, "LongBench-v2 generation task missing")
    require("max_gen_toks: 512" in lb_yaml, "LongBench-v2 512-token budget missing")
    require(re.search(r"(?m)^\s*until:\s*\[\]\s*$", lb_yaml) is not None,
            "LongBench-v2 until: [] missing")
    require("process_docs_by_token_length" in lb_utils, "LongBench-v2 token filter missing")
    require("process_generated_answer" in lb_utils, "LongBench-v2 answer parser missing")
    require(r"\b([A-D])\b" not in lb_utils, "unsafe bare-letter answer fallback remains")

    vt_launcher = read(repo_root / "evaluation/run_ruler_vt_control.sh")
    require('export RULER_GEN_KWARGS="max_gen_toks=128"' in vt_launcher,
            "VT launcher does not fix max_gen_toks=128")
    print(f"task setup OK: lm-eval {commit[:12]}, RULER 32K--256K, VT=128, LB2=512")


if __name__ == "__main__":
    main()
