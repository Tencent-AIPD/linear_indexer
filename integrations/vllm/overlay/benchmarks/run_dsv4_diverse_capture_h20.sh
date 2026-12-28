#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Build and capture the paper's DeepSeek-V4 mechanism dataset:
# 12 domains at 4K, 8K, 16K, 32K, and 64K (60 prompts total).
#
# Usage, after applying this overlay to the pinned vLLM checkout:
#   MODEL=/path/to/DeepSeek-V4-Flash-0731 \
#     bash benchmarks/run_dsv4_diverse_capture_h20.sh [build|smoke|le32k|eq64k|all]
#
# Optional paths:
#   DATA_ROOT       release data directory
#   LONGBENCH_ZIP   official LongBench data.zip
#   MATH_DIR        local Hendrycks MATH parquet mirror
#   OUT             capture output directory
#   PYTHON          Python executable for the vLLM environment
set -euo pipefail

VLLM_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RELEASE_ROOT="${LINEAR_INDEXER_ROOT:-$(cd "${VLLM_ROOT}/../.." && pwd)}"
MODEL="${MODEL:?Set MODEL to the DeepSeek-V4-Flash-0731 checkpoint path}"
DATA_ROOT="${DATA_ROOT:-${RELEASE_ROOT}/data}"
LONGBENCH_ZIP="${LONGBENCH_ZIP:-${DATA_ROOT}/longbench_data.zip}"
MATH_DIR="${MATH_DIR:-${DATA_ROOT}/math_hendrycks}"
OUT="${OUT:-${DATA_ROOT}/dsv4_diverse_capture}"
PYTHON="${PYTHON:-python3}"
DATASET="${DATA_ROOT}/dsv4_diverse_capture.jsonl"
TIER="${1:-all}"

# Avoid unrelated third-party vLLM plugins changing model initialization.
export VLLM_PLUGINS=""

build_dataset() {
  if [[ ! -f "${LONGBENCH_ZIP}" ]]; then
    echo "Missing LongBench archive: ${LONGBENCH_ZIP}" >&2
    exit 1
  fi
  if [[ ! -d "${MATH_DIR}" ]]; then
    echo "Missing Hendrycks MATH parquet directory: ${MATH_DIR}" >&2
    exit 1
  fi
  if ! "${PYTHON}" -c 'import pyarrow, transformers' >/dev/null 2>&1; then
    echo "Missing capture dependencies; install requirements-gpu.txt in the vLLM environment." >&2
    exit 1
  fi

  echo "=== build 12-domain, 4K--64K dataset ==="
  "${PYTHON}" "${VLLM_ROOT}/benchmarks/build_dsv4_diverse_capture_dataset.py" \
    --model "${MODEL}" \
    --longbench-zip "${LONGBENCH_ZIP}" \
    --math-dir "${MATH_DIR}" \
    --output "${DATASET}"

  # Split by context length so each engine can use a matching max_model_len.
  "${PYTHON}" - "${DATASET}" <<'PY'
import json
import sys
from pathlib import Path

source = Path(sys.argv[1])
records = [json.loads(line) for line in source.open() if line.strip()]
expected_lengths = {4096, 8192, 16384, 32768, 65536}
lengths = {int(record["length"]) for record in records}
domains = {record["provenance"]["domain"] for record in records}
if len(records) != 60 or len(domains) != 12 or lengths != expected_lengths:
    raise SystemExit(
        "unexpected dataset: expected 60 prompts, 12 domains, and lengths "
        f"{sorted(expected_lengths)}; got prompts={len(records)}, "
        f"domains={len(domains)}, lengths={sorted(lengths)}"
    )

tiers = {
    "le32k": [r for r in records if int(r["length"]) <= 32768],
    "eq64k": [r for r in records if int(r["length"]) == 65536],
}
for name, selected in tiers.items():
    destination = source.with_name(f"{source.stem}_{name}.jsonl")
    with destination.open("w", encoding="utf-8") as output:
        for record in selected:
            output.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(f"{name}: {len(selected)} prompts -> {destination}")
PY
}

ensure_dataset() {
  if [[ ! -f "${DATA_ROOT}/dsv4_diverse_capture_le32k.jsonl" || \
        ! -f "${DATA_ROOT}/dsv4_diverse_capture_eq64k.jsonl" ]]; then
    echo "Tier datasets are missing; building them first."
    build_dataset
  fi
}

capture_tier() {
  local name="$1"
  shift
  ensure_dataset
  echo "=== capture ${name} ==="
  "${PYTHON}" "${VLLM_ROOT}/benchmarks/collect_deepseek_v4_research.py" \
    --model "${MODEL}" \
    --dataset "${DATA_ROOT}/dsv4_diverse_capture_${name}.jsonl" \
    --output-dir "${OUT}" \
    --tensor-parallel-size 8 \
    "$@"
  # The collector writes manifest.json on each engine run. Preserve one copy
  # per tier when multiple tiers share the same capture directory.
  cp "${OUT}/manifest.json" "${OUT}/manifest_${name}.json"
}

case "${TIER}" in
  build)
    build_dataset
    ;;
  smoke)
    capture_tier le32k --max-prompts 1
    ;;
  le32k)
    capture_tier le32k
    ;;
  eq64k)
    capture_tier eq64k
    ;;
  all)
    build_dataset
    capture_tier le32k
    capture_tier eq64k
    ;;
  *)
    echo "usage: $0 [build|smoke|le32k|eq64k|all]" >&2
    exit 2
    ;;
esac

echo "Done. Captures are in ${OUT}"
