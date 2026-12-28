#!/bin/bash
# DSv4 attention-fidelity capture: CSA core-attention tensors for
# attention-mass and attention-output preservation analyses.
# Captures BOTH indexer files (*.csa.*) and attention files (*.attn.*)
# for the same query rows, so the offline analysis is self-contained.
#
# Usage:
#   bash benchmarks/run_dsv4_attn_fidelity_capture_h20.sh smoke   # 1 prompt @4k
#   bash benchmarks/run_dsv4_attn_fidelity_capture_h20.sh eq64k   # 12 prompts @64k
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RELEASE_ROOT="${LINEAR_INDEXER_ROOT:-$(cd "${REPO}/../.." && pwd)}"
MODEL="${MODEL:?Set MODEL to the DeepSeek-V4 checkpoint path}"
DATA="${DATA_ROOT:-${RELEASE_ROOT}/data}"
OUT=${OUT:-$DATA/dsv4_attn_fidelity_capture}
TIER="${1:-smoke}"
PYTHON="${PYTHON:-python3}"

ensure_dataset() {
  if [[ ! -f "$DATA/dsv4_diverse_capture_le32k.jsonl" || \
        ! -f "$DATA/dsv4_diverse_capture_eq64k.jsonl" ]]; then
    echo "Diverse-capture tiers are missing; building them first."
    MODEL="$MODEL" DATA_ROOT="$DATA" PYTHON="$PYTHON" \
      bash "$REPO/benchmarks/run_dsv4_diverse_capture_h20.sh" build
  fi
}

run() {  # $1=dataset tier, extra args to collect
  local tier="$1"; shift
  ensure_dataset
  echo "=== $tier ==="
  "$PYTHON" "$REPO/benchmarks/collect_deepseek_v4_research.py" \
    --model "$MODEL" \
    --dataset "$DATA/dsv4_diverse_capture_${tier}.jsonl" \
    --output-dir "$OUT" \
    --tensor-parallel-size 8 \
    --capture-attn \
    "$@"
}

case "$TIER" in
  smoke)
    run le32k --max-prompts 1
    echo "smoke done -> $OUT/prompt_books_plen004096/"
    ;;
  eq64k)
    run eq64k
    ;;
  *)
    echo "usage: $0 [smoke|eq64k]" >&2
    exit 1
    ;;
esac

echo "Done. Captures in $OUT"
