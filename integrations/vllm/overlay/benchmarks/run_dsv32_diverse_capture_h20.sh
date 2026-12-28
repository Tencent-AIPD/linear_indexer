#!/bin/bash
# Run on the 8xH20 machine. Captures DeepSeek-V3.2 (DSA) indexer tensors for
# the same 12-domain multi-length prompt set used by the DSv4 diverse capture.
#
# Differences vs the DSv4 script:
#   * Token ids are rebuilt with the V3.2 tokenizer (this script does it).
#   * The indexer K cache is per-token: VLLM_CAPTURE_COMPRESS_RATIO=1, and
#     production top-k is index_topk (2048) instead of 512.
#   * KV cache dtype: V3.2 requires an fp8 sparse-MLA layout; fp8_ds_mla
#     (FlashMLA sparse) is the SM90 path.
#   * Lengths are capped at 64K (8xH20 96GB cannot hold V3.2 at 128K):
#     le32k single-step prefill; eq64k CHUNKED prefill (8192 tokens/step,
#     the capture hook accumulates sampled queries across steps).
#
# Usage:
#   bash benchmarks/run_dsv32_diverse_capture_h20.sh [build|smoke|le32k|eq64k|all]
#   MODEL=/path/to/DeepSeek-V3.2 bash ...
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RELEASE_ROOT="${LINEAR_INDEXER_ROOT:-$(cd "${REPO}/../.." && pwd)}"
MODEL="${MODEL:-$RELEASE_ROOT/models/DeepSeek-V3.2}"
DATA="${DATA_ROOT:-${RELEASE_ROOT}/data}"
LONGBENCH_ZIP="${LONGBENCH_ZIP:-${DATA}/longbench_data.zip}"
MATH_DIR="${MATH_DIR:-${DATA}/math_hendrycks}"
OUT=${OUT:-$DATA/dsv32_diverse_capture}
JSONL=$DATA/dsv32_diverse_capture.jsonl
TIERS="${1:-all}"
PYTHON="${PYTHON:-python3}"

# V3.2 indexer K cache is per-token (no CSA 4-token compression).
export VLLM_CAPTURE_COMPRESS_RATIO=1
# The RoBSA plugin (robsa_vllm, auto-loaded via the vllm.general_plugins
# entry point) wraps MLA attention and assumes attn_metadata.decode exists;
# it crashes with the DSA FlashMLASparseMetadata. Disable all plugins for
# the capture run (V3.2/DSv4 are in-tree models and need no plugin).
export VLLM_PLUGINS=""

build() {
  if [[ ! -f "$LONGBENCH_ZIP" ]]; then
    echo "Missing LongBench archive: $LONGBENCH_ZIP" >&2
    exit 1
  fi
  if [[ ! -d "$MATH_DIR" ]]; then
    echo "Missing Hendrycks MATH parquet directory: $MATH_DIR" >&2
    exit 1
  fi
  if ! "$PYTHON" -c 'import pyarrow, transformers' >/dev/null 2>&1; then
    echo "Missing capture dependencies; install requirements-gpu.txt in the vLLM environment." >&2
    exit 1
  fi
  echo "=== build dataset (V3.2 tokenizer) ==="
  "$PYTHON" "$REPO/benchmarks/build_dsv4_diverse_capture_dataset.py" \
    --model "$MODEL" \
    --longbench-zip "$LONGBENCH_ZIP" \
    --math-dir "$MATH_DIR" \
    --output "$JSONL"
  # Split the paper dataset into le32k (<=32K) and eq64k (==64K) tiers.
  "$PYTHON" - "$JSONL" <<'EOF'
import json, sys
src = sys.argv[1]
recs = [json.loads(l) for l in open(src) if l.strip()]
for tier, pred in (("le32k", lambda L: L <= 32768),
                   ("eq64k", lambda L: L == 65536)):
    sel = [r for r in recs if pred(int(r["length"]))]
    out = src.replace(".jsonl", f"_{tier}.jsonl")
    with open(out, "w") as f:
        for r in sel:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(tier, len(sel), "prompts ->", out)
EOF
}

run_tier() {  # $1=tier name, extra args passed to collect
  local tier="$1"; shift
  if [[ ! -f "${JSONL%.jsonl}_${tier}.jsonl" ]]; then
    echo "tier dataset missing, building first..."
    build
  fi
  echo "=== tier $tier ==="
  "$PYTHON" "$REPO/benchmarks/collect_deepseek_v4_research.py" \
    --model "$MODEL" \
    --dataset "${JSONL%.jsonl}_${tier}.jsonl" \
    --output-dir "$OUT" \
    --tensor-parallel-size 8 \
    --kv-cache-dtype fp8_ds_mla \
    "$@"
  # Preserve one runtime manifest per tier when both runs share OUT.
  cp "$OUT/manifest.json" "$OUT/manifest_${tier}.json"
}

case "$TIERS" in
  build)
    build
    ;;
  smoke)
    # First le32k record (shortest prompt): validates the capture hooks
    # end-to-end before the full run.
    run_tier le32k --max-prompts 1
    echo "smoke OK — inspect $OUT/prompt_books_plen004096/ before 'all'"
    ;;
  le32k)
    # V3.2 fp8 weights take ~81.5 GiB/card. util must go DOWN not up: vLLM
    # hands (budget - weights) to KV blocks + reserved workspace, so util
    # 0.95 leaves only ~0.5 GiB of physical slack for transient prefill
    # buffers (FlashMLA sparse asks for 2 GiB -> OOM). util 0.90 keeps KV
    # (~1.6 GiB is the 32K hard requirement) while leaving ~9.5 GiB of
    # physical headroom outside the vLLM budget.
    run_tier le32k --gpu-memory-utilization 0.90 --max-num-batched-tokens 8192
    ;;
  eq64k)
    # 64K KV hard requirement ~3.2 GiB -> util 0.92 (budget 87.4, ~5.9 GiB
    # for KV+workspace, ~7.6 GiB physical slack).
    run_tier eq64k --gpu-memory-utilization 0.92 --max-num-batched-tokens 8192
    ;;
  all)
    build
    run_tier le32k --gpu-memory-utilization 0.90 --max-num-batched-tokens 8192
    run_tier eq64k --gpu-memory-utilization 0.92 --max-num-batched-tokens 8192
    ;;
  *)
    echo "usage: $0 [build|smoke|le32k|eq64k|all]" >&2
    exit 1
    ;;
esac

echo "Done. Captures in $OUT"
