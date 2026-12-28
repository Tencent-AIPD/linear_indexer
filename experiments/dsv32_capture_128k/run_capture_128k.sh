#!/usr/bin/env bash
# Run ONLY on the H20 worker/container with the original patched vLLM env.
set -euo pipefail
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
PYTHON_BIN=${PYTHON_BIN:-python}
MODEL=${MODEL:-$REPO/models/DeepSeek-V3.2}
VLLM_REPO=${VLLM_REPO:-$REPO/third_party/vllm}
OUT=${OUT:-$REPO/runs/cap32}
PREFILL_CHUNK=${PREFILL_CHUNK:-2048}
GPU_MEMORY_UTILIZATION=${GPU_MEMORY_UTILIZATION:-0.94}
DOMAINS=${DOMAINS:-books,papers,meetings,news,wiki_qa,gov_report,dialogue,zh_qa,zh_legal,code_completion,code_repo,math}
QUERIES=${QUERIES:-128}
export PYTHONPATH="$VLLM_REPO${PYTHONPATH:+:$PYTHONPATH}"
export VLLM_PLUGINS=""
export VLLM_CAPTURE_COMPRESS_RATIO=1
export VLLM_WORKER_MULTIPROC_METHOD=${VLLM_WORKER_MULTIPROC_METHOD:-spawn}
export VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=${VLLM_SPARSE_INDEXER_MAX_LOGITS_MB:-256}
export PYTHONUNBUFFERED=1
mode=${1:-smoke}
dataset="$OUT/data/dsv32_12domain_128k.jsonl"
args=(--model "$MODEL" --vllm-repo "$VLLM_REPO" --chunk "$PREFILL_CHUNK"
      --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION"
      --progress-interval "${PROGRESS_INTERVAL:-10}")

build() {
    "$PYTHON_BIN" "$HERE/build_dataset.py" --model "$MODEL" --output "$dataset" \
        --domains "$DOMAINS" --queries "$QUERIES" \
        --longbench-zip "$REPO/data/longbench_data.zip" --math-dir "$REPO/data/math_hendrycks"
}
check() { "$PYTHON_BIN" "$HERE/collect_128k.py" "${args[@]}" --check-only; }
capture() {
    local run stamp
    stamp=$(date +%Y%m%d_%H%M%S)
    run="$OUT/runs/${stamp}_${mode}"
    mkdir -p "$OUT/runs"
    mkdir "$run"  # A collision fails; never overwrite a previous attempt.
    local limits=()
    if [[ "$mode" == smoke ]]; then
        limits=(--max-prompts 1)
    elif [[ -n "${MAX_PROMPTS:-}" ]]; then
        limits=(--max-prompts "$MAX_PROMPTS")
    fi
    echo "RUN_DIR=$run"
    echo "Capture mode: collecting model states without latency measurements."
    "$PYTHON_BIN" "$HERE/collect_128k.py" "${args[@]}" --dataset "$dataset" \
        --output-dir "$run/captures" "${limits[@]}" 2>&1 | tee "$run/run.log"
    echo "Verified captures: $run/captures"
}
case "$mode" in
    build) build ;;
    check) check ;;
    smoke|capture|all) check; build; capture ;;
    verify)
        : "${CAPTURE_DIR:?Set CAPTURE_DIR to a runs/TIMESTAMP_MODE/captures directory}"
        "$PYTHON_BIN" "$HERE/verify_capture.py" --capture-dir "$CAPTURE_DIR"
        ;;
    *) echo "Usage: bash $0 [check|build|smoke|capture|all|verify]" >&2; exit 2 ;;
esac
