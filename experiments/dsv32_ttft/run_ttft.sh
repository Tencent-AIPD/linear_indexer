#!/usr/bin/env bash
# Isolated TTFT experiment; run inside the H20 vLLM GPU environment.
set -euo pipefail
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
mode=${1:-help}
PYTHON_BIN=${PYTHON_BIN:-python}
MODEL=${MODEL:-$REPO/models/DeepSeek-V3.2}
DATASET=${DATASET:-$REPO/runs/reproduce/dataset.jsonl}
OUT=${OUT:-$REPO/runs/timing32}
LOG_DIR=${LOG_DIR:-$REPO/runs/logs}
METHODS=${METHODS:-exact_dsa misa_h8 hisa_b128_m64 linear_direct_b2048}
EXECUTION=${EXECUTION:-prefill_graph}
INDEXER_ROWS=${INDEXER_ROWS:-512}
MISA_PROFILE=${MISA_PROFILE:-table10}
HISA_PROFILE=${HISA_PROFILE:-table10}
export MISA_TABLE10_MAX_LOGITS_MB=${MISA_TABLE10_MAX_LOGITS_MB:-1024}
case "$MISA_PROFILE" in causal|table10) ;; *) echo 'MISA_PROFILE must be causal or table10' >&2; exit 2 ;; esac
case "$HISA_PROFILE" in tiled|table10) ;; *) echo 'HISA_PROFILE must be tiled or table10' >&2; exit 2 ;; esac
export VLLM_REPO=${VLLM_REPO:-$REPO/third_party/vllm}
SHARED=$REPO/experiments/dsv32_downstream_prefill
export PYTHONPATH="$HERE:$SHARED:$VLLM_REPO"
export VLLM_PLUGINS="" VLLM_WORKER_MULTIPROC_METHOD=spawn
# Keep the V3.2 integration's bounded logits workspace and kernel row tile.
# 2048 below is the serving prefill chunk, NOT the standalone kernel batch.
export VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=${VLLM_SPARSE_INDEXER_MAX_LOGITS_MB:-256}
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=1800
export PYTHONUNBUFFERED=1 PYTHONFAULTHANDLER=1 TOKENIZERS_PARALLELISM=false
export DSV4_TWOSTAGE=0
unset DSV32_EVAL_ENABLE DSV32_EVAL_METHOD DSV32_TTFT_ENABLE DSV32_TTFT_METHOD
unset VLLM_DSV4_CAPTURE_CONTROL
export DSV4_TWOSTAGE_STAGE1_KERNEL=triton DSV4_TWOSTAGE_STAGE2_KERNEL=triton
export DSV4_TWOSTAGE_STAGE2_DOT=auto DSV4_TWOSTAGE_TOPB_KERNEL=production
export DSV4_TWOSTAGE_FINAL_TOPK_KERNEL=auto DSV4_TWOSTAGE_STAGE1_SCORE_DTYPE=fp32
export DSV4_TWOSTAGE_STAGE1_FOLD_BLOCK_D=32
export DSV4_TWOSTAGE_STAGE1_FOLD_BLOCK_H=8 DSV4_TWOSTAGE_STAGE1_FOLD_WARPS=4

if [[ "$mode" == test ]]; then
    exec "$PYTHON_BIN" -m unittest discover -s "$HERE" -p 'test_cpu*.py' -v
fi
case "$mode" in
    prepare|gpu-check|smoke|run) ;;
    *) echo 'Usage: bash run_ttft.sh [test|prepare|gpu-check|smoke|run]'; exit 0 ;;
esac
mkdir -p "$OUT" "$LOG_DIR"
# Local H20 disk; no cache deletion/copying and explicit user overrides respected.
export TRITON_CACHE_DIR=${TRITON_CACHE_DIR:-$REPO/runs/dsv32_kernel_cache/triton}
export VLLM_CACHE_ROOT=${VLLM_CACHE_ROOT:-$REPO/runs/dsv32_kernel_cache/vllm}
export DG_JIT_CACHE_DIR=${DG_JIT_CACHE_DIR:-$VLLM_CACHE_ROOT/deep_gemm}
export TMPDIR=${TMPDIR:-$REPO/runs/dsv32_kernel_cache/tmp}
mkdir -p "$TRITON_CACHE_DIR" "$VLLM_CACHE_ROOT" "$DG_JIT_CACHE_DIR" "$TMPDIR"

task_log=$(mktemp "$LOG_DIR/dsv32_ttft_${mode}_$(date -u +%Y%m%dT%H%M%SZ).log.XXXXXX")
echo "Launcher log: $task_log"
run_command() {
    if [[ "$mode" == gpu-check ]]; then
        for method in $METHODS; do
            local suffix=''
            if [[ "$method" == misa_h8 && "$MISA_PROFILE" == table10 ]]; then suffix='_table10'; fi
            if [[ "$method" == hisa_b128_m64 && "$HISA_PROFILE" == table10 ]]; then suffix='_table10'; fi
            "$PYTHON_BIN" "$SHARED/check_gpu.py" --method "$method" --rows "$INDEXER_ROWS" \
                --misa-profile "$MISA_PROFILE" \
                --hisa-profile "$HISA_PROFILE" \
                --diagnostic-dir "$LOG_DIR/dsv32_ttft_checks" \
                --output "$OUT/checks/${method}_rows${INDEXER_ROWS}${suffix}.json"
        done
        return
    fi
    local lengths=${LENGTHS:-32768 65536 131072}
    local trials=${TRIALS:-3} warmups=${WARMUPS:-2}
    local extra=()
    if [[ "$mode" == smoke ]]; then
        lengths=${LENGTHS:-8192}; trials=1; warmups=1
    fi
    if [[ "$mode" == prepare ]]; then extra+=(--prepare-only); fi
    case "${PREFIX_CACHE:-0}" in
        0) extra+=(--no-prefix-cache) ;;
        1) extra+=(--prefix-cache) ;;
        *) echo "PREFIX_CACHE must be 0 or 1" >&2; return 2 ;;
    esac
    local run_name
    run_name="${mode}_${EXECUTION}_$(date -u +%Y%m%dT%H%M%SZ)_$$"
    local result_dir="$LOG_DIR/dsv32_ttft_runs/$run_name"
    echo "Results/server logs: $result_dir"
    "$PYTHON_BIN" "$HERE/benchmark_ttft.py" --model "$MODEL" --dataset "$DATASET" \
        --output "$result_dir" --methods $METHODS --lengths $lengths \
        --execution "$EXECUTION" --trials "$trials" --warmups "$warmups" \
        --graph-max-size "${GRAPH_MAX_SIZE:-64}" \
        --misa-profile "$MISA_PROFILE" --misa-table10-max-logits-mb "$MISA_TABLE10_MAX_LOGITS_MB" \
        --hisa-profile "$HISA_PROFILE" \
        --tp "${TP:-8}" --chunk "${PREFILL_CHUNK:-2048}" --indexer-rows "$INDEXER_ROWS" \
        --memory "${GPU_MEMORY_UTILIZATION:-0.97}" --port "${PORT:-8016}" \
        --checks "$OUT/checks" "${extra[@]}"
}
set +e
(set -e; run_command) 2>&1 | tee -a "$task_log"
task_status=("${PIPESTATUS[@]}")
set -e
printf '\n[launcher exit] command_exit=%s tee_exit=%s\n' "${task_status[0]}" "${task_status[1]}" | tee -a "$task_log"
if [[ "${task_status[0]}" != 0 ]]; then exit "${task_status[0]}"; fi
exit "${task_status[1]}"
