#!/usr/bin/env bash
# Run on the H20 host, inside the existing vLLM 0.25 GPU environment.
set -euo pipefail
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
# Wrap the whole invocation, including startup errors and worker stderr.
# Keep Python sources unchanged so existing evaluation signatures remain valid.
if [[ "${DSV32_LOG_WRAPPED:-0}" != 1 ]]; then
    LOG_DIR=${LOG_DIR:-$REPO/runs/logs}
    mkdir -p "$LOG_DIR"
    log_mode=${1:-help}
    case "$log_mode" in
        build|prompt-check|runtime-check|data-check|ruler-check|test|gpu-check|check|smoke|run|all|summarize) ;;
        *) log_mode=help ;;
    esac
    task_log=$(mktemp "$LOG_DIR/dsv32_prefill_${log_mode}_$(date -u +%Y%m%dT%H%M%SZ).log.XXXXXX")
    echo "Full log: $task_log"
    set +e
    DSV32_LOG_WRAPPED=1 DSV32_RUN_LOG="$task_log" bash "$HERE/run_eval.sh" "$@" 2>&1 | tee -a "$task_log"
    task_status=("${PIPESTATUS[@]}")
    set -e
    printf '\n[launcher exit] time=%s command_exit=%s tee_exit=%s\n' \
        "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "${task_status[0]}" "${task_status[1]}" | tee -a "$task_log"
    if [[ "${task_status[0]}" != 0 ]]; then exit "${task_status[0]}"; fi
    exit "${task_status[1]}"
fi
PYTHON_BIN=${PYTHON_BIN:-python}
DATA_PYTHON_BIN=${DATA_PYTHON_BIN:-$PYTHON_BIN}
MODEL=${MODEL:-$REPO/models/DeepSeek-V3.2}
OUT=${OUT:-$REPO/runs/quality32}
DATASET=${DATASET:-$REPO/runs/reproduce/dataset.jsonl}
export GPU_MEMORY_UTILIZATION=${GPU_MEMORY_UTILIZATION:-0.95}
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=${VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS:-1800}
VLLM_REPO=${VLLM_REPO:-$REPO/third_party/vllm}
HARNESS=${HARNESS:-$REPO/third_party/lm-evaluation-harness}
METHODS=${METHODS:-exact_dsa misa_h8 hisa_b128_m64 linear_direct_b2048}
TP=${TP:-8}
REPEAT=${REPEAT:-1}
mode=${1:-help}
if [[ "$OUT" -ef "$(dirname "$DATASET")" || "$OUT" == "$(dirname "$DATASET")" ]]; then
    echo 'Use a separate OUT directory for evaluation.' >&2
    exit 2
fi
case "${BENCHMARK:-}" in longbench-v2|longbench2) BENCHMARK=longbench2 ;; esac
export MISA_PROFILE=table10 HISA_PROFILE=table10 INDEXER_ROWS=512
export MISA_TABLE10_MAX_LOGITS_MB=${MISA_TABLE10_MAX_LOGITS_MB:-1024}
printf '[run] time=%s mode=%s log=%s\n' \
    "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$mode" "${DSV32_RUN_LOG:-external}"
printf '[config] MODEL=%s OUT=%s METHODS=%s TP=%s REPEAT=%s LIMIT=%s\n' \
    "$MODEL" "$OUT" "$METHODS" "$TP" "$REPEAT" "${LIMIT:-all}"
printf '[scope] prefill-only; native DSA decode; MISA/HISA table10; DATASET=%s\n' "$DATASET"
printf '[runtime] PYTHON_BIN=%s DATA_PYTHON_BIN=%s GPU_MEMORY_UTILIZATION=%s PREFILL_CHUNK=%s CUDA_VISIBLE_DEVICES=%s\n' \
    "$PYTHON_BIN" "$DATA_PYTHON_BIN" "${GPU_MEMORY_UTILIZATION:-0.92}" \
    "${PREFILL_CHUNK:-2048}" "${CUDA_VISIBLE_DEVICES:-unset}"
case "$mode" in
    gpu-check|check|smoke|run|all)
        if command -v nvidia-smi >/dev/null 2>&1; then
            nvidia-smi --query-gpu=index,name,memory.total,memory.used,utilization.gpu --format=csv || true
            nvidia-smi --query-compute-apps=pid,process_name,used_gpu_memory --format=csv || true
        fi
        ;;
esac
export VLLM_REPO HARNESS
# Preserve explicit cache overrides.
if [[ -z "${HF_HOME:-}" ]]; then
    if [[ -d "$HOME/.cache/huggingface" ]]; then
        export HF_HOME="$HOME/.cache/huggingface"
    else
        export HF_HOME=$REPO/.cache/huggingface
    fi
fi
# punkt_tab is outside .cache; use the existing shared copy as a fallback.
export NLTK_DATA="${NLTK_DATA:+$NLTK_DATA:}$HOME/nltk_data:$REPO/nltk_data"
# Deliberately do not inherit other research hooks through PYTHONPATH.
export PYTHONPATH="$HERE:$VLLM_REPO:$HARNESS"
export VLLM_PLUGINS=""
export DSV4_TWOSTAGE=0
unset VLLM_DSV4_CAPTURE_CONTROL DSV32_EVAL_ENABLE DSV32_EVAL_METHOD DSV32_TTFT_ENABLE DSV32_TTFT_METHOD
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=256
export RULER_UPSTREAM_PART_METRIC=1
export PYTHONUNBUFFERED=1
export PYTHONFAULTHANDLER=1
export TOKENIZERS_PARALLELISM=false
export DSV4_TWOSTAGE_STAGE1_KERNEL=triton
export DSV4_TWOSTAGE_STAGE2_KERNEL=triton
export DSV4_TWOSTAGE_STAGE2_DOT=auto
export DSV4_TWOSTAGE_TOPB_KERNEL=production
export DSV4_TWOSTAGE_FINAL_TOPK_KERNEL=auto
export DSV4_TWOSTAGE_STAGE1_SCORE_DTYPE=fp32
export DSV4_TWOSTAGE_STAGE1_FOLD_BLOCK_D=32
export DSV4_TWOSTAGE_STAGE1_FOLD_BLOCK_H=8
export DSV4_TWOSTAGE_STAGE1_FOLD_WARPS=4
export TRITON_CACHE_DIR=${TRITON_CACHE_DIR:-$REPO/runs/dsv32_kernel_cache/triton}
export VLLM_CACHE_ROOT=${VLLM_CACHE_ROOT:-$REPO/runs/dsv32_kernel_cache/vllm}
export DG_JIT_CACHE_DIR=${DG_JIT_CACHE_DIR:-$VLLM_CACHE_ROOT/deep_gemm}
export TMPDIR=${TMPDIR:-$REPO/runs/dsv32_kernel_cache/tmp}

data_python() {
    if ! command -v "$DATA_PYTHON_BIN" >/dev/null 2>&1; then
        echo "Data Python unavailable: $DATA_PYTHON_BIN; set DATA_PYTHON_BIN to an lm_eval environment." >&2
        return 2
    fi
    echo "Data Python: $DATA_PYTHON_BIN" >&2
    # Dataset preparation needs lm_eval, not the GPU environment's vLLM sources.
    PYTHONPATH="$HERE:$HARNESS" "$DATA_PYTHON_BIN" "$@"
}
local_output() {
    mkdir -p "$OUT" "$TRITON_CACHE_DIR" "$VLLM_CACHE_ROOT" "$DG_JIT_CACHE_DIR" "$TMPDIR"
}
build() {
    echo 'Reuse the frozen official dataset; no rebuild is needed.'
    echo "DATASET=$DATASET"
    test -f "$DATASET" && test -f "${DATASET%.jsonl}.manifest.json"
}
evaluate() {
    local method=$1 action=$2 suffix= limits=()
    if [[ -n "${BENCHMARK:-}" ]]; then
        suffix+="_${BENCHMARK}"; limits+=(--benchmark "$BENCHMARK")
    fi
    if [[ -n "${LENGTH_LABEL:-}" ]]; then
        suffix+="_${LENGTH_LABEL}"; limits+=(--length-label "$LENGTH_LABEL")
    fi
    if [[ "$action" == smoke ]]; then
        suffix+="_smoke"; limits+=(--smoke)
    elif [[ -n "${LIMIT:-}" ]]; then
        suffix+="_limit${LIMIT}"; limits+=(--limit "$LIMIT")
    fi
    if [[ "$action" == check ]]; then limits+=(--check-only); fi
    DSV32_EVAL_ENABLE=1 DSV32_EVAL_METHOD="$method" \
    DSV32_EVAL_STATS="$OUT/bootstrap_hooks" \
    "$PYTHON_BIN" "$HERE/evaluate.py" --model "$MODEL" --dataset "$DATASET" \
        --checks "$OUT/checks" \
        --output "$OUT/runs/${method}_r${REPEAT}${suffix}" --method "$method" \
        --tp "$TP" --chunk "${PREFILL_CHUNK:-2048}" --memory "${GPU_MEMORY_UTILIZATION:-0.92}" \
        --repeat "$REPEAT" "${limits[@]}"
}
case "$mode" in
    build) build ;;
    prompt-check) data_python "$HERE/official_prompt.py" --model "$MODEL" ;;
    runtime-check) "$PYTHON_BIN" "$HERE/cudart_compat.py" ;;
    data-check) data_python "$HERE/lb2_data.py" ;;
    ruler-check) data_python "$HERE/ruler_resources.py" ;;
    test) "$PYTHON_BIN" -m unittest discover -s "$HERE" -p 'test_cpu*.py' -v ;;
    gpu-check)
        local_output
        for method in $METHODS; do
            suffix=''
            if [[ "$method" == misa_h8 || "$method" == hisa_b128_m64 ]]; then suffix='_table10'; fi
            "$PYTHON_BIN" "$HERE/check_gpu.py" --method "$method" --rows 512 \
                --misa-profile table10 --hisa-profile table10 \
                --diagnostic-dir "${LOG_DIR:-$REPO/runs/logs}/dsv32_prefill_checks" \
                --output "$OUT/checks/${method}_rows512${suffix}.json"
        done
        ;;
    check|smoke|run|all)
        local_output
        if [[ "$mode" == all ]]; then build; mode=run; fi
        for method in $METHODS; do
            evaluate "$method" "$mode" 2>&1 | tee -a "$OUT/${method}_${mode}.log"
        done
        ;;
    summarize) "$PYTHON_BIN" "$HERE/summarize.py" --root "$OUT/runs" ;;
    *) echo 'Usage: bash run_eval.sh [prompt-check|runtime-check|data-check|ruler-check|build|test|gpu-check|check|smoke|run|all|summarize]'
       echo 'Reuse frozen DATASET; gpu-check -> smoke -> run -> summarize' ;;
esac
