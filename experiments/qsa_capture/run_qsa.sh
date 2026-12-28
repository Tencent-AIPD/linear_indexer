#!/usr/bin/env bash
set -euo pipefail
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
mode=${1:-help}
export QSA_RUNTIME_ROOT=${QSA_RUNTIME_ROOT:-$REPO/runs/qsa_runtime}
MODEL=${MODEL:-$REPO/models/Qwen3.8-Flash-Next}
OUT=${OUT:-$REPO/runs/qsa}
TP=${TP:-8}
if [[ -z "${ENGINE_ARGS_JSON:-}" ]]; then ENGINE_ARGS_JSON='{"engram_config":{"cpu_offload":false}}'; fi
LOG_DIR=${LOG_DIR:-$REPO/runs/logs}
if [[ ${QSA_LOG_WRAPPED:-0} != 1 && "$mode" != help ]]; then
    mkdir -p "$LOG_DIR"
    logfile=$(mktemp "$LOG_DIR/qsa_${mode}_$(date -u +%Y%m%dT%H%M%SZ).log.XXXXXX")
    echo "Log: $logfile"
    set +e
    QSA_LOG_WRAPPED=1 bash "$HERE/run_qsa.sh" "$@" 2>&1 | tee -a "$logfile"
    status=("${PIPESTATUS[@]}")
    set -e
    printf '[launcher exit] command=%s tee=%s\n' "${status[0]}" "${status[1]}" | tee -a "$logfile"
    [[ ${status[0]} == 0 ]] || exit "${status[0]}"
    exit "${status[1]}"
fi
if [[ "$mode" == setup ]]; then exec bash "$HERE/setup_env.sh"; fi
if [[ "$mode" == help ]]; then
    echo 'Usage: bash run_qsa.sh setup|check|build|test|smoke|capture|analyze'
    exit 0
fi
PYTHON=${QSA_PYTHON:-$QSA_RUNTIME_ROOT/venv/bin/python}
if [[ ! -x "$PYTHON" ]]; then echo "Missing environment: $PYTHON; run setup first" >&2; exit 2; fi
unset PYTHONHOME QSA_CAPTURE_ENABLE QSA_CAPTURE_CONTROL
unset DSV32_EVAL_ENABLE DSV32_EVAL_METHOD VLLM_DSV4_CAPTURE_CONTROL VLLM_DSV41_CAPTURE_CONTROL
export PYTHONPATH="$HERE" PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export VLLM_PLUGINS='' VLLM_WORKER_MULTIPROC_METHOD=spawn DSV4_TWOSTAGE=0
export VLLM_CACHE_ROOT="$QSA_RUNTIME_ROOT/cache/vllm"
export TRITON_CACHE_DIR="$QSA_RUNTIME_ROOT/cache/triton"
export DG_JIT_CACHE_DIR="$QSA_RUNTIME_ROOT/cache/deep_gemm"
export XDG_CACHE_HOME="$QSA_RUNTIME_ROOT/cache"
export TMPDIR="$QSA_RUNTIME_ROOT/tmp"
export VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=128
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=${VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS:-1800}
export VLLM_ENGINE_READY_TIMEOUT_S=${VLLM_ENGINE_READY_TIMEOUT_S:-1800}
mkdir -p "$VLLM_CACHE_ROOT" "$TRITON_CACHE_DIR" "$DG_JIT_CACHE_DIR" "$TMPDIR"
dataset="$OUT/data/prompts.jsonl"
capture="$OUT/captures"
analysis=${ANALYSIS_OUT:-$OUT/analysis}
printf 'mode=%s model=%s out=%s python=%s TP=%s\n' "$mode" "$MODEL" "$OUT" "$PYTHON" "$TP"
case "$mode" in
    check) "$PYTHON" "$HERE/preflight.py" --model "$MODEL" --tp "$TP" ;;
    build) "$PYTHON" "$HERE/build_dataset.py" --model "$MODEL" --output "$dataset" ;;
    test) "$PYTHON" -m unittest discover -s "$HERE" -p 'test_*.py' -v ;;
    smoke|capture)
        extra=()
        if [[ "$mode" == smoke ]]; then
            capture="$OUT/smoke"; extra+=(--smoke)
        fi
        QSA_CAPTURE_ENABLE=1 "$PYTHON" "$HERE/collect.py" --model "$MODEL" --dataset "$dataset" \
            --output "$capture" --tp "$TP" --chunk "${PREFILL_CHUNK:-8192}" \
            --memory "${GPU_MEMORY_UTILIZATION:-0.85}" --max-prompts "${MAX_PROMPTS:-12}" \
            --engine-args-json "$ENGINE_ARGS_JSON" "${extra[@]}"
        if [[ "$mode" == smoke ]]; then
            "$PYTHON" "$HERE/analyze.py" --capture "$capture" --output "$OUT/smoke_analysis" --device "${ANALYSIS_DEVICE:-cuda}"
        fi
        ;;
    analyze) "$PYTHON" "$HERE/analyze.py" --capture "$capture" --output "$analysis" --device "${ANALYSIS_DEVICE:-cuda}" ;;
    *) echo "Unknown mode: $mode" >&2; exit 2 ;;
esac
