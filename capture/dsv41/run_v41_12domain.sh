#!/usr/bin/env bash
set -Eeuo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${PROJECT_DIR}/../.." && pwd)"
RUNTIME_ROOT="${V41_RUNTIME_ROOT:-${XDG_CACHE_HOME:-${HOME}/.cache}/linear-indexer/dsv41-runtime}"
VLLM_SRC="${VLLM_SRC:-${RUNTIME_ROOT}/vllm}"
VENV_DIR="${V41_VENV:-${RUNTIME_ROOT}/venv}"
CACHE_ROOT="${V41_CACHE_ROOT:-${RUNTIME_ROOT}/cache}"
MODEL="${MODEL:-/path/to/DeepSeek-V4.1-Flash}"
DATASET="${DATASET:-${REPO_ROOT}/data/dsv41_diverse_capture_eq64k.jsonl}"
RUN_TAG="${RUN_TAG:-$(date +%Y%m%d_%H%M%S)}"
OUT="${OUT:-${REPO_ROOT}/data/dsv41_linear_indexer_capture_${RUN_TAG}}"
MODE="${1:-all}"

case "${MODE}" in
    setup|data|capture|mechanism|all) ;;
    *)
        echo "Unknown stage: ${MODE}" >&2
        echo "Expected one of: setup, data, capture, mechanism, all" >&2
        exit 2
        ;;
esac

export VLLM_SRC
export V41_RUNTIME_ROOT="${RUNTIME_ROOT}"
export VLLM_USE_V1=1
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
export PYTHONUNBUFFERED=1
export UV_CACHE_DIR="${CACHE_ROOT}/uv"
export PIP_CACHE_DIR="${CACHE_ROOT}/pip"
export TORCH_EXTENSIONS_DIR="${CACHE_ROOT}/torch_extensions"
export TORCHINDUCTOR_CACHE_DIR="${CACHE_ROOT}/torchinductor"
export TRITON_CACHE_DIR="${CACHE_ROOT}/triton"
export VLLM_CACHE_ROOT="${CACHE_ROOT}/vllm"
export DG_JIT_CACHE_DIR="${CACHE_ROOT}/deep_gemm"
export HF_HOME="${HF_HOME:-${CACHE_ROOT}/huggingface}"
export TMPDIR="${V41_TMPDIR:-${RUNTIME_ROOT}/tmp}"
mkdir -p "${CACHE_ROOT}" "${TORCH_EXTENSIONS_DIR}" \
    "${TORCHINDUCTOR_CACHE_DIR}" "${TRITON_CACHE_DIR}" \
    "${VLLM_CACHE_ROOT}" "${DG_JIT_CACHE_DIR}" "${HF_HOME}" "${TMPDIR}"

if [[ "${MODE}" == "setup" || "${MODE}" == "all" ]]; then
    VLLM_SRC="${VLLM_SRC}" V41_VENV="${VENV_DIR}" \
        bash "${PROJECT_DIR}/setup_env.sh"
fi

if [[ "${MODE}" == "setup" ]]; then
    exit 0
fi

if [[ ! -x "${VENV_DIR}/bin/python" ]]; then
    echo "Missing ${VENV_DIR}; run: bash ${PROJECT_DIR}/run_v41_12domain.sh setup" >&2
    exit 1
fi
export VIRTUAL_ENV="${VENV_DIR}"
export PATH="${VENV_DIR}/bin:${PATH}"
V41_PYTHON="${VENV_DIR}/bin/python"

if ! "${V41_PYTHON}" -c 'import vllm' >/dev/null 2>&1; then
    echo "vLLM is not importable from ${V41_PYTHON}." >&2
    echo "The setup did not finish; rerun: bash ${PROJECT_DIR}/run_v41_12domain.sh setup" >&2
    "${V41_PYTHON}" -c 'import sys; print("python:", sys.executable); print("site:", *sys.path, sep="\n  ")' >&2
    exit 1
fi
echo "Using Python: ${V41_PYTHON}"

if [[ "${MODEL}" == /* && ! -d "${MODEL}" ]]; then
    echo "Model directory not found: ${MODEL}" >&2
    echo "Set MODEL to the mounted DeepSeek-V4.1-Flash checkpoint." >&2
    exit 1
fi

DOWNLOAD_FLAG=()
if [[ "${ALLOW_DOWNLOAD:-0}" == "1" ]]; then
    DOWNLOAD_FLAG+=(--allow-download)
fi

if [[ "${MODE}" == "data" || "${MODE}" == "all" || "${MODE}" == "capture" ]]; then
    if [[ ! -f "${DATASET}" || "${REBUILD_DATASET:-0}" == "1" ]]; then
        "${V41_PYTHON}" "${PROJECT_DIR}/build_v41_12domain_64k.py" \
            --model "${MODEL}" \
            --output "${DATASET}" \
            "${DOWNLOAD_FLAG[@]}"
    fi
fi

if [[ "${MODE}" == "capture" || "${MODE}" == "all" ]]; then
    mkdir -p "${OUT}"
    COLLECT_EXTRA=()
    if [[ -n "${MAX_PROMPTS:-}" ]]; then
        COLLECT_EXTRA+=(--max-prompts "${MAX_PROMPTS}")
    fi
    if [[ -n "${ENGINE_ARGS_JSON:-}" ]]; then
        COLLECT_EXTRA+=(--engine-args-json "${ENGINE_ARGS_JSON}")
    fi
    "${V41_PYTHON}" "${PROJECT_DIR}/collect_v41_csa.py" \
        --model "${MODEL}" \
        --dataset "${DATASET}" \
        --output-dir "${OUT}" \
        --tensor-parallel-size "${TP:-8}" \
        --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION:-0.92}" \
        --max-num-batched-tokens "${PREFILL_CHUNK:-8192}" \
        --resume \
        "${DOWNLOAD_FLAG[@]}" \
        "${COLLECT_EXTRA[@]}"
fi

if [[ "${MODE}" == "mechanism" || "${MODE}" == "all" ]]; then
    if ! "${V41_PYTHON}" -c 'import matplotlib' >/dev/null 2>&1; then
        echo "matplotlib is required for the mechanism figure." >&2
        echo "Install it with: uv pip install --python ${V41_PYTHON} matplotlib" >&2
        exit 1
    fi
    "${V41_PYTHON}" "${PROJECT_DIR}/analyze_v41_mechanism_signatures.py" \
        --capture-dir "${OUT}" \
        --device "${SIGNATURE_DEVICE:-${ANALYSIS_DEVICE:-cuda}}" \
        --rows "${SIGNATURE_ROWS:-32}" \
        --row-chunk "${SIGNATURE_ROW_CHUNK:-4}" \
        --resume
fi

echo "Done. Results: ${OUT}"
