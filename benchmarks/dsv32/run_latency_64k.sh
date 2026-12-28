#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${ROOT_DIR}/../.." && pwd)"
CAPTURE="${CAPTURE:-${REPO_ROOT}/data/dsv32_diverse_capture/prompt_books_plen065536/layer_030.csa.rank000.pt}"
RESULT_DIR="${RESULT_DIR:-${REPO_ROOT}/results/baselines/runs}"
STAMP="$(date +%Y%m%d_%H%M%S)"
OUTPUT="${OUTPUT:-${RESULT_DIR}/fig6b_e2e_sweep_v32_${STAMP}.json}"

resolve_python() {
  local candidate
  local candidates=()
  if [[ -n "${PYTHON_BIN:-}" ]]; then
    candidates=("${PYTHON_BIN}")
  else
    candidates=(python3.12 python3.11 python3.10 python3)
  fi
  for candidate in "${candidates[@]}"; do
    if command -v "${candidate}" >/dev/null 2>&1 && \
       "${candidate}" -c 'import sys; raise SystemExit(sys.version_info < (3, 10))'; then
      PYTHON_BIN="${candidate}"
      return
    fi
  done
  echo "Python >=3.10 is required; run inside the H20 vLLM environment or set PYTHON_BIN." >&2
  exit 2
}

resolve_python

# These make a failed project kernel explicit instead of silently timing a
# fallback implementation.
export DSV4_TWOSTAGE_STAGE1_KERNEL=triton
export DSV4_TWOSTAGE_STAGE2_KERNEL=triton
export DSV4_TWOSTAGE_STAGE2_DOT=auto
export DSV4_TWOSTAGE_TOPB_KERNEL=production
export DSV4_TWOSTAGE_STAGE1_FOLD_BLOCK_D=32
export DSV4_TWOSTAGE_STAGE1_FOLD_BLOCK_H=8
export DSV4_TWOSTAGE_STAGE1_FOLD_WARPS=4

mkdir -p "${RESULT_DIR}"

ARGS=(
  --capture "${CAPTURE}"
  --row-policy matched
  --rows 32
  --min-valid 16385
  --timing-rows 8192
  --row-multiple 32
  --pad-entries-multiple 128
  --topk 2048
  --misa-block-size 1024
  --hisa-block-size 128
  --warmup "${WARMUP:-10}"
  --iters "${ITERS:-20}"
  --output "${OUTPUT}"
  --vllm-src "${VLLM_SRC:-${REPO_ROOT}/third_party/vllm}"
  --linear-src "${LINEAR_SRC:-${REPO_ROOT}/runtime}"
  --misa-src "${MISA_SRC:-${REPO_ROOT}/third_party/transarch/MISA_preprint/misa_vllm_patch_1stage/misa_vllm_patch}"
  --hisa-src "${HISA_SRC:-${REPO_ROOT}/third_party/tilelang/examples/dsa_hisa}"
)

if [[ "${STRICT:-1}" == "1" ]]; then
  ARGS+=(--strict)
fi

"${PYTHON_BIN}" "${ROOT_DIR}/benchmark_all.py" \
  "${ARGS[@]}" "$@" --preflight

"${PYTHON_BIN}" "${ROOT_DIR}/benchmark_all.py" "${ARGS[@]}" "$@"
