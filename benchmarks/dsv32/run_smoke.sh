#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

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

echo "======================================================================="
echo "DIAGNOSTIC SMOKE RUN: checks imports, JIT, and basic correctness only."
echo "Its M=32 latency and single-capture quality are not Figure 6(b) results."
echo "Use ./run_latency_64k.sh for M=8192 latency and matched aggregate quality."
echo "======================================================================="

export DSV4_TWOSTAGE_STAGE1_KERNEL=triton
export DSV4_TWOSTAGE_STAGE2_KERNEL=triton
export DSV4_TWOSTAGE_TOPB_KERNEL=production

ARGS=(
  --row-policy matched
  --rows 32
  --timing-rows 32
  --row-multiple 32
  --warmup 1
  --iters 2
  --strict
)

"${PYTHON_BIN}" "${ROOT_DIR}/benchmark_all.py" \
  "${ARGS[@]}" "$@" --preflight

"${PYTHON_BIN}" "${ROOT_DIR}/benchmark_all.py" "${ARGS[@]}" "$@"
