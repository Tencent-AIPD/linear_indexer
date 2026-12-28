#!/bin/bash
# Sequential end-to-end prefill benchmark: only one vLLM service runs at
# a time. Starts exact CSA -> measures -> stops -> starts Linear Indexer ->
# measures -> compares and prints the speedup table.
#
# Usage:
#   MODEL=/path/to/checkpoint bash scripts/run_ttft.sh
#
# Sweep uniform budgets against the same baseline, e.g. BUDGETS="1024 512".
# Skipping baseline: SKIP_BASELINE=1 reuses an existing raw baseline file
# (RAW_BASE must point at it); useful because the baseline arm is the slow
# one at long lengths. The reused file must cover every length in LENGTHS
# and match the current single-request protocol:
#   SKIP_BASELINE=1 \
#   RAW_BASE=results/system/runs/e2e_raw_baseline_TIMESTAMP.json \
#   BUDGETS="512" \
#     bash scripts/run_ttft.sh
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${PY:-python3}"
DATA="${DATA:-${ROOT_DIR}/data/dsv4_diverse_capture.jsonl}"
LENGTHS="${LENGTHS:-16384 32768 65536 131072 262144}"
TRIALS="${TRIALS:-3}"
MAX_LEN="${MAX_LEN:-262657}"   # 256K prompt plus a small serving margin
PORT="${PORT:-8000}"
TS="$(date +%Y%m%d_%H%M%S)"
RESULT_DIR="${RESULT_DIR:-$ROOT_DIR/results/system/runs}"
mkdir -p "$RESULT_DIR"
SKIP_BASELINE="${SKIP_BASELINE:-0}"
if [[ "$SKIP_BASELINE" == "1" ]]; then
  RAW_BASE="${RAW_BASE:?SKIP_BASELINE=1 requires RAW_BASE=<existing raw baseline json>}"
else
  RAW_BASE="${RAW_BASE:-$RESULT_DIR/e2e_raw_baseline_${TS}.json}"
fi
# Never carry a custom layer map into a uniform benchmark.
unset DSV4_TWOSTAGE_BUDGET_JSON DSV4_TWOSTAGE_DEFAULT_B
if [[ -n "${VARIANTS:-}" ]]; then
  echo 'Use BUDGETS="2048 1024 512" instead of VARIANTS' >&2
  exit 2
fi
BUDGETS="${BUDGETS:-2048 1024 512}"
read -r -a budgets <<< "$BUDGETS"
(( ${#budgets[@]} )) || { echo "Empty budget list" >&2; exit 2; }
seen=" "
for b in "${budgets[@]}"; do
  if [[ ! "$b" =~ ^(512|1024|2048)$ || "$seen" == *" $b "* ]]; then
    echo "Unsupported or duplicate budget: $b" >&2
    exit 2
  fi
  seen+="$b "
done

# Each TTFT request uses a fresh nonce prefix to prevent cache reuse.
PREFIX_CACHING="${PREFIX_CACHING:-off}"
SERVICE_PID=""
command -v setsid >/dev/null || {
  echo "FATAL: run_ttft.sh requires the Linux 'setsid' utility." >&2
  exit 1
}

stop_service() {
  [[ -n "$SERVICE_PID" ]] || return 0
  echo "=== stopping service process group $SERVICE_PID ==="
  kill -- "-$SERVICE_PID" 2>/dev/null || true
  wait "$SERVICE_PID" 2>/dev/null || true
  SERVICE_PID=""
  for _ in $(seq 1 90); do
    curl -sf "http://127.0.0.1:${PORT}/v1/models" > /dev/null 2>&1 || return 0
    sleep 5
  done
  echo "ERROR: service port ${PORT} did not close" >&2
  return 1
}

trap 'stop_service' EXIT

cat <<SUMMARY
=====================================================================
 e2e latency benchmark
 lengths         : $LENGTHS
 trials          : $TRIALS   concurrency: 1
 max_model_len   : $MAX_LEN  port: $PORT
 prefix caching  : $PREFIX_CACHING  (fresh nonce per request)
 budgets         : $BUDGETS
=====================================================================
SUMMARY

measure_one() {  # $1=label(baseline|<variant>) $2=output.json [$3=budget]
  local label="$1" out="$2" budget="${3:-}"
  echo "=== starting ${label} service on :${PORT} (MAX_LEN=${MAX_LEN}) ==="
  if [[ "$label" == "baseline" ]]; then
    setsid env PORT="$PORT" MAX_LEN="$MAX_LEN" PREFIX_CACHING="$PREFIX_CACHING" \
      bash "$ROOT_DIR/scripts/serve_exact.sh" > /dev/null 2>&1 &
  else
    setsid env PORT="$PORT" MAX_LEN="$MAX_LEN" PREFIX_CACHING="$PREFIX_CACHING" \
      DSV4_TWOSTAGE_DEFAULT_B="$budget" \
      bash "$ROOT_DIR/scripts/serve_linear.sh" > /dev/null 2>&1 &
  fi
  SERVICE_PID=$!
  echo "waiting for service (model load + JIT can take tens of minutes) ..."
  until curl -sf "http://127.0.0.1:${PORT}/v1/models" > /dev/null 2>&1; do
    if ! kill -0 "$SERVICE_PID" 2>/dev/null; then
      echo "ERROR: ${label} service process died; check logs/serve_*" >&2
      exit 1
    fi
    sleep 15
  done

  # Resolve the served model name from the active endpoint.
  local served
  served="$(curl -sf -m 20 "http://127.0.0.1:${PORT}/v1/models" \
    | "$PY" -c 'import json,sys; ms=json.load(sys.stdin).get("data",[]); print(ms[0]["id"] if len(ms)==1 else "")' \
    2>/dev/null || true)"
  if [[ -z "$served" ]]; then
    echo "ERROR: could not resolve a unique served model name on :${PORT}" >&2
    exit 1
  fi
  echo "=== ${label}: server reports served-model-name '${served}' ==="

  bash "$ROOT_DIR/scripts/warmup_service.sh" "$PORT" "$served"

  # DATA and LENGTHS intentionally support whitespace-separated lists.
  # shellcheck disable=SC2086
  "$PY" "$ROOT_DIR/benchmarks/dsv4/benchmark_e2e_server.py" --mode measure \
    --name "$label" \
    --url "http://127.0.0.1:${PORT}/v1" \
    --model "$served" \
    --data $DATA \
    --lengths $LENGTHS \
    --trials "$TRIALS" \
    --max-model-len "$MAX_LEN" \
    --output "$out"
  stop_service
}

if [[ "$SKIP_BASELINE" == "1" ]]; then
  [[ -f "$RAW_BASE" ]] || { echo "ERROR: reused baseline not found: $RAW_BASE" >&2; exit 1; }
  echo "=== skipping baseline; reusing $RAW_BASE ==="
else
  measure_one baseline "$RAW_BASE"
fi

merged_files=()
for vbudget in "${budgets[@]}"; do
  vname="linear-B$vbudget"
  raw_v="$RESULT_DIR/e2e_raw_${vname}_${TS}.json"
  merged_v="$RESULT_DIR/e2e_compare_baseline_vs_${vname}_${TS}.json"
  echo "=== variant: name=$vname budget=$vbudget ==="
  measure_one "$vname" "$raw_v" "$vbudget"
  echo "=== comparing baseline vs $vname ==="
  "$PY" "$ROOT_DIR/benchmarks/dsv4/benchmark_e2e_server.py" --mode compare \
    "$RAW_BASE" "$raw_v" --output "$merged_v"
  merged_files+=("$merged_v")
done

trap - EXIT
echo "done. raw baseline: $RAW_BASE  merged: ${merged_files[*]}"
