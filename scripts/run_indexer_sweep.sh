#!/usr/bin/env bash
# =============================================================================
# Serving-regime latency sweep for the quality--speed Pareto figure.
# Measures two-stage indexer latency per layer at rows=8192 (production
# prefill scale) for B in {512,1024,2048,4096} from 8K to 256K tokens.
# GPU required. CPU-only figure regeneration afterwards:
#   python3 analysis/system/plot_pareto_sweep.py --glob 'results/system/pareto_B*_tok*_n*.json'
#
# Usage:
#   bash scripts/run_indexer_sweep.sh
# =============================================================================
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/..")"
cd "$ROOT_DIR"
VLLM_SRC="${VLLM_SRC:-${ROOT_DIR}/third_party/vllm}"
export PYTHONPATH="${VLLM_SRC}${PYTHONPATH:+:${PYTHONPATH}}"
PY="${PY:-python3}"
OUT="${OUT:-results/system}"
ROWS="${ROWS:-8192}"

# CSA uses 4:1 key compression, e.g. 8192 tokens -> 2048 entries.
for cfg in "8192:2048" "16384:4096" "32768:8192" "65536:16384" "131072:32768" "262144:65536"; do
  tok="${cfg%%:*}"; n="${cfg##*:}"
  for bd in 512 1024 2048 4096; do
    if (( bd > n )); then continue; fi
    echo "=== tok=$tok entries=$n B=$bd rows=$ROWS ==="
    extra=()
    if [ "$bd" -eq 512 ]; then
      extra=(--include-s2skip)  # B == topk: also time the no-Stage-2 shortcut
    fi
    "$PY" benchmarks/dsv4/benchmark_single_layer_indexer.py \
      --prefill-rows "$ROWS" --prefill-entries "$n" \
      --topk 512 --budget "$bd" \
      --iters 20 "${extra[@]}" \
      --output-json "$OUT/pareto_B${bd}_tok${tok}_n${n}.json"
  done
done

echo "latency sweep done -> $OUT/pareto_B*.json"
printf 'now run: python3 analysis/system/plot_pareto_sweep.py --glob %q\n' "$OUT/pareto_B*_tok*_n*.json"
