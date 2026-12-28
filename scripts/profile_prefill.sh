#!/usr/bin/env bash
# Re-profile exact CSA prefill composition at batch size 1, then plot it.
set -euo pipefail

PATCH_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VLLM_SRC="${VLLM_SRC:-${PATCH_ROOT}/third_party/vllm}"
BASE_PROFILE_SCRIPT="$VLLM_SRC/benchmarks/profile_deepseek_v4.py"
PROFILE_SCRIPT="$PATCH_ROOT/analysis/system/profile_deepseek_v4_real.py"
PLOT_SCRIPT="$PATCH_ROOT/analysis/system/plot_prefill_breakdown_rerun.py"
MODEL="${MODEL:?Set MODEL to the DeepSeek-V4 checkpoint path}"
PROFILE_DATA="${PROFILE_DATA:-$PATCH_ROOT/data/dsv4_diverse_capture.jsonl}"
NONCE_VOCAB="${NONCE_VOCAB:-$PATCH_ROOT/benchmarks/dsv4/nonce_vocab.json}"
VLLM_PYTHON="${VLLM_PYTHON:-python}"
PLOT_PYTHON="${PLOT_PYTHON:-python3}"
RUN_ID="${RUN_ID:-$(date +%Y%m%d_%H%M%S)}"
RUN_DIR="${RUN_DIR:-$PATCH_ROOT/results/system/runs/prefill_breakdown_bs1_$RUN_ID}"

if [[ -e "$RUN_DIR" ]]; then
  echo "Refusing to overwrite existing run directory: $RUN_DIR" >&2
  exit 1
fi

# Use the instrumented exact-CSA vLLM tree, without the Linear Indexer patch.
export PYTHONPATH="$VLLM_SRC"
export TILELANG_CACHE_DIR="${TILELANG_CACHE_DIR:-${TMPDIR:-/tmp}/linear-indexer-tilelang-cache}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
export DSV4_PROFILE_BASE="$BASE_PROFILE_SCRIPT"
export DSV4_PROFILE_DATA="$PROFILE_DATA"
export DSV4_PROFILE_NONCE_VOCAB="$NONCE_VOCAB"
export LINEAR_INDEXER_VLLM_SRC="$VLLM_SRC"
unset DSV4_TWOSTAGE VLLM_DSV4_CAPTURE_CONTROL VLLM_DSV4_PROFILE || true

"$VLLM_PYTHON" - <<'PY'
import os
import sys
from pathlib import Path
import torch
import triton
import vllm

print("python", sys.executable, sys.version.replace("\n", " "))
print("torch", torch.__version__)
print("vllm", vllm.__version__)
print("triton", triton.__version__)
print("gpus", torch.cuda.device_count())
print([torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])
assert sys.version_info >= (3, 9), "profile script requires Python >= 3.9"
source_root = Path(os.environ["LINEAR_INDEXER_VLLM_SRC"]).resolve()
loaded_vllm = Path(vllm.__file__).resolve()
assert source_root in loaded_vllm.parents, (
    f"loaded vLLM from {loaded_vllm}, expected source under {source_root}"
)
assert torch.cuda.device_count() == 8, "expected exactly eight visible GPUs"
PY

mkdir -p "$RUN_DIR/code"

# Record the vLLM revision and local changes for this profile.
cp "$PROFILE_SCRIPT" "$PATCH_ROOT/benchmarks/dsv4/prompt_bank.py" "$RUN_DIR/code/"
cp "$BASE_PROFILE_SCRIPT" "$RUN_DIR/code/"
cp "$VLLM_SRC/vllm/models/deepseek_v4/profiling.py" "$RUN_DIR/code/"
cp "$PLOT_SCRIPT" "$RUN_DIR/code/"
git -C "$VLLM_SRC" rev-parse HEAD > "$RUN_DIR/vllm_head.txt"
git -C "$VLLM_SRC" status --short > "$RUN_DIR/vllm_status.txt"
git -C "$VLLM_SRC" diff --binary > "$RUN_DIR/vllm_tracked_changes.patch"
sha256sum "$PROFILE_SCRIPT" \
  "$BASE_PROFILE_SCRIPT" \
  "$VLLM_SRC/vllm/models/deepseek_v4/profiling.py" \
  "$PLOT_SCRIPT" > "$RUN_DIR/code_sha256.txt"
"$VLLM_PYTHON" "$VLLM_SRC/collect_env.py" > "$RUN_DIR/environment.txt"

run_profile() {
  local tag="$1"
  local lengths="$2"
  "$VLLM_PYTHON" "$PROFILE_SCRIPT" \
    --model "$MODEL" \
    --input-lens "$lengths" \
    --batch-sizes 1 \
    --output-len 16 \
    --profile-decode-tokens 16 \
    --num-warmup 1 \
    --num-iters 1 \
    --tensor-parallel-size 8 \
    --gpu-memory-utilization 0.9 \
    --max-model-len 262657 \
    --max-num-batched-tokens 8192 \
    --kv-cache-dtype fp8_ds_mla \
    --engine-args-json '{"enable_chunked_prefill": true}' \
    --output-dir "$RUN_DIR/$tag" \
    2>&1 | tee "$RUN_DIR/$tag.log"
}

# Separate the long points to keep individual trace sets manageable. The
# latency pass warms every length before torch profiling begins.
run_profile "16k_32k" "16384,32768"
run_profile "64k" "65536"
run_profile "128k_256k" "131072,262144"

"$PLOT_PYTHON" "$PLOT_SCRIPT" \
  --source "$RUN_DIR/16k_32k" \
  --source "$RUN_DIR/64k" \
  --source "$RUN_DIR/128k_256k" \
  --batch-size 1 \
  --output-dir "$RUN_DIR" \
  --stem fig_prefill_breakdown

echo "Completed profile run: $RUN_DIR"
