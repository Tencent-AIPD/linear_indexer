#!/usr/bin/env bash
# Shared launcher for exact CSA and the prefill-only Linear Indexer.
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
VLLM_SRC="${VLLM_SRC:-$ROOT_DIR/third_party/vllm}"
export MODEL="${MODEL:?Set MODEL to the DeepSeek-V4-Flash-0731 checkpoint path}"
export TP="${TP:-8}" MAX_LEN="${MAX_LEN:-65537}" PREFIX_CACHING="${PREFIX_CACHING:-off}"
export TILELANG_CACHE_DIR="${TILELANG_CACHE_DIR:-${TMPDIR:-/tmp}/linear-indexer-tilelang-cache}"
export PYTHONPATH="$VLLM_SRC${PYTHONPATH:+:$PYTHONPATH}"
unset VLLM_DSV4_CAPTURE_CONTROL VLLM_DSV4_PROFILE
case "$1" in
  exact)
    export PORT="${PORT:-8001}" DSV4_TWOSTAGE=0
    unset DSV4_TWOSTAGE_BUDGET_JSON DSV4_TWOSTAGE_DEFAULT_B
    ;;
  linear)
    export PORT="${PORT:-8000}" DSV4_TWOSTAGE=1
    export PYTHONPATH="$ROOT_DIR/runtime:$PYTHONPATH"
    if [[ -n "${DSV4_TWOSTAGE_BUDGET_JSON:-}" && "$DSV4_TWOSTAGE_BUDGET_JSON" != /* ]]; then
      export DSV4_TWOSTAGE_BUDGET_JSON="$ROOT_DIR/$DSV4_TWOSTAGE_BUDGET_JSON"
    fi
    ;;
  *) echo 'Expected exact or linear' >&2; exit 2 ;;
esac

case "$PREFIX_CACHING" in
  on) EXTRA_ARGS=(--enable-prefix-caching) ;;
  off) EXTRA_ARGS=(--no-enable-prefix-caching) ;;
  *) echo 'PREFIX_CACHING must be on or off' >&2; exit 2 ;;
esac
if [[ -n "${VLLM_EXTRA_ARGS:-}" ]]; then
  [[ "$VLLM_EXTRA_ARGS" != *prefix-caching* ]] || { echo 'Use PREFIX_CACHING instead' >&2; exit 2; }
  read -r -a extra <<< "$VLLM_EXTRA_ARGS"
  EXTRA_ARGS+=("${extra[@]}")
fi

export LOG_DIR="${LOG_DIR:-$ROOT_DIR/logs}"
mkdir -p "$LOG_DIR"
revision="$(timeout 10 git -C "$VLLM_SRC" rev-parse HEAD 2>/dev/null || echo unknown)"
launch="$(python3 - "$revision" "${EXTRA_ARGS[@]}" <<'PY'
import hashlib
import json
import os
import sys
from datetime import datetime
from pathlib import Path

env = os.environ
now = datetime.now().astimezone()
arm, stem, effective = "exact", "baseline", "exact"
settings = {}
if env["DSV4_TWOSTAGE"] == "1":
    from linear_budget import Budget
    budget = Budget()
    effective = budget.default
    arm = f"B{effective}"
    settings = {"default_B": effective, "per_layer": budget.per_layer}
    if path := env.get("DSV4_TWOSTAGE_BUDGET_JSON"):
        digest = hashlib.sha256(Path(path).read_bytes()).hexdigest()
        settings.update(budget_json=path, budget_json_sha256=digest)
        if any(b != effective for b in budget.per_layer.values()):
            arm, effective = f"mixed-{digest[:10]}", None
    stem = f"linear_{arm}"

name = env.get("SERVED_MODEL_NAME") or f"dsv4-{arm}"
log = Path(env["LOG_DIR"]) / f"serve_{stem}_port{env['PORT']}_{now:%Y%m%d_%H%M%S}.log"
manifest = {
    "arm_id": arm, "served_model_name": name, "effective_B": effective,
    "mode": "exact-csa" if arm == "exact" else "linear-indexer-prefill",
    "port": int(env["PORT"]), "model_path": env["MODEL"],
    "tensor_parallel": int(env["TP"]), "max_model_len": int(env["MAX_LEN"]),
    "prefix_caching": env["PREFIX_CACHING"], "extra_args": " ".join(sys.argv[2:]),
    "log_file": str(log), "started_at": now.isoformat(), "vllm_commit": sys.argv[1],
    "dsv4_env": {k: v for k, v in env.items() if k.startswith("DSV4_TWOSTAGE")},
    **settings,
}
log.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
print(name)
print(log)
PY
)"
SERVED_NAME="${launch%%$'\n'*}"
LOG_FILE="${launch#*$'\n'}"
echo "Starting $SERVED_NAME on port $PORT (TP=$TP, prefix caching=$PREFIX_CACHING)"
echo "Service manifest: ${LOG_FILE%.log}.manifest.json"
python -m vllm.entrypoints.openai.api_server \
  --model "$MODEL" --served-model-name "$SERVED_NAME" \
  --tensor-parallel-size "$TP" --kv-cache-dtype fp8_ds_mla \
  --max-model-len "$MAX_LEN" --port "$PORT" \
  --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION:-0.9}" \
  "${EXTRA_ARGS[@]}" 2>&1 | tee -a "$LOG_FILE"
