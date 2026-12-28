#!/usr/bin/env bash
# Run LongBench-v2 for ONE arm (one indexer configuration), one repeat.
#
#   ./run_longbench2.sh <ARM_TAG> <BASE_URL> [REPEAT_INDEX]
#
# ARM_TAG labels the output directory. Set SERVED_MODEL or use /v1/models.
#
# Example:
#   SERVED_MODEL=dsv4-B1024 ./run_longbench2.sh B1024 http://127.0.0.1:8001/v1/chat/completions
#   ./run_longbench2.sh exact http://127.0.0.1:8001/v1/chat/completions   # auto-detect
#
# Reserve generation space when filtering inputs and record the evaluation settings.

set -Eeuo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

ARM_TAG="${1:?usage: run_longbench2.sh <ARM_TAG> <BASE_URL> [REPEAT_INDEX]}"
BASE_URL="${2:?usage: run_longbench2.sh <ARM_TAG> <BASE_URL> [REPEAT_INDEX]}"
REPEAT="${3:-1}"

HARNESS="${HARNESS:-${REPO_ROOT}/third_party/lm-evaluation-harness}"
TOKENIZER="${TOKENIZER:?Set TOKENIZER to the DeepSeek-V4 tokenizer path}"
RESULTS_ROOT="${RESULTS_ROOT:-${REPO_ROOT}/results/downstream/runs/longbench2}"

# ---- Context / generation budget -------------------------------------------
# The model window is 256K. Generation now needs real room (max_gen_toks=512),
# so the example filter must reserve it, otherwise the longest prompts can
# overflow the window mid-decode. MODEL_WINDOW - GEN_BUDGET - slack.
MODEL_WINDOW="${MODEL_WINDOW:-262144}"
GEN_BUDGET="${GEN_BUDGET:-512}"
SLACK="${SLACK:-8}"
LONGBENCH2_MAX_TOKENS="${LONGBENCH2_MAX_TOKENS:-$((MODEL_WINDOW - GEN_BUDGET - SLACK))}"

# Kept identical across arms for reproducibility. NOTE: with
# tokenizer_backend=none this value is inert (lm-eval skips the length check),
# so it must never be relied upon to filter examples -- that is
# LONGBENCH2_MAX_TOKENS' job.
MODEL_MAX_LENGTH="${MODEL_MAX_LENGTH:-262657}"
NUM_CONCURRENT="${NUM_CONCURRENT:-4}"
TIMEOUT="${TIMEOUT:-1800}"

RUN_ID="${ARM_TAG}-r${REPEAT}"
OUT_DIR="${RESULTS_ROOT}/${RUN_ID}"
LOG_FILE="${OUT_DIR}/run.log"

# ---- Response cache (SQLite) -------------------------------------------------
# Must live on a LOCAL filesystem. --use_cache keeps generated responses in a
# sqlitedict DB so an interrupted run can resume; SQLite is lock-heavy and
# latency-sensitive, and the shared CephFS mount here is slow. Deleting this DB
# while lm_eval holds it open surfaces as
# "sqlite3.OperationalError: disk I/O error"; use FRESH_CACHE=1 instead.
#
# Keep SQLite on node-local storage. Override when the system temp directory is
# not local to the worker.
RESP_CACHE_ROOT="${RESP_CACHE_ROOT:-${TMPDIR:-/tmp}/linear-indexer-cache/longbench2}"
# One cache per (arm, repeat). Never shared: it is keyed on request content
# only, so a shared DB would replay one arm's generations for another.
CACHE_DIR="${RESP_CACHE_ROOT}/${RUN_ID}"

mkdir -p "${OUT_DIR}" "${CACHE_DIR}"

if [[ "${FRESH_CACHE:-0}" == "1" ]]; then
  echo ">>> FRESH_CACHE=1: clearing ${CACHE_DIR}"
  rm -f "${CACHE_DIR}"/*.db "${CACHE_DIR}"/*.db-journal \
        "${CACHE_DIR}"/*.db-wal "${CACHE_DIR}"/*.db-shm 2>/dev/null || true
fi

# ---- Preflight --------------------------------------------------------------
[[ -d "${HARNESS}/lm_eval/tasks/longbench2" ]] \
  || { echo "FATAL: longbench2 task dir not found under ${HARNESS}" >&2; exit 1; }
[[ -d "${TOKENIZER}" ]] \
  || { echo "FATAL: tokenizer not found: ${TOKENIZER}" >&2; exit 1; }

if ! grep -q 'max_gen_toks: 512' "${HARNESS}/lm_eval/tasks/longbench2/_longbench_common_yaml"; then
  echo "FATAL: _longbench_common_yaml still has the old generation budget." >&2
  echo "       Expected 'max_gen_toks: 512'." >&2
  exit 1
fi
if ! grep -qE '^\s*until: \[\]' "${HARNESS}/lm_eval/tasks/longbench2/_longbench_common_yaml"; then
  echo "FATAL: 'until: []' missing; lm-eval would fall back to [\"\\n\\n\"] and" >&2
  echo "       truncate chain-of-thought at the first blank line." >&2
  exit 1
fi
if grep -q 'b(\[A-D\])' "${HARNESS}/lm_eval/tasks/longbench2/utils.py"; then
  echo "FATAL: the bare \\b([A-D])\\b fallback is still present in utils.py." >&2
  exit 1
fi

echo ">>> arm=${ARM_TAG} repeat=${REPEAT}"
echo ">>> url=${BASE_URL}"
echo ">>> LONGBENCH2_MAX_TOKENS=${LONGBENCH2_MAX_TOKENS} (window=${MODEL_WINDOW}, gen=${GEN_BUDGET})"
echo ">>> out=${OUT_DIR}"

# ---- Resolve and verify the served model name -------------------------------
# Verify the model name against the endpoint.
MODELS_URL="${BASE_URL%/v1/*}/v1/models"
echo -n ">>> probing ${MODELS_URL} ... "
if ! MODELS_JSON="$(curl -sf -m 20 "${MODELS_URL}" 2>/dev/null)"; then
  echo "UNREACHABLE"
  echo "FATAL: cannot reach the server. Start it first, or fix BASE_URL." >&2
  exit 1
fi
echo "reachable"

AVAILABLE="$(printf '%s' "${MODELS_JSON}" \
  | python3 -c 'import json,sys; print(" ".join(m["id"] for m in json.load(sys.stdin).get("data",[])))' \
  2>/dev/null || true)"
if [[ -z "${AVAILABLE}" ]]; then
  echo "FATAL: could not parse any model id from ${MODELS_URL}" >&2
  echo "       raw response: ${MODELS_JSON:0:300}" >&2
  exit 1
fi
echo ">>> server offers model(s): ${AVAILABLE}"

if [[ -n "${SERVED_MODEL:-}" ]]; then
  MODEL_NAME="${SERVED_MODEL}"
  if ! printf '%s\n' ${AVAILABLE} | grep -qxF "${MODEL_NAME}"; then
    echo "FATAL: SERVED_MODEL='${MODEL_NAME}' is not offered by the server." >&2
    echo "       Available: ${AVAILABLE}" >&2
    exit 1
  fi
else
  # shellcheck disable=SC2086
  set -- ${AVAILABLE}
  if [[ $# -ne 1 ]]; then
    echo "FATAL: the server offers ${#} models (${AVAILABLE}); cannot guess." >&2
    echo "       Re-run with SERVED_MODEL=<one of them>." >&2
    exit 1
  fi
  MODEL_NAME="$1"
  echo ">>> SERVED_MODEL not set; auto-detected '${MODEL_NAME}'"
fi

if [[ "${MODEL_NAME}" != "${ARM_TAG}" ]]; then
  # Match the arm against the configuration in dsv4-* model names.
  if [[ "${MODEL_NAME}" == dsv4-* ]]; then
    CONFIG_ID="${MODEL_NAME#dsv4-}"
    EXPECTED="${ARM_TAG}"
    [[ "${ARM_TAG}" == "exact" ]] && EXPECTED="exact"
    if [[ "${CONFIG_ID}" != "${EXPECTED}" && "${CONFIG_ID}" != "${EXPECTED}-"* ]]; then
      echo "ERROR: Indexer configuration mismatch. Expected '${ARM_TAG}', got '${MODEL_NAME}'." >&2
      exit 1
    fi
    echo ">>> arm verified against served model name: ${MODEL_NAME}"
  else
    echo "WARNING: Cannot verify the indexer configuration from served model '${MODEL_NAME}'. Expected '${ARM_TAG}'."
  fi
fi

# Verify the endpoint with a test request.
echo -n ">>> smoke request as model='${MODEL_NAME}' ... "
SMOKE="$(curl -s -m 120 -o /tmp/lb2_smoke.$$ -w '%{http_code}' \
  -H 'Content-Type: application/json' \
  -d "{\"model\":\"${MODEL_NAME}\",\"messages\":[{\"role\":\"user\",\"content\":\"Reply with the single letter B and nothing else.\"}],\"max_tokens\":8,\"temperature\":0}" \
  "${BASE_URL}" 2>/dev/null || echo 000)"
if [[ "${SMOKE}" != "200" ]]; then
  echo "HTTP ${SMOKE}"
  echo "FATAL: smoke request failed. Response:" >&2
  head -c 400 "/tmp/lb2_smoke.$$" >&2; echo >&2
  rm -f "/tmp/lb2_smoke.$$"
  exit 1
fi
echo "HTTP 200"
rm -f "/tmp/lb2_smoke.$$"

# ---- Request-cache isolation -------------------------------------------------
# Include task files and the input limit in the request cache key.
TASK_DIR="${HARNESS}/lm_eval/tasks/longbench2"
TASK_FINGERPRINT="$(cat "${TASK_DIR}"/_longbench_common_yaml "${TASK_DIR}"/*.py \
                     | sha256sum | cut -c1-12)"
CACHE_FP="$(printf '%s|%s' "${TASK_FINGERPRINT}" "${LONGBENCH2_MAX_TOKENS}" \
              | sha256sum | cut -c1-12)"
# Local disk as well: every run reads these pickles in full at startup.
REQ_CACHE_ROOT="${REQ_CACHE_ROOT:-${RESP_CACHE_ROOT}/_reqcache}"
export LM_HARNESS_CACHE_PATH="${REQ_CACHE_ROOT}/${CACHE_FP}"
mkdir -p "${LM_HARNESS_CACHE_PATH}"
echo ">>> request cache : ${LM_HARNESS_CACHE_PATH}"
echo ">>> response cache: ${CACHE_DIR}"

# ---- Manifest --------------------------------------------------------------
# Record the harness revision and hashes of the scoring files.
GIT_COMMIT="$(timeout 10 git -C "${HARNESS}" rev-parse HEAD 2>/dev/null || echo unknown)"
TASK_DIR="${HARNESS}/lm_eval/tasks/longbench2"
SCORING_SHA="$(cat "${TASK_DIR}/_longbench_common_yaml" "${TASK_DIR}/utils.py" \
                 | sha256sum | cut -c1-16)"

cat > "${OUT_DIR}/manifest.json" <<JSON
{
  "arm_tag": "${ARM_TAG}",
  "served_model_name": "${MODEL_NAME}",
  "repeat": ${REPEAT},
  "base_url": "${BASE_URL}",
  "started_at": "$(date -Is)",
  "harness_path": "${HARNESS}",
  "harness_commit": "${GIT_COMMIT}",
  "scoring_files_sha256_16": "${SCORING_SHA}",
  "tokenizer": "${TOKENIZER}",
  "longbench2_max_tokens": ${LONGBENCH2_MAX_TOKENS},
  "model_window": ${MODEL_WINDOW},
  "gen_budget": ${GEN_BUDGET},
  "model_max_length": ${MODEL_MAX_LENGTH},
  "num_concurrent": ${NUM_CONCURRENT},
  "response_cache_dir": "${CACHE_DIR}",
  "request_cache_dir": "${LM_HARNESS_CACHE_PATH}"
}
JSON
echo ">>> harness=${GIT_COMMIT:0:12} scoring_sha=${SCORING_SHA}"

# ---- Run -------------------------------------------------------------------
# A new input limit requires tokenizing the corpus again before serving requests.
echo ">>> starting lm_eval (first run re-tokenizes the corpus; this can take"
echo "    many minutes with no output before requests begin)"

LM_EVAL_INCLUDE_DEFAULT_TASKS=0 \
LONGBENCH2_TOKENIZER="${TOKENIZER}" \
LONGBENCH2_MAX_TOKENS="${LONGBENCH2_MAX_TOKENS}" \
LONGBENCH2_TRUST_REMOTE_CODE=1 \
python3 -u -m lm_eval \
  --model local-chat-completions \
  --model_args "model=${MODEL_NAME},base_url=${BASE_URL},tokenizer=${TOKENIZER},tokenizer_backend=none,num_concurrent=${NUM_CONCURRENT},max_length=${MODEL_MAX_LENGTH},timeout=${TIMEOUT}" \
  --apply_chat_template \
  --tasks longbench2 \
  --include_path "${HARNESS}/lm_eval/tasks/longbench2" \
  --seed 0 \
  --verbosity INFO \
  --log_samples \
  --use_cache "${CACHE_DIR}" \
  --cache_requests true \
  --output_path "${OUT_DIR}" \
  2>&1 | tee "${LOG_FILE}"

echo ">>> done: ${OUT_DIR}"
python3 - "${OUT_DIR}" <<'PY'
import glob, json, sys
files = sorted(glob.glob(sys.argv[1] + "/**/results_*.json", recursive=True))
if not files:
    print("WARN: no results json produced"); raise SystemExit(0)
r = json.load(open(files[-1]))["results"].get("longbench2", {})
print("    n=%s  acc=%s" % (r.get("sample_len"), r.get("acc,none")))
PY
