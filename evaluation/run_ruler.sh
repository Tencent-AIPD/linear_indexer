#!/usr/bin/env bash
# Run RULER for ONE arm (one indexer configuration), one repeat.
#
#   ./run_ruler.sh <ARM_TAG> <BASE_URL> [REPEAT_INDEX]
#
# ARM_TAG labels the output directory. Resolve the model name via /v1/models.
#
# Example:
#   ./run_ruler.sh B1024 http://127.0.0.1:8001/v1/chat/completions
#   SERVED_MODEL=dsv4-exact ./run_ruler.sh exact http://127.0.0.1:8001/v1/chat/completions 2
#
# Verify the prompt format, scoring rule and endpoint before evaluation.

set -Eeuo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

ARM_TAG="${1:?usage: run_ruler.sh <ARM_TAG> <BASE_URL> [REPEAT_INDEX]}"
BASE_URL="${2:?usage: run_ruler.sh <ARM_TAG> <BASE_URL> [REPEAT_INDEX]}"
REPEAT="${3:-1}"

HARNESS="${HARNESS:-${REPO_ROOT}/third_party/lm-evaluation-harness}"
TOKENIZER="${TOKENIZER:?Set TOKENIZER to the DeepSeek-V4 tokenizer path}"
RESULTS_ROOT="${RESULTS_ROOT:-${REPO_ROOT}/results/downstream/runs/ruler}"
PYBIN="${PYBIN:-python3}"

# Paper reports 32K/64K/128K/256K only.
SEQ_LENGTHS="${SEQ_LENGTHS:-32768, 65536, 131072, 262144}"
RULER_NUM_SAMPLES="${RULER_NUM_SAMPLES:-50}"
MODEL_MAX_LENGTH="${MODEL_MAX_LENGTH:-262657}"
NUM_CONCURRENT="${NUM_CONCURRENT:-4}"
TIMEOUT="${TIMEOUT:-1800}"

# The base sweep runs the standard RULER group. aggregate_downstream.py drops
# its 30-token VT field and replaces it with the matched 128-token VT run from
# run_ruler_vt_control.sh.
RULER_TASKS="${RULER_TASKS:-ruler}"

# Optional generation_kwargs override, passed to lm_eval --gen_kwargs. Empty by
# default so the base run uses each task YAML unchanged. It is merged into
# (not substituted for) the YAML values, so
# `max_gen_toks=128` leaves do_sample/temperature/until alone.
#
# This must feed the cache fingerprint below: lm-eval bakes generation_kwargs
# into the cached request objects, so a cache built at one cap would otherwise
# be replayed verbatim at another and silently ignore the override.
RULER_GEN_KWARGS="${RULER_GEN_KWARGS:-}"

RUN_ID="${ARM_TAG}-r${REPEAT}"
OUT_DIR="${RESULTS_ROOT}/${RUN_ID}"
LOG_FILE="${OUT_DIR}/run.log"
TASK_DIR="${HARNESS}/lm_eval/tasks/ruler"

# ---- Response cache (SQLite) -------------------------------------------------
# --use_cache stores generated responses in a sqlitedict DB so an interrupted
# run can resume. It must live on a LOCAL filesystem, not the shared CephFS
# mount: SQLite is latency-sensitive and lock-heavy, and the shared mount here
# is slow. The DB is small (well under a few MB) so local space is a non-issue.
#
RESP_CACHE_ROOT="${RESP_CACHE_ROOT:-${TMPDIR:-/tmp}/linear-indexer-cache/ruler}"
# One cache per (arm, repeat). Never shared: the cache is keyed on request
# content only, so a shared DB would replay one arm's generations for another.
CACHE_DIR="${RESP_CACHE_ROOT}/${RUN_ID}"

mkdir -p "${OUT_DIR}" "${CACHE_DIR}"

# Deleting this DB while lm_eval holds it open raises
# "sqlite3.OperationalError: disk I/O error" -- which is what killed the first
# attempt at this run. Wipe it before starting instead.
if [[ "${FRESH_CACHE:-0}" == "1" ]]; then
  echo ">>> FRESH_CACHE=1: clearing ${CACHE_DIR}"
  rm -f "${CACHE_DIR}"/*.db "${CACHE_DIR}"/*.db-journal \
        "${CACHE_DIR}"/*.db-wal "${CACHE_DIR}"/*.db-shm 2>/dev/null || true
fi

# Check the task configuration.
[[ -d "${TASK_DIR}" ]] || { echo "FATAL: ruler task dir not found: ${TASK_DIR}" >&2; exit 1; }
[[ -d "${TOKENIZER}" ]] || { echo "FATAL: tokenizer not found: ${TOKENIZER}" >&2; exit 1; }

if grep -qE '^\s*gen_prefix:' "${TASK_DIR}/niah_single_1.yaml"; then
  echo "FATAL: niah_single_1.yaml still declares gen_prefix, so a trailing" >&2
  echo "       assistant message will be sent and the server will close the" >&2
  echo "       turn -- reproducing the '.'-only degeneration." >&2
  exit 1
fi
if ! grep -qF 'doc_to_text: "{{input}} {{gen_prefix}}"' "${TASK_DIR}/niah_single_1.yaml"; then
  echo "FATAL: the answer prefix is not folded into doc_to_text." >&2
  exit 1
fi
if ! grep -q 'RULER_UPSTREAM_PART_METRIC' "${TASK_DIR}/common_utils.py"; then
  echo "FATAL: string_match_part fix is missing from common_utils.py." >&2
  exit 1
fi
if [[ "${RULER_UPSTREAM_PART_METRIC:-1}" != "1" ]]; then
  echo "WARNING: RULER_UPSTREAM_PART_METRIC=${RULER_UPSTREAM_PART_METRIC};" >&2
  echo "         qa_* will use the legacy (non-RULER) metric." >&2
fi

echo ">>> arm=${ARM_TAG} repeat=${REPEAT}"
echo ">>> url=${BASE_URL}"
echo ">>> lengths=[${SEQ_LENGTHS}] samples/task=${RULER_NUM_SAMPLES}"
echo ">>> out=${OUT_DIR}"

# ---- Resolve and verify the served model name -------------------------------
MODELS_URL="${BASE_URL%/v1/*}/v1/models"
echo -n ">>> probing ${MODELS_URL} ... "
if ! MODELS_JSON="$(curl -sf -m 20 "${MODELS_URL}" 2>/dev/null)"; then
  echo "UNREACHABLE"
  echo "FATAL: cannot reach the server. Start it first, or fix BASE_URL." >&2
  exit 1
fi
echo "reachable"

AVAILABLE="$(printf '%s' "${MODELS_JSON}" \
  | "${PYBIN}" -c 'import json,sys; print(" ".join(m["id"] for m in json.load(sys.stdin).get("data",[])))' \
  2>/dev/null || true)"
[[ -n "${AVAILABLE}" ]] || {
  echo "FATAL: could not parse any model id from ${MODELS_URL}" >&2
  echo "       raw: ${MODELS_JSON:0:300}" >&2; exit 1; }
echo ">>> server offers model(s): ${AVAILABLE}"

if [[ -n "${SERVED_MODEL:-}" ]]; then
  MODEL_NAME="${SERVED_MODEL}"
  printf '%s\n' ${AVAILABLE} | grep -qxF "${MODEL_NAME}" || {
    echo "FATAL: SERVED_MODEL='${MODEL_NAME}' not offered. Available: ${AVAILABLE}" >&2
    exit 1; }
else
  # shellcheck disable=SC2086
  set -- ${AVAILABLE}
  [[ $# -eq 1 ]] || {
    echo "FATAL: server offers $# models (${AVAILABLE}); pass SERVED_MODEL." >&2
    exit 1; }
  MODEL_NAME="$1"
  echo ">>> SERVED_MODEL not set; auto-detected '${MODEL_NAME}'"
fi

# Match the arm against the configuration in dsv4-* model names.
if [[ "${MODEL_NAME}" != "${ARM_TAG}" ]]; then
  if [[ "${MODEL_NAME}" == dsv4-* ]]; then
    CONFIG_ID="${MODEL_NAME#dsv4-}"
    if [[ "${CONFIG_ID}" != "${ARM_TAG}" && "${CONFIG_ID}" != "${ARM_TAG}-"* ]]; then
      echo "ERROR: Indexer configuration mismatch. Expected '${ARM_TAG}', got '${MODEL_NAME}'." >&2
      exit 1
    fi
    echo ">>> arm verified against served model name: ${MODEL_NAME}"
  else
    echo "WARNING: Cannot verify the indexer configuration from served model '${MODEL_NAME}'. Expected '${ARM_TAG}'."
  fi
fi

echo -n ">>> smoke request as model='${MODEL_NAME}' ... "
SMOKE_BODY="/tmp/ruler_smoke.$$"
SMOKE="$(curl -s -m 120 -o "${SMOKE_BODY}" -w '%{http_code}' \
  -H 'Content-Type: application/json' \
  -d "{\"model\":\"${MODEL_NAME}\",\"messages\":[{\"role\":\"user\",\"content\":\"The special magic number for smoke-test mentioned in the provided text is\"}],\"max_tokens\":16,\"temperature\":0}" \
  "${BASE_URL}" 2>/dev/null || echo 000)"
if [[ "${SMOKE}" != "200" ]]; then
  echo "HTTP ${SMOKE}"
  echo "FATAL: smoke request failed. Response:" >&2
  head -c 400 "${SMOKE_BODY}" >&2; echo >&2
  rm -f "${SMOKE_BODY}"; exit 1
fi
# A short reply may indicate that the template closed the assistant turn.
SMOKE_TEXT="$("${PYBIN}" -c '
import json,sys
try:
    d=json.load(open(sys.argv[1]))
    print(d["choices"][0]["message"]["content"].strip()[:60])
except Exception:
    print("")' "${SMOKE_BODY}" 2>/dev/null || true)"
rm -f "${SMOKE_BODY}"
echo "HTTP 200, reply=${SMOKE_TEXT:-<empty>}"
if [[ "${#SMOKE_TEXT}" -le 2 ]]; then
  echo "FATAL: smoke reply too short. Check the chat template and answer prefix." >&2
  exit 1
fi

# ---- Request-cache isolation -------------------------------------------------
# Include task definitions, sample counts, lengths and generation settings
# in the cache key so only matching configurations reuse requests.
TASK_FINGERPRINT="$(cat "${TASK_DIR}"/*.yaml "${TASK_DIR}"/*.py \
                     | sha256sum | cut -c1-12)"
# RULER_GEN_KWARGS participates because lm-eval stores generation_kwargs inside
# the pickled request objects; a cache built at one cap would otherwise be
# replayed verbatim at another and silently ignore the override. RULER_TASKS
# does not participate: the cache is already keyed per task file
# (requests-<task>-...pickle), so a subset run just populates fewer entries.
#
# The gen_kwargs component is appended only when set, so that the default
# configuration keeps the exact fingerprint the headline runs were made with
# (705a1b525d7f -> cache 562034a829a5) and stays reproducible.
CACHE_INPUT="$(printf '%s|%s|%s' "${TASK_FINGERPRINT}" "${RULER_NUM_SAMPLES}" \
                 "${SEQ_LENGTHS}")"
if [[ -n "${RULER_GEN_KWARGS}" ]]; then
  CACHE_INPUT="${CACHE_INPUT}|genkw:${RULER_GEN_KWARGS}"
fi
CACHE_FP="$(printf '%s' "${CACHE_INPUT}" | sha256sum | cut -c1-12)"
# Also kept on local disk: these are ~2.3 GB of pickles that every run reads in
# full at startup, which is slow on the shared mount. Unlike the SQLite DB they
# are plain dill files, so there is no locking concern -- only throughput.
REQ_CACHE_ROOT="${REQ_CACHE_ROOT:-${RESP_CACHE_ROOT}/_reqcache}"
export LM_HARNESS_CACHE_PATH="${REQ_CACHE_ROOT}/${CACHE_FP}"
mkdir -p "${LM_HARNESS_CACHE_PATH}"
echo ">>> request cache : ${LM_HARNESS_CACHE_PATH}"
echo "    (fingerprint over task files + num_samples + lengths)"
echo ">>> response cache: ${CACHE_DIR}"

# If this configuration already has a cache, verify it really matches before
# trusting it. A fingerprint collision is implausible, but a partially written
# cache from an interrupted run is not. Validate a task that this invocation
# actually evaluates, so a subset run checks its own entries.
if [[ "${RULER_TASKS}" == "ruler" ]]; then
  PROBE_TASK="niah_single_1"
else
  # First task of a comma-separated subset.
  PROBE_TASK="${RULER_TASKS%%,*}"
fi
if compgen -G "${LM_HARNESS_CACHE_PATH}/requests-${PROBE_TASK}-*.pickle" >/dev/null 2>&1; then
  echo -n ">>> validating existing request cache (${PROBE_TASK}) ... "
  if ! "${PYBIN}" - "${LM_HARNESS_CACHE_PATH}" "${RULER_NUM_SAMPLES}" \
       "${PROBE_TASK}" "${RULER_GEN_KWARGS}" <<'PY'
import collections, glob, json, pickle, sys

cache_dir, want_n, probe_task = sys.argv[1], int(sys.argv[2]), sys.argv[3]
want_genkw = sys.argv[4] if len(sys.argv) > 4 else ""
path = glob.glob("%s/requests-%s-*.pickle" % (cache_dir, probe_task))[0]
objs = pickle.load(open(path, "rb"))
flat = [i for sub in objs for i in (sub if isinstance(sub, list) else [sub])]

# 1. The prompt must be a single user turn. A trailing assistant message means
#    the cache predates the gen_prefix fix.
arg0 = flat[0].args[0]
try:
    msgs = json.loads(arg0) if isinstance(arg0, str) else arg0
except Exception:
    msgs = None
if isinstance(msgs, list) and msgs and isinstance(msgs[0], dict):
    roles = [m.get("role") for m in msgs]
    if roles[-1] != "user" or len(msgs) != 1:
        sys.exit("stale prompt format: roles=%s" % roles)
elif "role\": \"assistant\"" in str(arg0):
    sys.exit("stale prompt format: trailing assistant message present")

# 2. Sample count per length must match RULER_NUM_SAMPLES.
per_len = collections.Counter(i.doc.get("max_length") for i in flat)
bad = {L: c for L, c in per_len.items() if c != want_n}
if bad:
    sys.exit("sample-count mismatch (want %d/length): %s" % (want_n, dict(per_len)))

# 3. The generation kwargs baked into the cached requests must match the
#    override this run asks for. lm-eval applies --gen_kwargs before building
#    requests but AFTER a cache hit returns them, so a stale cache would
#    silently evaluate at the old cap.
cached_kw = flat[0].args[1] if len(flat[0].args) > 1 else {}
if isinstance(cached_kw, dict) and want_genkw:
    for item in want_genkw.split(","):
        if "=" not in item:
            continue
        k, v = item.split("=", 1)
        k, v = k.strip(), v.strip()
        got = cached_kw.get(k)
        if str(got) != v:
            sys.exit("gen_kwargs mismatch: cache has %s=%r, run wants %s=%s"
                     % (k, got, k, v))
print("ok: %d lengths x %d samples, single user turn%s"
      % (len(per_len), want_n,
         ", gen_kwargs match" if want_genkw else ""), end="")
PY
  then
    echo
    echo "FATAL: the cached requests do not match this configuration." >&2
    echo "       Remove ${LM_HARNESS_CACHE_PATH} and re-run." >&2
    exit 1
  fi
  echo
fi

# ---- Manifest ---------------------------------------------------------------
GIT_COMMIT="$(timeout 10 git -C "${HARNESS}" rev-parse HEAD 2>/dev/null || echo unknown)"
SCORING_SHA="$(cat "${TASK_DIR}/niah_single_1.yaml" "${TASK_DIR}/common_utils.py" \
                 | sha256sum | cut -c1-16)"
cat > "${OUT_DIR}/manifest.json" <<JSON
{
  "arm_tag": "${ARM_TAG}",
  "served_model_name": "${MODEL_NAME}",
  "repeat": ${REPEAT},
  "base_url": "${BASE_URL}",
  "started_at": "$(date -Is)",
  "harness_commit": "${GIT_COMMIT}",
  "scoring_files_sha256_16": "${SCORING_SHA}",
  "seq_lengths": "${SEQ_LENGTHS}",
  "num_samples_per_task": ${RULER_NUM_SAMPLES},
  "task_fingerprint": "${TASK_FINGERPRINT}",
  "request_cache": "${LM_HARNESS_CACHE_PATH}",
  "upstream_part_metric": "${RULER_UPSTREAM_PART_METRIC:-1}",
  "tokenizer": "${TOKENIZER}",
  "model_max_length": ${MODEL_MAX_LENGTH},
  "num_concurrent": ${NUM_CONCURRENT},
  "response_cache_dir": "${CACHE_DIR}"
}
JSON
echo ">>> harness=${GIT_COMMIT:0:12} scoring_sha=${SCORING_SHA}"

# ---- Run --------------------------------------------------------------------
# The first run regenerates the synthetic corpus for every (task, length) and
# tokenizes it, which is silent and slow; later arms hit the datasets cache.
echo ">>> starting lm_eval (first run builds the synthetic corpus; expect a"
echo "    long quiet period before any request is sent)"

GEN_KWARGS_ARGS=()
if [[ -n "${RULER_GEN_KWARGS}" ]]; then
  GEN_KWARGS_ARGS=(--gen_kwargs "${RULER_GEN_KWARGS}")
fi

LM_EVAL_INCLUDE_DEFAULT_TASKS=0 \
RULER_NUM_SAMPLES="${RULER_NUM_SAMPLES}" \
RULER_UPSTREAM_PART_METRIC="${RULER_UPSTREAM_PART_METRIC:-1}" \
"${PYBIN}" -u -m lm_eval \
  --model local-chat-completions \
  --model_args "model=${MODEL_NAME},base_url=${BASE_URL},tokenizer=${TOKENIZER},tokenizer_backend=none,num_concurrent=${NUM_CONCURRENT},max_length=${MODEL_MAX_LENGTH},timeout=${TIMEOUT}" \
  --apply_chat_template \
  --tasks "${RULER_TASKS}" \
  --include_path "${TASK_DIR}" \
  --metadata="{\"max_seq_lengths\":[${SEQ_LENGTHS}]}" \
  --seed 0 \
  "${GEN_KWARGS_ARGS[@]}" \
  --verbosity INFO \
  --log_samples \
  --use_cache "${CACHE_DIR}" \
  --cache_requests true \
  --output_path "${OUT_DIR}" \
  2>&1 | tee "${LOG_FILE}"

echo ">>> done: ${OUT_DIR}"
"${PYBIN}" - "${OUT_DIR}" "${RULER_NUM_SAMPLES}" "${RULER_TASKS}" <<'PY'
import glob, json, os, sys

root, want_n = sys.argv[1], int(sys.argv[2])
tasks_arg = sys.argv[3] if len(sys.argv) > 3 else "ruler"
res = sorted(glob.glob(os.path.join(root, "**", "results_*.json"), recursive=True))
if not res:
    print("WARN: no results json produced"); raise SystemExit(0)
all_results = json.load(open(res[-1]))["results"]

# For the full sweep the aggregate lives under the group key "ruler"; for a
# subset run there is no group, so report each requested task directly.
if tasks_arg == "ruler" and "ruler" in all_results:
    report = [("ruler", all_results["ruler"])]
else:
    report = [(t, all_results[t]) for t in tasks_arg.split(",")
              if t in all_results]
    if not report:
        print("WARN: none of '%s' found in results (have: %s)"
              % (tasks_arg, ", ".join(sorted(all_results))))

for name, r in report:
    lens = sorted((k.split(",")[0] for k in r
                   if k.endswith(",none") and not k.endswith("_stderr,none")),
                  key=lambda s: int(s) if s.isdigit() else 0)
    print("    %s mean by length:" % name)
    for L in lens:
        v = r.get(L + ",none")
        if v is not None and v != -1:
            print("      %8s : %.4f" % (L, v))

# Report degenerate replies separately from retrieval errors.
stamp = max({os.path.basename(p).split("_")[-1][:-6]
             for p in glob.glob(os.path.join(root, "**", "samples_*.jsonl"),
                                recursive=True)}, default=None)
if stamp:
    tot = deg = 0
    worst = []
    per_task_len = {}
    for p in glob.glob(os.path.join(root, "**", "samples_*_%s.jsonl" % stamp),
                       recursive=True):
        task = os.path.basename(p).split("samples_")[1].split("_2026")[0]
        t = d = 0
        for line in open(p):
            o = json.loads(line)
            resp = (o.get("filtered_resps") or [""])[0] or ""
            t += 1
            d += len(resp.strip()) <= 3
            L = o.get("doc", {}).get("max_length")
            per_task_len[(task, L)] = per_task_len.get((task, L), 0) + 1
        tot += t; deg += d
        if t:
            worst.append((d / t, task))

    # Validate the sample count for every task and length.
    wrong = {k: v for k, v in per_task_len.items() if v != want_n}
    if wrong:
        print("    *** ERROR: expected %d samples per (task, length) but got"
              % want_n)
        for k, v in sorted(wrong.items())[:6]:
            print("        %s@%s = %d" % (k[0], k[1], v))
        print("        Check request cache and sample settings before reporting results.")
    else:
        print("    sample count verified: %d per (task, length)" % want_n)

    if tot:
        rate = deg / tot
        print("    degenerate replies (<=3 chars): %d/%d = %.3f" % (deg, tot, rate))
        for r_, t_ in sorted(worst, reverse=True)[:5]:
            if r_ > 0.02:
                print("      %-18s %.3f" % (t_, r_))
        if rate > 0.05:
            print("    WARNING: over 5% degenerate replies. Check the prompt format before reporting results.")

    # Truncation audit. The paper's VT run uses 128 tokens; the other task caps
    # follow their task configs. A reply ending at its cap may be truncated
    # rather than
    # finished. Scores on truncated replies measure the cap, not retrieval, so
    # the rate has to be visible. Length is measured in characters here to keep
    # this check dependency-free; the cap is converted with a deliberately
    # conservative 2.5 chars/token so the estimate under- rather than
    # over-reports.
    vt_cap = 128 if "max_gen_toks=128" in os.environ.get("RULER_GEN_KWARGS", "") else 30
    caps = {"ruler_vt": vt_cap, "ruler_cwe": 120, "ruler_fwe": 50,
            "ruler_qa_squad": 32, "ruler_qa_hotpot": 32}
    print("    truncation audit (reply length vs generation cap):")
    for p in sorted(glob.glob(os.path.join(root, "**",
                                           "samples_*_%s.jsonl" % stamp),
                              recursive=True)):
        task = os.path.basename(p).split("samples_")[1].split("_2026")[0]
        rows = []
        for line in open(p):
            o = json.loads(line)
            kw = {}
            args = o.get("arguments", {})
            if isinstance(args, dict):
                for v in args.values():
                    if isinstance(v, dict):
                        kw = v.get("arg_1", {}) or {}
                        break
            cap = kw.get("max_gen_toks") or caps.get(task, 128)
            resp = (o.get("filtered_resps") or [""])[0] or ""
            rows.append((len(resp), cap * 2.5, o.get(str(
                o.get("doc", {}).get("max_length")), None)))
        if not rows:
            continue
        hit = [r for r in rows if r[0] >= r[1]]
        if not hit:
            continue
        scored = [r[2] for r in hit if isinstance(r[2], (int, float))
                  and r[2] != -1]
        print("      %-18s cap=%-4d at-cap %3d/%3d = %.0f%%%s"
              % (task, int(rows[0][1] / 2.5), len(hit), len(rows),
                 100.0 * len(hit) / len(rows),
                 "  score-when-capped %.3f" % (sum(scored) / len(scored))
                 if scored else ""))
        if len(hit) / len(rows) > 0.10:
            print("        *** %s is truncating on %.0f%% of replies. Its score"
                  % (task, 100.0 * len(hit) / len(rows)))
            print("            reflects the generation cap, not retrieval. ***")
PY
