#!/usr/bin/env bash
# Orchestrate the full LongBench-v2 sweep for the paper.
#
# Runs, in one session, with identical harness/settings:
#     exact  x3   (three repeats -> measures the run-to-run noise floor)
#     B=2048 x1
#     B=1024 x1
#     B=512  x1
#
# The paired baseline averages the three exact CSA scores per example.
#
# ---------------------------------------------------------------------------
# Two ways to supply servers:
#
# (A) Servers already running, one port per arm. Set ARM_URLS:
#   ARM_URLS="exact=http://127.0.0.1:8001 B2048=http://127.0.0.1:8002 ..."
#
# The served model name is resolved per arm by run_longbench2.sh from
# /v1/models. When a server exposes several models, pin it explicitly:
#     ARM_SERVED_MODELS="exact=dsv4-exact B1024=dsv4-B1024"
# or set a single SERVED_MODEL for all arms.
#
# (B) One server at a time, launched by this script. Set LB2_SERVER_CMD to a
#     command taking the arm tag as $1; it must block until the server is
#     ready to accept requests, or exit after backgrounding it.
#     LB2_SERVER_CMD=/path/to/serve_arm.sh
# ---------------------------------------------------------------------------

set -Eeuo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${HERE}/.." && pwd)"

ARMS=("${ARMS_OVERRIDE:-exact:3 B2048:1 B1024:1 B512:1}")
read -r -a ARM_SPECS <<< "${ARMS[0]}"

DEFAULT_URL="${DEFAULT_URL:-http://127.0.0.1:8001}"
RESULTS_ROOT="${RESULTS_ROOT:-${REPO_ROOT}/results/downstream/runs/longbench2}"
export RESULTS_ROOT

mkdir -p "${RESULTS_ROOT}"
SESSION_ID="$(date +%Y%m%dT%H%M%S)"
echo "${SESSION_ID}" > "${RESULTS_ROOT}/SESSION_ID"
echo "=== LongBench-v2 sweep, session ${SESSION_ID} ==="

url_for_arm() {
  local tag="$1"
  if [[ -n "${ARM_URLS:-}" ]]; then
    for kv in ${ARM_URLS}; do
      [[ "${kv%%=*}" == "${tag}" ]] && { echo "${kv#*=}"; return 0; }
    done
    # ARM_URLS was supplied but says nothing about this arm. Falling back to
    # DEFAULT_URL here would evaluate this arm against whatever model happens
    # to be served there and produce results that look distinct but are not.
    return 1
  fi
  echo "${DEFAULT_URL}"
}

for spec in "${ARM_SPECS[@]}"; do
  tag="${spec%%:*}"
  reps="${spec##*:}"
  if ! host="$(url_for_arm "${tag}")"; then
    echo "FATAL: ARM_URLS is set but contains no entry for arm '${tag}'." >&2
    echo "       Refusing to silently fall back to ${DEFAULT_URL}, which would" >&2
    echo "       evaluate '${tag}' against whichever model is served there." >&2
    echo "       Either list every arm in ARM_URLS, or restrict the sweep:" >&2
    echo "         ARMS_OVERRIDE=\"${tag}:1\" ARM_URLS=\"${tag}=<url>\" $0" >&2
    exit 1
  fi

  if [[ -n "${LB2_SERVER_CMD:-}" ]]; then
    echo "--- launching server for arm ${tag}"
    "${LB2_SERVER_CMD}" "${tag}"
  fi

  for r in $(seq 1 "${reps}"); do
    out="${RESULTS_ROOT}/${tag}-r${r}"
    if [[ -f "${out}/manifest.json" ]] && compgen -G "${out}/**/results_*.json" >/dev/null 2>&1; then
      echo "--- skip ${tag} r${r} (already complete)"
      continue
    fi
    echo "--- running ${tag} r${r}"
    served=""
    if [[ -n "${ARM_SERVED_MODELS:-}" ]]; then
      for kv in ${ARM_SERVED_MODELS}; do
        [[ "${kv%%=*}" == "${tag}" ]] && served="${kv#*=}"
      done
    fi
    [[ -z "${served}" ]] && served="${SERVED_MODEL:-}"
    SERVED_MODEL="${served}" \
      "${HERE}/run_longbench2.sh" "${tag}" "${host}/v1/chat/completions" "${r}"
  done

  if [[ -n "${LB2_SERVER_STOP_CMD:-}" ]]; then
    "${LB2_SERVER_STOP_CMD}" "${tag}"
  fi
done

echo "Sweep complete. Export and validate paired scores after all sweeps finish."
