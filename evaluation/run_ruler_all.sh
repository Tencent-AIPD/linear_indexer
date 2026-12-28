#!/usr/bin/env bash
# Orchestrate the full RULER sweep for the paper.
#
# Default plan (5 runs):
#     exact  x2   -> average both exact CSA scores per example
#     B2048  x1
#     B1024  x1
#     B512   x1
#
# Servers: either give every arm its own port,
#     ARM_URLS="exact=http://127.0.0.1:8001 B2048=http://127.0.0.1:8002 ..."
# or run one arm at a time against a single port (recommended here, since the
# 256K runs need the whole node):
#     ARMS_OVERRIDE="exact:2" ARM_URLS="exact=http://127.0.0.1:8001" ./run_ruler_all.sh
#
# The served model name is resolved per arm from /v1/models. Pin it with
# ARM_SERVED_MODELS="exact=dsv4-exact B1024=dsv4-B1024" or a single
# SERVED_MODEL when a server exposes several models.

set -Eeuo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${HERE}/.." && pwd)"

read -r -a ARM_SPECS <<< "${ARMS_OVERRIDE:-exact:2 B2048:1 B1024:1 B512:1}"

DEFAULT_URL="${DEFAULT_URL:-http://127.0.0.1:8001}"
RESULTS_ROOT="${RESULTS_ROOT:-${REPO_ROOT}/results/downstream/runs/ruler}"
export RESULTS_ROOT

mkdir -p "${RESULTS_ROOT}"
SESSION_ID="$(date +%Y%m%dT%H%M%S)"
echo "${SESSION_ID}" > "${RESULTS_ROOT}/SESSION_ID"
echo "=== RULER sweep, session ${SESSION_ID} ==="
echo "    plan: ${ARM_SPECS[*]}"

url_for_arm() {
  local tag="$1"
  if [[ -n "${ARM_URLS:-}" ]]; then
    for kv in ${ARM_URLS}; do
      [[ "${kv%%=*}" == "${tag}" ]] && { echo "${kv#*=}"; return 0; }
    done
    # ARM_URLS given but silent about this arm. Falling back to DEFAULT_URL
    # would evaluate it against whatever model is served there and yield
    # results that look distinct but are not.
    return 1
  fi
  echo "${DEFAULT_URL}"
}

for spec in "${ARM_SPECS[@]}"; do
  tag="${spec%%:*}"
  reps="${spec##*:}"
  if ! host="$(url_for_arm "${tag}")"; then
    echo "FATAL: ARM_URLS is set but has no entry for arm '${tag}'." >&2
    echo "       Refusing to fall back to ${DEFAULT_URL}. Either list every" >&2
    echo "       arm, or restrict the sweep:" >&2
    echo "         ARMS_OVERRIDE=\"${tag}:1\" ARM_URLS=\"${tag}=<url>\" $0" >&2
    exit 1
  fi

  if [[ -n "${RULER_SERVER_CMD:-}" ]]; then
    echo "--- launching server for arm ${tag}"
    "${RULER_SERVER_CMD}" "${tag}"
  fi

  for r in $(seq 1 "${reps}"); do
    out="${RESULTS_ROOT}/${tag}-r${r}"
    if compgen -G "${out}/**/results_*.json" >/dev/null 2>&1; then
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
      "${HERE}/run_ruler.sh" "${tag}" "${host}/v1/chat/completions" "${r}"
  done

  if [[ -n "${RULER_SERVER_STOP_CMD:-}" ]]; then
    "${RULER_SERVER_STOP_CMD}" "${tag}"
  fi
done

echo "Sweep complete. Export and validate paired scores after all sweeps finish."
