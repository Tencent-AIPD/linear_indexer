#!/usr/bin/env bash
# Run the VT component with the paper's task-appropriate 128-token output
# budget. The final aggregate replaces the 30-token VT cell from the base
# RULER sweep with this run, preventing output truncation from being counted as
# a retrieval failure. All arms share the same generated examples.
#
# Usage
# -----
#   # one arm at a time against a single port (the 256K runs need the node)
#   ARMS_OVERRIDE="exact:2" ARM_URLS="exact=http://127.0.0.1:8001" \
#     ./run_ruler_vt_control.sh
#
#   # or, with a launcher that can bring up each arm
#   RULER_SERVER_CMD=/path/to/start_arm.sh ./run_ruler_vt_control.sh

set -Eeuo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${HERE}/.." && pwd)"

# 128 tokens: the answer is five 5-letter names (~20 tokens) and the observed
# preamble costs ~15, so this leaves roughly 3x headroom. It is also the cap
# the eight NIAH tasks already use, which makes the control a single uniform
# number rather than a value tuned for this task.
# Fix the paper protocol rather than inheriting a possibly stale shell value.
# The base YAML caps VT at 30 tokens; this isolated run deliberately overrides
# only VT to 128 so answer truncation is not counted as retrieval failure.
if [[ -n "${RULER_GEN_KWARGS:-}" && "${RULER_GEN_KWARGS}" != "max_gen_toks=128" ]]; then
  echo "FATAL: the paper VT run requires RULER_GEN_KWARGS=max_gen_toks=128" >&2
  exit 1
fi
export RULER_GEN_KWARGS="max_gen_toks=128"
export RULER_TASKS="${RULER_TASKS:-ruler_vt}"
export RESULTS_ROOT="${RESULTS_ROOT:-${REPO_ROOT}/results/downstream/runs/ruler-vt-128}"

echo "=== ruler_vt headroom control ==="
echo "    tasks      : ${RULER_TASKS}"
echo "    gen_kwargs : ${RULER_GEN_KWARGS}"
echo "    results    : ${RESULTS_ROOT}"
echo
echo "    NOTE: aggregate_downstream.py uses this 128-token VT run for the"
echo "          final RULER table. Request objects are matched across arms;"
echo "          generated-response caches remain isolated by arm and repeat."
echo

# Reuse the sweep orchestrator: it already handles arm/URL mapping, per-arm
# server launch hooks and resume-on-restart.
exec "${HERE}/run_ruler_all.sh" "$@"
