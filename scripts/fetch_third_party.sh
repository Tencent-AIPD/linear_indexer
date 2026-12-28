#!/usr/bin/env bash
# Fetch the exact upstream revisions used by the paper without vendoring them.
set -euo pipefail

REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
THIRD_PARTY="${THIRD_PARTY:-${REPO_ROOT}/third_party}"

VLLM_COMMIT="702f4814fe54fabff350d43cb753ae3e47c0c276"
LM_EVAL_COMMIT="8a07e1110d060de48cfc7a9a7987b7659060b60b"
TRANSARCH_COMMIT="eaf4dde7a9b0592566166fd347959738e70ecefd"
TILELANG_COMMIT="ed73ab67102119a86ac9d4f465c36da75f950fe4"

clone_at_commit() {
  local url="$1" destination="$2" commit="$3"
  if [[ ! -d "${destination}/.git" ]]; then
    git clone --filter=blob:none --no-checkout "${url}" "${destination}"
  fi
  git -C "${destination}" fetch --depth 1 origin "${commit}"
  git -C "${destination}" checkout --detach "${commit}"
  [[ "$(git -C "${destination}" rev-parse HEAD)" == "${commit}" ]]
}

mkdir -p "${THIRD_PARTY}"

clone_at_commit https://github.com/vllm-project/vllm.git \
  "${THIRD_PARTY}/vllm" "${VLLM_COMMIT}"

VLLM_PATCH="${REPO_ROOT}/integrations/vllm/vllm-v0.25.0.patch"
if git -C "${THIRD_PARTY}/vllm" apply --reverse --check "${VLLM_PATCH}" \
    >/dev/null 2>&1; then
  echo "vLLM instrumentation patch is already applied"
elif git -C "${THIRD_PARTY}/vllm" apply --check "${VLLM_PATCH}"; then
  git -C "${THIRD_PARTY}/vllm" apply "${VLLM_PATCH}"
else
  echo "Cannot apply ${VLLM_PATCH} to pinned vLLM" >&2
  exit 1
fi
cp -R "${REPO_ROOT}/integrations/vllm/overlay/." "${THIRD_PARTY}/vllm/"

clone_at_commit https://github.com/EleutherAI/lm-evaluation-harness.git \
  "${THIRD_PARTY}/lm-evaluation-harness" "${LM_EVAL_COMMIT}"

LM_EVAL_PATCH="${REPO_ROOT}/integrations/lm_eval/lm-evaluation-harness.patch"
if git -C "${THIRD_PARTY}/lm-evaluation-harness" apply --reverse --check \
    "${LM_EVAL_PATCH}" >/dev/null 2>&1; then
  echo "lm-eval task patch is already applied"
elif git -C "${THIRD_PARTY}/lm-evaluation-harness" apply --check \
    "${LM_EVAL_PATCH}"; then
  git -C "${THIRD_PARTY}/lm-evaluation-harness" apply "${LM_EVAL_PATCH}"
else
  echo "Cannot apply ${LM_EVAL_PATCH} to pinned lm-eval" >&2
  exit 1
fi
python3 "${REPO_ROOT}/evaluation/check_task_setup.py" \
  --harness "${THIRD_PARTY}/lm-evaluation-harness"

clone_at_commit https://github.com/MuLabPKU/TransArch.git \
  "${THIRD_PARTY}/transarch" "${TRANSARCH_COMMIT}"
git -C "${THIRD_PARTY}/transarch" sparse-checkout init --cone
git -C "${THIRD_PARTY}/transarch" sparse-checkout set \
  MISA_preprint/misa_vllm_patch_1stage/misa_vllm_patch

clone_at_commit https://github.com/tile-ai/tilelang.git \
  "${THIRD_PARTY}/tilelang" "${TILELANG_COMMIT}"
git -C "${THIRD_PARTY}/tilelang" sparse-checkout init --cone
git -C "${THIRD_PARTY}/tilelang" sparse-checkout set examples/dsa_hisa

cat <<EOF
Third-party sources are ready under ${THIRD_PARTY}:
  vLLM       ${VLLM_COMMIT}
  lm-eval    ${LM_EVAL_COMMIT}
  TransArch  ${TRANSARCH_COMMIT}
  TileLang   ${TILELANG_COMMIT}
EOF
