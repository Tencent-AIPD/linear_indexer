#!/usr/bin/env bash
set -Eeuo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RUNTIME_ROOT="${V41_RUNTIME_ROOT:-${XDG_CACHE_HOME:-${HOME}/.cache}/linear-indexer/dsv41-runtime}"
VLLM_SRC="${VLLM_SRC:-${RUNTIME_ROOT}/vllm}"
PINNED_COMMIT="c9d909e802a39292f54101bff8a36096761ea605"
PATCH_FILE="${PROJECT_DIR}/patches/vllm_v41_capture.patch"
OVERLAY="${PROJECT_DIR}/vllm_overlay/research_capture.py"
TARGET="${VLLM_SRC}/vllm/models/deepseek_v4_1/research_capture.py"

if [[ ! -d "${VLLM_SRC}/.git" ]]; then
    echo "Missing dedicated vLLM checkout: ${VLLM_SRC}" >&2
    exit 1
fi
HEAD="$(git -C "${VLLM_SRC}" rev-parse HEAD)"
if [[ "${HEAD}" != "${PINNED_COMMIT}" ]]; then
    echo "Expected vLLM ${PINNED_COMMIT}, found ${HEAD}; refusing to patch." >&2
    exit 1
fi

if [[ -e "${TARGET}" ]] && ! cmp -s "${OVERLAY}" "${TARGET}"; then
    if ! grep -q "Opt-in capture of DeepSeek-V4.1 CSA2 indexer tensors" "${TARGET}"; then
        echo "Unexpected existing capture module at ${TARGET}; refusing to overwrite." >&2
        exit 1
    fi
    echo "Updating the previously installed V4.1 research capture module."
fi
install -m 0644 "${OVERLAY}" "${TARGET}"

if git -C "${VLLM_SRC}" apply --reverse --check "${PATCH_FILE}" >/dev/null 2>&1; then
    echo "vLLM capture hooks already applied."
elif git -C "${VLLM_SRC}" apply --check "${PATCH_FILE}"; then
    git -C "${VLLM_SRC}" apply "${PATCH_FILE}"
    echo "Applied V4.1 capture hooks."
else
    echo "Capture patch does not match the pinned source; refusing partial edits." >&2
    exit 1
fi

GIT_PAGER=cat git -C "${VLLM_SRC}" diff --check
echo "Capture overlay ready in ${VLLM_SRC}"
