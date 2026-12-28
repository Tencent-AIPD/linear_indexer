#!/usr/bin/env bash
set -Eeuo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RUNTIME_ROOT="${V41_RUNTIME_ROOT:-${XDG_CACHE_HOME:-${HOME}/.cache}/linear-indexer/dsv41-runtime}"
VLLM_SRC="${VLLM_SRC:-${RUNTIME_ROOT}/vllm}"
VENV_DIR="${V41_VENV:-${RUNTIME_ROOT}/venv}"
CACHE_ROOT="${V41_CACHE_ROOT:-${RUNTIME_ROOT}/cache}"
PINNED_COMMIT="c9d909e802a39292f54101bff8a36096761ea605"
REMOTE="https://github.com/vllm-project/vllm.git"

export UV_CACHE_DIR="${CACHE_ROOT}/uv"
export PIP_CACHE_DIR="${CACHE_ROOT}/pip"
export TORCH_EXTENSIONS_DIR="${CACHE_ROOT}/torch_extensions"
export TORCHINDUCTOR_CACHE_DIR="${CACHE_ROOT}/torchinductor"
export TRITON_CACHE_DIR="${CACHE_ROOT}/triton"
export VLLM_CACHE_ROOT="${CACHE_ROOT}/vllm"
export DG_JIT_CACHE_DIR="${CACHE_ROOT}/deep_gemm"
export HF_HOME="${HF_HOME:-${CACHE_ROOT}/huggingface}"
export TMPDIR="${V41_TMPDIR:-${RUNTIME_ROOT}/tmp}"
mkdir -p "${RUNTIME_ROOT}" "${UV_CACHE_DIR}" "${PIP_CACHE_DIR}" \
    "${TORCH_EXTENSIONS_DIR}" "${TORCHINDUCTOR_CACHE_DIR}" \
    "${TRITON_CACHE_DIR}" "${VLLM_CACHE_ROOT}" "${DG_JIT_CACHE_DIR}" \
    "${HF_HOME}" "${TMPDIR}"

if [[ -n "${PYTHON_BIN:-}" ]]; then
    PYTHON_CMD="${PYTHON_BIN}"
elif command -v python3.12 >/dev/null 2>&1; then
    PYTHON_CMD="$(command -v python3.12)"
elif command -v python3.11 >/dev/null 2>&1; then
    PYTHON_CMD="$(command -v python3.11)"
else
    echo "Python 3.10--3.13 is required." >&2
    exit 1
fi

PYTHON_MM="$(${PYTHON_CMD} -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')"
case "${PYTHON_MM}" in
    3.10|3.11|3.12|3.13) ;;
    *) echo "Unsupported Python ${PYTHON_MM}; use Python 3.10--3.13." >&2; exit 1 ;;
esac

if [[ -e "${VLLM_SRC}" && ! -d "${VLLM_SRC}/.git" ]]; then
    echo "${VLLM_SRC} exists but is not a git checkout; refusing to overwrite." >&2
    exit 1
fi
INITIAL_CHECKOUT=0
if [[ ! -d "${VLLM_SRC}/.git" ]]; then
    git clone --filter=blob:none "${REMOTE}" "${VLLM_SRC}"
else
    WORKTREE_ENTRY="$(
        find "${VLLM_SRC}" -mindepth 1 -maxdepth 1 ! -name .git -print -quit
    )"
    if [[ -z "${WORKTREE_ENTRY}" ]]; then
        # Only initialize a checkout when the directory contains nothing but .git.
        INITIAL_CHECKOUT=1
    fi
fi

CURRENT_HEAD="$(git -C "${VLLM_SRC}" rev-parse HEAD 2>/dev/null || true)"
if [[ "${CURRENT_HEAD}" != "${PINNED_COMMIT}" ]]; then
    if (( ! INITIAL_CHECKOUT )) && \
        [[ -n "$(git -C "${VLLM_SRC}" status --porcelain --untracked-files=no)" ]]; then
        echo "Tracked edits found in ${VLLM_SRC}; refusing to change revisions." >&2
        exit 1
    fi
    git -C "${VLLM_SRC}" fetch --depth 1 origin refs/pull/56214/head
    if (( INITIAL_CHECKOUT )); then
        git -C "${VLLM_SRC}" checkout --force --detach "${PINNED_COMMIT}"
    else
        git -C "${VLLM_SRC}" checkout --detach "${PINNED_COMMIT}"
    fi
fi
[[ "$(git -C "${VLLM_SRC}" rev-parse HEAD)" == "${PINNED_COMMIT}" ]]

VLLM_SRC="${VLLM_SRC}" bash "${PROJECT_DIR}/install_capture_patch.sh"

# Source builds require GCC/G++ >=11.3. Prefer a versioned toolchain when one
# is present, but never modify the host compiler installation.
if [[ -z "${CC:-}" ]]; then
    for candidate in gcc-13 gcc-12 gcc-11 gcc; do
        if command -v "${candidate}" >/dev/null 2>&1; then
            export CC="$(command -v "${candidate}")"
            break
        fi
    done
fi
if [[ -z "${CXX:-}" ]]; then
    for candidate in g++-13 g++-12 g++-11 g++; do
        if command -v "${candidate}" >/dev/null 2>&1; then
            export CXX="$(command -v "${candidate}")"
            break
        fi
    done
fi
if [[ -z "${CC:-}" || -z "${CXX:-}" ]]; then
    echo "GCC/G++ >=11.3 are required." >&2
    exit 1
fi
GCC_VERSION="$(${CC} -dumpfullversion -dumpversion)"
GCC_MAJOR="${GCC_VERSION%%.*}"
GCC_MINOR_PART="${GCC_VERSION#*.}"
GCC_MINOR="${GCC_MINOR_PART%%.*}"
if (( GCC_MAJOR < 11 || (GCC_MAJOR == 11 && GCC_MINOR < 3) )); then
    echo "${CC} is GCC ${GCC_VERSION}; vLLM requires GCC/G++ >=11.3." >&2
    echo "Load the H20 runtime/toolchain before running this setup script." >&2
    exit 1
fi

if ! command -v nvcc >/dev/null 2>&1; then
    echo "nvcc is absent; run setup inside the H20 CUDA development runtime." >&2
    exit 1
fi
CUDA_VERSION="$(nvcc --version | sed -n 's/.*release \([0-9]\+\.[0-9]\+\).*/\1/p' | head -n1)"
CUDA_MAJOR="${CUDA_VERSION%%.*}"
CUDA_MINOR="${CUDA_VERSION#*.}"
if [[ -z "${CUDA_VERSION}" ]] || \
    (( CUDA_MAJOR < 12 || (CUDA_MAJOR == 12 && CUDA_MINOR < 8) )); then
    echo "CUDA toolkit ${CUDA_VERSION:-unknown} is too old; use CUDA >=12.8." >&2
    exit 1
fi

CUDA_HOME_DETECTED="$(cd "$(dirname "$(command -v nvcc)")/.." && pwd)"
CUDA_COMPAT_DIR=""
if [[ -d "${CUDA_HOME_DETECTED}/compat" ]] && \
    find "${CUDA_HOME_DETECTED}/compat" -maxdepth 1 -name 'libcuda.so*' \
        -print -quit | grep -q .; then
    CUDA_COMPAT_DIR="${CUDA_HOME_DETECTED}/compat"
    export LD_LIBRARY_PATH="${CUDA_COMPAT_DIR}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
fi

# `uv --torch-backend=auto` follows the CUDA version advertised by the GPU
# driver, which can be newer than the nvcc toolkit used for a source build.
# Pin the PyTorch wheel family to the toolkit instead.  Current vLLM maps its
# CUDA-12 source builds to cu129 and CUDA-13 builds to cu130.
if [[ -z "${TORCH_BACKEND:-}" ]]; then
    case "${CUDA_MAJOR}" in
        12) TORCH_BACKEND=cu129 ;;
        13) TORCH_BACKEND=cu130 ;;
        *)
            echo "No default PyTorch backend for CUDA ${CUDA_VERSION}." >&2
            echo "Set TORCH_BACKEND explicitly and rerun setup." >&2
            exit 1
            ;;
    esac
fi
export TORCH_BACKEND
export UV_TORCH_BACKEND="${TORCH_BACKEND}"

# This experiment runs on NVIDIA H20 (Hopper, compute capability 9.0).  Use a
# task-specific override instead of inheriting a host-wide
# TORCH_CUDA_ARCH_LIST, which may contain every architecture baked into Torch.
export TORCH_CUDA_ARCH_LIST="${V41_CUDA_ARCH_LIST:-9.0}"

# Avoid an unnecessarily large compile pool on many-core inference hosts.
export MAX_JOBS="${MAX_JOBS:-32}"
export NVCC_THREADS="${NVCC_THREADS:-2}"

if [[ ! -x "${VENV_DIR}/bin/python" ]]; then
    "${PYTHON_CMD}" -m venv "${VENV_DIR}"
fi
export VIRTUAL_ENV="${VENV_DIR}"
export PATH="${VENV_DIR}/bin:${PATH}"
python -m pip install --upgrade pip uv

# The CUDA-13 compiler image on the H20 host does not expose libnvrtc through
# /usr/local/cuda, while PyTorch's CUDA wheel ships the matching library.  Put
# Torch in the target venv first and explicitly pass that NVRTC library to the
# legacy FindCUDA variables still referenced by a few vLLM extension targets.
uv pip install --python "${VENV_DIR}/bin/python" \
    "torch==2.13.0" --torch-backend="${TORCH_BACKEND}"
NVRTC_LIBRARY="$(${VENV_DIR}/bin/python - <<'PY'
from pathlib import Path
import site

candidates = []
for root in site.getsitepackages():
    candidates.extend(Path(root).glob("nvidia/cuda_nvrtc/lib/libnvrtc.so*"))
    candidates.extend(Path(root).glob("nvidia/cuda_nvrtc/lib64/libnvrtc.so*"))
    candidates.extend(Path(root).glob("nvidia/cu13/lib/libnvrtc.so*"))
    candidates.extend(Path(root).glob("nvidia/cu12/lib/libnvrtc.so*"))

# Prefer the unversioned linker name, then the shortest versioned soname.
candidates = sorted(set(candidates), key=lambda p: (p.name != "libnvrtc.so", len(p.name), str(p)))
if candidates:
    print(candidates[0])
PY
)"
if [[ -z "${NVRTC_LIBRARY}" || ! -f "${NVRTC_LIBRARY}" ]]; then
    echo "PyTorch ${TORCH_BACKEND} was installed, but libnvrtc.so was not found." >&2
    find "${VENV_DIR}" -name 'libnvrtc.so*' -print >&2 2>/dev/null || true
    exit 1
fi
NVRTC_DIR="$(dirname "${NVRTC_LIBRARY}")"

CUSPARSE_HEADER="$(${VENV_DIR}/bin/python - <<'PY'
from pathlib import Path
import site

candidates = []
for root in site.getsitepackages():
    candidates.extend(Path(root).glob("nvidia/cu13/include/cusparse.h"))
    candidates.extend(Path(root).glob("nvidia/cu12/include/cusparse.h"))
    candidates.extend(Path(root).glob("nvidia/cusparse/include/cusparse.h"))
if candidates:
    print(sorted(set(candidates), key=str)[0])
PY
)"
if [[ -z "${CUSPARSE_HEADER}" || ! -f "${CUSPARSE_HEADER}" ]]; then
    echo "PyTorch ${TORCH_BACKEND} was installed, but cusparse.h was not found." >&2
    find "${VENV_DIR}" -name 'cusparse.h' -print >&2 2>/dev/null || true
    exit 1
fi
CUDA_WHEEL_INCLUDE="$(dirname "${CUSPARSE_HEADER}")"

# NVIDIA's CUDA-13 wheel provides only the versioned soname
# `libnvrtc.so.13`, whereas DeepGEMM links with `-lnvrtc` and therefore needs
# an unversioned linker name.  Keep the shim inside this isolated runtime.
CUDA_SHIM_LIB="${RUNTIME_ROOT}/cuda_shims/lib"
mkdir -p "${CUDA_SHIM_LIB}"
ln -sfn "${NVRTC_LIBRARY}" "${CUDA_SHIM_LIB}/libnvrtc.so"

export LD_LIBRARY_PATH="${CUDA_SHIM_LIB}:${NVRTC_DIR}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
export LIBRARY_PATH="${CUDA_SHIM_LIB}:${NVRTC_DIR}${LIBRARY_PATH:+:${LIBRARY_PATH}}"
export CPATH="${CUDA_WHEEL_INCLUDE}${CPATH:+:${CPATH}}"
export C_INCLUDE_PATH="${CUDA_WHEEL_INCLUDE}${C_INCLUDE_PATH:+:${C_INCLUDE_PATH}}"
export CPLUS_INCLUDE_PATH="${CUDA_WHEEL_INCLUDE}${CPLUS_INCLUDE_PATH:+:${CPLUS_INCLUDE_PATH}}"
export CMAKE_ARGS="${CMAKE_ARGS:-} -DCUDA_nvrtc_LIBRARY=${CUDA_SHIM_LIB}/libnvrtc.so"

if [[ "${CHECK_CUDA_RUNTIME:-1}" == "1" ]]; then
    "${VENV_DIR}/bin/python" - <<'PY'
import torch

print("torch:", torch.__version__, "CUDA build:", torch.version.cuda)
if not torch.cuda.is_available():
    raise SystemExit(
        "PyTorch cannot initialize CUDA. CUDA 13 requires an R580+ driver "
        "or a working cuda-compat-13-x user-mode library path."
    )
x = torch.empty(1, device="cuda")
print("CUDA runtime probe:", torch.cuda.get_device_name(0), x.device)
PY
fi

BUILD_LOG="${V41_BUILD_LOG:-${PROJECT_DIR}/vllm_build.log}"
mkdir -p "$(dirname "${BUILD_LOG}")"
: > "${BUILD_LOG}"
{
    echo "vLLM source build"
    echo "source=${VLLM_SRC}"
    echo "commit=${PINNED_COMMIT}"
    echo "python=$(${VENV_DIR}/bin/python --version 2>&1)"
    if command -v cmake >/dev/null 2>&1; then
        echo "cmake=$(cmake --version | head -n1)"
    else
        echo "cmake=provided by the isolated build environment"
    fi
    echo "ninja=$(ninja --version 2>&1)"
    echo "cc=${CC} ($(${CC} --version | head -n1))"
    echo "cxx=${CXX} ($(${CXX} --version | head -n1))"
    echo "nvcc=$(command -v nvcc)"
    nvcc --version
    echo "cuda_compat_dir=${CUDA_COMPAT_DIR:-none}"
    echo "torch_backend=${TORCH_BACKEND}"
    echo "torch_cuda_arch_list=${TORCH_CUDA_ARCH_LIST}"
    echo "cuda_nvrtc_library=${NVRTC_LIBRARY}"
    echo "cuda_shim_lib=${CUDA_SHIM_LIB}"
    echo "cuda_wheel_include=${CUDA_WHEEL_INCLUDE}"
    echo "max_jobs=${MAX_JOBS}"
    echo "nvcc_threads=${NVCC_THREADS}"
    nvidia-smi --query-gpu=name,driver_version --format=csv,noheader 2>/dev/null || true
} 2>&1 | tee -a "${BUILD_LOG}"

set +e
uv pip install --verbose --python "${VENV_DIR}/bin/python" \
    --editable "${VLLM_SRC}" --torch-backend="${TORCH_BACKEND}" \
    2>&1 | tee -a "${BUILD_LOG}"
BUILD_STATUS="${PIPESTATUS[0]}"
set -e
if (( BUILD_STATUS != 0 )); then
    echo >&2
    echo "vLLM source build failed. First inspect these diagnostic lines:" >&2
    grep -nEi \
        'CMake Error|Could NOT find|mismatch|unsupported|FAILED:|fatal error|error:' \
        "${BUILD_LOG}" | tail -n 100 >&2 || true
    echo "Full build log: ${BUILD_LOG}" >&2
    exit "${BUILD_STATUS}"
fi
uv pip install --python "${VENV_DIR}/bin/python" pyarrow

if [[ "${INSTALL_DEEPGEMM:-1}" == "1" ]]; then
    DEEPGEMM_REF="$(sed -n 's/^DEEPGEMM_GIT_REF="\([^"]*\)"/\1/p' \
        "${VLLM_SRC}/tools/install_deepgemm.sh" | head -n1)"
    DEEPGEMM_STAMP="${VENV_DIR}/.deepgemm-ref"
    OLD_REF="$(test -f "${DEEPGEMM_STAMP}" && sed -n '1p' "${DEEPGEMM_STAMP}" || true)"
    if [[ -z "${DEEPGEMM_REF}" || "${OLD_REF}" != "${DEEPGEMM_REF}" ]]; then
        (cd "${VLLM_SRC}" && bash tools/install_deepgemm.sh \
            --cuda-version "${CUDA_VERSION}")
        printf '%s\n' "${DEEPGEMM_REF}" > "${DEEPGEMM_STAMP}"
    fi
fi

export VLLM_SRC
python - <<'PY'
import os
from pathlib import Path
import torch
import vllm

source = Path(os.environ["VLLM_SRC"]).resolve()
module = Path(vllm.__file__).resolve()
assert source in module.parents, (source, module)
capture = source / "vllm/models/deepseek_v4_1/research_capture.py"
assert capture.is_file(), capture
print("vLLM:", getattr(vllm, "__version__", "unknown"), module)
print("torch:", torch.__version__, "CUDA build:", torch.version.cuda)
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0))
else:
    print("WARNING: CUDA is not visible; run capture in the H20 runtime.")
PY

python -m pip freeze > "${PROJECT_DIR}/environment.freeze.txt"
{
    date -Is
    echo "vllm_commit=${PINNED_COMMIT}"
    echo "python=${PYTHON_MM}"
    echo "gcc=${GCC_VERSION}"
    echo "cuda_toolkit=${CUDA_VERSION}"
    echo "torch_backend=${TORCH_BACKEND}"
    echo "torch_cuda_arch_list=${TORCH_CUDA_ARCH_LIST}"
    echo "max_jobs=${MAX_JOBS}"
    echo "nvcc_threads=${NVCC_THREADS}"
    uv --version
    nvidia-smi --query-gpu=name,driver_version --format=csv,noheader 2>/dev/null || true
} > "${PROJECT_DIR}/environment.txt"

echo "Environment ready: ${VENV_DIR}"
echo "Pinned experimental V4.1 vLLM: ${PINNED_COMMIT}"
