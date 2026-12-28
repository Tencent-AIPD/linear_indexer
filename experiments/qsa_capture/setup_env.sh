#!/usr/bin/env bash
set -euo pipefail
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
: "${QSA_RUNTIME_ROOT:=$REPO/runs/qsa_runtime}"
: "${BOOTSTRAP_PYTHON:=python3.12}"
if [[ "$QSA_RUNTIME_ROOT" != /* || "$QSA_RUNTIME_ROOT" == / ]]; then
    echo 'Use an absolute, dedicated QSA runtime directory.' >&2
    exit 2
fi
mkdir -p "$QSA_RUNTIME_ROOT/cache/pip" "$QSA_RUNTIME_ROOT/tmp"
export PIP_CACHE_DIR="$QSA_RUNTIME_ROOT/cache/pip" TMPDIR="$QSA_RUNTIME_ROOT/tmp"
unset PYTHONHOME PYTHONPATH
export PYTHONNOUSERSITE=1
venv="$QSA_RUNTIME_ROOT/venv"
if [[ ! -f "$QSA_RUNTIME_ROOT/.qsa_owned" ]]; then
    if [[ -e "$venv" ]]; then
        echo "Refusing to change an existing unowned environment: $venv" >&2
        exit 2
    fi
    "$BOOTSTRAP_PYTHON" -c 'import sys; assert sys.version_info[:2]==(3,12), "Use Python 3.12"'
    "$BOOTSTRAP_PYTHON" -m venv "$venv"
    touch "$QSA_RUNTIME_ROOT/.qsa_owned"
fi
"$venv/bin/python" -m pip install --upgrade --only-binary=:all: pip
# No source-build fallback: fail visibly rather than start an hours-long build.
"$venv/bin/python" -m pip install --only-binary=:all: 'vllm==0.33.0' pyarrow
"$venv/bin/python" -m pip check
"$venv/bin/python" -m pip freeze > "$QSA_RUNTIME_ROOT/environment.freeze.txt"
"$venv/bin/python" -c 'from importlib.metadata import version; print("Installed vLLM",version("vllm"))'
echo 'Environment installed. Next: bash run_qsa.sh check; then smoke.'
