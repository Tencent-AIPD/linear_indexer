# Installation and tests

[Back to the workflows](../README.md#start-here) · [Experiment recipes](RESULTS_PROVENANCE.md)

Run commands from the repository root. Use separate environments for CPU replay and GPU experiments.

## Reproduce the included statistics and figures

Use Python 3.12 and Make. Choose dependencies by task:

| Task | Install | Additional setup |
|---|---|---|
| Replay figures and statistics | `-r requirements.txt` | No PyTorch or CUDA |
| Analyze tensors or run CPU tests | `-r requirements.txt torch` | Use a compatible PyTorch build |
| Capture, GPU tests, serving and evaluation | `-r requirements-gpu.txt` | Includes replay dependencies; see below for vLLM, TileLang and lm-eval |

For cached replay, create a lightweight environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Then regenerate the downstream aggregate and all figures that depend only on
the released compact results:

```bash
make downstream
make figures
```

Outputs are written to `results/downstream/downstream_summary.json` and
`figures/`. The downstream command repeats the paper's 100,000-replicate
paired bootstrap. Figure scripts that require tensor captures are listed
separately in `docs/PAPER_MAP.md`.

## Tests

In a separate environment, install the PyTorch build for your platform first
if the default wheel is unsuitable. Tests use `unittest`, not pytest.

```bash
python -m pip install -r requirements.txt torch
CUDA_VISIBLE_DEVICES="" make check PYTHON=python
```

This runs CPU checks and regenerates the downstream aggregate. For kernel
tests, complete the GPU setup
and run the [single-GPU check](../README.md#kernel) from the repository root.
Use the GPU environment, not the CPU replay virtual environment.
See [extended tests](../experiments/README.md) for experiment-specific suites.

## GPU setup

We tested the V4 kernels on NVIDIA H20 GPUs (96 GB) running Linux with
Python 3.12, CUDA 13.0, PyTorch 2.11.0, Triton 3.6.0 and vLLM 0.25.0.
For other GPUs or CUDA versions, follow the upstream vLLM build instructions
for your platform and run the [GPU tests](../README.md#kernel) after installation.

Install a compatible PyTorch/Triton stack, then fetch the pinned upstream sources:

```bash
bash scripts/fetch_third_party.sh
```

This creates `third_party/` and checks out pinned revisions of vLLM,
lm-evaluation-harness, TransArch (MISA), and TileLang (HISA). Only the paths
needed by this artifact are checked out for the baseline repositories; the
fetch script also validates and applies the released vLLM and lm-eval patches.
Build the patched vLLM source against the active CUDA/PyTorch environment;
placing its Python files over an ABI-incompatible prebuilt wheel is not
sufficient. A standard source setup is:

```bash
pip install --verbose --editable third_party/vllm
python -m pip install -r requirements-gpu.txt
PYTHONPATH=third_party/vllm python - <<'PY'
from pathlib import Path
import torch
import vllm
import vllm._custom_ops as ops

source = Path(vllm.__file__).resolve()
if Path("third_party/vllm").resolve() not in source.parents:
    raise RuntimeError(f"Unexpected vLLM checkout: {source}")
print(vllm.__version__, source)
print(ops.top_k_per_row_prefill, torch.ops._C.top_k_per_row_prefill)
PY
```

The final command must resolve `vllm` inside `third_party/vllm` and load both
the Python prefill Top-K wrapper and its compiled PyTorch operator. See the pinned environment metadata in
`docs/THIRD_PARTY.md`; GPU software may require platform-specific installation.
For the V3.2 MISA/HISA kernel benchmarks only, install TileLang:

```bash
python -m pip install tilelang==0.1.9
```

For downstream evaluation, install the patched harness and NLTK data:

```bash
python -m pip install -e "third_party/lm-evaluation-harness[api,hf,ruler]"
python -m nltk.downloader punkt_tab
python3 evaluation/check_task_setup.py
```

See
`docs/THIRD_PARTY.md` for revisions, integration boundaries, and licensing
notes.

## Plot new timings

After the [speed benchmarks](../README.md#speed), use a fresh checkout and
`REBUILD=1 bash scripts/reproduce.sh kernel` to populate `results/system/`
if the kernel sweep was saved elsewhere. Alternatively, copy the new
`pareto_B*_tok*_n*.json` files from `runs/kernel/` to `results/system/`
in that checkout. Specify all three TTFT files to avoid mixing runs:

```bash
python analysis/system/plot_system_speedup.py \
  --prefill-result 2048=/path/to/B2048-result.json \
  --prefill-result 1024=/path/to/B1024-result.json \
  --prefill-result 512=/path/to/B512-result.json
```

For V3.2, run `bash benchmarks/dsv32/run_latency_64k.sh` after collecting
the [64K captures](../data/README.md#building-captures).

For V4.1, follow the [separate installation guide](../capture/dsv41/README.md).
