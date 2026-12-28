<h1 align="center">Linear Indexer:<br>Understanding and Accelerating DeepSeek Sparse Attention</h1>

<p align="center">
  <a href="https://arxiv.org/abs/2612.38694">arXiv</a> ·
  <a href="#quickstart">Quickstart</a> ·
  <a href="#start-here">Workflows</a> ·
  <a href="docs/PAPER_MAP.md">Paper figures &amp; tables</a> ·
  <a href="docs/FINAL_RESULTS.md">Results</a> ·
  <a href="docs/SETUP.md">Installation</a> ·
  <a href="#citation">Citation</a>
</p>

<p align="center">
  <strong>Training-free · 10.36× indexer speedup · 1.39× prefill TTFT speedup</strong><br>
  <sub>DeepSeek-V4-Flash at 256K · B = 512 · vs. exact CSA · 1 H20 for the indexer, 8 H20s for prefill</sub>
</p>

[![Figure 1. At 64K, increasing the candidate budget trades indexer speed for higher recall. Removing ReLU lets 64 weighted heads fold into one query.](assets/figure1.png)](assets/figure1.png)

**Figure 1 · 64K pilot.** Removing the head-wise ReLUs lets us fold 64 queries into one before scanning the keys.
The linear score recovers **77.1%** of the original Top-512 keys directly and **98.9%** with 2,048 candidates.
The V4 implementation accelerates prefill and leaves decoding unchanged.

## Start here

| I want to… | Start with | What I get |
|:---|:---|:---|
| **Capture** model states | [Build the dataset and collect tensors](#capture) | Queries, keys, head weights and exact Top-K |
| **Analyze** retrieval | [Replay the paper or analyze captures](#analysis) | Recall, attention fidelity and mechanism plots |
| **Use the kernel** | [Run Linear Indexer in vLLM](#kernel) | Direct or refined retrieval |
| **Measure speed** | [Benchmark kernels and prefill](#speed) | Layer latency and time to first token (TTFT) |
| **Measure quality** | [Evaluate LongBench-v2 and RULER](#quality) | Paired scores and 95% confidence intervals |

## Quickstart

**No GPU or model weights required.** From the repository root with Python 3.12, Bash and Make:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
bash scripts/reproduce.sh cached
```

Open `figures/` for plots or [downstream_summary.json](results/downstream/downstream_summary.json)
for quality results. To reproduce a single panel, find its command in the [paper map](docs/PAPER_MAP.md).

For model runs, [GPU setup](docs/SETUP.md#gpu-setup) uses `requirements-gpu.txt`,
which includes the replay dependencies. For [CPU tests](docs/SETUP.md#tests), add PyTorch only.

## Capture

Complete [GPU setup](docs/SETUP.md#gpu-setup) first. Use a fresh checkout for new experiments:
`REBUILD=1` allows the selected stages to replace bundled results.

```bash
export V4=/path/to/DeepSeek-V4-Flash-0731
REBUILD=1 bash scripts/reproduce.sh data
REBUILD=1 bash scripts/reproduce.sh dsv4
```

This builds 60 prompts across 12 domains (4K–64K) and collects V4 tensors under `data/dsv4_diverse_capture/`.
For other suites, see [V4 pilot and V3.2](data/README.md#building-captures) or [V4.1 CSA2](capture/dsv41/README.md).

## Analysis

[![Figure 6. V4 retrieval fidelity versus latency and V3.2 proposal quality versus scoring compute.](assets/retrieval_efficiency.png)](assets/retrieval_efficiency.png)

**Figure 6 · Retrieval efficiency.** On V4 at 64K (left), 2,048 candidates recover 99.0% of the exact Top-512 keys and retain 99.5% of compressed-key attention mass. On V3.2 (right), the horizontal axis measures scoring work in single-head scans, not wall-clock time.

| Input | Command |
|:---|:---|
| Bundled results | `make figures` |
| Bundled paired scores | `make downstream` |
| V4 tensors from Capture + PyTorch | `python analysis/mechanism/analyze_diverse.py --data data/dsv4_diverse_capture --out runs/v4-analysis` |

[Attention fidelity](analysis/retrieval/attention_fidelity.py) needs a separate capture with attention outputs.
See [all capture and analysis stages](docs/RESULTS_PROVENANCE.md#run-new-experiments) for prerequisites.

## Kernel

After [GPU setup](docs/SETUP.md#gpu-setup), start a V4 service with direct retrieval:

```bash
export MODEL=/path/to/DeepSeek-V4-Flash-0731
DSV4_TWOSTAGE_DEFAULT_B=512 bash scripts/serve_linear.sh
```

[Fold and score](runtime/linear_stage1_kernel.py) → [Select Top-B](runtime/stage1_topb.py) → [Rerank if B > 512](runtime/fused_stage2_kernel.py)

For refinement, set `DSV4_TWOSTAGE_DEFAULT_B` to `1024` or `2048` (default).
To override individual layers, save this example as `custom.json` at the repository root:

```json
{"default": 512, "per_layer": {"2": 1024, "4": 2048}}
```

Run `DSV4_TWOSTAGE_BUDGET_JSON=custom.json bash scripts/serve_linear.sh`.
Keys are model layer indices. Unlisted layers use the JSON default, then
`DSV4_TWOSTAGE_DEFAULT_B` if the JSON omits it. Paper runs use uniform budgets.
[Dispatch](runtime/twostage_indexer.py) falls back to exact CSA for short prefixes.
Check the fold, Top-B selection and fused reranker on one GPU before benchmarking.
Run from the repository root after [GPU setup](docs/SETUP.md#tests); no checkpoint is needed.

```bash
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=third_party/vllm python -m unittest discover -s tests -v
```

Check that the CUDA tests ran rather than being skipped.

## Speed

[![Figure 7. V4 indexer and prefill speedups over exact CSA at 64K, 128K and 256K.](assets/system_speedup.png)](assets/system_speedup.png)

**Figure 7 · Prefill speedup.** At 256K, direct retrieval (B = 512) speeds up the single-layer indexer by 10.36× on one H20 and reduces time to first token from 36.52 s to 26.25 s on eight H20s.

Run these independently in the [GPU environment](docs/SETUP.md#gpu-setup).
Stop any service using the benchmark GPUs first.

```bash
# Single-layer latency: synthetic inputs, one GPU, no checkpoint.
OUT=runs/kernel bash scripts/run_indexer_sweep.sh

# Single-request TTFT: build prompts only, then benchmark exact and linear services.
export MODEL=/path/to/DeepSeek-V4-Flash-0731
REBUILD=1 bash scripts/reproduce.sh data
python integrations/vllm/overlay/benchmarks/build_dsv4_diverse_capture_dataset.py \
  --model "$MODEL" --ttft
DATA=data/dsv4_ttft.jsonl PREFIX_CACHING=on bash scripts/run_ttft.sh
```

**TTFT inputs differ from the capture suite.** The default 12-domain capture stops at 64K.
`--ttft` uses the same prompt builder and seed to generate one LongBench NarrativeQA
(`books`) prompt at each of 16K, 32K, 64K, 128K and 256K, matching the source IDs in
the [published results](docs/FINAL_RESULTS.md). This keeps the 60 capture prompts intact
and avoids concatenating shorter prompts at 128K and 256K.

The TTFT sweep uses uniform budgets only and ignores any layer map.
Set `BUDGETS="1024 512"` to run a subset of the default `2048 1024 512`.
TTFT uses eight GPUs and a fresh nonce per request. Results go to `results/system/runs/`.
[Plot new timings](docs/SETUP.md#plot-new-timings) · [Timing protocol](docs/REPRODUCIBILITY.md#v4-latency) · [Compare MISA and HISA on V3.2](docs/REPRODUCIBILITY.md#deepseek-v32-proposal-baselines)

## Quality

Install the [evaluation dependencies](docs/SETUP.md#gpu-setup). Start the
[exact](scripts/serve_exact.sh) and [linear](scripts/serve_linear.sh) services with
`MAX_LEN=262657`. Replace the example URLs with your verified endpoints.

```bash
export V4=/path/to/DeepSeek-V4-Flash-0731
export ARM_URLS="exact=http://localhost:8001 B2048=http://localhost:8002 B1024=http://localhost:8003 B512=http://localhost:8004"
REBUILD=1 bash scripts/reproduce.sh downstream
```

The [exporter](evaluation/export_paired_scores.py) combines the main RULER run with
the 128-token VT run and checks that examples and repeats match across methods.
The [aggregator](evaluation/aggregate_downstream.py) averages exact CSA repeats per
example and computes 95% paired bootstrap intervals for RULER and LongBench-v2.
For one service at a time, see [downstream evaluation](docs/REPRODUCIBILITY.md#downstream-quality).

## Citation

If you find Linear Indexer useful in your research, please cite our paper:

```bibtex
@inproceedings{gu2027linear,
  title     = {Linear Indexer: Understanding and Accelerating {DeepSeek} Sparse Attention},
  author    = {Gu, Wangyun and Zhou, Fangyun and Huang, Zhen and Meng, Jintao and Deng, Minwen},
  booktitle = {International Conference on Learning Representations},
  year      = {2027}
}
```

---

[Extended experiments](experiments/README.md) · [JSON producers](docs/RESULTS_PROVENANCE.md#json-and-jsonl-inventory) · [Third-party licenses](docs/THIRD_PARTY.md) · [Apache-2.0](LICENSE)
