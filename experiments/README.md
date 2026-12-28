# Extended experiments

Run from the repository root. Start with [setup](../docs/REPRODUCIBILITY.md)
and the [paper map](../docs/PAPER_MAP.md). Run `python experiments/check_tables.py`
without GPUs to check published aggregates against the included summaries.
This does not rerun inference. Raw prompts, model weights, per-token tensors,
logs and full third-party checkouts are not distributed.

Run the CPU suites in separate interpreters with PyTorch and NumPy installed.
The explicit path selects each experiment's own sitecustomize module.

```bash
python -m pip install -r requirements.txt torch
for suite in dsv32_capture_128k dsv32_downstream_prefill dsv32_ttft mechanism qsa_capture qsa_capture/analysis_tools; do
    d="experiments/$suite"
    CUDA_VISIBLE_DEVICES="" PYTHONPATH="$PWD/$d" python -B -m unittest discover -s "$d" || exit 1
done
```

## DeepSeek-V3.2 serving

Use the pinned vLLM and TransArch dependencies from the repository setup.
Use a separate harness environment for dataset preparation if needed.
Set MODEL to the official V3.2 checkpoint and DATASET to a writable JSONL
path outside the checkout. Set WORK to a fresh absolute output directory.
The bundled prompt encoding reference is from deepseek-ai/DeepSeek-V3.2
(revision a7e62ac04ecb2c0a54d736dc46601c5606cf10a6); retain the adjacent
MIT notice. Both launchers share the selector in `benchmarks/dsv32/benchmark_all.py`
and the validation utilities in `dsv32_downstream_prefill/`. Use the launchers
to select the correct serving hook; no manual PYTHONPATH setup is needed.

```bash
export MODEL DATASET WORK
: "${MODEL:?}" "${DATASET:?}" "${WORK:?}"
python experiments/dsv32_downstream_prefill/build_dataset.py --model "$MODEL" --output "$DATASET"
T=experiments/dsv32_ttft/run_ttft.sh
OUT="$WORK/smoke" bash "$T" smoke
OUT="$WORK/timing" bash "$T" run
E=experiments/dsv32_downstream_prefill/run_eval.sh
OUT="$WORK/lb2" BENCHMARK=longbench2 bash "$E" run
OUT="$WORK/ruler" BENCHMARK=ruler LENGTH_LABEL=131072 bash "$E" run
```

Table 1 combines two runs (MISA/HISA and exact/Linear) with the same dataset
SHA-256: `6c22261e1dcdc7caae08b3cf9eb16da25cf4fad79b52a53566fad314868138d6`.
Use prefill graphs, 2048-token chunks, 512 indexer rows and median TTFT
over three trials after two warmups. Each request uses a fresh nonce prefix
to prevent reuse. See [TTFT settings](../docs/REPRODUCIBILITY.md#ttft-settings). The legacy profile name `table10` identifies the
baseline kernels, not the current table number. For quality, keep native
decoding. The original exact LongBench-v2 reference was collected separately;
the launcher includes exact DSA for a fresh comparison. Check 316 matched
LongBench-v2 examples and 13 RULER tasks with 50 examples each at 128K.

## Capture and analysis

* V3.2 128K: supply LongBench and Hendrycks math inputs as specified in
  `dsv32_capture_128k/build_dataset.py`. Check the checkpoint explicitly
  (default `models/DeepSeek-V3.2`; for archived Exp captures, set
  `MODEL=models/DeepSeek-V3.2-Exp`). Use a fresh `OUT` for each checkpoint. Run
  `bash experiments/dsv32_capture_128k/run_capture_128k.sh all`, then
  `python experiments/dsv32_analysis_128k/analyze_128k.py --capture-root "$CAP" --scratch "$SCRATCH" --out "$RESULTS"`
  and `python experiments/dsv32_analysis_128k/summarize.py --results "$RESULTS"`.
* V4/V4.1: run the following after obtaining the corresponding captures.
  Set D to a fresh results directory. Keep the same query population when
  comparing interventions; the fixed-pool analysis uses more than 4096 visible entries.
  Use `v41_refinement_replay.py`, `v41_priority_retention.py` and
  `analyze_topk_boundary.py` for the separate replay and boundary studies.
* QSA: use a separate vLLM 0.33.0 environment. Inspect paths in
  `qsa_capture/run_qsa.sh` before running its setup, check, build, smoke,
  capture and analyze stages in order. The smoke test uses 8K tokens;
  the full Qwen3.8-Flash-Next capture uses 64K prompts and 8K prefill chunks.
  Run `qsa_capture/analysis_tools/rank_sign.py` on the capture directory.
  This is a diagnostic, not a DeepSeek serving result.

```bash
M=experiments/mechanism
python "$M/mixed_sign_counterfactual.py" --capture-root "$V4" --dataset v4diverse --signatures results/mechanism/generalization_signatures.json --out "$D/v4diverse_selective_relu"
python "$M/mixed_sign_counterfactual.py" --capture-root "$V41" --dataset v41 --signatures results/mechanism/v41/mechanism_signatures_v41.json --out "$D/v41_selective_relu"
python "$M/recall_k_sweep.py" --results "$D" --out "$D/recall_k_sweep_20261110"
python "$M/original_signatures_joint.py" --results "$D" --out "$D/joint"
python "$M/report_original_signatures_joint.py" --root "$D/joint" --previous results/extended
```

The dated regression directory is retained for the report's alignment check.
Use fresh output directories when changing code: capture and analysis manifests validate source hashes.
