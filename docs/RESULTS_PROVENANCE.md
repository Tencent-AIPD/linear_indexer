# From public datasets to figures and tables

[Paper map](PAPER_MAP.md) identifies the reader of each result. This page
identifies the producer. Run from the root of a fresh, disposable Linux checkout.
Do not mix checkpoints or reuse a previous run directory.

## Replay without model weights

```bash
python3 -m pip install -r requirements.txt
python3 scripts/check_provenance.py
bash scripts/reproduce.sh cached
```

The inventory expands the patterns below against tracked files and checks the
paper links. Cached replay runs the paired bootstrap, draws the data-driven
figures, checks matched baselines, and prints extended table values. V4 heatmaps
and layer plots go in `figures/v4_diverse/` to avoid colliding with V3.2.
Fig. 1(b) is vector artwork, not a measurement. Typeset tables, plot placement
and other manual presentation steps are not reconstructed by these commands.

## Run new experiments

Use the pinned dependencies and compiled vLLM extension in [GPU setup](SETUP.md#gpu-setup).
Use Python 3.12, Bash, curl, unzip, the Hugging Face CLI, and the appropriate
model licenses and hardware. No weights or raw prompts are redistributed.
Fetch the MATH and LongBench inputs once. The evaluation harness also downloads
LongBench-v2 and RULER sources; see [evaluation setup](REPRODUCIBILITY.md#downstream-quality).
Some upstream tasks require network access during generation.

```bash
bash scripts/fetch_third_party.sh
python3 -m pip install -e third_party/vllm
python3 -m pip install -r requirements-gpu.txt
python3 -m pip install tilelang==0.1.9  # V3.2 kernel baselines only
python3 -m pip install -e "third_party/lm-evaluation-harness[api,hf,ruler]"
python3 -m nltk.downloader punkt_tab
export REBUILD=1 WORK="$PWD/runs/my-first-run"
export V4=/models/DeepSeek-V4-Flash-0731 BASE=/models/DeepSeek-V4-Flash-Base
export V32=/models/DeepSeek-V3.2 V41=/models/DeepSeek-V4.1-Flash
export QSA=/models/Qwen3.8-Flash-Next
bash scripts/reproduce.sh data
```

Each command below is independent once its prerequisites exist. **REBUILD=1
allows replacement of tracked derived results in this checkout**. Raw captures
go under data/ or WORK, not in Git. For V3.2 capture experiments the checkpoint
can be selected independently with CAP32. To reproduce the archived Exp captures
set `export CAP32=/models/DeepSeek-V3.2-Exp` before dsv32 and long32; keep
V32 on the official checkpoint for quality and serving. Record the actual
model and compare dataset hashes before attributing changes to the algorithm.
See [TTFT settings](REPRODUCIBILITY.md#ttft-settings) for cache controls.

```bash
# Prepare presets / tokenizer inputs and capture tensors (TP8).
for step in nonce pilot base dsv4 dsv32; do
    bash scripts/reproduce.sh "$step" || break
done
# V4 kernel grid feeds Fig. 1(a), Fig. 6(a), Fig. 7 and Fig. 15.
bash scripts/reproduce.sh kernel
bash scripts/reproduce.sh pilot-metrics
bash scripts/reproduce.sh diverse-metrics
bash scripts/reproduce.sh proposals
bash scripts/reproduce.sh latency32
bash scripts/reproduce.sh fidelity
bash scripts/reproduce.sh ttft4
bash scripts/reproduce.sh profile
# Supply verified model endpoints and TOKENIZER per the evaluation guide.
export ARM_URLS="exact=http://127.0.0.1:8001 B2048=http://127.0.0.1:8002 B1024=http://127.0.0.1:8003 B512=http://127.0.0.1:8004"
bash scripts/reproduce.sh downstream
# Isolated V4.1 and QSA environments; use separate, writable runtime directories.
bash scripts/reproduce.sh v41
bash scripts/reproduce.sh mechanism
bash scripts/reproduce.sh replay
bash scripts/reproduce.sh qsa
# long32 also reads 64K signatures and matched proposals.
bash scripts/reproduce.sh long32
bash scripts/reproduce.sh inputs32
bash scripts/reproduce.sh quality32
bash scripts/reproduce.sh ttft32
bash scripts/reproduce.sh tables
```

Plot commands use existing results. Latency and floating-point values can vary
across hardware and software versions.
Fresh V4 timing commands plot their own outputs in figures/ or WORK/profile;
`make figures` uses the published TTFT filenames and profiler directory.
Do not run it over a mixture of fresh and published results. For independent
CPU redraws of fresh V4 timings, pass three `--prefill-result B=PATH` arguments
to analysis/system/plot_system_speedup.py and use the new profile directories
as the three --source arguments in Makefile.

## JSON and JSONL inventory

For any stage below use `REBUILD=1 bash scripts/reproduce.sh STAGE`.
The [driver](../scripts/reproduce.sh) contains the exact Python arguments.
Paths below identify the corresponding repository files. New captures include
both runtime manifests and the SHA-256 hashes of their input prompts. Compare
prompt hashes and settings across runs, not timestamps or machine paths.

| Released path | Stage | Producer and prerequisites |
|---|---|---|
| `benchmarks/dsv4/nonce_vocab.json` | `nonce` | build_inputs.py encodes the fixed nonce words and digits with V4 |
| `data/manifests/dsv4_pilot/*.json` | `pilot` | build_dsv4_capture_dataset.py then collect_deepseek_v4_research.py; six LongBench prompts |
| `data/manifests/dsv4_base/*.json` | `base` | same pilot JSONL, Base checkpoint |
| `data/manifests/dsv4_diverse/*.json` | `dsv4` | 12-domain builder, tiered V4 collector and build_inputs.py |
| `data/manifests/dsv32_diverse/*.json` | `dsv32` | same public sources, V3.2 tokenizer and tiered DSA capture |
| `data/manifests/dsv4_attention_fidelity/*.json` | `fidelity` | eq64k attention and CSA capture after dsv4 |
| `data/manifests/v41/*.json` | `v41` | run_v41_12domain.sh all |
| `experiments/dsv32_downstream_prefill/reference/official_v32/*.json` | `reference` | original model metadata; pinned download below |
| `results/mechanism/bsweep_pilot.json` | `pilot-metrics` | plot_bsweep_pilot.py without --plot-only; pilot + kernel |
| `results/mechanism/abs_score.json` | `pilot-metrics` | analyze_abs_score.py |
| `results/mechanism/geometry_metrics.json` | `pilot-metrics` | analyze_fold_geometry.py |
| `results/mechanism/positivity_panels.json` | `pilot-metrics` | plot_positivity_panels.py |
| `results/mechanism/cone_mechanism.json` | `pilot-metrics` | plot_cone_mechanism.py after geometry |
| `results/mechanism/group_contributions.json` | `pilot-metrics` | plot_group_contributions.py after geometry |
| `results/mechanism/corank_metrics.json` | `pilot-metrics` | plot_corank_metrics.py after geometry |
| `results/mechanism/rand_w.json` | `pilot-metrics` | analyze_rand_w.py |
| `results/mechanism/*/metrics.json` | `diverse-metrics` | analyze_diverse.py on base, pilot, dsv4 and dsv32 |
| `results/mechanism/*/fold_abs_metrics.json` | `diverse-metrics` | analyze_diverse_fold_abs.py on the two diverse captures |
| `results/mechanism/generalization_*.json` | `diverse-metrics` | compute_generalization_signatures.py roots --fresh followed by heldout |
| `results/mechanism/v41/*.json` | `v41` | analyze_v41_mechanism_signatures.py |
| `results/retrieval/attention_fidelity_summary.json` | `fidelity` | attention_fidelity.py then summarize_fidelity.py; raw cosines and relative errors remain in WORK/fidelity |
| `results/baselines/source/*.json` | `proposals` | analyze_misa_baseline.py --min-nv 16385 then build_inputs.py baseline |
| `results/baselines/fig6b_quality.json` | `proposals` | summarize_fig6b_quality.py |
| `results/baselines/appendix_latency_64k.json` | `latency32` | run_latency_64k.sh on the books 64K layer-30 capture |
| `results/system/pareto_B*.json` | `kernel` | run_indexer_sweep.sh; six lengths; skip B=4096 at 8K |
| `results/system/e2e_compare_baseline_vs_final-*.json` | `ttft4` | run_ttft.sh on the five `--ttft` books prompts (generated by `ttft4` unless `DATA` is set); fresh comparisons in WORK/ttft4 |
| `results/system/prefill_breakdown_*/*.json` | `profile` | profile_prefill.sh generates three manifests and plot_prefill_breakdown_rerun.py aggregates their CSVs |
| `results/downstream/paired_scores/*.jsonl` | `downstream` | export_paired_scores.py after RULER, VT-128 and LongBench-v2 |
| `results/downstream/downstream_summary.json` | `downstream` | aggregate_downstream.py; use make downstream for scores already provided |
| `results/extended/v32_ttft.json` | `ttft32` | benchmark_ttft.py, same frozen inputs32 dataset for both groups |
| `results/extended/v32_quality.json` | `quality32` | evaluate.py, four arms x two benchmarks after inputs32 |
| `results/extended/v32_128k.json` | `long32` | collect_128k.py → analyze_128k.py → summarize.py |
| `results/extended/v4_groups.json` | `mechanism` | mixed_sign_counterfactual.py after diverse-metrics and v41 |
| `results/extended/mid_alignment.json` | `mechanism` | mid_weight_alignment.py |
| `results/extended/recall_k_sweep_20261110/regressions.json` | `mechanism` | structural_layer_analysis.py, bundle_structural_results.py, recall_k_sweep.py and report_recall_k_sweep.py |
| `results/extended/joint_regressions.json` | `mechanism` | original_signatures_joint.py and report_original_signatures_joint.py on the fresh sweep |
| `results/extended/v41_replay.json` | `replay` | v41_refinement_replay.py after v41 |
| `results/extended/v41_priority.json` | `replay` | v41_priority_retention.py |
| `results/extended/v41_boundary.json` | `replay` | analyze_topk_boundary.py |
| `results/extended/qsa.json` | `qsa` | QSA collect.py and analyze.py |
| `results/extended/qsa_sign.json` | `qsa` | rank_sign.py on the same captures |

Extended stages use [export_results.py](../scripts/export_results.py) to
produce WORK/extended without replacing the published summaries. For example:

```bash
python3 scripts/export_results.py v32_ttft "$WORK"/logs/dsv32_ttft_runs/run_prefill_graph_*/summary.json --out results/extended --check
hf download deepseek-ai/DeepSeek-V3.2 config.json tokenizer_config.json --revision a7e62ac04ecb2c0a54d736dc46601c5606cf10a6 --local-dir "$WORK/reference"
```

Use --check only to verify the same run, not a different GPU measurement.
