# Paper figure and table map

This guide maps the 16 figures and 22 tables in the paper to their code and inputs.

The **primary code** column names the script that owns the plotted values or
table statistics. It does not imply that the script emits the final LaTeX
table: numerical tables are typeset in the paper after checking the script
output. Composite figures are listed one panel at a time when their panels
come from different pipelines.

For upstream commands and JSON producers, see [Results provenance](RESULTS_PROVENANCE.md).

For a quick CPU-only reproduction of all released plots and downstream
statistics, run:

```bash
bash scripts/reproduce.sh cached
```

Run commands from the repository root. For new measurements, follow the
[stage prerequisites](RESULTS_PROVENANCE.md#run-new-experiments) in a fresh checkout.
The [single-layer benchmark](../benchmarks/dsv4/benchmark_single_layer_indexer.py)
uses synthetic FP8 inputs, not the captures used to measure retrieval quality.
Its [8K–256K sweep](../scripts/run_indexer_sweep.sh) supplies Figs. 1(a), 6(a), 7 and 15.

## Figures

| PDF item | Content | Primary code and command | Authoritative input |
|---|---|---|---|
| Fig. 1(a) | Pilot candidate recall and 64K indexer speed | [`plot_bsweep_pilot.py`](../analysis/mechanism/plot_bsweep_pilot.py): `python analysis/mechanism/plot_bsweep_pilot.py --plot-only` | [`bsweep_pilot.json`](../results/mechanism/bsweep_pilot.json) for recall; final 64K [`pareto_B*.json`](../results/system/) records for median latency |
| Fig. 1(b) | Exact 64-to-1 query-fold diagram | No analysis script; the final vector artwork is maintained with the paper source | Equations in the method and the fold in [`linear_stage1_kernel.py`](../runtime/linear_stage1_kernel.py) |
| Fig. 2 | Signed, absolute-value, and unsigned scores by layer | [`plot_abs_score.py`](../analysis/mechanism/plot_abs_score.py): `python analysis/mechanism/plot_abs_score.py` | [`abs_score.json`](../results/mechanism/abs_score.json) |
| Fig. 3 | Head sign polarization and Top-512 sign retention | [`plot_positivity_panels.py`](../analysis/mechanism/plot_positivity_panels.py): `python analysis/mechanism/plot_positivity_panels.py --plot-only` | [`positivity_panels.json`](../results/mechanism/positivity_panels.json) |
| Fig. 4 | Key cone, cone-axis alignment, and head-weight signs | [`plot_cone_mechanism.py`](../analysis/mechanism/plot_cone_mechanism.py): `python analysis/mechanism/plot_cone_mechanism.py --plot-only` | [`cone_mechanism.json`](../results/mechanism/cone_mechanism.json) |
| Fig. 5 | PD/ND score contributions and intervention controls | [`plot_group_contributions.py`](../analysis/mechanism/plot_group_contributions.py): `python analysis/mechanism/plot_group_contributions.py --plot-only` | [`group_contributions.json`](../results/mechanism/group_contributions.json) |
| Fig. 6(a) | V4 retrieval/attention fidelity versus median indexer latency | [`plot_pareto.py`](../analysis/retrieval/plot_pareto.py): `python analysis/retrieval/plot_pareto.py` | final 64K [`pareto_B*.json`](../results/system/) plus the sink-excluded Table 16 fidelity values |
| Fig. 6(b) | V3.2 proposal IoU versus normalized scoring compute | [`analyze_misa_baseline.py`](../analysis/retrieval/analyze_misa_baseline.py): `python analysis/retrieval/analyze_misa_baseline.py --plot-only` | [`misa_baseline_matched.json`](../results/baselines/source/misa_baseline_matched.json) |
| Fig. 7 | V4 indexer-kernel and served-prefill speedups | [`plot_system_speedup.py`](../analysis/system/plot_system_speedup.py): `python analysis/system/plot_system_speedup.py` | final V4 [`pareto_B*.json`](../results/system/) and three `e2e_compare_baseline_vs_final-*.json` files |
| Fig. 8 | Per-layer weight-pairing interventions | [`analyze_rand_w.py`](../analysis/mechanism/analyze_rand_w.py): `python analysis/mechanism/analyze_rand_w.py --plot-only` | [`rand_w.json`](../results/mechanism/rand_w.json) |
| Fig. 9 | PD/ND rank correlation and Top-512 overlap | [`plot_corank_metrics.py`](../analysis/mechanism/plot_corank_metrics.py): `python analysis/mechanism/plot_corank_metrics.py --plot-only` | [`corank_metrics.json`](../results/mechanism/corank_metrics.json) |
| Fig. 10 | V4 direct recall by domain and context length | [`analyze_diverse.py`](../analysis/mechanism/analyze_diverse.py): `python analysis/mechanism/analyze_diverse.py --plot-only` | `data/dsv4_diverse_capture/`; cached values in [`v4_diverse/metrics.json`](../results/mechanism/v4_diverse/metrics.json) |
| Fig. 11 | V4 domain consistency by layer | [`analyze_diverse.py`](../analysis/mechanism/analyze_diverse.py): same run as Fig. 10 | `data/dsv4_diverse_capture/`; cached values in [`v4_diverse/metrics.json`](../results/mechanism/v4_diverse/metrics.json) |
| Fig. 12 | V3.2 domain consistency by layer | [`regen_figs_top2048.py`](../analysis/mechanism/regen_figs_top2048.py): `python analysis/mechanism/regen_figs_top2048.py` | [`v32/metrics.json`](../results/mechanism/v32/metrics.json) |
| Fig. 13 | V4.1 domain consistency by layer, separating full-scan and hierarchical reindex layers | [`plot_v41_mechanism_from_cache.py`](../capture/dsv41/plot_v41_mechanism_from_cache.py): `python capture/dsv41/plot_v41_mechanism_from_cache.py` | [`mechanism_signatures_v41.json`](../results/mechanism/v41/mechanism_signatures_v41.json) |
| Fig. 14 | V3.2 baseline comparison by layer | [`analyze_misa_baseline.py`](../analysis/retrieval/analyze_misa_baseline.py): `python analysis/retrieval/analyze_misa_baseline.py --plot-only` | [`misa_baseline_matched.json`](../results/baselines/source/misa_baseline_matched.json) |
| Fig. 15 | V4 single-layer latency on synthetic inputs (median CUDA-event time) | [`plot_pareto_sweep.py`](../analysis/system/plot_pareto_sweep.py): `python analysis/system/plot_pareto_sweep.py`; regenerate timings with `REBUILD=1 bash scripts/reproduce.sh kernel` | final 8K--256K V4 [`pareto_B*.json`](../results/system/) |
| Fig. 16 | Batch-size-1 prefill GPU busy-time composition | [`plot_prefill_breakdown_rerun.py`](../analysis/system/plot_prefill_breakdown_rerun.py): use the command in `make figures` | profiler CSVs/manifests in [`prefill_breakdown_bs1_20260907_163134/`](../results/system/prefill_breakdown_bs1_20260907_163134/) |

## Tables

| PDF item | Content | Primary code and command | Authoritative input/result |
|---|---|---|---|
| Table 1 | Served V3.2 TTFT | [run_ttft.sh](../experiments/dsv32_ttft/run_ttft.sh) | [v32_ttft.json](../results/extended/v32_ttft.json) |
| Table 2 | Main RULER and LongBench-v2 results | [`aggregate_downstream.py`](../evaluation/aggregate_downstream.py): `python evaluation/aggregate_downstream.py` | paired scores in [`results/downstream/paired_scores/`](../results/downstream/paired_scores/) and [`downstream_summary.json`](../results/downstream/downstream_summary.json) |
| Table 3 | V3.2 downstream quality | [run_eval.sh](../experiments/dsv32_downstream_prefill/run_eval.sh) | [v32_quality.json](../results/extended/v32_quality.json) |
| Table 4 | Capture sets, lengths, layer counts, and roles | [`collect_deepseek_v4_research.py`](../integrations/vllm/overlay/benchmarks/collect_deepseek_v4_research.py) covers V4/V3.2; [`collect_v41_csa.py`](../capture/dsv41/collect_v41_csa.py) covers V4.1 | provenance and counts in [`data/manifests/`](../data/manifests/), including the V4.1 [`manifest.json`](../data/manifests/v41/manifest.json) |
| Table 5 | V4 selective ReLU removal | [mixed_sign_counterfactual.py](../experiments/mechanism/mixed_sign_counterfactual.py) | [v4_groups.json](../results/extended/v4_groups.json) |
| Table 6 | V4 mechanism signatures by context length | [`compute_generalization_signatures.py`](../analysis/mechanism/compute_generalization_signatures.py): `python analysis/mechanism/compute_generalization_signatures.py report` | [`generalization_signatures.json`](../results/mechanism/generalization_signatures.json) |
| Table 7 | V4 Base versus 0731 mechanism signatures | [`compute_generalization_signatures.py`](../analysis/mechanism/compute_generalization_signatures.py): compute roots `base` and `pilot`, then aggregate the matching 64K rows | [`generalization_signatures.json`](../results/mechanism/generalization_signatures.json) |
| Table 8 | Architecture settings and six mechanism signatures across V4 CSA, V3.2 DSA, and V4.1 CSA2; V4.1 is also split into full-scan and reindex groups | [`compute_generalization_signatures.py`](../analysis/mechanism/compute_generalization_signatures.py) owns the V4/V3.2 columns; [`analyze_v41_mechanism_signatures.py`](../capture/dsv41/analyze_v41_mechanism_signatures.py) owns the V4.1 columns | [`generalization_signatures.json`](../results/mechanism/generalization_signatures.json) and V4.1 [`mechanism_summary_v41.json`](../results/mechanism/v41/mechanism_summary_v41.json); generated V4.1 LaTeX rows in [`table5_v41_rows.tex`](../results/mechanism/v41/table5_v41_rows.tex) |
| Table 9 | 128K DSA signatures and long prefixes | [analyze_128k.py](../experiments/dsv32_analysis_128k/analyze_128k.py) → [summarize.py](../experiments/dsv32_analysis_128k/summarize.py): `REBUILD=1 bash scripts/reproduce.sh long32` | [v32_128k.json](../results/extended/v32_128k.json) |
| Table 10 | L24 joint source and reindex replay | [v41_refinement_replay.py](../experiments/mechanism/v41_refinement_replay.py) | [v41_replay.json](../results/extended/v41_replay.json) |
| Table 11 | Five-signature joint regression | [report_original_signatures_joint.py](../experiments/mechanism/report_original_signatures_joint.py) | [joint_regressions.json](../results/extended/joint_regressions.json) |
| Table 12 | L24 priority retention | [v41_priority_retention.py](../experiments/mechanism/v41_priority_retention.py) | [v41_priority.json](../results/extended/v41_priority.json) |
| Table 13 | QSA proposal and selective restoration | [analyze.py](../experiments/qsa_capture/analyze.py) and [rank_sign.py](../experiments/qsa_capture/analysis_tools/rank_sign.py): `REBUILD=1 bash scripts/reproduce.sh qsa` | [qsa.json](../results/extended/qsa.json) and [qsa_sign.json](../results/extended/qsa_sign.json) |
| Table 14 | Budget-dependent dispatch thresholds | [`twostage_indexer.py`](../runtime/twostage_indexer.py), especially `_EXACT_MAX_ENTRIES`; thresholds are selected from the sweep run by [`run_indexer_sweep.sh`](../scripts/run_indexer_sweep.sh) | V4 [`pareto_B*.json`](../results/system/) |
| Table 15 | V4 pilot and V3.2 candidate coverage | [`plot_bsweep_pilot.py`](../analysis/mechanism/plot_bsweep_pilot.py) owns the V4 block; [`analyze_misa_baseline.py`](../analysis/retrieval/analyze_misa_baseline.py) runs the [separate V3.2 sweep](#table-15-v32-coverage) | [`bsweep_pilot.json`](../results/mechanism/bsweep_pilot.json), V3.2 captures in `data/dsv32_diverse_capture/` |
| Table 16 | V4 set recall, sink-excluded retained compressed-key mass, and output fidelity | [`attention_fidelity.py`](../analysis/retrieval/attention_fidelity.py): `REBUILD=1 bash scripts/reproduce.sh fidelity` | `data/dsv4_attention_fidelity_capture/`; released aggregate [`attention_fidelity_summary.json`](../results/retrieval/attention_fidelity_summary.json); aggregate with [`summarize_fidelity.py`](../analysis/retrieval/summarize_fidelity.py) |
| Table 17 | Matched V3.2 proposal quality and normalized compute | [`summarize_fig6b_quality.py`](../benchmarks/dsv32/summarize_fig6b_quality.py): `python benchmarks/dsv32/summarize_fig6b_quality.py --strict --check-only` | [`misa_baseline_matched.json`](../results/baselines/source/misa_baseline_matched.json) to [`fig6b_quality.json`](../results/baselines/fig6b_quality.json) |
| Table 18 | V3.2 64K latency through final Top-2048 | [`benchmark_all.py`](../benchmarks/dsv32/benchmark_all.py), via [run_latency_64k.sh](../benchmarks/dsv32/run_latency_64k.sh): `REBUILD=1 bash scripts/reproduce.sh latency32` | V3.2 64K tensor capture; final archived result [`appendix_latency_64k.json`](../results/baselines/appendix_latency_64k.json) |
| Table 19 | Absolute single-request TTFT and speedup | [`benchmark_e2e_server.py`](../benchmarks/dsv4/benchmark_e2e_server.py), orchestrated by [`run_ttft.sh`](../scripts/run_ttft.sh) | three final `e2e_compare_baseline_vs_final-*.json` records in [`results/system/`](../results/system/) |
| Table 20 | Full downstream aggregate and paired confidence intervals | [`aggregate_downstream.py`](../evaluation/aggregate_downstream.py): `python evaluation/aggregate_downstream.py` | paired scores in [`results/downstream/paired_scores/`](../results/downstream/paired_scores/) and [`downstream_summary.json`](../results/downstream/downstream_summary.json) |
| Table 21 | V3.2 RULER by task | [summarize.py](../experiments/dsv32_downstream_prefill/summarize.py) | [v32_quality.json](../results/extended/v32_quality.json) |
| Table 22 | Per-task RULER scores at 32K--256K | [`aggregate_downstream.py`](../evaluation/aggregate_downstream.py): `python evaluation/aggregate_downstream.py` | [`ruler_paired_scores.jsonl`](../results/downstream/paired_scores/ruler_paired_scores.jsonl) and [`downstream_summary.json`](../results/downstream/downstream_summary.json) |

## Table 15: V3.2 coverage

Use the V3.2 captures and PyTorch for this sweep. The direct arm uses prefixes
with at least 2,048 visible keys. Each refined arm reports non-saturated rows
separately from rows covered by its entire candidate budget.

```bash
python analysis/retrieval/analyze_misa_baseline.py --min-nv 0 \
  --output runs/table15/proposals.json --figure-dir runs/table15/figures
```

Figs. 6(b) and 14 and Table 17 instead use the same rows across budgets
(`--min-nv 16385`). Use `REBUILD=1 bash scripts/reproduce.sh proposals` to
regenerate their compact cache.

## Algorithm and implementation correspondence

Although it is not a figure or table, Algorithm 1 is implemented by
[`runtime/twostage_indexer.py`](../runtime/twostage_indexer.py). Its three
computational stages are separated into:

- [`linear_stage1_kernel.py`](../runtime/linear_stage1_kernel.py): the folded
  one-head global scan;
- [`stage1_topb.py`](../runtime/stage1_topb.py): candidate Top-$B$ and final
  Top-$K$ selection; and
- [`fused_stage2_kernel.py`](../runtime/fused_stage2_kernel.py): exact
  64-head nonlinear reranking over the shortlist.

## Data-generation chain

The tensor captures consumed by the mechanism analyses are built through the
small vLLM overlay under
[`integrations/vllm/overlay/`](../integrations/vllm/overlay/). The principal
entry points are:

- [`build_dsv4_capture_dataset.py`](../integrations/vllm/overlay/benchmarks/build_dsv4_capture_dataset.py)
  for the six-prompt pilot;
- [`build_dsv4_diverse_capture_dataset.py`](../integrations/vllm/overlay/benchmarks/build_dsv4_diverse_capture_dataset.py)
  for the 12-domain suites;
- [`collect_deepseek_v4_research.py`](../integrations/vllm/overlay/benchmarks/collect_deepseek_v4_research.py)
  for captured model states; and
- `run_dsv4_diverse_capture_h20.sh` and `run_dsv32_diverse_capture_h20.sh`
  in the same directory for the exact paper grids.

The V4.1 CSA2 capture is intentionally isolated under
[`capture/dsv41/`](../capture/dsv41/), because it uses a separate pinned vLLM
V4.1 development revision. Its end-to-end entry point is
[`run_v41_12domain.sh`](../capture/dsv41/run_v41_12domain.sh); the `mechanism`
stage generates the V4.1 columns of Table 8 and the records behind Figure 13.
The production hierarchical candidate mask is retained for reindex layers.

Table 9 uses the [shared prompt builder](../integrations/vllm/overlay/benchmarks/build_dsv4_diverse_capture_dataset.py)
with the V3.2 tokenizer and reuses the [signature](../analysis/mechanism/compute_generalization_signatures.py)
and [proposal](../analysis/retrieval/analyze_misa_baseline.py) functions at 128K.
For Table 13, [QSA](../experiments/qsa_capture/build_dataset.py) uses the
[V4.1 packing functions](../capture/dsv41/build_v41_12domain_64k.py) with its own
tokenizer. The smoke test uses 8K tokens; the full capture uses 64K.

Raw downstream reproduction uses
[`run_ruler_all.sh`](../evaluation/run_ruler_all.sh),
[`run_ruler_vt_control.sh`](../evaluation/run_ruler_vt_control.sh), and
[`run_longbench2_all.sh`](../evaluation/run_longbench2_all.sh). The exact task
changes are in
[`lm-evaluation-harness.patch`](../integrations/lm_eval/lm-evaluation-harness.patch).
[`export_paired_scores.py`](../evaluation/export_paired_scores.py) converts
the prompt-bearing lm-eval logs into the compact, text-free score records
used by Tables 2, 20, and 22.

See the [extended experiment guide](../experiments/README.md) for the V3.2 serving and quality runs, 128K analysis, V4 interventions, V4.1 replay, joint regressions and QSA.
