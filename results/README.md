# Released results

- `mechanism/`: cached statistics for the mechanism and generalization
  analyses, including the V4.1 CSA2 Table 8/Figure 13 records under `v41/`.
- `retrieval/`: compact retrieval-fidelity aggregates, including the
  sink-excluded compressed-key attention-mass values used by Figure 6(a) and
  Table 16.
- `system/`: V4 single-layer indexer sweeps, matched served-TTFT comparisons,
  and batch-size-1 prefill-profile summaries. The authoritative final TTFT
  records are named `e2e_compare_baseline_vs_final-*.json`; the authoritative
  kernel sweep is the unsuffixed `pareto_B*_tok*_n*.json` grid covering
  8K--256K.
- `baselines/`: V3.2 normalized-compute quality and the 64K appendix latency
  result. `baselines/source/` is a compact, strict-JSON version of the
  per-capture quality cache containing only paper-plotted arms.
- `downstream/`: compact paired scores and their reproducible aggregate.

These files contain analysis inputs and aggregate results, not raw model
generations. See [Results provenance](../docs/RESULTS_PROVENANCE.md) for
the commands that produce each result.

The final V4 kernel records use median CUDA-event latency and identify the
`sharded(d=32,h=8,w=4)` fold plus the local-int32 candidate interface in their
metadata. The final V3.2 latency record is
`baselines/appendix_latency_64k.json`. See `docs/FINAL_RESULTS.md` for compact
human-readable tables.


See the [extended experiment guide](../experiments/README.md) for the V3.2 serving and quality runs, 128K analysis, V4 interventions, V4.1 replay, joint regressions and QSA.
