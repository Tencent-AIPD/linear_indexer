#!/usr/bin/env bash
# Run one stage at a time from a disposable checkout. See docs/RESULTS_PROVENANCE.md.
set -euo pipefail
cd "$(dirname "$0")/.."
stage=${1:?Choose a stage from docs/RESULTS_PROVENANCE.md}
w=${WORK:-$PWD/runs/reproduce}
[[ "$w" == /* ]] || { echo "WORK must be absolute" >&2; exit 2; }
if [[ "$stage" != cached && ${REBUILD:-0} != 1 ]]; then
    echo 'Use a disposable checkout and REBUILD=1: stages replace derived files.' >&2
    exit 2
fi
py=${PYTHON_BIN:-python3}
export PYTHON_BIN="$py" PYTHON="$py" PY="$py"
export MPLBACKEND=Agg
bench=third_party/vllm/benchmarks
a=analysis/mechanism
e=experiments
m=$e/mechanism
d=$w/mechanism
r=results/mechanism
v4=$PWD/data/dsv4_diverse_capture
v41=$PWD/data/dsv41_linear_indexer_capture
pilot=$PWD/data/dsv4_64k_capture_pilot_v2
s=$r/generalization_signatures.json
s41=$r/v41/mechanism_signatures_v41.json
mkdir -p "$w" figures "$r" results/system results/baselines/source results/retrieval
pack() { "$py" scripts/export_results.py "$@" --out "$w/extended"; }
one() {
    if [[ $# != 1 || ! -e "$1" ]]; then echo "Expected exactly one file: $*" >&2; return 2; fi
    echo "$1"
}
case "$stage" in
cached)
    make downstream figures PYTHON="$py"
    "$py" benchmarks/dsv32/summarize_fig6b_quality.py --strict --check-only
    "$py" "$e/check_tables.py"
    ;;
data)
    if [[ ! -s data/longbench_data.zip ]]; then
        curl -fL https://huggingface.co/datasets/ZAI-ORG/LongBench/resolve/main/data.zip -o "$w/longbench.zip"
        unzip -tq "$w/longbench.zip"
        mv "$w/longbench.zip" data/longbench_data.zip
    fi
    hf download EleutherAI/hendrycks_math --repo-type dataset --local-dir data/math_hendrycks
    ;;
nonce)
    "$py" scripts/build_inputs.py nonce --input "${V4:?}" --output benchmarks/dsv4/nonce_vocab.json
    ;;
pilot|base)
    model=${V4:?Set V4 to Flash-0731}
    out=$pilot
    if [[ "$stage" == base ]]; then model=${BASE:?Set BASE}; out=$PWD/data/dsv4_base_64k_capture; fi
    input=data/dsv4_64k_capture.jsonl
    if [[ "$stage" == pilot ]]; then
        "$py" "$bench/build_dsv4_capture_dataset.py" --model "$V4" --output "$input" --local-files-only
    fi
    PYTHONPATH="$PWD/third_party/vllm" "$py" "$bench/collect_deepseek_v4_research.py" \
        --model "$model" --dataset "$input" --output-dir "$out"
    ;;
dsv4|dsv32)
    if [[ "$stage" == dsv4 ]]; then model=${V4:?}; else model=${CAP32:-${V32:?}}; fi
    MODEL="$model" bash "$bench/run_${stage}_diverse_capture_h20.sh" all
    "$py" scripts/build_inputs.py "$stage" --output "data/${stage}_diverse_capture/suite.json"
    ;;
v41)
    MODEL="${V41:?}" OUT="$v41" bash capture/dsv41/run_v41_12domain.sh all
    mkdir -p "$r/v41"
    cp "$v41"/analysis/mechanism_signatures/mechanism_{signatures,summary}_v41.json "$r/v41/"
    ;;
fidelity)
    cap=$PWD/data/dsv4_attention_fidelity_capture
    MODEL="${V4:?}" OUT="$cap" bash "$bench/run_dsv4_attn_fidelity_capture_h20.sh" eq64k
    "$py" analysis/retrieval/attention_fidelity.py --csa-dir "$cap" --length 65536 --out "$w/fidelity"
    "$py" analysis/retrieval/summarize_fidelity.py "$w/fidelity/attention_fidelity.json" \
        --output results/retrieval/attention_fidelity_summary.json
    "$py" analysis/retrieval/plot_pareto.py
    ;;
pilot-metrics)
    for f in analyze_abs_score analyze_fold_geometry plot_positivity_panels plot_cone_mechanism \
             plot_group_contributions plot_corank_metrics analyze_rand_w plot_bsweep_pilot; do
        "$py" "$a/$f.py"
    done
    ;;
diverse-metrics)
    for name in base_64k r731_64k v4_diverse v32; do
        case "$name" in
            base_64k) cap=data/dsv4_base_64k_capture ;;
            r731_64k) cap=$pilot ;;
            v4_diverse) cap=$v4 ;;
            v32) cap=data/dsv32_diverse_capture ;;
        esac
        "$py" "$a/analyze_diverse.py" --data "$cap" --out "$r/$name"
        if [[ "$name" == v4_diverse || "$name" == v32 ]]; then
            "$py" "$a/analyze_diverse_fold_abs.py" --data "$cap" --out "$r/$name"
        fi
    done
    "$py" "$a/compute_generalization_signatures.py" roots --fresh v4diverse pilot base v32
    "$py" "$a/compute_generalization_signatures.py" heldout
    "$py" "$a/compute_generalization_signatures.py" report
    ;;
proposals)
    "$py" analysis/retrieval/analyze_misa_baseline.py --min-nv 16385 --output "$w/proposals.json"
    "$py" scripts/build_inputs.py baseline --input "$w/proposals.json" \
        --output results/baselines/source/misa_baseline_matched.json
    "$py" benchmarks/dsv32/summarize_fig6b_quality.py
    ;;
latency32)
    out="$w/latency32/appendix_latency_64k.json"
    OUTPUT="$out" bash benchmarks/dsv32/run_latency_64k.sh
    cp "$out" results/baselines/appendix_latency_64k.json ;;
kernel) OUT="$PWD/results/system" bash scripts/run_indexer_sweep.sh ;;
profile) MODEL="${V4:?}" RUN_DIR="$w/profile" bash scripts/profile_prefill.sh ;;
ttft4)
    if [[ -z "${DATA:-}" ]]; then
        DATA="$PWD/data/dsv4_ttft.jsonl"
        "$py" integrations/vllm/overlay/benchmarks/build_dsv4_diverse_capture_dataset.py \
            --model "${V4:?}" --ttft --output "$DATA"
    fi
    DATA="$DATA" MODEL="${V4:?}" RESULT_DIR="$w/ttft4" bash scripts/run_ttft.sh
    args=()
    for b in 512 1024 2048; do
        file=$(one "$w/ttft4/e2e_compare_baseline_vs_linear-B${b}_"*.json)
        args+=(--prefill-result "$b=$file")
    done
    "$py" analysis/system/plot_system_speedup.py "${args[@]}"
    ;;
downstream)
    export TOKENIZER=${V4:?}
    : "${ARM_URLS:?Set four verified endpoints; see docs/REPRODUCIBILITY.md}"
    for f in run_ruler_all run_ruler_vt_control run_longbench2_all; do bash "evaluation/$f.sh"; done
    raw=results/downstream/runs
    "$py" evaluation/export_paired_scores.py --ruler-root "$raw/ruler" --ruler-vt-root "$raw/ruler-vt-128" \
        --longbench-root "$raw/longbench2" --output-dir results/downstream/paired_scores
    "$py" evaluation/aggregate_downstream.py
    ;;
mechanism)
    mkdir -p "$d"
    "$py" "$m/mid_weight_alignment.py" --signatures "$s" --out "$d/mid.json"
    pack mid_alignment "$d/mid.json"
    for ds in v4diverse v41; do
        cap=$v4; sig=$s
        if [[ "$ds" == v41 ]]; then cap=$v41; sig=$s41; fi
        args=(--capture-root "$cap" --signatures "$sig" --dataset "$ds")
        "$py" "$m/mixed_sign_counterfactual.py" "${args[@]}" --out "$d/${ds}_selective_relu"
        "$py" "$m/structural_layer_analysis.py" "${args[@]}" --out "$d/${ds}_structure"
    done
    pack v4_groups "$d/v4diverse_selective_relu/summary.json"
    sweep=$d/recall_k_sweep_20261110
    "$py" "$m/bundle_structural_results.py" --results "$d" --datasets v4diverse v41
    "$py" "$m/recall_k_sweep.py" --results "$d" --out "$sweep"
    "$py" "$m/report_recall_k_sweep.py" --root "$sweep" --previous "$d"
    pack regressions "$sweep/regressions.json"
    "$py" "$m/original_signatures_joint.py" --results "$d" --out "$d/joint"
    "$py" "$m/report_original_signatures_joint.py" --root "$d/joint" --previous "$d" --signatures-dir "$r"
    pack joint_regressions "$d/joint/joint_regressions.json"
    ;;
replay)
    for pair in v41_refinement_replay:v41_replay v41_priority_retention:v41_priority analyze_topk_boundary:v41_boundary; do
        key=${pair#*:}
        "$py" "$m/${pair%:*}.py" --capture-root "$v41" --out "$w/$key"
        pack "$key" "$w/$key/summary.json"
    done
    ;;
long32)
    MODEL="${CAP32:-${V32:?}}" OUT="$w/cap32" bash "$e/dsv32_capture_128k/run_capture_128k.sh" all
    cap=$(one "$w/cap32/runs/"*_all/captures)
    "$py" "$e/dsv32_analysis_128k/analyze_128k.py" --capture-root "$cap" --scratch "$w/scratch" --out "$w/long32"
    "$py" "$e/dsv32_analysis_128k/summarize.py" --results "$w/long32"
    pack v32_128k "$w/long32/summary.json"
    ;;
qsa)
    export OUT="$w/qsa" MODEL="${QSA:?}" QSA_RUNTIME_ROOT="${QSA_RUNTIME_ROOT:-$w/qsa_runtime}"
    for step in setup check build smoke capture analyze; do bash "$e/qsa_capture/run_qsa.sh" "$step"; done
    "${QSA_PYTHON:-$QSA_RUNTIME_ROOT/venv/bin/python}" "$e/qsa_capture/analysis_tools/rank_sign.py" \
        --capture "$OUT/captures" --output "$OUT/rank"
    pack qsa "$OUT/analysis/summary.json"
    pack qsa_sign "$OUT/rank/summary.json"
    ;;
inputs32|quality32|ttft32)
    export MODEL="${V32:?}" DATASET="$w/dataset.jsonl" LOG_DIR="$w/logs"
    export TMPDIR="$w/tmp" TRITON_CACHE_DIR="$w/triton" VLLM_CACHE_ROOT="$w/vllm_cache"
    mkdir -p "$TMPDIR"
    E=$e/dsv32_downstream_prefill
    if [[ "$stage" == inputs32 ]]; then
        "${DATA_PYTHON_BIN:-$py}" "$E/build_dataset.py" --model "$MODEL" --output "$DATASET"
    elif [[ "$stage" == quality32 ]]; then
        export OUT="$w/quality32" REPEAT=1
        bash "$E/run_eval.sh" gpu-check
        BENCHMARK=longbench2 bash "$E/run_eval.sh" run
        BENCHMARK=ruler LENGTH_LABEL=131072 bash "$E/run_eval.sh" run
        pack v32_quality "$OUT"/runs/*_r1_{longbench2,ruler_131072}/summary.json
    else
        export OUT="$w/timing32"
        T=$e/dsv32_ttft/run_ttft.sh
        bash "$T" gpu-check
        METHODS="misa_h8 hisa_b128_m64" bash "$T" run
        METHODS="exact_dsa linear_direct_b2048" bash "$T" run
        pack v32_ttft "$LOG_DIR"/dsv32_ttft_runs/run_prefill_graph_*/summary.json
    fi
    ;;
tables) "$py" "$e/check_tables.py" --root "$w/extended" ;;
*) echo "Unknown stage: $stage" >&2; exit 2 ;;
esac
