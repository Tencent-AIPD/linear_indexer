# Reproducibility protocol

For new runs, use the revisions in [Third-party dependencies](THIRD_PARTY.md),
the integration patches, and `runtime/`. Git metadata in benchmark records
describes the measurement environment, not a checkout target.

## Models and retrieval settings

- **DeepSeek-V4-Flash-0731 (primary):** 21 CSA layers, 64 indexer heads,
  head dimension 128, 4:1 key compression, final budget `K=512`.
- **DeepSeek-V3.2 (cross-model/baselines):** 61 DSA indexer layers,
  uncompressed indexed tokens, final budget `K=2048`.
- **DeepSeek-V4.1-Flash (cross-model):** 8 CSA2 scorer layers, 32 indexer
  heads, final budget `K=512`, with four full-scan layers and four
  hierarchical reindex layers. Reuse-only layers do not invoke an indexer.
- V4 candidate analyses cover `B={512,1024,2048,4096}`. Served TTFT and
  downstream evaluations use `B={512,1024,2048}`.
- For V4, `B=512` is direct linear retrieval. `B>K` uses linear Top-B proposal
  followed by the original nonlinear scorer on the shortlist.
- Linear retrieval is used when the number of visible CSA entries satisfies
  `S > S_min`, with `S_min={0,2048,4096}` for
  `B={512,1024,2048}`, respectively.

The public runtime patches prefill only. Decode and mixed
prefill/decode batches always call the unmodified vLLM implementation.

## Capture protocol

Manifests under `data/manifests/` record model identifiers, prompt IDs,
lengths, tensor parallelism, KV-cache type, and capture mode. Capture scripts
live in `integrations/vllm/overlay/benchmarks/` and are applied by
`scripts/fetch_third_party.sh`.

Capture analysis uses prepared post-RoPE query/key representations, learned
per-query head weights, visible-entry counts, and production Top-K indices.
Capture files are model-derived and large, so this release provides manifests
and hashes rather than redistributing tensors.

### DeepSeek-V4.1 CSA2

The V4.1 experiment uses a separate vLLM development revision pinned by
[`capture/dsv41/setup_env.sh`](../capture/dsv41/setup_env.sh). It records 12
matched 64K domain prompts at scorer layers 2, 8, 14, 20, 24, 28, 32, and 36.
For reindex layers, the mechanism analysis retains the production hierarchical
candidate pool so the experiment isolates linearization of the scorer.

```bash
MODEL=/path/to/DeepSeek-V4.1-Flash \
OUT=$PWD/data/dsv41_linear_indexer_capture \
  bash capture/dsv41/run_v41_12domain.sh all
```

The `mechanism` stage computes the V4.1 columns of Table 8 from 32 sampled
query rows per capture file and generates Figure 13. The released
`results/mechanism/v41/` records reproduce the figure without the raw capture:

```bash
python capture/dsv41/plot_v41_mechanism_from_cache.py
```

## V4 latency

Single-layer indexer latency uses one NVIDIA H20 96 GB GPU with 8,192 query
rows per layer, 3 warm-up iterations, and median CUDA-event latency over 20
measurements. The final kernel uses a sharded folded-query kernel
(`D=32`, `H=8`, 4 warps) that accumulates in FP32 and stores FP16 directly.
The production Top-B output remains local int32 and is consumed directly by
the fused reranker, avoiding an int64/global-index round trip. In direct
`B=512` mode, the production selector writes into the final output buffer.

Served prefill uses one request on eight
H20 96 GB GPUs with TP8, FP8 KV cache, and 8,192-token prefill chunks. Each
TTFT point is the median of three trials and generates one token.

#### TTFT settings

For the full V4 sweep, [build the TTFT prompts](../README.md#speed) and set `DATA=data/dsv4_ttft.jsonl`.
Exact and Linear Indexer runs use matched prompt bodies and truncation.
Each request starts with a fresh nonce (12 tokens on V4) to prevent prefix reuse.
The reported measurements used prefix caching with this nonce protocol
(V4: `PREFIX_CACHING=on`; V3.2: `PREFIX_CACHE=1`).

Run smoke and logic checks before a long sweep:

```bash
python3 -m pip install -r requirements.txt torch
python3 -m unittest discover -s tests -v
MODEL=/path/to/model \
  LENGTHS="16384" TRIALS=1 bash scripts/run_ttft.sh
```

## DeepSeek-V3.2 proposal baselines

The quality comparison is an offline FP32 analysis over dequantized captures.
It contains 1,464 nonempty capture files and 28,548 matched query-layer rows
whose visible prefix exceeds 16,384 tokens. Proposal quality is IoU with the
production DSA Top-2048 set. Compute counts scoring arithmetic and normalizes
one full single-head scan to 1.

The appendix latency table is a separate kernel experiment on prepared
post-RoPE FP8 inputs. MISA uses the official one-stage kernel from TransArch;
MISA-dagger adds the paper's common exact shortlist reranker. HISA uses the
official TileLang kernels with a correctness adapter for padding and partial
tails. Each arm is timed in an isolated worker after 10 warm-up iterations and
20 measured iterations. The fixed 8,192-row timing layout repeats the 21 real
eligible rows from one 64K capture to expose the production kernel shape; the
quality columns in this latency run are sanity checks, not the aggregate
Figure 6(b) values.

Because the offline quality calculation and GPU latency path intentionally use
different numeric implementations, do not combine the latency run's
single-capture recall with the 28,548-row aggregate quality result.

## Downstream quality

- **RULER:** all 13 tasks, 50 matched examples per task, at 32K, 64K, 128K,
  and 256K (`n=2600`). Variable tracking uses `max_gen_toks=128`; other tasks
  retain their task-specific output budgets. Exact CSA has two repeats; each
  Linear Indexer arm has one. The released lm-eval patch also folds RULER's
  answer prefix into the user turn for the remote chat-completions backend,
  exposes the matched sample count and long-context metrics, and restores the
  reference partial-match metric used by the QA tasks.
- **LongBench-v2:** 407 of 503 examples whose tokenized input fits within the
  256K limit. The task uses generation with `max_gen_toks=512`, no implicit
  stop string, and conservative extraction of the final A--D answer. Exact CSA
  has three repeats; each Linear Indexer arm has one.
- Exact repeats are averaged per example before pairing with an approximate
  arm. Confidence intervals use 100,000 paired bootstrap replicates with seed
  0.

Fetch and install the pinned, patched harness before a raw evaluation:

```bash
bash scripts/fetch_third_party.sh
python3 -m pip install -r requirements-gpu.txt
python3 -m pip install -e "third_party/lm-evaluation-harness[api,hf,ruler]"
python3 -m nltk.downloader punkt_tab
python3 evaluation/check_task_setup.py
```

With one verified service URL per arm, run both the main RULER sweep and its
VT-128 component, followed by LongBench-v2. `TOKENIZER` must name the same
DeepSeek-V4 tokenizer used by the services. The launchers document the
alternative one-server-at-a-time hooks.

```bash
export TOKENIZER=/path/to/DeepSeek-V4-Flash-0731
export ARM_URLS="exact=http://127.0.0.1:8001 B2048=http://127.0.0.1:8002 B1024=http://127.0.0.1:8003 B512=http://127.0.0.1:8004"
bash evaluation/run_ruler_all.sh
bash evaluation/run_ruler_vt_control.sh
bash evaluation/run_longbench2_all.sh
```

The VT launcher fixes `max_gen_toks=128` and refuses a conflicting override.
All launchers fingerprint the installed task files and isolate response caches
by arm and repeat. Convert the raw lm-eval logs to text-free paired records,
then reproduce the table and confidence intervals:

```bash
python3 evaluation/export_paired_scores.py \
  --ruler-root results/downstream/runs/ruler \
  --ruler-vt-root results/downstream/runs/ruler-vt-128 \
  --longbench-root results/downstream/runs/longbench2 \
  --output-dir results/downstream/paired_scores
python3 evaluation/aggregate_downstream.py
```

The released JSONL files contain identifiers, hashes, arm/repeat metadata, and
scores only. Prompts and generated responses are excluded.

## Determinism and expected variation

Cached statistics and derived figures are deterministic. GPU kernel latency
and TTFT are hardware-, driver-, clock-, and integration-dependent; compare
methods within the same process layout and machine. The normalized scoring
compute comparison is hardware-independent by construction.


See the [extended experiment guide](../experiments/README.md) for the V3.2 serving and quality runs, 128K analysis, V4 interventions, V4.1 replay, joint regressions and QSA.
