# Data and capture layout

This directory intentionally contains manifests rather than tensor captures or
benchmark text.

LongBench-v2 and the source corpora used by RULER are also not redistributed.
After the patched `lm-evaluation-harness` is installed, its task definitions
download the public source datasets and deterministically construct/filter the
evaluation examples. Network access is therefore required for the first raw
downstream run; subsequent arms reuse the Hugging Face dataset cache and
receive the same examples. The launchers additionally fingerprint the
task definitions, tokenizer limit, sequence lengths, and sample count to avoid
reusing stale request objects.

## Expected local layout

Place locally generated captures at these paths when recomputing analyses:

```text
data/
├── dsv4_diverse_capture.jsonl   # 12-domain capture prompts (4K–64K)
├── dsv4_ttft.jsonl              # five books prompts (16K–256K); see README → Speed
├── dsv4_64k_capture_pilot_v2/   # six prompts × 21 CSA layers
├── dsv4_diverse_capture/        # 12 domains × five lengths × 21 layers
├── dsv4_base_64k_capture/       # matched base-checkpoint capture
├── dsv32_diverse_capture/       # 12 domains × five lengths × 61 layers
├── dsv41_diverse_capture_eq64k.jsonl # matched 12-domain V4.1 prompt suite
├── dsv41_linear_indexer_capture/     # 12 domains × 8 CSA2 scorer layers
└── dsv4_attention_fidelity_capture/ # matched 64K attention and indexer tensors
```

Each capture directory contains prompt subdirectories and files named like
`layer_030.csa.rank000.pt`. The analysis scripts expect, as applicable:

- `q_index_post_rope`
- `k_index_post_rope_dequant`
- `index_head_weights`
- `valid_entry_count`
- `production_scores`, `production_topk_indices`, and
  `production_topk_scores`
- `sampled_query_positions` and `prompt_id`

The exact contents are validated by the consuming scripts.

## Building captures

After fetching third-party sources, the relevant builders and collectors are
under `integrations/vllm/overlay/benchmarks/`. The overlay includes fixed- and
multi-domain dataset builders plus V4/V3.2 capture and profiling entry points.
Install the dataset and tokenizer dependencies in the patched vLLM environment:

```bash
pip install -r requirements-gpu.txt
```

The 12-domain builder expects the official LongBench archive at
`data/longbench_data.zip` and a Hugging Face snapshot of
[`EleutherAI/hendrycks_math`](https://huggingface.co/datasets/EleutherAI/hendrycks_math)
at `data/math_hendrycks/`. One way to prepare them is:

```bash
mkdir -p data
curl --fail --location \
  https://huggingface.co/datasets/ZAI-ORG/LongBench/resolve/main/data.zip \
  --output data/longbench_data.zip
hf download EleutherAI/hendrycks_math --repo-type dataset \
  --local-dir data/math_hendrycks
```

The MATH snapshot must retain its subject subdirectories containing Parquet
files. Review and comply with the source datasets' licenses before use.
For the 12-domain mechanism suite, the self-contained launchers are:

```bash
MODEL=/path/to/DeepSeek-V4-Flash-0731 \
  bash third_party/vllm/benchmarks/run_dsv4_diverse_capture_h20.sh all
MODEL=/path/to/DeepSeek-V3.2 \
  bash third_party/vllm/benchmarks/run_dsv32_diverse_capture_h20.sh all
```

Both commands build the paper's five context lengths and split them into
memory-appropriate engine runs. `suite.json` under each diverse-capture
manifest directory records both tiers, prompt counts, and SHA-256 hashes of
their source JSONL datasets. The included `manifest.json` covers the 64K tier.
The launchers write `manifest_le32k.json` and `manifest_eq64k.json` separately.

V4.1 uses an isolated capture stack because the paper experiment targets a
separate pinned vLLM development revision:

```bash
MODEL=/path/to/DeepSeek-V4.1-Flash \
OUT=$PWD/data/dsv41_linear_indexer_capture \
  bash capture/dsv41/run_v41_12domain.sh all
```

See [`capture/dsv41/README.md`](../capture/dsv41/README.md) for the captured
CSA2 schema, full-scan/reindex distinction, and resumable stages.

The V3.2 64K latency benchmark expects:

```text
data/dsv32_diverse_capture/prompt_books_plen065536/layer_030.csa.rank000.pt
```

Its source capture had SHA-256
`de97584912d5b02caf50f5c6b554ca09304655fd77dbfe569d144f256b595fcb`.

## Why large data are not included

The complete tensor captures are large and contain model-derived activations.
Raw prompts also retain source-dataset text. To
avoid redistributing model artifacts or dataset content under unclear terms,
this release provides builders, schemas, prompt IDs, manifests, hashes, and
compact derived statistics instead. The score-only JSONLs under
`results/downstream/paired_scores/` contain no prompts or model responses.
