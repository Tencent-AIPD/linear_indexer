# DeepSeek-V4.1 Linear Indexer capture and analysis

Use a separate vLLM checkout for V4.1 capture and recall analysis.
The capture code targets PR #56214 at commit
`c9d909e802a39292f54101bff8a36096761ea605`, not the V4 serving environment.
This setup does not measure V4.1 latency.

## What is captured

For each of the 12 matched 64K domain prompts and 128 sampled query positions,
rank 0 stores the production indexer's:

- quantized post-RoPE Q values and effective head weights;
- FP8 index K values and their FP32 scales;
- raw native nonlinear logits before HSI masking;
- native Top-512 indices and native HSI candidate-block IDs.

The eight actual V4.1 scorer layers are captured (2, 8, 14, 20, 24, 28, 32,
36). Reuse-only layers do not run a scorer and are intentionally omitted.

For the Appendix E.3 comparison, reindex layers retain the production HSI
candidate pool. This isolates the effect of removing ReLU from the scorer
instead of conflating scorer linearization with changes to hierarchical
candidate construction.

## Run

Run inside the 8xH20 CUDA development runtime (CUDA >=12.8 and GCC/G++ >=11.3):

```bash
cd /path/to/linear_indexer
MODEL=/path/to/DeepSeek-V4.1-Flash \
OUT=$PWD/data/dsv41_linear_indexer_capture \
bash capture/dsv41/run_v41_12domain.sh all
```

By default, the dedicated vLLM checkout, virtual environment, build/JIT
products, temporary files, and package/model caches live below
`${XDG_CACHE_HOME:-$HOME/.cache}/linear-indexer/dsv41-runtime`. Override this
location with `V41_RUNTIME_ROOT` when a faster local disk is available.

For a one-prompt smoke test, add `MAX_PROMPTS=1` and use a separate `OUT`.
Interrupted runs can be resumed by reusing the same `OUT`; complete prompt
directories are skipped.

The first `all` run creates an isolated venv, builds the pinned vLLM source and
its pinned DeepGEMM dependency, applies the two capture hooks, retokenizes the
matched source data with the V4.1 tokenizer, runs capture, and computes the six
mechanism signatures reported in Table 5.

Useful individual stages are `setup`, `data`, `capture`, and `mechanism`:

```bash
bash capture/dsv41/run_v41_12domain.sh setup
MODEL=/path/to/model bash capture/dsv41/run_v41_12domain.sh data
MODEL=/path/to/model OUT=/path/to/run bash capture/dsv41/run_v41_12domain.sh capture
OUT=/path/to/run bash capture/dsv41/run_v41_12domain.sh mechanism
```

If the model is intentionally fetched from Hugging Face rather than mounted
locally, set `MODEL=deepseek-ai/DeepSeek-V4.1-Flash ALLOW_DOWNLOAD=1`.

Results are written below `OUT/analysis/mechanism_signatures/`, including the
per-file records, aggregate JSON, Table 5 rows, and Figure 13. The captured
tensors remain under `OUT/prompt_*/layer_*.csa2.rank000.pt`.

The compact paper records are released under `results/mechanism/v41/`. The
raw 3.9 GB capture is intentionally excluded. Figure 13 can be regenerated
without the model or PyTorch runtime:

```bash
python capture/dsv41/plot_v41_mechanism_from_cache.py
```
