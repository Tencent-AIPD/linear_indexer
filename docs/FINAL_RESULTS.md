# Final performance results

V4 kernel
latency is the median of 20 CUDA-event measurements after 3 warm-up iterations
on one NVIDIA H20. V3.2 uses 10 warm-up iterations and 20 measured iterations.
Served TTFT is the median of three single-request trials on eight H20 GPUs with
tensor parallelism 8.

## DeepSeek-V4 single-layer indexer speedup

| Context | B=512 | B=1024 | B=2048 | B=4096 |
|---:|---:|---:|---:|---:|
| 8K | 2.33x | 0.81x | 0.58x | — |
| 16K | 3.59x | 1.34x | 0.91x | 0.60x |
| 32K | 5.15x | 2.23x | 1.53x | 0.96x |
| 64K | 6.94x | 3.56x | 2.55x | 1.64x |
| 128K | 8.74x | 5.33x | 4.01x | 2.73x |
| 256K | 10.36x | 7.42x | 6.02x | 4.32x |

`B=512` is direct retrieval; the other arms include exact reranking. The 8K
`B=4096` setting is omitted
because only 2,048 compressed keys are visible.

## DeepSeek-V4 served prefill speedup

| Context | B=512 | B=1024 | B=2048 |
|---:|---:|---:|---:|
| 16K | 1.025x | 1.003x | 0.999x |
| 32K | 1.054x | 1.028x | 1.013x |
| 64K | 1.111x | 1.083x | 1.060x |
| 128K | 1.216x | 1.184x | 1.159x |
| 256K | 1.391x | 1.360x | 1.333x |

At 256K, exact CSA takes 36.52 s. Linear Indexer TTFT is 26.25 s, 26.85 s,
and 27.39 s for `B=512`, `B=1024`, and `B=2048`, respectively.

## DeepSeek-V3.2 64K latency

| Method | Setting | Latency (ms) | Speedup |
|---|---:|---:|---:|
| Exact DSA | -- | 18.26 | 1.00x |
| Linear Indexer, direct | B=2048 | 2.51 | 7.26x |
| MISA | h=8 | 10.14 | 1.80x |
| Linear Indexer + refine | B=4096 | 15.19 | 1.20x |
| MISA-dagger | B=4096 | 22.55 | 0.81x |
| HISA | B=4096 | 7.20 | 2.54x |
| Linear Indexer + refine | B=8192 | 18.57 | 0.98x |
| MISA-dagger | B=8192 | 25.84 | 0.71x |
| HISA | B=8192 | 11.45 | 1.60x |
| Linear Indexer + refine | B=16384 | 24.99 | 0.73x |
| MISA-dagger | B=16384 | 32.28 | 0.57x |
| HISA | B=16384 | 20.90 | 0.87x |

The complete machine-readable records live in `results/system/` and
`results/baselines/appendix_latency_64k.json`. The V3.2 latency file's quality
fields are single-capture sanity checks; Figure 6(b) uses the separate
28,548-row matched quality aggregate.
