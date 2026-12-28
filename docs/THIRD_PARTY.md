# Third-party sources

`scripts/fetch_third_party.sh` retrieves the following upstream revisions:

| Project | Revision | Purpose |
|---|---|---|
| [vLLM](https://github.com/vllm-project/vllm) | `702f4814fe54fabff350d43cb753ae3e47c0c276` | V4 serving, capture, and profiling integration |
| [vLLM V4.1 development revision](https://github.com/vllm-project/vllm/pull/56214) | `c9d909e802a39292f54101bff8a36096761ea605` | isolated V4.1 CSA2 capture for Appendix E.3 |
| [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness) | `8a07e1110d060de48cfc7a9a7987b7659060b60b` | RULER and LongBench-v2 evaluation |
| [TransArch](https://github.com/MuLabPKU/TransArch) | `eaf4dde7a9b0592566166fd347959738e70ecefd` | official MISA one-stage kernel |
| [TileLang](https://github.com/tile-ai/tilelang) | `ed73ab67102119a86ac9d4f465c36da75f950fe4` | official HISA kernel example |

The release does not copy any complete upstream repository. It carries small
patches for vLLM and lm-evaluation-harness plus paper-specific vLLM overlay
files; the fetch script applies them after checking out the pinned revisions.
MISA and HISA are loaded from their upstream source trees at benchmark time.
The V4.1 revision is installed separately by `capture/dsv41/setup_env.sh`; it
is used for capture and mechanism analysis only, not for latency claims.

The V3.2 appendix-latency run used Python 3.12.13, PyTorch 2.11.0+cu130,
CUDA 13.0, Triton 3.6.0, and TileLang 0.1.9. Its installed vLLM distribution
metadata reported 0.24.0 while Python executed the pinned source tree above.
The source revision and released benchmark manifest are therefore the
authoritative code provenance; exact wall-clock values may vary on a clean
environment. Build the patched vLLM checkout against the active PyTorch/CUDA
stack, and verify that both `vllm` and its compiled extension import from that
environment before running GPU benchmarks.

Upstream licenses and usage terms apply. At the time this artifact was
assembled, the pinned TransArch tree did not expose an unambiguous repository
license; it is therefore fetched on demand and is not redistributed here.
