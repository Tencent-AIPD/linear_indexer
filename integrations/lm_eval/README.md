# lm-evaluation-harness integration

The upstream harness is not vendored. `scripts/fetch_third_party.sh` checks out
commit `8a07e1110d060de48cfc7a9a7987b7659060b60b` and applies
`lm-evaluation-harness.patch` idempotently.

The patch contains only the task-layer changes used for the paper:

- RULER lengths through 256K, a configurable matched sample count, the
  single-user-turn prompt fix, and the reference RULER partial-match metric;
- LongBench-v2 token-length filtering, generation-based multiple-choice
  evaluation with a 512-token budget, and conservative final-answer parsing;
- two small task-loader switches needed to load only the patched task path and
  safely omit task instances whose filtering produces no samples.

Variable tracking keeps the upstream 30-token task definition in the base
RULER sweep. `evaluation/run_ruler_vt_control.sh` runs that task separately
with the paper's fixed `max_gen_toks=128`; the export step replaces only the VT
records when constructing the paper aggregate.

Run the dependency/task check after fetching if the harness is moved or edited:

```bash
python3 evaluation/check_task_setup.py \
  --harness third_party/lm-evaluation-harness
```
