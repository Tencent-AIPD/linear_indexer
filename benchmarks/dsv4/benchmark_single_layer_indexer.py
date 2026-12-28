#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Benchmark one complete DSv4 sparse-indexer layer during prefill.

The measured path starts from prepared FP8 Q/K tensors and ends at the final
Top-512 index buffer. It compares exact CSA with the released Linear Indexer:

* exact: 64-head DeepGEMM scores -> production Top-K;
* refined: linear Stage 1 -> production Top-B -> exact candidate rescore ->
  production Top-K;
* direct (B=K): linear Stage 1 -> production Top-K.

Model projections, RoPE, cache insertion, scheduling, and HTTP are excluded.
The paper reports prefill only, so no paged/decode benchmark is included.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
from pathlib import Path
from typing import Any, Callable


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RUNTIME_DIR = PROJECT_ROOT / "runtime"
if str(RUNTIME_DIR) not in sys.path:
    sys.path.insert(0, str(RUNTIME_DIR))

# A fallback would silently benchmark a different implementation.
os.environ["DSV4_TWOSTAGE_STAGE1_KERNEL"] = "triton"
os.environ["DSV4_TWOSTAGE_STAGE2_KERNEL"] = "triton"
os.environ["DSV4_TWOSTAGE_TOPB_KERNEL"] = "production"
os.environ["DSV4_TWOSTAGE_STAGE1_FOLD_BLOCK_D"] = "32"
os.environ["DSV4_TWOSTAGE_STAGE1_FOLD_BLOCK_H"] = "8"
os.environ["DSV4_TWOSTAGE_STAGE1_FOLD_WARPS"] = "4"

# Loaded after parsing so ``--help`` remains usable without the GPU stack.
torch: Any = None
FP8_DTYPE: Any = None
linear_prefill_scores: Any = None
stage1_status: Any = None
stage2_prefill_scores: Any = None
stage2_status: Any = None
stage1_topb_prefill: Any = None
final_topk_prefill: Any = None
topk_status: Any = None


def _load_dependencies() -> None:
    global torch, FP8_DTYPE
    global linear_prefill_scores, stage1_status
    global stage2_prefill_scores, stage2_status
    global stage1_topb_prefill, final_topk_prefill, topk_status

    import torch as torch_module
    import fused_stage2_kernel as stage2
    import linear_stage1_kernel as stage1
    import stage1_topb as selection

    torch = torch_module
    try:
        FP8_DTYPE = torch.float8_e4m3fn
    except AttributeError as error:
        raise RuntimeError("this benchmark requires torch.float8_e4m3fn") from error
    linear_prefill_scores = stage1.linear_prefill_scores
    stage1_status = stage1.status
    stage2_prefill_scores = stage2.stage2_prefill_scores
    stage2_status = stage2.status
    stage1_topb_prefill = selection.stage1_topb_prefill
    final_topk_prefill = selection.final_topk_prefill
    topk_status = selection.status


def _load_vllm_backends() -> tuple[Any, Any]:
    try:
        import vllm._custom_ops as ops
        import vllm.utils.deep_gemm as deep_gemm
    except ImportError as error:
        raise RuntimeError(
            "cannot import vLLM; set PYTHONPATH=third_party/vllm"
        ) from error
    deep_gemm._lazy_init()
    if deep_gemm._fp8_fp4_mqa_logits_impl is None:
        raise RuntimeError("DeepGEMM MQA logits backend is unavailable")
    return ops, deep_gemm


def _cuda_time(
    fn: Callable[[], Any], warmup: int, iters: int
) -> dict[str, float]:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()

    samples: list[float] = []
    for _ in range(iters):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end))
    ordered = sorted(samples)
    p90_index = min(len(ordered) - 1, int(0.9 * (len(ordered) - 1)))
    return {
        "median_ms": statistics.median(samples),
        "mean_ms": statistics.fmean(samples),
        "min_ms": ordered[0],
        "p90_ms": ordered[p90_index],
        "max_ms": ordered[-1],
    }


def _quantize_per_row(value: Any) -> tuple[Any, Any]:
    """Quantize ``[..., D]`` to FP8 with one scale per outer row."""
    scale = value.float().abs().amax(dim=-1).clamp_min(1e-6) / 448.0
    quantized = (value.float() / scale.unsqueeze(-1)).to(FP8_DTYPE)
    return quantized.contiguous(), scale.contiguous()


def _index_recall(got: Any, ref: Any, max_rows: int) -> float | None:
    """Mean set recall over a small diagnostic subset of query rows."""
    recalls: list[float] = []
    rows = min(max_rows, got.shape[0], ref.shape[0])
    width = min(got.shape[1], ref.shape[1])
    for row in range(rows):
        got_set = {int(x) for x in got[row, :width].tolist() if int(x) >= 0}
        ref_set = {int(x) for x in ref[row, :width].tolist() if int(x) >= 0}
        if ref_set:
            recalls.append(len(got_set & ref_set) / len(ref_set))
    return sum(recalls) / len(recalls) if recalls else None


def _make_synthetic_prefill(
    rows: int,
    entries: int,
    heads: int,
    dim: int,
    device: Any,
    seed: int,
) -> dict[str, Any]:
    """Create deterministic tensors for the paper's length/row sweep."""
    generator = torch.Generator(device="cpu").manual_seed(seed + 2)
    q = (
        torch.randn(rows, heads, dim, generator=generator)
        .clamp_(-4.0, 4.0)
        .to(FP8_DTYPE)
        .to(device)
    )
    weights = (
        torch.randn(rows, heads, generator=generator) * 0.02
    ).to(device)
    k = (
        torch.randn(entries, dim, generator=generator)
        .clamp_(-4.0, 4.0)
        .to(FP8_DTYPE)
        .to(device)
    )
    k_scales = (
        torch.rand(entries, generator=generator) * 0.02 + 0.005
    ).to(device)
    valid = torch.randint(
        max(1, entries // 4),
        entries + 1,
        (rows,),
        generator=generator,
        dtype=torch.int32,
    ).to(device)
    return {
        "q": q,
        "weights": weights,
        "k": k,
        "k_scales": k_scales,
        "ks": torch.zeros(rows, dtype=torch.int32, device=device),
        "ke": valid,
        "rows": rows,
        "entries": entries,
        "heads": heads,
        "dim": dim,
        "capture": f"synthetic(rows={rows}, entries={entries})",
    }


def _direct_indices(candidates: Any, ks: Any, ke: Any, topk: int) -> Any:
    """Validate production-local Stage-1 candidates for direct retrieval."""
    valid_counts = (ke - ks).long()
    selected = torch.where(
        (candidates >= 0) & (candidates < valid_counts.unsqueeze(1)),
        candidates,
        torch.full_like(candidates, -1),
    )
    natural = torch.arange(
        topk, dtype=selected.dtype, device=selected.device
    ).unsqueeze(0)
    natural = torch.where(
        natural < valid_counts.unsqueeze(1),
        natural,
        torch.full_like(natural, -1),
    )
    return torch.where(
        (valid_counts <= topk).unsqueeze(1), natural, selected
    ).to(torch.int32)


def benchmark_prefill(
    args: argparse.Namespace, device: Any, ops: Any, deep_gemm: Any
) -> dict[str, Any]:
    data = _make_synthetic_prefill(
        args.prefill_rows, args.prefill_entries, args.heads, args.dim, device, args.seed
    )

    rows = data["rows"]
    topk = args.topk
    budget = min(args.budget, data["entries"])
    baseline_out = torch.empty(rows, topk, dtype=torch.int32, device=device)
    linear_out = torch.empty_like(baseline_out)

    def exact_fn() -> Any:
        baseline_out.fill_(-1)
        logits = deep_gemm.fp8_fp4_mqa_logits(
            (data["q"], None),
            (data["k"], data["k_scales"]),
            data["weights"],
            data["ks"],
            data["ke"],
            clean_logits=False,
        )
        ops.top_k_per_row_prefill(
            logits,
            data["ks"],
            data["ke"],
            baseline_out,
            rows,
            logits.stride(0),
            logits.stride(1),
            topk,
        )
        return baseline_out

    def candidates_fn() -> Any:
        scores = linear_prefill_scores(
            data["q"],
            data["k"],
            data["k_scales"],
            data["weights"],
            data["ks"],
            data["ke"],
        )
        if scores is None:
            raise RuntimeError(
                f"Triton Stage 1 returned None in strict mode: {stage1_status()}"
            )
        return stage1_topb_prefill(
            scores,
            data["ks"],
            data["ke"],
            budget,
            keep_local=True,
        )

    def refined_fn() -> Any:
        linear_out.fill_(-1)
        candidates = candidates_fn()
        scores = stage2_prefill_scores(
            data["q"],
            data["k"],
            data["k_scales"],
            data["weights"],
            candidates,
            data["ks"],
            data["ke"],
            candidate_is_local=True,
        )
        if scores is None:
            raise RuntimeError(
                f"Triton Stage 2 returned None in strict mode: {stage2_status()}"
            )
        selected = final_topk_prefill(
            scores,
            candidates,
            (data["ke"] - data["ks"]).long(),
            topk,
        )
        linear_out.copy_(selected.to(torch.int32))
        return linear_out

    def direct_fn() -> Any:
        scores = linear_prefill_scores(
            data["q"],
            data["k"],
            data["k_scales"],
            data["weights"],
            data["ks"],
            data["ke"],
        )
        if scores is None:
            raise RuntimeError(
                f"Triton Stage 1 returned None in strict mode: "
                f"{stage1_status()}"
            )
        return stage1_topb_prefill(
            scores,
            data["ks"],
            data["ke"],
            topk,
            keep_local=True,
            out=linear_out,
        )

    exact_result = exact_fn().clone()
    refined_result = refined_fn().clone()
    baseline_ms = _cuda_time(exact_fn, args.warmup, args.iters)
    twostage_ms = _cuda_time(refined_fn, args.warmup, args.iters)

    result: dict[str, Any] = {
        "capture": data["capture"],
        "rows": rows,
        "entries": data["entries"],
        "heads": data["heads"],
        "dim": data["dim"],
        "budget": budget,
        "topk": topk,
        "baseline_ms": baseline_ms,
        "twostage_ms": twostage_ms,
        "stage2_kernel": stage2_status(),
        "topb_kernel": "production",
        "local_candidate_interface": "stage1-topb-int32-local",
        "stage1_fold": "sharded-fp16(d=32,h=8,w=4)",
        "final_topk_kernel": topk_status(),
        "speedup_twostage_vs_baseline": (
            baseline_ms["median_ms"] / twostage_ms["median_ms"]
        ),
        "twostage_vs_baseline_recall": _index_recall(
            refined_result, exact_result.long(), args.check_rows
        ),
    }
    if args.include_s2skip:
        if budget != topk:
            raise ValueError(
                "--include-s2skip requires --budget == --topk"
            )
        direct_result = direct_fn().clone()
        direct_ms = _cuda_time(direct_fn, args.warmup, args.iters)
        # Preserve the published result schema consumed by the plotting code.
        result["twostage_s2skip_ms"] = direct_ms
        result["speedup_s2skip_vs_baseline"] = (
            baseline_ms["median_ms"] / direct_ms["median_ms"]
        )
        result["speedup_s2skip_vs_twostage"] = (
            twostage_ms["median_ms"] / direct_ms["median_ms"]
        )
        result["s2skip_vs_baseline_recall"] = _index_recall(
            direct_result, exact_result.long(), args.check_rows
        )
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--budget", type=int, default=2048)
    parser.add_argument("--topk", type=int, default=512)
    parser.add_argument("--prefill-rows", type=int, required=True)
    parser.add_argument("--prefill-entries", type=int, required=True)
    parser.add_argument("--heads", type=int, default=64)
    parser.add_argument("--dim", type=int, default=128)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iters", type=int, default=10)
    parser.add_argument("--check-rows", type=int, default=16)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument(
        "--include-s2skip",
        action="store_true",
        help="also time direct retrieval; requires B=K",
    )
    parser.add_argument("--output-json", type=Path)
    return parser


def _validate_args(args: argparse.Namespace) -> None:
    if args.budget <= 0 or args.topk <= 0 or args.budget < args.topk:
        raise ValueError("require budget >= topk > 0")
    for name in ("prefill_rows", "prefill_entries", "heads", "dim", "iters", "check_rows"):
        if getattr(args, name) <= 0:
            raise ValueError(f"--{name.replace('_', '-')} must be positive")
    if args.warmup < 0:
        raise ValueError("--warmup must be non-negative")


def main() -> None:
    args = build_parser().parse_args()
    _validate_args(args)
    _load_dependencies()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this benchmark")
    device = torch.device("cuda")
    ops, deep_gemm = _load_vllm_backends()

    prefill = benchmark_prefill(args, device, ops, deep_gemm)
    results: dict[str, Any] = {
        "device": torch.cuda.get_device_name(device),
        "torch": torch.__version__,
        "triton_status": stage1_status(),
        "stage2_triton_status": stage2_status(),
        "topb_status": topk_status(),
        "warmup": args.warmup,
        "iters": args.iters,
        "note": (
            "Indexer-level prefill latency from prepared FP8 Q/K to Top-K; "
            "speedup > 1 means the Linear Indexer is faster."
        ),
        "prefill": prefill,
    }

    text = json.dumps(results, indent=2, sort_keys=True)
    print(text)
    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
