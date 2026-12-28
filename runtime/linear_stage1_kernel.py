# SPDX-License-Identifier: Apache-2.0
"""Fused Triton kernel for Linear Indexer prefill proposal scoring.

The kernels compute

    L[t, n] = 0.5 * dot(sum_h(weights[t, h] * q[t, h]), k[n])

with one small FP16 folded-query workspace, but without requantizing it,
padding it to 16 fake heads, or launching the production ReLU MQA kernel twice.
Only contiguous prefill K is supported. Importing this module is safe when
Triton is not installed; callers fall back to the DeepGEMM identity path.
"""

from __future__ import annotations

import os
from typing import Optional

import torch

try:
    import triton
    import triton.language as tl
except ImportError:  # The runtime patch retains its DeepGEMM fallback.
    triton = None
    tl = None


_MODE = os.getenv("DSV4_TWOSTAGE_STAGE1_KERNEL", "auto").strip().lower()
if _MODE not in {"auto", "triton", "deepgemm"}:
    raise ValueError(
        "DSV4_TWOSTAGE_STAGE1_KERNEL must be auto, triton, or deepgemm, "
        f"got {_MODE!r}"
    )
# Stage 1 writes a dense score matrix for Top-B. BF16 halves the traffic
# but requires torch.topk because the vLLM selectors expect FP32 scores.
# Check shortlist recall when changing precision.
_SCORE_DTYPE = os.getenv("DSV4_TWOSTAGE_STAGE1_SCORE_DTYPE", "fp32").strip().lower()
if _SCORE_DTYPE not in {"fp32", "bf16"}:
    raise ValueError(
        "DSV4_TWOSTAGE_STAGE1_SCORE_DTYPE must be fp32 or bf16, "
        f"got {_SCORE_DTYPE!r}"
    )


def score_dtype() -> torch.dtype:
    return torch.bfloat16 if _SCORE_DTYPE == "bf16" else torch.float32


# Prefill tile defaults target H20 at 8192 rows and 32768 entries.
_PREFILL_BLOCK_M = int(os.getenv("DSV4_TWOSTAGE_STAGE1_BLOCK_M", "64"))
_PREFILL_BLOCK_N = int(os.getenv("DSV4_TWOSTAGE_STAGE1_BLOCK_N", "128"))
_PREFILL_WARPS = int(os.getenv("DSV4_TWOSTAGE_STAGE1_WARPS", "4"))
_PREFILL_STAGES = int(os.getenv("DSV4_TWOSTAGE_STAGE1_STAGES", "2"))
# "1" accumulates as [BLOCK_M, BLOCK_N] so the store's inner index is `n`
# (stride 1) instead of `row` (stride `entries`). Measured 1.11x, i.e. the
# win is real but far smaller than the "uncoalesced store" theory predicted --
# L2 was already merging most of the strided writes.
_PREFILL_ROW_MAJOR = os.getenv("DSV4_TWOSTAGE_STAGE1_ROW_MAJOR", "1") == "1"
# The kernel shards the 128-dimensional fold across four programs.
# Each shard accumulates eight heads at a time in FP32 and writes the FP16
# operand consumed by the following GEMM directly.  This removes the old
# FP32 workspace plus a separate FP32-to-FP16 conversion in the score kernel.
_PREFILL_FOLD_BLOCK_D = int(
    os.getenv("DSV4_TWOSTAGE_STAGE1_FOLD_BLOCK_D", "32")
)
_PREFILL_FOLD_BLOCK_H = int(
    os.getenv("DSV4_TWOSTAGE_STAGE1_FOLD_BLOCK_H", "8")
)
_PREFILL_FOLD_WARPS = int(
    os.getenv("DSV4_TWOSTAGE_STAGE1_FOLD_WARPS", "4")
)
_DISABLED_REASON: Optional[str] = None


if triton is not None:

    @triton.jit
    def _fold_query_sharded_fp16_kernel(
        q_ptr,
        weights_ptr,
        q_eff_ptr,
        rows,
        stride_qm,
        stride_qh,
        stride_qd,
        stride_wm,
        stride_wh,
        stride_em,
        stride_ed,
        HEADS: tl.constexpr,
        DIM: tl.constexpr,
        BLOCK_H: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """Fold one row/dimension shard in FP32 and store FP16 directly."""
        tl.static_assert(HEADS % BLOCK_H == 0)
        row = tl.program_id(0)
        d = tl.program_id(1) * BLOCK_D + tl.arange(0, BLOCK_D)
        d_mask = d < DIM
        q_fold = tl.zeros((BLOCK_D,), tl.float32)
        for h0 in tl.static_range(0, HEADS, BLOCK_H):
            h = h0 + tl.arange(0, BLOCK_H)
            q = tl.load(
                q_ptr
                + row * stride_qm
                + h[:, None] * stride_qh
                + d[None, :] * stride_qd,
                mask=d_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            w = tl.load(
                weights_ptr + row * stride_wm + h * stride_wh
            ).to(tl.float32)
            q_fold += tl.sum(q * w[:, None], axis=0)
        tl.store(
            q_eff_ptr + row * stride_em + d * stride_ed,
            q_fold,
            mask=d_mask,
        )


    @triton.jit
    def _linear_prefill_kernel(
        q_eff_ptr,
        k_ptr,
        k_scale_ptr,
        ks_ptr,
        ke_ptr,
        out_ptr,
        rows,
        entries,
        stride_em,
        stride_ed,
        stride_kn,
        stride_kd,
        stride_om,
        stride_on,
        DIM: tl.constexpr,
        BLOCK_D: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        ROW_MAJOR: tl.constexpr,
    ):
        row = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
        n = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
        d = tl.arange(0, BLOCK_D)
        row_mask = row < rows
        n_mask = n < entries
        d_mask = d < DIM

        q_eff = tl.load(
            q_eff_ptr + row[:, None] * stride_em + d[None, :] * stride_ed,
            mask=row_mask[:, None] & d_mask[None, :],
            other=0.0,
        ).to(tl.float16)
        k = tl.load(
            k_ptr + n[:, None] * stride_kn + d[None, :] * stride_kd,
            mask=n_mask[:, None] & d_mask[None, :],
            other=0.0,
        ).to(tl.float16)
        scale = tl.load(k_scale_ptr + n, mask=n_mask, other=0.0)
        ks = tl.load(ks_ptr + row, mask=row_mask, other=0)
        ke = tl.load(ke_ptr + row, mask=row_mask, other=0)

        if ROW_MAJOR:
            # Accumulate as [BLOCK_M, BLOCK_N] so the fastest-varying register
            # index is `n`, which has stride 1 in `out`. Consecutive lanes then
            # write consecutive addresses and the store coalesces.
            #
            # The [BLOCK_N, BLOCK_M] layout below is the opposite: its inner
            # index is `row`, whose stride is `entries` (128 KB at n=32768), so
            # every 4-byte write claims its own 32-byte sector and the store
            # runs at ~1/8 of peak. That is the dominant cost at this shape,
            # not the tile size.
            dots = tl.dot(q_eff, tl.trans(k), out_dtype=tl.float32)
            valid = (
                row_mask[:, None]
                & n_mask[None, :]
                & (n[None, :] >= ks[:, None])
                & (n[None, :] < ke[:, None])
            )
            score = 0.5 * dots * scale[None, :]
            score = tl.where(valid, score, -float("inf"))
            tl.store(
                out_ptr + row[:, None] * stride_om + n[None, :] * stride_on,
                score,
                mask=row_mask[:, None] & n_mask[None, :],
            )
        else:
            # One tensor-core tile scores 16 real query rows. This follows
            # MISA's GEMM tiling while avoiding the old two ReLU kernels and
            # fake heads.
            dots = tl.dot(k, tl.trans(q_eff), out_dtype=tl.float32)
            valid = (
                n_mask[:, None]
                & row_mask[None, :]
                & (n[:, None] >= ks[None, :])
                & (n[:, None] < ke[None, :])
            )
            score = 0.5 * dots * scale[:, None]
            score = tl.where(valid, score, -float("inf"))
            tl.store(
                out_ptr + row[None, :] * stride_om + n[:, None] * stride_on,
                score,
                mask=n_mask[:, None] & row_mask[None, :],
            )



def _can_run(q: torch.Tensor, k: torch.Tensor) -> bool:
    return (
        _MODE != "deepgemm"
        and _DISABLED_REASON is None
        and triton is not None
        and q.is_cuda
        and k.is_cuda
        and q.ndim == 3
        and k.ndim == 2
        and q.shape[-1] == k.shape[-1]
        and q.shape[1] % 8 == 0
        and q.shape[-1] % 16 == 0
    )


def _handle_failure(error: Exception) -> None:
    global _DISABLED_REASON
    if _MODE == "triton":
        raise error
    _DISABLED_REASON = f"{type(error).__name__}: {error}"
    print(
        "[linear_indexer] fused linear Stage-1 kernel disabled; "
        f"falling back to DeepGEMM ({_DISABLED_REASON})",
        flush=True,
    )


def linear_prefill_scores(
    q: torch.Tensor,
    k: torch.Tensor,
    k_scales: torch.Tensor,
    weights: torch.Tensor,
    ks: torch.Tensor,
    ke: torch.Tensor,
) -> Optional[torch.Tensor]:
    """Return packed prefill linear scores, or ``None`` to request fallback."""
    if not _can_run(q, k):
        if _MODE == "triton" and triton is None:
            raise RuntimeError("Triton is unavailable")
        return None
    try:
        rows, heads, dim = q.shape
        entries = k.shape[0]
        if weights.shape != (rows, heads):
            raise ValueError("weights must match q's row and head dimensions")
        if ks.numel() != rows or ke.numel() != rows:
            raise ValueError("ks and ke must contain one bound per query row")
        if any(x.device != q.device for x in (k, k_scales, weights, ks, ke)):
            raise ValueError("all Stage-1 tensors must be on the same device")
        scales = k_scales.reshape(-1)
        if scales.numel() < entries:
            raise ValueError("K scale tensor is shorter than K")
        scales = scales.contiguous()
        ks = ks.contiguous()
        ke = ke.contiguous()
        block_d = triton.next_power_of_2(dim)
        q_eff = torch.empty(
            (rows, dim), dtype=torch.float16, device=q.device
        )
        _fold_query_sharded_fp16_kernel[
            (rows, triton.cdiv(dim, _PREFILL_FOLD_BLOCK_D))
        ](
            q,
            weights,
            q_eff,
            rows,
            q.stride(0),
            q.stride(1),
            q.stride(2),
            weights.stride(0),
            weights.stride(1),
            q_eff.stride(0),
            q_eff.stride(1),
            HEADS=heads,
            DIM=dim,
            BLOCK_H=_PREFILL_FOLD_BLOCK_H,
            BLOCK_D=_PREFILL_FOLD_BLOCK_D,
            num_warps=_PREFILL_FOLD_WARPS,
        )
        out = torch.empty(
            (rows, entries), dtype=score_dtype(), device=q.device
        )
        block_m = _PREFILL_BLOCK_M
        block_n = _PREFILL_BLOCK_N
        grid = (triton.cdiv(rows, block_m), triton.cdiv(entries, block_n))
        _linear_prefill_kernel[grid](
            q_eff,
            k,
            scales,
            ks,
            ke,
            out,
            rows,
            entries,
            q_eff.stride(0),
            q_eff.stride(1),
            k.stride(0),
            k.stride(1),
            out.stride(0),
            out.stride(1),
            DIM=dim,
            BLOCK_D=block_d,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            ROW_MAJOR=_PREFILL_ROW_MAJOR,
            num_warps=_PREFILL_WARPS,
            num_stages=_PREFILL_STAGES,
        )
        return out
    except Exception as error:  # Compilation differs across Triton/Hopper builds.
        _handle_failure(error)
        return None



def status() -> str:
    if _MODE == "deepgemm":
        return "deepgemm-forced"
    if triton is None:
        return "triton-unavailable"
    if _DISABLED_REASON is not None:
        return f"triton-disabled:{_DISABLED_REASON}"
    # Report the prefill tile so a benchmark JSON records which configuration
    # produced it -- an unset env var silently reverting to another tile is
    # otherwise indistinguishable from "the tuning did nothing".
    tile = (
        f"rm={int(_PREFILL_ROW_MAJOR)},m={_PREFILL_BLOCK_M},"
        f"n={_PREFILL_BLOCK_N},w={_PREFILL_WARPS},s={_PREFILL_STAGES},"
        "fold=sharded"
        f"(d={_PREFILL_FOLD_BLOCK_D},h={_PREFILL_FOLD_BLOCK_H},"
        f"w={_PREFILL_FOLD_WARPS})"
    )
    if _SCORE_DTYPE != "fp32":
        return f"triton-ready(score={_SCORE_DTYPE},{tile})"
    return f"triton-ready({tile})"
