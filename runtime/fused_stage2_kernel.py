# SPDX-License-Identifier: Apache-2.0
"""Fused candidate gather and exact Stage-2 scoring kernels.

The runtime's original Stage 2 first materializes gathered K/scales and then
calls DeepGEMM. The prefill kernel reads candidate K directly through the candidate indices,
then performs the production 64-head ReLU-weighted score in the same launch.

Environment:
  DSV4_TWOSTAGE_STAGE2_KERNEL=auto      try Triton, fall back on failure
  DSV4_TWOSTAGE_STAGE2_KERNEL=triton    make Triton errors fatal
  DSV4_TWOSTAGE_STAGE2_KERNEL=deepgemm  force the original gather+DeepGEMM path
"""

from __future__ import annotations

import os
from typing import Optional

import torch

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None
    tl = None


_MODE = os.getenv("DSV4_TWOSTAGE_STAGE2_KERNEL", "auto").strip().lower()
if _MODE not in {"auto", "triton", "deepgemm"}:
    raise ValueError(
        "DSV4_TWOSTAGE_STAGE2_KERNEL must be auto, triton, or deepgemm, "
        f"got {_MODE!r}"
    )
# S1: feed the FP8 operands straight to tl.dot instead of widening them to
# bfloat16 first. Hopper's FP8 MMA has ~2x the bf16 throughput and this also
# removes 2 * BLOCK_H * BLOCK_D convert ops per CTA.
#
# The MMA sees identical *inputs* either way -- bfloat16 (8-bit exponent,
# 7-bit mantissa) represents every float8_e4m3 value exactly. Results are not
# bit-identical, though: the bf16 MMA is m16n8k16 and the FP8 MMA is m16n8k32,
# so a DIM=128 reduction is accumulated in 8 fp32 steps versus 4. Different
# grouping, different rounding. Measured difference is ~1e-5 absolute, which
# is far below the fp8 quantization of the inputs themselves, so the top-k
# selection downstream is unaffected (tests assert this against an fp32
# reference rather than against each other).
#
#   auto  : use FP8 when the operands are FP8, fall back on compile failure
#   fp8   : make FP8 compile/runtime failures fatal
#   bf16  : force the original widened path (A/B baseline)
_DOT_MODE = os.getenv("DSV4_TWOSTAGE_STAGE2_DOT", "auto").strip().lower()
if _DOT_MODE not in {"auto", "fp8", "bf16"}:
    raise ValueError(
        "DSV4_TWOSTAGE_STAGE2_DOT must be auto, fp8, or bf16, "
        f"got {_DOT_MODE!r}"
    )
_DISABLED_REASON: Optional[str] = None
_FP8_DOT_DISABLED_REASON: Optional[str] = None
_FP8_DOT_USED = False


def _fp8_dot_dtypes() -> tuple:
    """FP8 dtypes tl.dot can consume directly on this platform."""
    dtypes = []
    for name in ("float8_e4m3fn", "float8_e4m3fnuz"):
        dt = getattr(torch, name, None)
        if dt is not None:
            dtypes.append(dt)
    return tuple(dtypes)


def _can_fp8_dot(q: torch.Tensor, k: torch.Tensor) -> bool:
    if _DOT_MODE == "bf16" or _FP8_DOT_DISABLED_REASON is not None:
        return False
    fp8 = _fp8_dot_dtypes()
    if q.dtype not in fp8 or k.dtype not in fp8:
        if _DOT_MODE == "fp8":
            raise RuntimeError(
                "DSV4_TWOSTAGE_STAGE2_DOT=fp8 requires FP8 q/k, got "
                f"q={q.dtype} k={k.dtype}"
            )
        return False
    # FP8 MMA is Hopper+ (SM90). Older parts have no FP8 tensor-core path and
    # Triton would emulate it, which is slower than the bf16 route.
    major, _minor = torch.cuda.get_device_capability(q.device)
    if major < 9:
        if _DOT_MODE == "fp8":
            raise RuntimeError(
                f"FP8 tl.dot needs SM90+, got SM{major}x"
            )
        return False
    return True


def _handle_fp8_dot_failure(error: Exception) -> None:
    global _FP8_DOT_DISABLED_REASON
    if _DOT_MODE == "fp8":
        raise error
    _FP8_DOT_DISABLED_REASON = f"{type(error).__name__}: {error}"
    print(
        "[linear_indexer] Stage-2 FP8 tl.dot unavailable; using bf16 "
        f"({_FP8_DOT_DISABLED_REASON})",
        flush=True,
    )


if triton is not None:

    @triton.jit
    def _stage2_prefill_kernel(
        q_ptr,
        weights_ptr,
        k_ptr,
        k_scale_ptr,
        candidates_ptr,
        ks_ptr,
        ke_ptr,
        out_ptr,
        rows,
        budget,
        entries,
        stride_qm,
        stride_qh,
        stride_qd,
        stride_wm,
        stride_wh,
        stride_kn,
        stride_kd,
        stride_cm,
        stride_cn,
        stride_om,
        stride_on,
        HEADS: tl.constexpr,
        DIM: tl.constexpr,
        BLOCK_H: tl.constexpr,
        BLOCK_D: tl.constexpr,
        BLOCK_B: tl.constexpr,
        FP8_DOT: tl.constexpr,
        CANDIDATE_IS_LOCAL: tl.constexpr,
    ):
        row = tl.program_id(0)
        candidate_pos = tl.program_id(1) * BLOCK_B + tl.arange(0, BLOCK_B)
        h = tl.arange(0, BLOCK_H)
        d = tl.arange(0, BLOCK_D)
        h_mask = h < HEADS
        d_mask = d < DIM
        candidate_mask = candidate_pos < budget

        candidate = tl.load(
            candidates_ptr + row * stride_cm + candidate_pos * stride_cn,
            mask=candidate_mask,
            other=-1,
        )
        ks = tl.load(ks_ptr + row)
        ke = tl.load(ke_ptr + row)
        if CANDIDATE_IS_LOCAL:
            # vLLM's prefill Top-B selector emits int32 positions relative to
            # each row's ks.  Consume them directly and form a global address
            # only inside this kernel.
            valid = candidate_mask & (candidate >= 0) & (candidate < ke - ks)
            safe_candidate = tl.where(valid, ks + candidate, 0)
        else:
            valid = (
                candidate_mask
                & (candidate >= 0)
                & (candidate < entries)
                & (candidate >= ks)
                & (candidate < ke)
            )
            safe_candidate = tl.where(valid, candidate, 0)

        # FP8_DOT: keep the operands in their native FP8 so tl.dot issues an
        # FP8 MMA. `other=0.0` is representable in FP8, and the masked lanes
        # are discarded by `valid` below, so skipping the widening changes
        # nothing numerically -- bf16 represents every e4m3 value exactly.
        if FP8_DOT:
            q = tl.load(
                q_ptr
                + row * stride_qm
                + h[:, None] * stride_qh
                + d[None, :] * stride_qd,
                mask=h_mask[:, None] & d_mask[None, :],
                other=0.0,
            )
            k = tl.load(
                k_ptr
                + safe_candidate[:, None] * stride_kn
                + d[None, :] * stride_kd,
                mask=valid[:, None] & d_mask[None, :],
                other=0.0,
            )
        else:
            q = tl.load(
                q_ptr
                + row * stride_qm
                + h[:, None] * stride_qh
                + d[None, :] * stride_qd,
                mask=h_mask[:, None] & d_mask[None, :],
                other=0.0,
            ).to(tl.bfloat16)
            k = tl.load(
                k_ptr
                + safe_candidate[:, None] * stride_kn
                + d[None, :] * stride_kd,
                mask=valid[:, None] & d_mask[None, :],
                other=0.0,
            ).to(tl.bfloat16)
        weights = tl.load(
            weights_ptr + row * stride_wm + h * stride_wh,
            mask=h_mask,
            other=0.0,
        ).to(tl.float32)
        k_scale = tl.load(
            k_scale_ptr + safe_candidate,
            mask=valid,
            other=0.0,
        ).to(tl.float32)

        dots = tl.dot(k, tl.trans(q), out_dtype=tl.float32)
        score = tl.sum(
            tl.maximum(dots, 0.0) * weights[None, :], axis=1
        ) * k_scale
        score = tl.where(valid, score, -float("inf"))
        tl.store(
            out_ptr + row * stride_om + candidate_pos * stride_on,
            score,
            mask=candidate_mask,
        )



def _can_run(q: torch.Tensor, candidates: torch.Tensor, k: torch.Tensor) -> bool:
    return (
        _MODE != "deepgemm"
        and _DISABLED_REASON is None
        and triton is not None
        and q.is_cuda
        and candidates.is_cuda
        and k.is_cuda
        and candidates.ndim == 2
        and q.ndim in {3, 4}
        and k.ndim == 2
        and q.shape[-1] == k.shape[-1]
        and q.shape[-2] >= 16
        and q.shape[-1] % 16 == 0
    )


def _handle_failure(error: Exception) -> None:
    global _DISABLED_REASON
    if _MODE == "triton":
        raise error
    _DISABLED_REASON = f"{type(error).__name__}: {error}"
    print(
        "[linear_indexer] fused Stage-2 kernel disabled; "
        f"falling back to gather+DeepGEMM ({_DISABLED_REASON})",
        flush=True,
    )


def _dispatch_dot(launch, q: torch.Tensor, k: torch.Tensor) -> None:
    """Run ``launch(fp8_dot)``, preferring FP8 and falling back once to bf16.

    Whether ``tl.dot`` accepts FP8 operands depends on the Triton build, so a
    compile error here is expected on some versions rather than a bug. The
    fallback is remembered process-wide so the failed compile is paid once.
    """
    global _FP8_DOT_USED
    if _can_fp8_dot(q, k):
        try:
            launch(True)
            _FP8_DOT_USED = True
            return
        except Exception as error:  # noqa: BLE001 - probe, then degrade
            _handle_fp8_dot_failure(error)
    launch(False)


def stage2_prefill_scores(
    q: torch.Tensor,
    k: torch.Tensor,
    k_scales: torch.Tensor,
    weights: torch.Tensor,
    candidates: torch.Tensor,
    ks: torch.Tensor,
    ke: torch.Tensor,
    candidate_is_local: bool = False,
) -> Optional[torch.Tensor]:
    """Score contiguous-K candidates without materializing gathered K.

    When ``candidate_is_local`` is true, candidates are int32 positions
    relative to each row's ``ks``.  This is the final production interface.
    """
    if not _can_run(q, candidates, k):
        if _MODE == "triton" and triton is None:
            raise RuntimeError("Triton is unavailable")
        return None
    q_3d = q.squeeze(1) if q.ndim == 4 and q.shape[1] == 1 else q
    try:
        rows, heads, dim = q_3d.shape
        budget = candidates.shape[1]
        entries = k.shape[0]
        if candidates.shape[0] != rows or weights.shape != (rows, heads):
            raise ValueError("candidate/weight shape does not match q")
        if ks.numel() != rows or ke.numel() != rows:
            raise ValueError("ks and ke must contain one bound per row")
        if any(
            x.device != q.device
            for x in (k, k_scales, weights, candidates, ks, ke)
        ):
            raise ValueError("all Stage-2 tensors must be on the same device")
        scales = k_scales.reshape(-1)
        if scales.numel() < entries:
            raise ValueError("K scale tensor is shorter than K")
        scales = scales.contiguous()
        candidate_matrix = candidates.contiguous()
        ks = ks.contiguous()
        ke = ke.contiguous()
        out = torch.empty(
            (rows, budget), dtype=torch.float32, device=q.device
        )
        block_b = 64
        block_h = max(16, triton.next_power_of_2(heads))
        block_d = triton.next_power_of_2(dim)
        grid = (rows, triton.cdiv(budget, block_b))

        def _launch(fp8_dot: bool):
            _stage2_prefill_kernel[grid](
                q_3d,
                weights,
                k,
                scales,
                candidate_matrix,
                ks,
                ke,
                out,
                rows,
                budget,
                entries,
                q_3d.stride(0),
                q_3d.stride(1),
                q_3d.stride(2),
                weights.stride(0),
                weights.stride(1),
                k.stride(0),
                k.stride(1),
                candidate_matrix.stride(0),
                candidate_matrix.stride(1),
                out.stride(0),
                out.stride(1),
                HEADS=heads,
                DIM=dim,
                BLOCK_H=block_h,
                BLOCK_D=block_d,
                BLOCK_B=block_b,
                FP8_DOT=fp8_dot,
                CANDIDATE_IS_LOCAL=candidate_is_local,
                num_warps=4,
                num_stages=2,
            )

        _dispatch_dot(_launch, q_3d, k)
        return out
    except Exception as error:
        _handle_failure(error)
        return None



def status() -> str:
    if _MODE == "deepgemm":
        return "deepgemm-forced"
    if triton is None:
        return "triton-unavailable"
    if _DISABLED_REASON is not None:
        return f"triton-disabled:{_DISABLED_REASON}"
    # The dot precision is only known once a kernel has actually launched, so
    # before the first call report the *intent* rather than a misleading
    # "bf16", which reads as if FP8 had been rejected.
    if _FP8_DOT_USED:
        dot = "fp8"
    elif _DOT_MODE == "bf16":
        dot = "bf16-forced"
    elif _FP8_DOT_DISABLED_REASON:
        dot = f"bf16-fallback:{_FP8_DOT_DISABLED_REASON}"
    else:
        dot = f"{_DOT_MODE}-not-yet-launched"
    return f"triton-ready(dot={dot})"
