# SPDX-License-Identifier: Apache-2.0
"""Optimized Stage-1 Top-B candidate selection.

PyTorch's generic ``torch.topk`` is convenient but expensive for the large
shortlists used by the Linear Indexer (B=512/1024/2048). This module uses
vLLM's production prefill Top-K selector where possible and keeps
``torch.topk`` as a correctness fallback.

Environment:
  DSV4_TWOSTAGE_TOPB_KERNEL=auto        production Top-K, fallback to torch
  DSV4_TWOSTAGE_TOPB_KERNEL=production  make production Top-K errors fatal
  DSV4_TWOSTAGE_TOPB_KERNEL=torch       force torch.topk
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


_MODE = os.getenv("DSV4_TWOSTAGE_TOPB_KERNEL", "auto").strip().lower()
if _MODE not in {"auto", "production", "torch"}:
    raise ValueError(
        "DSV4_TWOSTAGE_TOPB_KERNEL must be auto, production, or torch, "
        f"got {_MODE!r}"
    )
_DISABLED_REASON: Optional[str] = None
_FINAL_DISABLED_REASON: Optional[str] = None
_ZEROS: dict[torch.device, torch.Tensor] = {}


if triton is not None:

    @triton.jit
    def _final_epilogue_kernel(
        scores_ptr,
        positions_ptr,
        idx_ptr,
        valid_counts_ptr,
        out_ptr,
        width,
        stride_sm,
        stride_pm,
        stride_im,
        stride_om,
        TOPK: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        """One-launch epilogue for production top-k slot indices."""
        row = tl.program_id(0)
        k = tl.arange(0, BLOCK_K)
        km = k < TOPK
        slot = tl.load(idx_ptr + row * stride_im + k, mask=km, other=-1)
        safe = tl.minimum(tl.maximum(slot, 0), width - 1)
        val = tl.load(
            scores_ptr + row * stride_sm + safe, mask=km, other=float("-inf")
        )
        pos = tl.load(
            positions_ptr + row * stride_pm + safe, mask=km, other=-1
        ).to(tl.int32)
        finite = (val > float("-inf")) & (val < float("inf"))
        outv = tl.where((slot >= 0) & finite, pos, -1)
        vc = tl.load(valid_counts_ptr + row).to(tl.int32)
        natural = tl.where(k < vc, k, -1)
        outv = tl.where(vc <= TOPK, natural, outv)
        tl.store(out_ptr + row * stride_om + k, outv, mask=km)



def _zeros(device: torch.device, rows: int) -> torch.Tensor:
    buf = _ZEROS.get(device)
    if buf is None or buf.numel() < rows:
        buf = torch.zeros(max(rows, 1024), dtype=torch.int32, device=device)
        _ZEROS[device] = buf
    return buf[:rows]


def _handle_failure(error: Exception) -> None:
    global _DISABLED_REASON
    if _MODE == "production":
        raise error
    _DISABLED_REASON = f"{type(error).__name__}: {error}"
    print(
        "[linear_indexer] production Stage-1 Top-B disabled; "
        f"falling back to torch.topk ({_DISABLED_REASON})",
        flush=True,
    )



def _torch_topb(scores: torch.Tensor, budget: int) -> torch.Tensor:
    return torch.topk(scores, budget, dim=1).indices


def _torch_topb_prefill(
    scores: torch.Tensor,
    ks: torch.Tensor,
    budget: int,
    keep_local: bool,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Torch fallback with the same global/local contract as production."""
    global_indices = _torch_topb(scores, budget)
    if not keep_local:
        return global_indices
    local = global_indices - ks.to(torch.long).unsqueeze(1)
    local = local.to(torch.int32)
    if out is not None:
        out.copy_(local)
        return out
    return local


def _needs_torch_topb(scores: torch.Tensor) -> bool:
    """True when the C++ top-k kernels cannot consume ``scores``.

    All three of them (cooperative_topk, persistent_topk, top_k_per_row_*)
    assert ``scalar_type == Float``; see
    csrc/libtorch_stable/topk.cu "Only float32 supported". Routing a bf16
    score matrix to them would raise, get swallowed by the fallback handler,
    and permanently disable the production path for the whole process. Detect
    it up front instead.
    """
    return scores.dtype != torch.float32


def stage1_topb_prefill(
    scores: torch.Tensor,
    ks: torch.Tensor,
    ke: torch.Tensor,
    budget: int,
    force_production: bool = False,
    keep_local: bool = False,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Return Top-B positions for contiguous prefill K.

    The production vLLM selector naturally emits int32 positions relative to
    each row's ``ks``.  ``keep_local=True`` preserves that representation and
    avoids widening to int64 plus a table-wide add/subtract around Stage 2.
    The direct ``B=K`` path may also provide an int32 ``out`` buffer so the
    selector writes the final result without an additional device copy.
    """
    rows = scores.shape[0]
    budget = min(budget, scores.shape[1])
    if out is not None:
        if not keep_local:
            raise ValueError("out is supported only with keep_local=True")
        if (
            out.shape != (rows, budget)
            or out.dtype != torch.int32
            or out.device != scores.device
            or out.stride(1) != 1
        ):
            raise ValueError(
                "out must be a row-contiguous int32 [rows, budget] tensor "
                "on the score device"
            )
    if _needs_torch_topb(scores):
        # bf16/fp16 score matrix: the C++ kernels only accept fp32.
        return _torch_topb_prefill(scores, ks, budget, keep_local, out)
    if (
        not force_production
        and (_MODE == "torch" or _DISABLED_REASON is not None)
    ):
        return _torch_topb_prefill(scores, ks, budget, keep_local, out)
    try:
        import vllm._custom_ops as ops

        selection_out = out
        if selection_out is None or not selection_out.is_contiguous():
            selection_out = torch.empty(
                rows, budget, dtype=torch.int32, device=scores.device
            )
        ks_i32 = ks.to(torch.int32).contiguous()
        ke_i32 = ke.to(torch.int32).contiguous()
        ops.top_k_per_row_prefill(
            scores,
            ks_i32,
            ke_i32,
            selection_out,
            rows,
            scores.stride(0),
            scores.stride(1),
            budget,
        )
        if out is not None and selection_out is not out:
            out.copy_(selection_out)
            selection_out = out
        if keep_local:
            return selection_out
        local = selection_out.long()
        # The production prefill kernel returns positions relative to ks.
        return torch.where(
            local >= 0,
            local + ks.to(torch.long).unsqueeze(1),
            local,
        )
    except Exception as error:
        _handle_failure(error)
        return _torch_topb_prefill(scores, ks, budget, keep_local, out)



def _torch_final_topk(
    scores: torch.Tensor,
    positions: torch.Tensor,
    topk: int,
    valid_counts: Optional[torch.Tensor],
) -> torch.Tensor:
    """Portable final selection: torch.topk plus the production epilogue."""
    vals, idx = torch.topk(scores, topk, dim=-1)
    out = positions.gather(-1, idx)
    out = torch.where(
        torch.isfinite(vals), out, torch.full_like(out, -1)
    )
    if valid_counts is not None:
        natural = torch.arange(
            topk, dtype=out.dtype, device=out.device
        ).unsqueeze(0)
        natural = natural.expand(out.shape[0], -1)
        natural = torch.where(
            natural < valid_counts.to(out.dtype).unsqueeze(1),
            natural,
            torch.full_like(natural, -1),
        )
        out = torch.where(
            (valid_counts <= topk).unsqueeze(1), natural, out
        )
    return out


def _final_epilogue(
    scores: torch.Tensor,
    positions: torch.Tensor,
    idx: torch.Tensor,
    valid_counts: Optional[torch.Tensor],
    topk: int,
) -> torch.Tensor:
    """Map production top-k slot indices back through ``positions``.

    Slots the kernel left at -1 (short rows) or whose score is -inf
    (invalid candidate, already masked inside the fused kernels) become -1.
    Rows with ``valid_counts <= topk`` keep natural positional order, matching
    the previous torch.topk-based implementation.
    """
    width = scores.shape[1]
    slots = idx.long()
    negative = slots < 0
    safe = slots.clamp(0, width - 1)
    vals = scores.gather(1, safe)
    pos = positions.gather(1, safe)
    out = torch.where(
        negative | ~torch.isfinite(vals), torch.full_like(pos, -1), pos
    )
    if valid_counts is not None:
        natural = torch.arange(
            topk, dtype=out.dtype, device=out.device
        ).unsqueeze(0)
        natural = natural.expand(out.shape[0], -1)
        natural = torch.where(
            natural < valid_counts.to(out.dtype).unsqueeze(1),
            natural,
            torch.full_like(natural, -1),
        )
        out = torch.where(
            (valid_counts <= topk).unsqueeze(1), natural, out
        )
    return out


def _handle_final_failure(error: Exception) -> None:
    global _FINAL_DISABLED_REASON
    _FINAL_DISABLED_REASON = f"{type(error).__name__}: {error}"
    print(
        "[linear_indexer] production final Top-K disabled; "
        f"falling back to torch.topk ({_FINAL_DISABLED_REASON})",
        flush=True,
    )


def _try_final_epilogue_triton(
    scores: torch.Tensor,
    positions: torch.Tensor,
    idx: torch.Tensor,
    valid_counts: torch.Tensor,
    topk: int,
) -> Optional[torch.Tensor]:
    """Fused one-kernel epilogue; ``None`` when Triton cannot run it."""
    if triton is None:
        return None
    try:
        rows, width = scores.shape
        out = torch.empty(
            (rows, topk), dtype=torch.int32, device=scores.device
        )
        _final_epilogue_kernel[(rows,)](
            scores,
            positions,
            idx,
            valid_counts,
            out,
            width,
            scores.stride(0),
            positions.stride(0),
            idx.stride(0),
            out.stride(0),
            TOPK=topk,
            BLOCK_K=triton.next_power_of_2(topk),
            num_warps=4,
        )
        return out
    except Exception:
        return None



def final_topk_prefill(
    scores: torch.Tensor,
    positions: torch.Tensor,
    valid_counts: torch.Tensor,
    topk: int,
    force_production: bool = False,
) -> torch.Tensor:
    """Return the exact Top-K positions within a prefill proposal."""
    rows, width = scores.shape
    topk = min(topk, width)
    if _MODE != "torch" and _FINAL_DISABLED_REASON is None:
        try:
            import vllm._custom_ops as ops

            out = torch.full(
                (rows, topk), -1, dtype=torch.int32, device=scores.device
            )
            ends = (
                valid_counts.clamp(min=0, max=width)
                .to(torch.int32)
                .contiguous()
            )
            ops.top_k_per_row_prefill(
                scores,
                _zeros(scores.device, rows),
                ends,
                out,
                rows,
                scores.stride(0),
                scores.stride(1),
                topk,
            )
            epilogue = _try_final_epilogue_triton(
                scores, positions, out, valid_counts, topk
            )
            if epilogue is not None:
                return epilogue
            return _final_epilogue(
                scores, positions, out, valid_counts, topk
            )
        except Exception as error:
            if force_production or _MODE == "production":
                raise
            _handle_final_failure(error)
    return _torch_final_topk(scores, positions, topk, valid_counts)


def status() -> str:
    if _MODE == "torch":
        return "torch-forced"
    if _DISABLED_REASON is not None:
        return f"production-disabled:{_DISABLED_REASON}"
    return "production-ready"
