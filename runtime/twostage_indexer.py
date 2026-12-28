# SPDX-License-Identifier: Apache-2.0
"""Prefill-only Linear Indexer patch for DeepSeek-V4 CSA.

The patch replaces ``SparseAttnIndexer.forward_cuda`` only for pure prefill
steps. Decode and mixed prefill/decode steps always use vLLM's original
implementation.

The V4 runtime supports:

* candidate budgets ``B in {512, 1024, 2048}``;
* budget-dependent exact dispatch for short prefixes;
* direct linear retrieval when ``B = K = 512``; and
* linear Top-B proposal followed by exact nonlinear reranking when ``B > K``.

Enable the patch with ``DSV4_TWOSTAGE=1`` and optionally select a uniform or
per-layer budget with ``DSV4_TWOSTAGE_DEFAULT_B`` or
``DSV4_TWOSTAGE_BUDGET_JSON``. A budget JSON has the form
``{"per_layer": {"2": 1024, ...}, "default": 1024}``.
"""

from __future__ import annotations

import os

from linear_budget import Budget as _Budget, EXACT_MAX_ENTRIES, validate_budget as _validate_budget

import torch

from fused_stage2_kernel import (
    stage2_prefill_scores,
    status as stage2_kernel_status,
)
from linear_stage1_kernel import (
    linear_prefill_scores,
    status as stage1_kernel_status,
)
from stage1_topb import (
    final_topk_prefill,
    stage1_topb_prefill,
    status as topb_kernel_status,
)


_ENABLED = os.getenv("DSV4_TWOSTAGE", "0") == "1"
_BUDGET_JSON = os.getenv("DSV4_TWOSTAGE_BUDGET_JSON", "")
_STAGE2_GATHER_MB = int(os.getenv("DSV4_TWOSTAGE_STAGE2_GATHER_MB", "512"))


def _dispatch_threshold(budget: int) -> int:
    return EXACT_MAX_ENTRIES[_validate_budget(budget)]


def _layer_id(prefix: str) -> int | None:
    try:
        fragment = prefix.split("layers.", 1)[1]
        return int(fragment.split(".", 1)[0])
    except (IndexError, ValueError):
        return None


_BUDGET = _Budget()


class _Fallback(Exception):
    """Internal control flow: run the original vLLM implementation."""


def _is_pure_prefill(metadata) -> bool:
    return (
        metadata is not None
        and getattr(metadata, "num_prefills", 0) > 0
        and getattr(metadata, "num_decodes", 1) == 0
    )


def _quantize_pm(q_fold: torch.Tensor, fp8_dtype):
    """Quantize a folded query for the portable DeepGEMM fallback."""
    scale = q_fold.abs().amax(dim=-1).clamp_min(1e-6) / 448.0
    denominator = scale.unsqueeze(-1)
    q_pos = (q_fold / denominator).to(fp8_dtype)
    q_neg = (-q_fold / denominator).to(fp8_dtype)
    return q_pos, q_neg, (0.5 * scale).unsqueeze(-1).contiguous()


def _pad_stage1_heads(q: torch.Tensor, weights: torch.Tensor):
    """Pad the logical single-head query to DeepGEMM's 16-head minimum."""
    q = q.unsqueeze(-2).expand(*q.shape[:-1], 16, q.shape[-1]).contiguous()
    return q, torch.nn.functional.pad(weights, (0, 15))


_APPLIED = False


def apply_patch(sai_module=None) -> None:
    """Install the prefill-only patch after vLLM loads its indexer module."""
    global _APPLIED
    if not _ENABLED or _APPLIED:
        return
    if sai_module is None:
        import sys

        sai_module = sys.modules.get(
            "vllm.model_executor.layers.sparse_attn_indexer"
        )
        if sai_module is None:
            return

    from vllm.logger import init_logger

    logger = init_logger("linear_indexer")
    original_forward_cuda = sai_module.SparseAttnIndexer.forward_cuda

    def forward_cuda_linear(self, hidden_states, q_quant, k, weights):
        if (
            isinstance(q_quant, tuple)
            or self.use_fp4_cache
            or self.dcp_world_size != 1
            or self.topk_tokens != 512
        ):
            return original_forward_cuda(self, hidden_states, q_quant, k, weights)
        try:
            return _linear_prefill_forward(
                self, hidden_states, q_quant, k, weights
            )
        except _Fallback:
            return original_forward_cuda(self, hidden_states, q_quant, k, weights)

    sai_module.SparseAttnIndexer.forward_cuda = forward_cuda_linear
    _APPLIED = True
    message = (
        "prefill-only Linear Indexer patch applied "
        f"(default_B={_BUDGET.default}, "
        f"budget_json={_BUDGET_JSON or '<none>'}, "
        f"stage1={stage1_kernel_status()}, "
        f"stage2={stage2_kernel_status()}, "
        f"topb={topb_kernel_status()}, "
        f"stage2_gather_mb={_STAGE2_GATHER_MB})"
    )
    print(f"[linear_indexer] {message}", flush=True)
    logger.info(message)


def _linear_prefill_forward(self, hidden_states, q_quant, k, weights):
    import vllm._custom_ops as ops
    import vllm.utils.deep_gemm as deep_gemm_utils
    from vllm.compilation.breakable_cudagraph import eager_break_during_capture
    from vllm.forward_context import get_forward_context
    from vllm.platforms import current_platform
    from vllm.utils.deep_gemm import fp8_fp4_mqa_logits
    from vllm.v1.worker.workspace import current_workspace_manager

    if not current_platform.is_cuda():
        raise _Fallback()

    attn_metadata = get_forward_context().attn_metadata
    if not isinstance(attn_metadata, dict):
        raise _Fallback()

    layer_key = self.k_cache.prefix
    meta = attn_metadata.get(layer_key)
    # Linear retrieval applies only to prefill. In particular, a mixed
    # scheduler step is handed to the original op as one unit so K insertion
    # and persistent-buffer writes are never duplicated.
    if not _is_pure_prefill(meta):
        raise _Fallback()

    fp8_dtype = current_platform.fp8_dtype()
    topk = self.topk_tokens
    buffer = self.topk_indices_buffer
    layer = _layer_id(layer_key)
    configured_budget = _BUDGET.for_layer(layer)

    @eager_break_during_capture
    def _run() -> torch.Tensor:
        live_meta = get_forward_context().attn_metadata[layer_key]
        slot_mapping = live_meta.slot_mapping
        num_tokens = slot_mapping.shape[0]

        if not self.skip_k_cache_insert:
            ops.indexer_k_quant_and_cache(
                k[:num_tokens],
                self.k_cache.kv_cache,
                slot_mapping,
                self.quant_block_size,
                self.scale_fmt,
            )
        buffer[: hidden_states.shape[0]] = -1
        _prefill(live_meta.prefill)
        return buffer

    def _stage1_scores(q_chunk, w_chunk, k_values, k_scales, starts, ends):
        scores = linear_prefill_scores(
            q_chunk, k_values, k_scales, w_chunk, starts, ends
        )
        if scores is not None:
            return scores, True

        # Portable identity: ReLU(x) - ReLU(-x) = x. This path reuses the
        # production MQA scorer when the Triton kernel is unavailable.
        folded = torch.einsum("th,thd->td", w_chunk, q_chunk.float())
        q_pos, q_neg, half_scale = _quantize_pm(folded, fp8_dtype)
        q_pos, stage1_weights = _pad_stage1_heads(q_pos, half_scale)
        q_neg, _ = _pad_stage1_heads(q_neg, half_scale)
        positive = fp8_fp4_mqa_logits(
            (q_pos, None),
            (k_values, k_scales),
            stage1_weights,
            starts,
            ends,
            clean_logits=True,
        )
        negative = fp8_fp4_mqa_logits(
            (q_neg, None),
            (k_values, k_scales),
            stage1_weights,
            starts,
            ends,
            clean_logits=True,
        )
        return positive - negative, False

    def _compressed_mqa_logits(
        q_chunk, w_chunk, gathered_values, gathered_scales, width
    ):
        deep_gemm_utils._lazy_init()
        implementation = deep_gemm_utils._fp8_fp4_mqa_logits_impl
        if implementation is None:
            raise RuntimeError("DeepGEMM MQA logits backend is unavailable")
        starts = (
            torch.arange(
                q_chunk.shape[0], dtype=torch.int32, device=q_chunk.device
            )
            * width
        )
        return implementation(
            (q_chunk, None),
            (gathered_values, gathered_scales),
            w_chunk,
            starts,
            starts + width,
            clean_logits=False,
            max_seqlen_k=width,
        )

    def _rescore_exact(
        q_chunk,
        w_chunk,
        k_values,
        k_scales,
        candidates,
        row_starts,
        row_ends,
        candidate_is_local=False,
    ):
        scores = stage2_prefill_scores(
            q_chunk,
            k_values,
            k_scales,
            w_chunk,
            candidates,
            row_starts,
            row_ends,
            candidate_is_local=candidate_is_local,
        )
        if scores is not None:
            return scores

        # The fused path consumes production int32 local positions directly.
        # Only the rare portable DeepGEMM fallback needs global indices.
        if candidate_is_local:
            candidates = torch.where(
                candidates >= 0,
                candidates.long() + row_starts.to(torch.long).unsqueeze(1),
                candidates.long(),
            )

        rows, budget = candidates.shape
        scores = torch.empty(
            (rows, budget), dtype=torch.float32, device=q_chunk.device
        )
        max_gather_bytes = _STAGE2_GATHER_MB * 1024 * 1024
        bytes_per_row = budget * self.head_dim * k_values.element_size()
        rows_per_chunk = max(1, max_gather_bytes // bytes_per_row)
        for row_start in range(0, rows, rows_per_chunk):
            row_end = min(row_start + rows_per_chunk, rows)
            selected = candidates[row_start:row_end]
            safe = torch.where(selected >= 0, selected, torch.zeros_like(selected))
            gathered_values = k_values[safe.reshape(-1)]
            gathered_scales = k_scales[safe.reshape(-1)]
            scores[row_start:row_end].copy_(
                _compressed_mqa_logits(
                    q_chunk[row_start:row_end],
                    w_chunk[row_start:row_end],
                    gathered_values,
                    gathered_scales,
                    budget,
                )
            )
        valid = (
            (candidates >= 0)
            & (candidates >= row_starts.to(torch.long).unsqueeze(1))
            & (candidates < row_ends.to(torch.long).unsqueeze(1))
        )
        scores.masked_fill_(~valid, float("-inf"))
        return scores

    def _prefill(prefill_meta) -> None:
        workspace = current_workspace_manager()
        k_values_full, k_scales_full_u8 = workspace.get_simultaneous(
            ((self.max_total_seq_len, self.head_dim), fp8_dtype),
            ((self.max_total_seq_len, 4), torch.uint8),
        )
        exact_max_entries = _dispatch_threshold(configured_budget)

        for chunk in prefill_meta.chunks:
            row_starts, row_ends = chunk.cu_seqlen_ks, chunk.cu_seqlen_ke
            visible_entries = min(
                chunk.max_local_total_seq_lens, self.max_model_len
            )
            k_values = k_values_full[: chunk.max_local_total_seq_lens]
            k_scales_u8 = k_scales_full_u8[: chunk.max_local_total_seq_lens]
            if not chunk.skip_kv_gather and chunk.local_total_seq_lens > 0:
                ops.cp_gather_indexer_k_quant_cache(
                    self.k_cache.kv_cache,
                    k_values,
                    k_scales_u8,
                    chunk.block_table,
                    chunk.local_cu_seq_lens,
                )

            token_start, token_end = chunk.token_start, chunk.token_end
            out = buffer[token_start:token_end, :topk]
            if chunk.local_total_seq_lens == 0:
                out.fill_(-1)
                continue

            k_scales = k_scales_u8.view(torch.float32).squeeze(-1)
            q_chunk = q_quant[token_start:token_end]
            w_chunk = weights[token_start:token_end]
            valid_counts = (row_ends - row_starts).to(torch.long)

            # Short prefixes are faster on the unchanged production kernel.
            # Thresholds are calibrated separately for each paper budget.
            if visible_entries <= exact_max_entries:
                logits = fp8_fp4_mqa_logits(
                    (q_chunk, None),
                    (k_values, k_scales),
                    w_chunk,
                    row_starts,
                    row_ends,
                    clean_logits=False,
                )
                ops.top_k_per_row_prefill(
                    logits,
                    row_starts,
                    row_ends,
                    out,
                    logits.shape[0],
                    logits.stride(0),
                    logits.stride(1),
                    topk,
                )
                continue

            # When every visible key fits in the final budget, selection is an
            # all-select operation and no indexer score is needed.
            if visible_entries <= topk:
                natural = torch.arange(
                    topk, dtype=out.dtype, device=out.device
                ).unsqueeze(0)
                natural = torch.where(
                    natural < valid_counts.unsqueeze(1),
                    natural,
                    torch.full_like(natural, -1),
                )
                out.copy_(natural)
                continue

            budget = min(configured_budget, visible_entries)
            stage1_scores, already_masked = _stage1_scores(
                q_chunk,
                w_chunk,
                k_values,
                k_scales,
                row_starts,
                row_ends,
            )
            if not already_masked:
                entry_ids = torch.arange(
                    stage1_scores.shape[1], device=stage1_scores.device
                )
                valid = (
                    (
                        entry_ids.unsqueeze(0)
                        >= row_starts.to(torch.long).unsqueeze(1)
                    )
                    & (
                        entry_ids.unsqueeze(0)
                        < row_ends.to(torch.long).unsqueeze(1)
                    )
                    & torch.isfinite(stage1_scores)
                )
                stage1_scores.masked_fill_(~valid, float("-inf"))
            if configured_budget == topk:
                # Direct B=K retrieval: exact reranking changes only order, not
                # the selected set consumed by downstream sparse attention.
                # Write production local int32 indices directly into the final
                # output buffer, matching the measured one-stage hot path.
                stage1_topb_prefill(
                    stage1_scores,
                    row_starts,
                    row_ends,
                    topk,
                    keep_local=True,
                    out=out,
                )
                continue

            candidates = stage1_topb_prefill(
                stage1_scores,
                row_starts,
                row_ends,
                budget,
                keep_local=True,
            )

            exact_scores = _rescore_exact(
                q_chunk,
                w_chunk,
                k_values,
                k_scales,
                candidates,
                row_starts,
                row_ends,
                candidate_is_local=True,
            )
            selected = final_topk_prefill(
                exact_scores, candidates, valid_counts, topk
            )
            out.copy_(selected.to(out.dtype))

    return _run()
