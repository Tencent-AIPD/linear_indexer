# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Opt-in tensor capture for DeepSeek-V4 long-context research.

This module is inert unless ``configure_capture`` enables it inside a worker.
It is intended for eager, batch-size-one prefill experiments only.

Both single-step and chunked prefill are supported: per-scheduler-step
staging lives in ``_STATE.csa_pending`` while completed samples accumulate
across steps in ``_STATE.csa_completed`` / ``_STATE.hca_completed``, keyed by
global query position, so a chunked capture yields the same payload layout
as a single-step capture of the same prompt.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch


@dataclass
class _CaptureState:
    enabled: bool = False
    output_dir: Path | None = None
    prompt_id: str = ""
    query_positions: tuple[int, ...] = ()
    # HCA tensor capture is opt-in (currently unused by the research
    # analyses); CSA capture is always on when capture is enabled.
    capture_hca: bool = False
    # CSA core-attention capture (q_main / gathered KV / combined indices /
    # sinks) for attention-mass & output fidelity analyses. Files land in
    # layer_XXX.attn.rank000.pt alongside the indexer captures.
    capture_attn: bool = False
    # Per-step staging for CSA queries (overwritten every scheduler step).
    csa_pending: dict[str, dict[str, Any]] = field(default_factory=dict)
    # Cross-step accumulated captures, keyed by layer name. Under chunked
    # prefill (max_num_batched_tokens < prompt length) each scheduler step
    # only sees its own token slice, so completed samples must persist
    # across steps until the prompt finishes.
    csa_completed: dict[str, dict[str, Any]] = field(default_factory=dict)
    hca_completed: dict[str, dict[str, Any]] = field(default_factory=dict)


_STATE = _CaptureState()
_CONTROL_SIGNATURE: tuple[int, int, int] | None = None


def configure_capture(
    enabled: bool,
    output_dir: str | None = None,
    prompt_id: str = "",
    query_positions: list[int] | tuple[int, ...] = (),
    capture_hca: bool = False,
    capture_attn: bool = False,
) -> dict[str, Any]:
    """Configure one capture session in the current model worker."""
    _STATE.enabled = enabled
    _STATE.output_dir = Path(output_dir).resolve() if output_dir else None
    _STATE.prompt_id = str(prompt_id)
    _STATE.query_positions = tuple(sorted(set(int(x) for x in query_positions)))
    _STATE.capture_hca = bool(capture_hca)
    _STATE.capture_attn = bool(capture_attn)
    _STATE.csa_pending.clear()
    _STATE.csa_completed.clear()
    _STATE.hca_completed.clear()
    if enabled:
        if _STATE.output_dir is None:
            raise ValueError("output_dir is required when capture is enabled")
        if not _STATE.query_positions:
            raise ValueError("query_positions must not be empty")
        _STATE.output_dir.mkdir(parents=True, exist_ok=True)
    return {
        "enabled": _STATE.enabled,
        "prompt_id": _STATE.prompt_id,
        "num_query_positions": len(_STATE.query_positions),
        "rank": _rank(),
    }


def _refresh_capture_control() -> None:
    """Load an atomically replaced control file shared by all local workers."""
    global _CONTROL_SIGNATURE
    path_value = os.getenv("VLLM_DSV4_CAPTURE_CONTROL")
    if not path_value:
        return
    path = Path(path_value)
    try:
        stat = path.stat()
    except FileNotFoundError:
        return
    signature = (stat.st_ino, stat.st_mtime_ns, stat.st_size)
    if signature == _CONTROL_SIGNATURE:
        return
    with path.open(encoding="utf-8") as file:
        control = json.load(file)
    configure_capture(
        enabled=bool(control.get("enabled", False)),
        output_dir=control.get("output_dir"),
        prompt_id=str(control.get("prompt_id", "")),
        query_positions=tuple(int(x) for x in control.get("query_positions", ())),
        capture_hca=bool(control.get("capture_hca", False)),
        capture_attn=bool(control.get("capture_attn", False)),
    )
    _CONTROL_SIGNATURE = signature


def is_capture_enabled() -> bool:
    _refresh_capture_control()
    return _STATE.enabled


def _rank() -> int:
    try:
        from vllm.distributed import get_world_group

        return int(get_world_group().rank)
    except Exception:
        return int(os.getenv("RANK", os.getenv("LOCAL_RANK", "0")))


def _tp_rank() -> int:
    try:
        from vllm.distributed import get_tensor_model_parallel_rank

        return int(get_tensor_model_parallel_rank())
    except Exception:
        return _rank()


def _layer_name(prefix: Any) -> str:
    text = str(prefix)
    match = re.search(r"layers\.(\d+)\.(?:self_)?attn(?:\.indexer)?", text)
    if match:
        return f"layer_{int(match.group(1)):03d}"
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", text).replace(".", "_")


def _save(prefix: Any, kind: str, payload: dict[str, Any], rank: int) -> None:
    assert _STATE.output_dir is not None
    directory = _STATE.output_dir / _STATE.prompt_id
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{_layer_name(prefix)}.{kind}.rank{rank:03d}.pt"
    payload = {
        "schema_version": 1,
        "prompt_id": _STATE.prompt_id,
        "layer_prefix": str(prefix),
        "rank": rank,
        **payload,
    }
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp_path)
    tmp_path.replace(path)


def _sample_rows(positions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    if not _STATE.query_positions or positions.numel() == 0:
        empty = torch.empty(0, dtype=torch.long, device=positions.device)
        return empty, empty
    wanted = torch.tensor(
        _STATE.query_positions, dtype=positions.dtype, device=positions.device
    )
    rows = torch.searchsorted(positions, wanted)
    valid = rows < positions.numel()
    safe_rows = rows.clamp(max=max(positions.numel() - 1, 0))
    valid &= positions[safe_rows] == wanted
    return safe_rows[valid].to(torch.long), wanted[valid].to(torch.long)


def _apply_gptj_rope(
    q: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    rope_dim: int,
) -> torch.Tensor:
    out = q.clone()
    half = rope_dim // 2
    rotary = q[..., -rope_dim:].float()
    cache = cos_sin_cache[positions]
    cos = cache[..., :half].float().unsqueeze(1)
    sin = cache[..., half:rope_dim].float().unsqueeze(1)
    even = rotary[..., 0::2]
    odd = rotary[..., 1::2]
    rotated = torch.empty_like(rotary)
    rotated[..., 0::2] = even * cos - odd * sin
    rotated[..., 1::2] = odd * cos + even * sin
    out[..., -rope_dim:] = rotated.to(out.dtype)
    return out


def capture_csa_queries(
    prefix: Any,
    positions: torch.Tensor,
    q_pre_rope: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    index_head_weights: torch.Tensor,
    rope_dim: int,
    softmax_scale: float,
    head_scale: float,
) -> None:
    """Stage sampled CSA queries until production logits become available."""
    if not _STATE.enabled or _tp_rank() != 0:
        return
    rows, sampled_positions = _sample_rows(positions)
    if rows.numel() == 0:
        return
    q_pre = q_pre_rope[rows].detach()
    q_post = _apply_gptj_rope(q_pre, sampled_positions, cos_sin_cache, rope_dim)
    _STATE.csa_pending[_layer_name(prefix)] = {
        "sampled_query_positions": sampled_positions.cpu(),
        "query_token_rows": rows.cpu(),
        "q_index_pre_rope": q_pre.to(torch.bfloat16).cpu(),
        "q_index_post_rope": q_post.to(torch.bfloat16).cpu(),
        "index_head_weights": index_head_weights[rows].detach().float().cpu(),
        "rope_dim": int(rope_dim),
        "attention_scale": float(softmax_scale),
        "index_head_scale": float(head_scale),
        "note": (
            "The production V4 indexer has no Hadamard transform. "
            "The last rope_dim coordinates are the GPT-J RoPE subspace."
        ),
    }


def _apply_neox_rope_first(
    q: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    rope_dim: int,
) -> torch.Tensor:
    """NeoX RoPE on the FIRST rope_dim coordinates (DeepSeek-V3.2 indexer).

    Pairs are (i, i + rope_dim/2); mirrors the is_neox branch of
    _fused_indexer_q_rope_quant_kernel in
    vllm/model_executor/layers/sparse_attn_indexer.py.
    """
    out = q.clone()
    half = rope_dim // 2
    rotary = q[..., :rope_dim].float()
    cache = cos_sin_cache[positions]
    cos = cache[..., :half].float().unsqueeze(1)
    sin = cache[..., half:rope_dim].float().unsqueeze(1)
    x0 = rotary[..., :half]
    x1 = rotary[..., half:]
    rotated = torch.empty_like(rotary)
    rotated[..., :half] = x0 * cos - x1 * sin
    rotated[..., half:] = x1 * cos + x0 * sin
    out[..., :rope_dim] = rotated.to(out.dtype)
    return out


def capture_v32_indexer_queries(
    prefix: Any,
    positions: torch.Tensor,
    q_pre_rope: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    index_head_weights: torch.Tensor,
    rope_dim: int,
    softmax_scale: float,
    head_scale: float,
) -> None:
    """Stage sampled DeepSeek-V3.2 (DSA) indexer queries.

    Unlike V4, the indexer K cache is per-token (no 4-token compression), and
    RoPE is NeoX on the FIRST rope_dim dims. index_head_weights is the raw
    per-head weight BEFORE the q_scale/softmax_scale/head_scale folding
    (same convention as capture_csa_queries).
    """
    if not _STATE.enabled or _tp_rank() != 0:
        if os.getenv("VLLM_CAPTURE_DEBUG") == "1":
            print(
                f"[capture] v32 stage skip {prefix}: enabled={_STATE.enabled} "
                f"tp_rank={_tp_rank()} env={os.getenv('VLLM_DSV4_CAPTURE_CONTROL')}",
                flush=True,
            )
        return
    rows, sampled_positions = _sample_rows(positions)
    if os.getenv("VLLM_CAPTURE_DEBUG") == "1":
        print(
            f"[capture] v32 stage {prefix}: positions={positions.numel()} "
            f"[{int(positions.min())}..{int(positions.max())}] "
            f"wanted={len(_STATE.query_positions)} rows_matched={rows.numel()}",
            flush=True,
        )
    if rows.numel() == 0:
        return
    q_pre = q_pre_rope[rows].detach()
    q_post = _apply_neox_rope_first(
        q_pre, sampled_positions, cos_sin_cache, rope_dim
    )
    _STATE.csa_pending[_layer_name(prefix)] = {
        "sampled_query_positions": sampled_positions.cpu(),
        "query_token_rows": rows.cpu(),
        "q_index_pre_rope": q_pre.to(torch.bfloat16).cpu(),
        "q_index_post_rope": q_post.to(torch.bfloat16).cpu(),
        "index_head_weights": index_head_weights[rows].detach().float().cpu(),
        "rope_dim": int(rope_dim),
        "attention_scale": float(softmax_scale),
        "index_head_scale": float(head_scale),
        "note": (
            "DeepSeek-V3.2 DSA indexer: NeoX RoPE on the FIRST rope_dim "
            "coordinates [rope|nope]; K cache is per-token "
            "(compress_ratio=1); production top-k width is index_topk."
        ),
    }


def capture_csa_prefill_chunk(
    prefix: Any,
    token_start: int,
    token_end: int,
    k_quant: torch.Tensor,
    k_scale: torch.Tensor,
    logits: torch.Tensor,
    topk_indices: torch.Tensor,
    cu_seqlen_ks: torch.Tensor,
    cu_seqlen_ke: torch.Tensor,
    compress_ratio: int,
) -> None:
    """Accumulate sampled CSA rows across indexer prefill chunks and steps.

    Within one scheduler step ``csa_pending`` holds this step's staged
    queries (token rows are step-local). Completed samples are moved into
    ``csa_completed`` keyed by global query position, so chunked prefill
    (multiple scheduler steps per prompt) accumulates a full prompt's
    samples instead of keeping only the last step's. The saved payload is
    identical in layout to the single-step capture.
    """
    if not _STATE.enabled or _tp_rank() != 0:
        return
    pending_key = _layer_name(prefix)
    pending = _STATE.csa_pending.get(pending_key)
    if pending is None:
        if os.getenv("VLLM_CAPTURE_DEBUG") == "1":
            print(
                f"[capture] chunk no-pending {pending_key} "
                f"(have: {list(_STATE.csa_pending)}) enabled={_STATE.enabled}",
                flush=True,
            )
        return
    query_rows = pending["query_token_rows"].to(torch.long)
    selected = (query_rows >= token_start) & (query_rows < token_end)
    if not bool(selected.any()):
        return
    selected_sample_rows = torch.nonzero(selected, as_tuple=False).flatten()
    local_rows = query_rows[selected] - token_start
    starts = cu_seqlen_ks[local_rows.to(cu_seqlen_ks.device)].to(torch.long)
    ends = cu_seqlen_ke[local_rows.to(cu_seqlen_ke.device)].to(torch.long)
    if starts.numel() and int(starts.min().item()) != 0:
        raise RuntimeError("Research capture currently requires batch_size=1 prefill")
    valid_counts = ends - starts
    max_entries = int(ends.max().item()) if ends.numel() else 0

    if not k_quant.dtype.is_floating_point:
        raise RuntimeError("Research capture currently supports the FP8 indexer cache")
    scales = k_scale[:max_entries]
    if scales.ndim > 1:
        scales = scales.view(torch.float32).reshape(max_entries, -1)[:, 0]
    k_dequant = k_quant[:max_entries].float() * scales.float().unsqueeze(-1)

    selected_logits = logits[local_rows.to(logits.device), :max_entries].float()
    arange = torch.arange(max_entries, device=selected_logits.device)
    selected_logits = selected_logits.masked_fill(
        arange.unsqueeze(0) >= valid_counts.to(selected_logits.device).unsqueeze(1),
        -torch.inf,
    )
    selected_topk = topk_indices[local_rows.to(topk_indices.device)].to(torch.long)
    safe_topk = selected_topk.clamp(min=0, max=max(max_entries - 1, 0))
    topk_scores = selected_logits.gather(1, safe_topk)
    topk_scores = topk_scores.masked_fill(selected_topk < 0, -torch.inf)

    completed = _STATE.csa_completed.setdefault(
        pending_key,
        {
            "samples": {},  # global query position -> per-query tensors
            "k_index_post_rope_dequant": None,
            "rope_dim": pending["rope_dim"],
            "attention_scale": pending["attention_scale"],
            "index_head_scale": pending["index_head_scale"],
            "note": pending["note"],
            "compress_ratio": int(compress_ratio),
        },
    )
    # Later prefill steps gather a strictly larger prefix of the indexer K
    # cache; keep the most complete dequantized copy.
    previous_k = completed["k_index_post_rope_dequant"]
    if previous_k is None or k_dequant.shape[0] >= previous_k.shape[0]:
        completed["k_index_post_rope_dequant"] = k_dequant.to(torch.bfloat16).cpu()

    samples = completed["samples"]
    staged_positions = pending["sampled_query_positions"].to(torch.long)
    for offset, sample_row in enumerate(selected_sample_rows.tolist()):
        position = int(staged_positions[sample_row].item())
        count = int(valid_counts[offset].item())
        samples[position] = {
            "q_index_pre_rope": pending["q_index_pre_rope"][sample_row],
            "q_index_post_rope": pending["q_index_post_rope"][sample_row],
            "index_head_weights": pending["index_head_weights"][sample_row],
            "production_scores": selected_logits[offset, :count]
            .to(torch.float16)
            .cpu(),
            "production_topk_indices": selected_topk[offset].to(torch.int32).cpu(),
            "production_topk_scores": topk_scores[offset].to(torch.float16).cpu(),
            "valid_entry_count": count,
        }

    saved_k = completed["k_index_post_rope_dequant"]
    saved_entries = saved_k.shape[0]
    captured_positions = sorted(samples)
    production_scores = torch.full(
        (len(captured_positions), saved_entries), -torch.inf, dtype=torch.float16
    )
    for output_row, position in enumerate(captured_positions):
        sample = samples[position]
        count = min(sample["valid_entry_count"], saved_entries)
        production_scores[output_row, :count] = sample["production_scores"][:count]

    positions_tensor = torch.tensor(captured_positions, dtype=torch.long)
    spans_base = torch.arange(saved_entries, dtype=torch.int64)
    overlap_groups = int(compress_ratio == 4)
    span_starts = ((spans_base - overlap_groups) * compress_ratio).clamp_min(0)
    span_ends = (spans_base + 1) * compress_ratio
    payload = {
        "sampled_query_positions": positions_tensor,
        # batch_size=1 prefill: step-local row == global token position.
        "query_token_rows": positions_tensor.clone(),
        "q_index_pre_rope": torch.stack(
            [samples[p]["q_index_pre_rope"] for p in captured_positions]
        ),
        "q_index_post_rope": torch.stack(
            [samples[p]["q_index_post_rope"] for p in captured_positions]
        ),
        "index_head_weights": torch.stack(
            [samples[p]["index_head_weights"] for p in captured_positions]
        ),
        "rope_dim": completed["rope_dim"],
        "attention_scale": completed["attention_scale"],
        "index_head_scale": completed["index_head_scale"],
        "note": completed["note"],
        "k_index_post_rope_dequant": saved_k,
        "production_scores": production_scores,
        "production_topk_indices": torch.stack(
            [samples[p]["production_topk_indices"] for p in captured_positions]
        ),
        "production_topk_scores": torch.stack(
            [samples[p]["production_topk_scores"] for p in captured_positions]
        ),
        "valid_entry_count": torch.tensor(
            [samples[p]["valid_entry_count"] for p in captured_positions],
            dtype=torch.int32,
        ),
        "csa_entry_spans": torch.stack((span_starts, span_ends), dim=1),
        "compress_ratio": completed["compress_ratio"],
    }
    _save(prefix, "csa", payload, rank=_rank())


def capture_csa_attn_prefill(
    prefix: Any,
    q: torch.Tensor,
    positions: torch.Tensor,
    kv: torch.Tensor,
    compressed_count: int,
    combined_indices: torch.Tensor,
    combined_lens: torch.Tensor,
    topk_indices: torch.Tensor,
    query_start: int,
    query_end: int,
    attention_scale: float,
    attention_sink_logits: torch.Tensor,
    compress_ratio: int,
    num_local_heads: int,
    window_size: int,
    attn_out: torch.Tensor | None = None,
) -> None:
    """Capture CSA core-attention tensors for fidelity analyses (ratio==4).

    Saves, per sampled query row: post-RoPE main q (local heads), the
    gathered [compressed | SWA] KV buffer, the combined selection indices,
    the raw indexer top-k, attention scale and per-head sink logits. The
    offline analysis joins these with the indexer *.csa.* files on
    (prompt, layer, query position) and reconstructs the reference
    attention (softmax over selected compressed entries + SWA + sink).
    Accumulates across scheduler steps keyed by global query position.
    """
    if not _STATE.enabled or not _STATE.capture_attn or _tp_rank() != 0:
        # TP0 only (same convention as the indexer capture): the KV buffer is
        # TP-replicated, and per-rank copies are 7/8 redundant (they filled
        # the 200G quota once already).
        return
    query_positions = positions[query_start:query_end]
    rows, sampled_positions = _sample_rows(query_positions)
    if rows.numel() == 0:
        return
    if kv.shape[0] != 1:
        raise RuntimeError("Research capture currently requires batch_size=1 prefill")

    q_sample = q[query_start:query_end][rows, :num_local_heads].detach()
    idx = combined_indices[rows.to(combined_indices.device)].to(torch.long)
    lens = combined_lens[rows.to(combined_lens.device)].to(torch.long)
    topk = topk_indices[query_start:query_end][rows].detach()
    out_sample = (
        attn_out[query_start:query_end][rows, :num_local_heads].detach()
        if attn_out is not None
        else None
    )

    completed = _STATE.hca_completed.setdefault(
        _layer_name(prefix),
        {
            "samples": {},
            "kv_attn": None,
            "compressed_count": 0,
            "attention_scale": float(attention_scale),
            "attention_sink_logits": attention_sink_logits[:num_local_heads]
            .detach()
            .float()
            .cpu(),
            "compress_ratio": int(compress_ratio),
            "window_size": int(window_size),
            "num_local_heads": int(num_local_heads),
        },
    )
    if compressed_count >= completed["compressed_count"]:
        completed["kv_attn"] = kv[0].detach().to(torch.bfloat16).cpu()
        completed["compressed_count"] = compressed_count

    samples = completed["samples"]
    for row in range(rows.numel()):
        position = int(sampled_positions[row].item())
        samples[position] = {
            "q_main": q_sample[row].to(torch.bfloat16).cpu(),
            "combined_indices": idx[row].cpu(),
            "combined_len": int(lens[row].item()),
            "topk_indices_raw": topk[row].to(torch.int32).cpu(),
            "attn_out_prod": (
                out_sample[row].to(torch.bfloat16).cpu()
                if out_sample is not None
                else None
            ),
        }

    captured_positions = sorted(samples)
    saved_kv = completed["kv_attn"]
    positions_tensor = torch.tensor(captured_positions, dtype=torch.long)
    payload = {
        "sampled_query_positions": positions_tensor,
        "q_main": torch.stack([samples[p]["q_main"] for p in captured_positions]),
        "kv_attn": saved_kv,
        "compressed_count": completed["compressed_count"],
        "combined_indices": torch.stack(
            [samples[p]["combined_indices"] for p in captured_positions]
        ),
        "combined_lens": torch.tensor(
            [samples[p]["combined_len"] for p in captured_positions],
            dtype=torch.int32,
        ),
        "topk_indices_raw": torch.stack(
            [samples[p]["topk_indices_raw"] for p in captured_positions]
        ),
        "attn_out_prod": (
            torch.stack([samples[p]["attn_out_prod"] for p in captured_positions])
            if samples[captured_positions[0]]["attn_out_prod"] is not None
            else None
        ),
        "attention_scale": completed["attention_scale"],
        "attention_sink_logits": completed["attention_sink_logits"],
        "compress_ratio": completed["compress_ratio"],
        "window_size": completed["window_size"],
        "num_local_heads": completed["num_local_heads"],
        "note": (
            "kv_attn rows [0:compressed_count) are 4:1-compressed MLA "
            "latents (entry ids = CSA entry ids); rows [compressed_count:) "
            "are sliding-window per-token latents. combined_indices index "
            "into kv_attn rows. q_main is post-RoPE bf16, local TP heads."
        ),
    }
    _save(prefix, "attn", payload, rank=_rank())


def capture_hca_prefill(
    prefix: Any,
    q: torch.Tensor,
    positions: torch.Tensor,
    kv: torch.Tensor,
    compressed_count: int,
    combined_indices: torch.Tensor,
    combined_lens: torch.Tensor,
    query_start: int,
    query_end: int,
    attention_scale: float,
    attention_sink_logits: torch.Tensor,
    compress_ratio: int,
    num_local_heads: int,
) -> None:
    """Save HCA Q/K and branch log-sum-exp statistics for sampled queries.

    Accumulates samples across scheduler steps (chunked prefill) keyed by
    global query position; the compressed-KV snapshot keeps the latest
    (largest-prefix) gather, matching the single-step payload layout.
    Skipped entirely unless the capture session opted into HCA tensors.
    """
    if not _STATE.enabled or not _STATE.capture_hca:
        return
    query_positions = positions[query_start:query_end]
    rows, sampled_positions = _sample_rows(query_positions)
    if rows.numel() == 0:
        return
    if kv.shape[0] != 1:
        raise RuntimeError("Research capture currently requires batch_size=1 prefill")

    q_sample = q[query_start:query_end][rows, :num_local_heads].detach().float()
    indices = combined_indices[rows.to(combined_indices.device)].to(torch.long)
    lengths = combined_lens[rows.to(combined_lens.device)].to(torch.long)
    global_lse = torch.full(
        (rows.numel(), num_local_heads), -torch.inf, device=q.device, dtype=torch.float32
    )
    local_lse = torch.full_like(global_lse, -torch.inf)
    for row in range(rows.numel()):
        valid = indices[row, : int(lengths[row].item())]
        valid = valid[valid >= 0]
        for is_global, target in ((True, global_lse), (False, local_lse)):
            branch = valid[valid < compressed_count] if is_global else valid[valid >= compressed_count]
            if branch.numel() == 0:
                continue
            keys = kv[0, branch].float()
            scores = torch.einsum("hd,kd->hk", q_sample[row], keys)
            target[row] = torch.logsumexp(scores * attention_scale, dim=-1)

    completed = _STATE.hca_completed.setdefault(
        _layer_name(prefix),
        {
            "samples": {},  # global query position -> per-query tensors
            "kv_hca_compressed": None,
            "compressed_count": 0,
            "attention_scale": float(attention_scale),
            "attention_sink_logits": attention_sink_logits[:num_local_heads]
            .detach()
            .float()
            .cpu(),
            "compress_ratio": int(compress_ratio),
            "num_local_heads": int(num_local_heads),
        },
    )
    # Later prefill steps gather a strictly larger compressed-KV prefix.
    if compressed_count >= completed["compressed_count"]:
        completed["kv_hca_compressed"] = (
            kv[0, :compressed_count].detach().to(torch.bfloat16).cpu()
        )
        completed["compressed_count"] = compressed_count

    samples = completed["samples"]
    for row in range(rows.numel()):
        position = int(sampled_positions[row].item())
        samples[position] = {
            "q_hca": q_sample[row].to(torch.bfloat16).cpu(),
            "local_logsumexp": local_lse[row].cpu(),
            "global_logsumexp": global_lse[row].cpu(),
        }

    captured_positions = sorted(samples)
    compressed_count = completed["compressed_count"]
    positions_tensor = torch.tensor(captured_positions, dtype=torch.long)
    spans_base = torch.arange(compressed_count, dtype=torch.int64)
    payload = {
        "sampled_query_positions": positions_tensor,
        "q_hca": torch.stack([samples[p]["q_hca"] for p in captured_positions]),
        "kv_hca_compressed": completed["kv_hca_compressed"],
        "valid_entry_count": ((positions_tensor + 1) // compress_ratio)
        .to(torch.int32)
        .cpu(),
        "attention_scale": completed["attention_scale"],
        "attention_sink_logits": completed["attention_sink_logits"],
        "local_logsumexp": torch.stack(
            [samples[p]["local_logsumexp"] for p in captured_positions]
        ),
        "global_logsumexp": torch.stack(
            [samples[p]["global_logsumexp"] for p in captured_positions]
        ),
        "hca_entry_spans": torch.stack(
            (spans_base * compress_ratio, (spans_base + 1) * compress_ratio), dim=1
        ),
        "compress_ratio": completed["compress_ratio"],
        "num_local_heads": completed["num_local_heads"],
    }
    _save(prefix, "hca", payload, rank=_rank())
