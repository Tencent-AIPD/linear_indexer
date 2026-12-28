# SPDX-License-Identifier: Apache-2.0
"""Opt-in capture of DeepSeek-V4.1 CSA2 indexer tensors.

The module is inert unless ``VLLM_DSV41_CAPTURE_CONTROL`` points to an
enabled JSON control file.  It is deliberately limited to eager,
batch-size-one, FP8-indexer-cache prefill runs.  Tensor-parallel replicas all
execute the hook, but only global rank zero writes files.

The capture is performed around the production vLLM indexer kernels.  Thus
``production_scores_raw`` and ``production_topk_indices`` are kernel outputs,
while the stored Q/K/weight tensors are exactly the quantized operands used by
that kernel (represented losslessly as bf16 where possible for portability).
"""

from __future__ import annotations

import json
import os
import re
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

import torch


CONTROL_ENV = "VLLM_DSV41_CAPTURE_CONTROL"


@dataclass
class _CallContext:
    prefix: str
    positions: torch.Tensor
    compress_ratio: int
    layer_mode: str
    candidate_block_size: int
    topk_tokens: int
    n_heads: int
    head_dim: int


@dataclass
class _CaptureState:
    enabled: bool = False
    output_dir: Path | None = None
    prompt_id: str = ""
    query_positions: tuple[int, ...] = ()
    current: _CallContext | None = None
    completed: dict[str, dict[str, Any]] = field(default_factory=dict)


_STATE = _CaptureState()
_CONTROL_SIGNATURE: tuple[int, int, int] | None = None


def _rank() -> int:
    try:
        from vllm.distributed import get_world_group

        return int(get_world_group().rank)
    except Exception:
        return int(os.getenv("RANK", os.getenv("LOCAL_RANK", "0")))


def _layer_name(prefix: Any) -> str:
    text = str(prefix)
    match = re.search(r"layers\.(\d+)\.(?:self_)?attn(?:\.indexer)?", text)
    if match:
        return f"layer_{int(match.group(1)):03d}"
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", text).replace(".", "_")


def _layer_id(prefix: Any) -> int:
    match = re.search(r"layers\.(\d+)\.", str(prefix))
    return int(match.group(1)) if match else -1


def _configure(control: dict[str, Any]) -> None:
    _STATE.enabled = bool(control.get("enabled", False))
    output_dir = control.get("output_dir")
    _STATE.output_dir = Path(output_dir).resolve() if output_dir else None
    _STATE.prompt_id = str(control.get("prompt_id", ""))
    _STATE.query_positions = tuple(
        sorted(set(int(x) for x in control.get("query_positions", ())))
    )
    _STATE.current = None
    _STATE.completed.clear()
    if _STATE.enabled:
        if _STATE.output_dir is None:
            raise ValueError("output_dir is required when capture is enabled")
        if not _STATE.prompt_id:
            raise ValueError("prompt_id is required when capture is enabled")
        if not _STATE.query_positions:
            raise ValueError("query_positions must not be empty")
        _STATE.output_dir.mkdir(parents=True, exist_ok=True)


def _refresh_control() -> None:
    global _CONTROL_SIGNATURE
    value = os.getenv(CONTROL_ENV)
    if not value:
        return
    path = Path(value)
    try:
        stat = path.stat()
    except FileNotFoundError:
        return
    signature = (stat.st_ino, stat.st_mtime_ns, stat.st_size)
    if signature == _CONTROL_SIGNATURE:
        return
    with path.open(encoding="utf-8") as file:
        control = json.load(file)
    _configure(control)
    _CONTROL_SIGNATURE = signature


def _capture_enabled() -> bool:
    _refresh_control()
    return _STATE.enabled and _rank() == 0


@contextmanager
def capture_indexer_call(
    *,
    prefix: Any,
    positions: torch.Tensor,
    compress_ratio: int,
    uses_candidates: bool,
    candidate_write: bool,
    candidate_block_size: int,
    topk_tokens: int,
    n_heads: int,
    head_dim: int,
) -> Iterator[None]:
    """Associate a generic sparse-indexer custom-op call with a V4.1 layer."""
    if not _capture_enabled():
        yield
        return
    if _STATE.current is not None:
        raise RuntimeError("Nested V4.1 indexer capture calls are unsupported")
    if candidate_write:
        layer_mode = "candidate_source"
    elif uses_candidates:
        layer_mode = "reindex"
    else:
        layer_mode = "full"
    _STATE.current = _CallContext(
        prefix=str(prefix),
        positions=positions.detach(),
        compress_ratio=int(compress_ratio),
        layer_mode=layer_mode,
        candidate_block_size=int(candidate_block_size),
        topk_tokens=int(topk_tokens),
        n_heads=int(n_heads),
        head_dim=int(head_dim),
    )
    try:
        yield
    finally:
        _STATE.current = None


def _sample_chunk_rows(
    token_start: int, token_end: int
) -> tuple[torch.Tensor, torch.Tensor]:
    context = _STATE.current
    if context is None or token_end <= token_start:
        empty = torch.empty(0, dtype=torch.long)
        return empty, empty
    positions = context.positions[token_start:token_end]
    if positions.numel() == 0:
        empty = torch.empty(0, dtype=torch.long, device=positions.device)
        return empty, empty
    wanted = torch.tensor(
        _STATE.query_positions, dtype=positions.dtype, device=positions.device
    )
    rows = torch.searchsorted(positions, wanted)
    valid = rows < positions.numel()
    safe = rows.clamp(max=positions.numel() - 1)
    valid &= positions[safe] == wanted
    return safe[valid].to(torch.long), wanted[valid].to(torch.long)


def _fp8_k_to_cpu(
    k_quant: torch.Tensor, k_scale: torch.Tensor, n: int
) -> tuple[torch.Tensor, torch.Tensor]:
    if not k_quant.dtype.is_floating_point:
        raise RuntimeError(
            "V4.1 research capture supports the FP8 indexer cache only; "
            "launch with attention_config.indexer_kv_dtype='fp8'."
        )
    scales = k_scale[:n]
    if not scales.dtype.is_floating_point:
        scales = scales.contiguous().view(torch.float32)
    else:
        scales = scales.float()
    scales = scales.reshape(n, -1)[:, 0]
    # Every FP8 value is exactly representable in bf16. Keeping its fp32 scale
    # separately avoids an additional rounding step in offline reconstruction.
    return (
        k_quant[:n].to(torch.bfloat16).cpu(),
        scales.to(torch.float32).cpu(),
    )


def capture_prefill_before_mask(
    *,
    token_start: int,
    token_end: int,
    q_quant: torch.Tensor,
    q_scale: torch.Tensor | None,
    weights: torch.Tensor,
    k_quant: torch.Tensor,
    k_scale: torch.Tensor,
    logits: torch.Tensor,
    cu_seqlen_ks: torch.Tensor,
    cu_seqlen_ke: torch.Tensor,
    use_fp4_cache: bool,
) -> None:
    """Save selected rows before V4.1's HSI candidate mask mutates logits."""
    if not _capture_enabled() or _STATE.current is None:
        return
    if use_fp4_cache or q_scale is not None:
        raise RuntimeError(
            "This H20 capture path requires an FP8 indexer cache, not MXFP4."
        )
    rows, sampled_positions = _sample_chunk_rows(token_start, token_end)
    if rows.numel() == 0:
        return
    starts = cu_seqlen_ks[rows.to(cu_seqlen_ks.device)].to(torch.long)
    ends = cu_seqlen_ke[rows.to(cu_seqlen_ke.device)].to(torch.long)
    if starts.numel() and int(starts.min().item()) != 0:
        raise RuntimeError("V4.1 capture requires batch_size=1 prefill")
    counts = ends - starts
    max_entries = int(ends.max().item()) if ends.numel() else 0
    context = _STATE.current
    key = _layer_name(context.prefix)
    completed = _STATE.completed.setdefault(
        key,
        {
            "samples": {},
            "k_index_post_rope_quant": None,
            "k_index_scale": None,
            "prefix": context.prefix,
            "layer_id": _layer_id(context.prefix),
            "layer_mode": context.layer_mode,
            "compress_ratio": context.compress_ratio,
            "candidate_block_size": context.candidate_block_size,
            "topk_tokens": context.topk_tokens,
            "n_heads": context.n_heads,
            "head_dim": context.head_dim,
        },
    )
    k_cpu, k_scale_cpu = _fp8_k_to_cpu(k_quant, k_scale, max_entries)
    old_k = completed["k_index_post_rope_quant"]
    if old_k is None or k_cpu.shape[0] >= old_k.shape[0]:
        completed["k_index_post_rope_quant"] = k_cpu
        completed["k_index_scale"] = k_scale_cpu

    q_rows = q_quant[rows.to(q_quant.device)].detach().to(torch.bfloat16).cpu()
    w_rows = weights[rows.to(weights.device)].detach().float().cpu()
    score_rows = logits[rows.to(logits.device), :max_entries].detach().float().cpu()
    samples = completed["samples"]
    for offset, position_tensor in enumerate(sampled_positions.cpu()):
        position = int(position_tensor.item())
        count = int(counts[offset].item())
        samples[position] = {
            "q": q_rows[offset],
            "weights": w_rows[offset],
            "production_scores_raw": score_rows[offset, :count].clone(),
            "valid_entry_count": count,
        }


def capture_prefill_after_topk(
    *,
    token_start: int,
    token_end: int,
    topk_indices: torch.Tensor,
    candidate_blocks: torch.Tensor | None,
) -> None:
    """Attach production Top-K/candidate blocks and atomically save a layer."""
    if not _capture_enabled() or _STATE.current is None:
        return
    rows, sampled_positions = _sample_chunk_rows(token_start, token_end)
    if rows.numel() == 0:
        return
    context = _STATE.current
    key = _layer_name(context.prefix)
    completed = _STATE.completed.get(key)
    if completed is None:
        raise RuntimeError(f"Missing pre-mask capture state for {key}")
    topk_cpu = topk_indices[rows.to(topk_indices.device)].detach().to(torch.int32).cpu()
    candidates_cpu = (
        candidate_blocks[rows.to(candidate_blocks.device)]
        .detach()
        .to(torch.int32)
        .cpu()
        if candidate_blocks is not None
        else None
    )
    samples = completed["samples"]
    for offset, position_tensor in enumerate(sampled_positions.cpu()):
        position = int(position_tensor.item())
        sample = samples[position]
        sample["production_topk_indices"] = topk_cpu[offset]
        sample["candidate_blocks"] = (
            candidates_cpu[offset] if candidates_cpu is not None else None
        )
    _save_completed(key)


def _save_completed(key: str) -> None:
    completed = _STATE.completed[key]
    samples = completed["samples"]
    positions = sorted(
        position
        for position, sample in samples.items()
        if "production_topk_indices" in sample
    )
    if not positions:
        return
    saved_k = completed["k_index_post_rope_quant"]
    if saved_k is None:
        raise RuntimeError(f"No index K captured for {key}")
    n_entries = int(saved_k.shape[0])
    raw_scores = torch.full(
        (len(positions), n_entries), -torch.inf, dtype=torch.float32
    )
    for row, position in enumerate(positions):
        sample = samples[position]
        count = min(int(sample["valid_entry_count"]), n_entries)
        raw_scores[row, :count] = sample["production_scores_raw"][:count]

    candidate_width = max(
        (
            int(samples[position]["candidate_blocks"].numel())
            for position in positions
            if samples[position]["candidate_blocks"] is not None
        ),
        default=0,
    )
    candidate_tensor = torch.full(
        (len(positions), candidate_width), -1, dtype=torch.int32
    )
    if candidate_width:
        for row, position in enumerate(positions):
            blocks = samples[position]["candidate_blocks"]
            if blocks is not None:
                candidate_tensor[row, : blocks.numel()] = blocks

    payload = {
        "schema_version": 2,
        "model_family": "DeepSeek-V4.1",
        "prompt_id": _STATE.prompt_id,
        "layer_prefix": completed["prefix"],
        "layer_id": completed["layer_id"],
        "layer_mode": completed["layer_mode"],
        "rank": _rank(),
        "sampled_query_positions": torch.tensor(positions, dtype=torch.int64),
        "q_index_post_rope_quant_dequant": torch.stack(
            [samples[position]["q"] for position in positions]
        ),
        "index_head_weights_effective": torch.stack(
            [samples[position]["weights"] for position in positions]
        ),
        "k_index_post_rope_quant": saved_k,
        "k_index_scale": completed["k_index_scale"],
        "production_scores_raw": raw_scores,
        "production_topk_indices": torch.stack(
            [samples[position]["production_topk_indices"] for position in positions]
        ),
        "candidate_blocks": candidate_tensor,
        "valid_entry_count": torch.tensor(
            [samples[position]["valid_entry_count"] for position in positions],
            dtype=torch.int32,
        ),
        "compress_ratio": completed["compress_ratio"],
        "candidate_block_size": completed["candidate_block_size"],
        "topk_tokens": completed["topk_tokens"],
        "n_heads": completed["n_heads"],
        "head_dim": completed["head_dim"],
        "capture_note": (
            "FP8 Q values with their per-row scale folded into effective head "
            "weights; FP8 K values plus fp32 scales; raw production logits before HSI "
            "masking; production Top-K and native HSI block IDs."
        ),
    }
    assert _STATE.output_dir is not None
    directory = _STATE.output_dir / _STATE.prompt_id
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{key}.csa2.rank000.pt"
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)
