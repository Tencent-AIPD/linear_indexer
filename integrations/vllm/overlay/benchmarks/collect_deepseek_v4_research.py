# SPDX-License-Identifier: Apache-2.0
"""Run DeepSeek-V4 prefill and capture sampled CSA/HCA research tensors."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any

# Running this file as a script prepends benchmarks/ to sys.path, and the
# benchmarks/kernels/ subdirectory then shadows the pip-installed `kernels`
# package that transformers integrates with (is_kernels_available() finds the
# shadow and the subsequent "from kernels import CUDAProperties" fails).
# Drop the script directory from sys.path; this script imports no siblings.
_SCRIPT_DIR = Path(__file__).resolve().parent
sys.path = [
    entry
    for entry in sys.path
    if Path(entry or ".").resolve() != _SCRIPT_DIR
]


def _write_capture_control(
    path: Path,
    *,
    enabled: bool,
    output_dir: Path | None = None,
    prompt_id: str = "",
    query_positions: list[int] | tuple[int, ...] = (),
    capture_hca: bool = False,
    capture_attn: bool = False,
) -> None:
    control = {
        "enabled": enabled,
        "output_dir": str(output_dir.resolve()) if output_dir else None,
        "prompt_id": prompt_id,
        "query_positions": [int(x) for x in query_positions],
        "capture_hca": bool(capture_hca),
        "capture_attn": bool(capture_attn),
    }
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as file:
        json.dump(control, file)
        file.flush()
        os.fsync(file.fileno())
    temporary.replace(path)


def _load_dataset(path: Path, max_prompts: int | None) -> list[dict[str, Any]]:
    records = []
    with path.open(encoding="utf-8") as file:
        for line in file:
            if not line.strip():
                continue
            record = json.loads(line)
            required = {"prompt_id", "prompt_token_ids", "query_positions", "length"}
            missing = required - record.keys()
            if missing:
                raise ValueError(f"Dataset record is missing {sorted(missing)}")
            if len(record["prompt_token_ids"]) != int(record["length"]):
                raise ValueError(f"Length mismatch in {record['prompt_id']}")
            records.append(record)
            if max_prompts is not None and len(records) >= max_prompts:
                break
    if not records:
        raise ValueError(f"No records found in {path}")
    return records


def _generate_one(llm: Any, token_ids: list[int]) -> None:
    from vllm import SamplingParams

    llm.generate(
        [{"prompt_token_ids": token_ids}],
        SamplingParams(
            temperature=0.0,
            ignore_eos=True,
            max_tokens=1,
            detokenize=False,
        ),
        use_tqdm=False,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("data/dsv4_64k_capture.jsonl"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/dsv4_64k_capture"),
    )
    parser.add_argument("--tensor-parallel-size", type=int, default=8)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    parser.add_argument("--kv-cache-dtype", default="fp8_ds_mla")
    parser.add_argument("--max-prompts", type=int, default=None)
    parser.add_argument(
        "--max-num-batched-tokens",
        type=int,
        default=None,
        help="Scheduler chunk cap. Default: one full-prefill step (= max prompt "
        "length). Set a smaller value (e.g. 8192) for chunked-prefill capture "
        "on memory-constrained GPUs; the capture hook accumulates sampled "
        "queries across prefill steps.",
    )
    parser.add_argument(
        "--capture-hca",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Also capture HCA tensors (*.hca.rank*.pt). Off by default: the "
        "current L_F/CSA budget analyses only need the *.csa.rank000.pt files.",
    )
    parser.add_argument(
        "--capture-attn",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Also capture CSA core-attention tensors (*.attn.rank000.pt): "
        "main q, gathered compressed+SWA KV, combined indices, sinks — for "
        "attention-mass / attention-output fidelity analyses.",
    )
    parser.add_argument("--warmup", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--engine-args-json", default="{}")
    args = parser.parse_args()

    dataset_path = args.dataset.resolve()
    records = _load_dataset(dataset_path, args.max_prompts)
    max_length = max(int(record["length"]) for record in records)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    control_path = (args.output_dir / "capture_control.json").resolve()
    _write_capture_control(control_path, enabled=False)
    os.environ["VLLM_DSV4_CAPTURE_CONTROL"] = str(control_path)

    from vllm import LLM

    engine_args: dict[str, Any] = {
        "model": args.model,
        "skip_tokenizer_init": True,
        "tensor_parallel_size": args.tensor_parallel_size,
        "gpu_memory_utilization": args.gpu_memory_utilization,
        "kv_cache_dtype": args.kv_cache_dtype,
        "max_model_len": max_length + 1,
        "max_num_batched_tokens": max_length,
        "max_num_seqs": 1,
        "enable_prefix_caching": False,
        "enforce_eager": True,
        "seed": args.seed,
        "disable_log_stats": True,
    }
    extra_args = json.loads(args.engine_args_json)
    if not isinstance(extra_args, dict):
        raise TypeError("--engine-args-json must decode to an object")
    engine_args.update(extra_args)
    # Capture requires eager execution and batch_size=1. By default the whole
    # prompt is prefilled in a single scheduler step; a smaller
    # --max-num-batched-tokens enables chunked-prefill capture (the research
    # hook accumulates sampled queries across steps).
    engine_args["max_num_batched_tokens"] = (
        args.max_num_batched_tokens or max_length
    )
    engine_args["max_num_seqs"] = 1
    engine_args["enforce_eager"] = True
    chunked = engine_args["max_num_batched_tokens"] < max_length

    print("Loading model with engine arguments:")
    print(json.dumps({key: str(value) for key, value in engine_args.items()}, indent=2))
    llm = LLM(**engine_args)

    if args.warmup:
        print(f"Warmup: {records[0]['prompt_id']}")
        _generate_one(llm, records[0]["prompt_token_ids"])

    completed: list[str] = []
    for record in records:
        prompt_id = str(record["prompt_id"])
        print(f"Capturing: {prompt_id}")
        _write_capture_control(
            control_path,
            enabled=True,
            output_dir=args.output_dir,
            prompt_id=prompt_id,
            query_positions=record["query_positions"],
            capture_hca=args.capture_hca,
            capture_attn=args.capture_attn,
        )
        try:
            _generate_one(llm, record["prompt_token_ids"])
        finally:
            _write_capture_control(control_path, enabled=False)
        completed.append(prompt_id)

    digest = hashlib.sha256(dataset_path.read_bytes()).hexdigest()
    manifest = {
        "schema_version": 1,
        "model": args.model,
        "dataset": str(dataset_path),
        "dataset_sha256": digest,
        "prompts": completed,
        "input_length": max_length,
        "tensor_parallel_size": args.tensor_parallel_size,
        "kv_cache_dtype": args.kv_cache_dtype,
        "capture_hca": bool(args.capture_hca),
        "engine_args": engine_args,
        "capture_mode": (
            f"eager, batch_size=1, chunked prefill "
            f"(max_num_batched_tokens={engine_args['max_num_batched_tokens']}), "
            f"hook-accumulated capture"
            if chunked
            else "eager, batch_size=1, one full prefill step"
        ),
        "sampling_note": "One token is sampled because vLLM generate requires output; capture uses prefill rows only.",
    }
    with (args.output_dir / "manifest.json").open("w", encoding="utf-8") as file:
        json.dump(manifest, file, indent=2, default=str)
    print(f"Capture completed: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
