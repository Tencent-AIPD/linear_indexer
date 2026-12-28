#!/usr/bin/env python3
"""Run V4.1 prefill and capture production CSA2 indexer operands/results."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
from pathlib import Path
from typing import Any


CONTROL_ENV = "VLLM_DSV41_CAPTURE_CONTROL"
EXPECTED_INDEX_LAYERS = (2, 8, 14, 20, 24, 28, 32, 36)
REPO_ROOT = Path(__file__).resolve().parents[2]


def write_control(
    path: Path,
    *,
    enabled: bool,
    output_dir: Path | None = None,
    prompt_id: str = "",
    query_positions: list[int] | tuple[int, ...] = (),
) -> None:
    value = {
        "enabled": bool(enabled),
        "output_dir": str(output_dir.resolve()) if output_dir else None,
        "prompt_id": str(prompt_id),
        "query_positions": [int(x) for x in query_positions],
    }
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as file:
        json.dump(value, file)
        file.flush()
        os.fsync(file.fileno())
    temporary.replace(path)


def load_records(path: Path, max_prompts: int | None) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as file:
        for line in file:
            if not line.strip():
                continue
            record = json.loads(line)
            required = {"prompt_id", "length", "query_positions", "prompt_token_ids"}
            missing = required - record.keys()
            if missing:
                raise ValueError(f"Dataset row is missing {sorted(missing)}")
            if len(record["prompt_token_ids"]) != int(record["length"]):
                raise ValueError(f"Length mismatch in {record['prompt_id']}")
            records.append(record)
            if max_prompts is not None and len(records) >= max_prompts:
                break
    if not records:
        raise ValueError(f"No prompts in {path}")
    return records


def generate_one(llm: Any, token_ids: list[int]) -> None:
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


def validate_model_config(model: str, allow_download: bool) -> dict[str, Any]:
    from vllm.transformers_utils.config import get_config

    if not Path(model).exists() and not allow_download:
        raise FileNotFoundError(
            f"Model is not local: {model}. Pass --allow-download intentionally."
        )
    config = get_config(
        model,
        trust_remote_code=True,
    )
    # V4.1 is a multimodal composite config; indexer fields live in text_config.
    text_config = getattr(config, "text_config", config)
    observed = {
        "model_type": getattr(config, "model_type", None),
        "text_model_type": getattr(text_config, "model_type", None),
        "index_n_heads": getattr(text_config, "index_n_heads", None),
        "index_head_dim": getattr(text_config, "index_head_dim", None),
        "index_topk": getattr(text_config, "index_topk", None),
        "index_source_layer_ids": list(
            getattr(text_config, "index_source_layer_ids", ()) or ()
        ),
        "candidate_source_layer_id": getattr(
            text_config, "candidate_source_layer_id", None
        ),
        "candidate_topk_blocks": getattr(
            text_config, "candidate_topk_blocks", None
        ),
        "candidate_block_size": getattr(
            text_config, "candidate_block_size", None
        ),
        "vocab_size": getattr(text_config, "vocab_size", None),
    }
    if observed["index_n_heads"] != 32 or observed["index_head_dim"] != 128:
        raise RuntimeError(f"Unexpected V4.1 indexer shape: {observed}")
    if observed["index_topk"] != 512:
        raise RuntimeError(f"Unexpected V4.1 Top-K: {observed}")
    if tuple(observed["index_source_layer_ids"]) != EXPECTED_INDEX_LAYERS:
        raise RuntimeError(f"Unexpected V4.1 index layers: {observed}")
    return observed


def git_commit(path: str | None) -> str | None:
    if not path:
        return None
    try:
        return subprocess.check_output(
            ["git", "-C", path, "rev-parse", "HEAD"], text=True
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument(
        "--dataset",
        type=Path,
        default=REPO_ROOT / "data" / "dsv41_diverse_capture_eq64k.jsonl",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "data" / "dsv41_linear_indexer_capture",
    )
    parser.add_argument("--tensor-parallel-size", type=int, default=8)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.92)
    parser.add_argument("--max-num-batched-tokens", type=int, default=8192)
    parser.add_argument("--max-prompts", type=int)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--no-warmup", action="store_true")
    parser.add_argument("--allow-download", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--engine-args-json", default="{}")
    args = parser.parse_args()

    dataset = args.dataset.resolve()
    records = load_records(dataset, args.max_prompts)
    model_config = validate_model_config(args.model, args.allow_download)
    vocab_size = model_config.get("vocab_size")
    if vocab_size is not None:
        max_token_id = max(max(record["prompt_token_ids"]) for record in records)
        if max_token_id >= int(vocab_size):
            raise RuntimeError(
                f"Dataset token id {max_token_id} exceeds vocab size {vocab_size}; "
                "rebuild it with the V4.1 tokenizer."
            )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    control = (args.output_dir / "capture_control.json").resolve()
    write_control(control, enabled=False)
    os.environ[CONTROL_ENV] = str(control)

    from vllm import LLM

    max_length = max(int(record["length"]) for record in records)
    engine_args: dict[str, Any] = {
        "model": args.model,
        "tensor_parallel_size": args.tensor_parallel_size,
        "gpu_memory_utilization": args.gpu_memory_utilization,
        "max_model_len": max_length + 1,
        "max_num_batched_tokens": args.max_num_batched_tokens,
        "max_num_seqs": 1,
        "enable_chunked_prefill": True,
        "enable_prefix_caching": False,
        "enforce_eager": True,
        "seed": args.seed,
        "disable_log_stats": True,
        "attention_config": {"indexer_kv_dtype": "fp8"},
    }
    extra = json.loads(args.engine_args_json)
    if not isinstance(extra, dict):
        raise TypeError("--engine-args-json must decode to an object")
    engine_args.update(extra)
    # Capture invariants must not be overridden by extra engine arguments.
    engine_args["max_num_seqs"] = 1
    engine_args["enforce_eager"] = True
    engine_args["enable_prefix_caching"] = False
    engine_args["skip_tokenizer_init"] = False
    attention_config = dict(engine_args.get("attention_config") or {})
    attention_config["indexer_kv_dtype"] = "fp8"
    engine_args["attention_config"] = attention_config

    print("Loading DeepSeek-V4.1 with:")
    print(json.dumps({key: str(value) for key, value in engine_args.items()}, indent=2))
    llm = LLM(**engine_args)
    if not args.no_warmup:
        print(f"Warmup (capture disabled): {records[0]['prompt_id']}")
        generate_one(llm, records[0]["prompt_token_ids"])

    completed: list[str] = []
    for record in records:
        prompt_id = str(record["prompt_id"])
        existing = sorted(
            (args.output_dir / prompt_id).glob("*.csa2.rank000.pt")
        )
        if args.resume and len(existing) == len(EXPECTED_INDEX_LAYERS):
            print(f"Skipping complete prompt: {prompt_id}", flush=True)
            completed.append(prompt_id)
            continue
        print(f"Capturing {prompt_id}", flush=True)
        write_control(
            control,
            enabled=True,
            output_dir=args.output_dir,
            prompt_id=prompt_id,
            query_positions=record["query_positions"],
        )
        try:
            generate_one(llm, record["prompt_token_ids"])
        finally:
            write_control(control, enabled=False)

        files = sorted((args.output_dir / prompt_id).glob("*.csa2.rank000.pt"))
        if len(files) != len(EXPECTED_INDEX_LAYERS):
            raise RuntimeError(
                f"{prompt_id}: expected {len(EXPECTED_INDEX_LAYERS)} index-layer "
                f"captures, found {len(files)}"
            )
        completed.append(prompt_id)

    manifest = {
        "schema_version": 2,
        "model": args.model,
        "model_config": model_config,
        "dataset": str(dataset),
        "dataset_sha256": hashlib.sha256(dataset.read_bytes()).hexdigest(),
        "prompts": completed,
        "capture": "eager batch=1 chunked prefill; rank-0 production kernel operands",
        "engine_args": engine_args,
        "vllm_commit": git_commit(os.getenv("VLLM_SRC")),
        "note": (
            "This V4.1 vLLM branch is experimental. Captures are for retrieval "
            "fidelity, not latency claims."
        ),
    }
    with (args.output_dir / "manifest.json").open("w", encoding="utf-8") as file:
        json.dump(manifest, file, indent=2, default=str)
    print(f"Capture complete: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
