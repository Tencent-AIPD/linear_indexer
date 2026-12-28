#!/usr/bin/env python3
"""Measure and compare single-request prefill TTFT through vLLM.

Measure the exact and Linear Indexer services separately, then compare their
raw result files. Every request contains a fixed-length random nonce followed
by the same real captured document, preventing prefix-cache reuse without
changing prompt length.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import statistics
import time
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA = [str(REPO_ROOT / "data" / "dsv4_diverse_capture.jsonl")]
DEFAULT_LENGTHS = [16_384, 32_768, 65_536, 98_304, 131_072, 262_144]
if __package__:
    from .prompt_bank import NONCE_LEN, PromptBank, make_nonce_ids
else:
    from prompt_bank import NONCE_LEN, PromptBank, make_nonce_ids

aiohttp = None


def build_prompt_ids(bank: PromptBank, n_tokens: int) -> tuple[list[int], str]:
    nonce = make_nonce_ids()
    body, provenance = bank.get(n_tokens - len(nonce))
    prompt = nonce + body
    assert len(prompt) == n_tokens
    return prompt, provenance


class StreamResult:
    def __init__(self) -> None:
        self.ttft_ms = None
        self.prompt_tokens = None
        self.completion_tokens = None
        self.text = ""
        self.error = None


async def stream_request(session, base_url, model, prompt, timeout_s):
    result = StreamResult()
    payload = {
        "model": model,
        "prompt": prompt,
        "max_tokens": 1,
        "temperature": 0,
        "stream": True,
        "stream_options": {"include_usage": True},
        "ignore_eos": True,
    }
    start = time.perf_counter()
    try:
        timeout = aiohttp.ClientTimeout(total=timeout_s)
        async with session.post(
            f"{base_url}/completions", json=payload, timeout=timeout
        ) as response:
            if response.status != 200:
                result.error = (
                    f"HTTP {response.status}: {(await response.text())[:300]}"
                )
                return result
            async for raw in response.content:
                line = raw.decode("utf-8", "ignore").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    event = json.loads(data)
                except json.JSONDecodeError:
                    continue
                if event.get("usage"):
                    result.prompt_tokens = event["usage"].get("prompt_tokens")
                    result.completion_tokens = event["usage"].get(
                        "completion_tokens"
                    )
                for choice in event.get("choices", []):
                    piece = choice.get("text")
                    if piece and result.ttft_ms is None:
                        result.ttft_ms = (time.perf_counter() - start) * 1e3
                    if piece:
                        result.text += piece
        if result.ttft_ms is None:
            result.error = "no token streamed"
    except Exception as error:  # report partial sweeps instead of hiding them
        result.error = f"{type(error).__name__}: {error}"
    return result


async def run_point(
    session, base_url, model, n_tokens, trials, timeout_s, bank
):
    completed = []
    provenance = None
    body_hash = None
    for _ in range(trials):
        prompt, provenance = build_prompt_ids(bank, n_tokens)
        # Hash only the document, outside the timed request.
        digest = hashlib.sha256(json.dumps(prompt[NONCE_LEN:]).encode()).hexdigest()
        if body_hash is not None and body_hash != digest:
            raise ValueError("prompt body changed between trials")
        body_hash = digest
        result = await stream_request(
            session, base_url, model, prompt, timeout_s
        )
        if result.error:
            print(f"    [warn] request failed: {result.error}")
        else:
            completed.append(result)
    if not completed:
        return None

    def optional_median(values):
        values = [value for value in values if value is not None]
        return statistics.median(values) if values else None

    return {
        "ttft_ms": statistics.median(r.ttft_ms for r in completed),
        "prompt_tokens": optional_median(
            [r.prompt_tokens for r in completed]
        ),
        "completion_tokens": optional_median(
            [r.completion_tokens for r in completed]
        ),
        "n_ok": len(completed),
        "n_fail": trials - len(completed),
        "provenance": provenance,
        "body_sha256": body_hash,
    }


async def wait_service(session, base_url, name, timeout_s):
    start = time.time()
    while time.time() - start < timeout_s:
        try:
            timeout = aiohttp.ClientTimeout(total=10)
            async with session.get(
                f"{base_url}/models", timeout=timeout
            ) as response:
                if response.status == 200:
                    print(f"service '{name}' is up at {base_url}")
                    return True
        except Exception:
            pass
        await asyncio.sleep(5)
    return False


async def measure_main(args) -> None:
    global aiohttp
    import aiohttp as aiohttp_module

    aiohttp = aiohttp_module
    bank = PromptBank(args.data, skip_missing=True)
    report = {
        "name": args.name,
        "url": args.url,
        "model": args.model,
        "args": {key: value for key, value in vars(args).items() if key not in {"raw", "data", "url", "output"}},
        "suites": {},
    }
    async with aiohttp.ClientSession() as session:
        if not await wait_service(session, args.url, args.name, args.wait):
            raise SystemExit(f"service not reachable at {args.url}")
        lengths = [n for n in args.lengths if n + 1 <= args.max_model_len]
        dropped = sorted(set(args.lengths) - set(lengths))
        if dropped:
            print(f"skip lengths {dropped}: prompt plus one token is too long")

        rows = []
        for length in lengths:
            print(f"  [prefill] len={length} service={args.name} ...", flush=True)
            row = await run_point(
                session,
                args.url,
                args.model,
                length,
                args.trials,
                args.timeout,
                bank,
            )
            rows.append(row)
            if row is not None:
                print(f"    -> ttft_ms={row['ttft_ms']:.1f}")
            if row is None or row["n_fail"]:
                if not await wait_service(session, args.url, args.name, 30):
                    print("  [abort] service is down; saving partial results")
                    break
        report["suites"]["prefill"] = {
            "lengths": lengths,
            "max_new": 1,
            "concurrency": 1,
            "rows": rows,
        }

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
        handle.write("\n")
    print(f"saved {output}")


def _without_generated_text(row: dict) -> dict:
    """Keep released comparison files numeric and prompt/response-free."""
    return {key: value for key, value in row.items() if key != "sample_text"}


def validate_pair(base, linear):
    """Reject incomplete or mismatched runs before emitting any speedups."""
    lengths = base["lengths"]
    if not lengths or lengths != linear["lengths"] or len(set(lengths)) != len(lengths):
        raise ValueError("expected matching, unique prefill lengths")
    for suite in (base, linear):
        if suite.get("max_new") != 1 or suite.get("concurrency") != 1:
            raise ValueError("expected one request and one generated token")
        if len(suite["rows"]) != len(lengths):
            raise ValueError("incomplete prefill sweep")
    for length, a, b in zip(lengths, base["rows"], linear["rows"]):
        for row in (a, b):
            if not row or row.get("n_fail") != 0 or row.get("n_ok", 0) <= 0:
                raise ValueError(f"missing or failed trials at {length}")
            ms = row.get("ttft_ms")
            if not isinstance(ms, (int, float)) or not math.isfinite(ms) or ms <= 0:
                raise ValueError(f"invalid TTFT at {length}")
            if row.get("prompt_tokens") not in (None, length) or row.get("completion_tokens") not in (None, 1):
                raise ValueError(f"unexpected token count at {length}")
        if a["n_ok"] != b["n_ok"] or not a.get("provenance") or a["provenance"] != b.get("provenance"):
            raise ValueError(f"unmatched trials or prompts at {length}")
        if a.get("body_sha256") != b.get("body_sha256"):
            raise ValueError(f"unmatched token sequences at {length}")
    return lengths, base["rows"], linear["rows"]


def compare_main(args) -> None:
    with open(args.raw[0], encoding="utf-8") as handle:
        baseline = json.load(handle)
    with open(args.raw[1], encoding="utf-8") as handle:
        linear = json.load(handle)
    lengths, base_rows, linear_rows = validate_pair(
        baseline["suites"]["prefill"], linear["suites"]["prefill"]
    )

    merged_rows = []
    print(f"{'length':>8} {'exact ms':>12} {'linear ms':>12} {'speedup':>10}")
    for length, exact, candidate in zip(lengths, base_rows, linear_rows):
        speedup = exact["ttft_ms"] / candidate["ttft_ms"]
        print(
            f"{length:>8} {exact['ttft_ms']:>12.1f} "
            f"{candidate['ttft_ms']:>12.1f} {speedup:>9.2f}x"
        )
        merged_rows.append(
            {
                "length": length,
                "baseline": _without_generated_text(exact),
                "twostage": _without_generated_text(candidate),
                "speedup": speedup,
            }
        )

    output = Path(args.output) if args.output else Path(args.raw[0]).with_name(
        f"e2e_compare_{time.strftime('%Y%m%d_%H%M%S')}.json"
    )
    payload = {
        "baseline_file": Path(args.raw[0]).name,
        "twostage_file": Path(args.raw[1]).name,
        "suites": {"prefill": {"key": "ttft_ms", "rows": merged_rows}},
    }
    with output.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
        handle.write("\n")
    print(f"saved {output}")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("measure", "compare"), default="measure")
    parser.add_argument("raw", nargs="*", help="compare: exact.json linear.json")
    parser.add_argument("--name", default="service")
    parser.add_argument("--url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--model", default="dsv4-B2048")
    parser.add_argument("--data", nargs="+", default=DEFAULT_DATA)
    parser.add_argument("--lengths", type=int, nargs="+", default=DEFAULT_LENGTHS)
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--timeout", type=float, default=1800)
    parser.add_argument("--wait", type=float, default=900)
    parser.add_argument("--max-model-len", type=int, default=262_657)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    if args.mode == "compare":
        if len(args.raw) != 2:
            parser.error("compare mode needs exact.json and linear.json")
    elif args.output is None:
        parser.error("measure mode requires --output")
    return args


if __name__ == "__main__":
    parsed = parse_args()
    if parsed.mode == "compare":
        compare_main(parsed)
    else:
        asyncio.run(measure_main(parsed))
