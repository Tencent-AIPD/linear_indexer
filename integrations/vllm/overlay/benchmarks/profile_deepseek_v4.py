# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Profile DeepSeek-V4-Flash component latency in vLLM.

The primary percentage is overlap-adjusted GPU busy time on each rank. Kernel
work percentages are also emitted and should not be interpreted as a critical
path because DeepSeek-V4 uses multiple CUDA streams.
"""

import argparse
import csv
import gzip
import json
import os
import random
import re
import statistics
import time
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

_RANGE_PREFIX = "dsv4::"
_ITERATION_RE = re.compile(
    r"execute_context_(\d+)\((\d+)\)_generation_(\d+)\((\d+)\)"
)


@dataclass(frozen=True)
class Workload:
    input_len: int
    batch_size: int

    @property
    def name(self) -> str:
        return f"in{self.input_len}_bs{self.batch_size}"


@dataclass
class CpuRange:
    start: float
    end: float
    pid: Any
    tid: Any
    category: str
    detail: str
    workload_id: int = -1
    phase: str = ""


@dataclass(frozen=True)
class KernelInterval:
    start: float
    end: float
    category: str
    detail: str


def _csv_ints(value: str) -> list[int]:
    values = [int(item.strip()) for item in value.split(",") if item.strip()]
    if not values or any(item <= 0 for item in values):
        raise argparse.ArgumentTypeError("expected a comma-separated list of positives")
    return values


def _percentile(values: list[float], percentile: float) -> float:
    ordered = sorted(values)
    if not ordered:
        return 0.0
    position = (len(ordered) - 1) * percentile / 100.0
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def _summary(values: list[float]) -> dict[str, float]:
    return {
        "mean": statistics.fmean(values) if values else 0.0,
        "p50": _percentile(values, 50),
        "p90": _percentile(values, 90),
        "p99": _percentile(values, 99),
    }


def _load_json(path: Path) -> Any:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as file:
        return json.load(file)


def _correlation(event: dict[str, Any]) -> int | None:
    for key, value in event.get("args", {}).items():
        normalized = key.lower().replace(" ", "_")
        if normalized in {"correlation", "correlation_id"}:
            try:
                return int(value)
            except (TypeError, ValueError):
                return None
    return None


def _is_runtime_launch(event: dict[str, Any]) -> bool:
    if event.get("ph") != "X" or _correlation(event) is None:
        return False
    category = str(event.get("cat", "")).lower()
    name = str(event.get("name", "")).lower()
    return (
        "cuda_runtime" in category
        or "cuda_driver" in category
        or name.startswith("cudalaunch")
        or name.startswith("cumodulelaunch")
    )


def _is_device_event(event: dict[str, Any]) -> bool:
    if event.get("ph") != "X" or _correlation(event) is None:
        return False
    category = str(event.get("cat", "")).lower()
    return category in {"kernel", "gpu_memcpy", "gpu_memset"} or (
        "kernel" in category and "cuda_runtime" not in category
    )


def _normalize_detail(detail: str) -> str:
    detail = re.sub(r"^.*?layers\.\d+\.", "layer.", detail)
    return detail.removeprefix("model.")


def _rank_name(path: Path) -> str:
    match = re.search(r"(?:rank|worker|tp)[_=-]?(\d+)", path.name, re.IGNORECASE)
    return match.group(1) if match else path.stem.replace(".pt.trace", "")


def _extract_ranges(
    events: list[dict[str, Any]], workload_count: int
) -> tuple[list[CpuRange], list[CpuRange]]:
    component_ranges: list[CpuRange] = []
    iterations: list[CpuRange] = []
    for event in events:
        if event.get("ph") != "X":
            continue
        name = str(event.get("name", ""))
        start = float(event.get("ts", 0.0))
        end = start + float(event.get("dur", 0.0))
        if name.startswith(_RANGE_PREFIX):
            parts = name.split("::", 2)
            if len(parts) == 3:
                component_ranges.append(
                    CpuRange(
                        start,
                        end,
                        event.get("pid"),
                        event.get("tid"),
                        parts[1],
                        _normalize_detail(parts[2]),
                    )
                )
            continue
        match = _ITERATION_RE.fullmatch(name)
        if match:
            ctx_requests, ctx_tokens, gen_requests, gen_tokens = map(int, match.groups())
            if ctx_tokens and gen_tokens:
                phase = "mixed"
            elif ctx_tokens:
                phase = "prefill"
            elif gen_tokens:
                phase = "decode"
            else:
                continue
            iterations.append(
                CpuRange(
                    start,
                    end,
                    event.get("pid"),
                    event.get("tid"),
                    "iteration",
                    f"ctx={ctx_requests}:{ctx_tokens},gen={gen_requests}:{gen_tokens}",
                    phase=phase,
                )
            )

    iterations.sort(key=lambda item: item.start)
    workload_id = -1
    saw_decode = False
    for iteration in iterations:
        is_context = iteration.phase in {"prefill", "mixed"}
        if is_context and (workload_id < 0 or saw_decode):
            workload_id += 1
            saw_decode = False
        iteration.workload_id = workload_id
        # Only pure decode steps close a workload group. At batch > 1,
        # chunked prefill produces "mixed" steps (prefill chunks + decode
        # tokens in the same step) inside a single workload; treating those
        # as decode boundaries would split the group spuriously.
        if iteration.phase == "decode":
            saw_decode = True
    if workload_id + 1 != workload_count:
        print(
            "Warning: trace contains "
            f"{workload_id + 1} workload groups, expected {workload_count}."
        )
    return component_ranges, iterations


def _attribute_kernels(
    events: list[dict[str, Any]],
    component_ranges: list[CpuRange],
    iterations: list[CpuRange],
) -> dict[tuple[int, str], list[KernelInterval]]:
    kernels_by_correlation: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for event in events:
        if _is_device_event(event):
            correlation = _correlation(event)
            assert correlation is not None
            kernels_by_correlation[correlation].append(event)

    components_by_thread: dict[tuple[Any, Any], list[CpuRange]] = defaultdict(list)
    iterations_by_thread: dict[tuple[Any, Any], list[CpuRange]] = defaultdict(list)
    launches_by_thread: dict[tuple[Any, Any], list[dict[str, Any]]] = defaultdict(list)
    for item in component_ranges:
        components_by_thread[(item.pid, item.tid)].append(item)
    for item in iterations:
        iterations_by_thread[(item.pid, item.tid)].append(item)
    for event in events:
        if _is_runtime_launch(event):
            launches_by_thread[(event.get("pid"), event.get("tid"))].append(event)

    attributed: dict[tuple[int, str], list[KernelInterval]] = defaultdict(list)
    seen_device_events: set[int] = set()
    all_threads = set(launches_by_thread)
    for thread in all_threads:
        points: list[tuple[float, int, str, Any]] = []
        for item in components_by_thread.get(thread, []):
            points.append((item.start, 0, "component_start", item))
            points.append((item.end, 2, "component_end", item))
        for item in iterations_by_thread.get(thread, []):
            points.append((item.start, 0, "iteration_start", item))
            points.append((item.end, 2, "iteration_end", item))
        for launch in launches_by_thread[thread]:
            points.append((float(launch.get("ts", 0.0)), 1, "launch", launch))
        points.sort(key=lambda item: (item[0], item[1]))

        active_components: list[CpuRange] = []
        active_iterations: list[CpuRange] = []
        for _, _, kind, item in points:
            if kind == "component_start":
                active_components.append(item)
            elif kind == "component_end":
                if item in active_components:
                    active_components.remove(item)
            elif kind == "iteration_start":
                active_iterations.append(item)
            elif kind == "iteration_end":
                if item in active_iterations:
                    active_iterations.remove(item)
            elif active_iterations:
                iteration = max(active_iterations, key=lambda value: value.start)
                if iteration.workload_id < 0:
                    continue
                component = (
                    max(active_components, key=lambda value: value.start)
                    if active_components
                    else None
                )
                category = component.category if component else "other"
                detail = component.detail if component else "unannotated"
                correlation = _correlation(item)
                if correlation is None:
                    continue
                for kernel in kernels_by_correlation.get(correlation, []):
                    identity = id(kernel)
                    if identity in seen_device_events:
                        continue
                    seen_device_events.add(identity)
                    start = float(kernel.get("ts", 0.0))
                    end = start + float(kernel.get("dur", 0.0))
                    if end > start:
                        attributed[(iteration.workload_id, iteration.phase)].append(
                            KernelInterval(start, end, category, detail)
                        )
    return attributed


def _busy_attribution(
    intervals: list[KernelInterval],
) -> tuple[float, dict[tuple[str, str], float], dict[tuple[str, str], float]]:
    work: dict[tuple[str, str], float] = defaultdict(float)
    points: list[tuple[float, int, tuple[str, str]]] = []
    for interval in intervals:
        label = (interval.category, interval.detail)
        work[label] += interval.end - interval.start
        points.append((interval.start, 1, label))
        points.append((interval.end, -1, label))
    points.sort(key=lambda item: item[0])

    active: Counter[tuple[str, str]] = Counter()
    attributed_busy: dict[tuple[str, str], float] = defaultdict(float)
    total_busy = 0.0
    previous: float | None = None
    index = 0
    while index < len(points):
        timestamp = points[index][0]
        if previous is not None and timestamp > previous and active:
            duration = timestamp - previous
            labels = list(active)
            share = duration / len(labels)
            for label in labels:
                attributed_busy[label] += share
            total_busy += duration
        while index < len(points) and points[index][0] == timestamp:
            _, delta, label = points[index]
            active[label] += delta
            if active[label] <= 0:
                del active[label]
            index += 1
        previous = timestamp
    return total_busy, attributed_busy, work


def _trace_files(trace_dir: Path) -> list[Path]:
    files = sorted(trace_dir.rglob("*.pt.trace.json"))
    files.extend(sorted(trace_dir.rglob("*.pt.trace.json.gz")))
    return files


def parse_traces(
    trace_dir: Path, workloads: list[Workload], output_dir: Path
) -> dict[str, Any]:
    trace_files = _trace_files(trace_dir)
    if not trace_files:
        raise FileNotFoundError(f"No *.pt.trace.json[.gz] files found under {trace_dir}")

    detail_rows: list[dict[str, Any]] = []
    category_rows: list[dict[str, Any]] = []
    parsed_rank_count = 0
    for trace_file in trace_files:
        trace = _load_json(trace_file)
        events = trace.get("traceEvents", trace) if isinstance(trace, dict) else trace
        if not isinstance(events, list):
            continue
        component_ranges, iterations = _extract_ranges(events, len(workloads))
        if not component_ranges or not iterations:
            continue
        attributed = _attribute_kernels(events, component_ranges, iterations)
        if not attributed:
            continue
        parsed_rank_count += 1
        rank = _rank_name(trace_file)
        iteration_counts = Counter(
            (item.workload_id, item.phase)
            for item in iterations
            if item.workload_id >= 0
        )
        for (workload_id, phase), intervals in attributed.items():
            if not 0 <= workload_id < len(workloads):
                continue
            workload = workloads[workload_id]
            total_busy, busy, work = _busy_attribution(intervals)
            total_work = sum(work.values())
            iterations_in_phase = iteration_counts[(workload_id, phase)]
            labels = sorted(set(busy) | set(work))
            for category, detail in labels:
                busy_us = busy.get((category, detail), 0.0)
                work_us = work.get((category, detail), 0.0)
                detail_rows.append(
                    {
                        "workload": workload.name,
                        "input_len": workload.input_len,
                        "batch_size": workload.batch_size,
                        "phase": phase,
                        "rank": rank,
                        "category": category,
                        "detail": detail,
                        "gpu_busy_attributed_ms": busy_us / 1000.0,
                        "busy_pct": 100.0 * busy_us / total_busy if total_busy else 0.0,
                        "kernel_work_ms": work_us / 1000.0,
                        "work_pct": 100.0 * work_us / total_work if total_work else 0.0,
                        "phase_gpu_busy_ms": total_busy / 1000.0,
                        "iterations": iterations_in_phase,
                        "gpu_busy_ms_per_iteration": (
                            total_busy / 1000.0 / iterations_in_phase
                            if iterations_in_phase
                            else 0.0
                        ),
                    }
                )

            category_busy: dict[str, float] = defaultdict(float)
            category_work: dict[str, float] = defaultdict(float)
            for (category, _), value in busy.items():
                category_busy[category] += value
            for (category, _), value in work.items():
                category_work[category] += value
            for category in sorted(set(category_busy) | set(category_work)):
                busy_us = category_busy.get(category, 0.0)
                work_us = category_work.get(category, 0.0)
                category_rows.append(
                    {
                        "workload": workload.name,
                        "input_len": workload.input_len,
                        "batch_size": workload.batch_size,
                        "phase": phase,
                        "rank": rank,
                        "category": category,
                        "gpu_busy_attributed_ms": busy_us / 1000.0,
                        "busy_pct": 100.0 * busy_us / total_busy if total_busy else 0.0,
                        "kernel_work_ms": work_us / 1000.0,
                        "work_pct": 100.0 * work_us / total_work if total_work else 0.0,
                        "phase_gpu_busy_ms": total_busy / 1000.0,
                        "iterations": iterations_in_phase,
                        "gpu_busy_ms_per_iteration": (
                            total_busy / 1000.0 / iterations_in_phase
                            if iterations_in_phase
                            else 0.0
                        ),
                    }
                )

    if not category_rows:
        raise RuntimeError(
            "Traces were found, but no annotated GPU kernels were attributed. "
            "Ensure VLLM_DSV4_PROFILE=1 and enforce_eager=True were used."
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in (
        ("component_details.csv", detail_rows),
        ("component_categories.csv", category_rows),
    ):
        with (output_dir / name).open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    aggregate: dict[tuple[str, str, str], dict[str, float]] = defaultdict(
        lambda: defaultdict(float)
    )
    for row in category_rows:
        key = (row["workload"], row["phase"], row["category"])
        aggregate[key]["busy_ms"] += row["gpu_busy_attributed_ms"]
        aggregate[key]["work_ms"] += row["kernel_work_ms"]
    aggregate_totals: dict[tuple[str, str], dict[str, float]] = defaultdict(
        lambda: defaultdict(float)
    )
    for (workload, phase, _), values in aggregate.items():
        aggregate_totals[(workload, phase)]["busy_ms"] += values["busy_ms"]
        aggregate_totals[(workload, phase)]["work_ms"] += values["work_ms"]

    summary_rows = []
    for (workload, phase, category), values in sorted(aggregate.items()):
        totals = aggregate_totals[(workload, phase)]
        summary_rows.append(
            {
                "workload": workload,
                "phase": phase,
                "category": category,
                "busy_pct_across_ranks": (
                    100.0 * values["busy_ms"] / totals["busy_ms"]
                    if totals["busy_ms"]
                    else 0.0
                ),
                "work_pct_across_ranks": (
                    100.0 * values["work_ms"] / totals["work_ms"]
                    if totals["work_ms"]
                    else 0.0
                ),
                "gpu_busy_attributed_ms_mean_rank": values["busy_ms"]
                / parsed_rank_count,
                "kernel_work_ms_mean_rank": values["work_ms"] / parsed_rank_count,
            }
        )
    result = {
        "method": {
            "primary_metric": "overlap-adjusted GPU busy-time attribution",
            "overlap_rule": "each concurrent category receives an equal share",
            "architecture_mapping": {
                "compress_ratio_4": "CSA",
                "compress_ratio_128": "HCA",
                "compress_ratio_1": "SWA-only",
            },
            "kernel_work_warning": (
                "kernel work sums kernels across streams and is not critical-path time"
            ),
        },
        "parsed_rank_traces": parsed_rank_count,
        "trace_files": [str(path) for path in trace_files],
        "category_summary": summary_rows,
    }
    with (output_dir / "profile_summary.json").open("w", encoding="utf-8") as file:
        json.dump(result, file, indent=2)
    return result


def _make_prompts(workload: Workload, seed: int) -> list[dict[str, list[int]]]:
    generator = random.Random(seed + workload.input_len * 1009 + workload.batch_size)
    return [
        {
            "prompt_token_ids": [
                generator.randrange(100, 10000) for _ in range(workload.input_len)
            ]
        }
        for _ in range(workload.batch_size)
    ]


def _run_generation(llm: Any, prompts: list[dict[str, list[int]]], output_len: int) -> float:
    from vllm import SamplingParams

    params = SamplingParams(
        temperature=0.0,
        ignore_eos=True,
        max_tokens=output_len,
        detokenize=False,
    )
    start = time.perf_counter()
    llm.generate(prompts, params, use_tqdm=False)
    return time.perf_counter() - start


def benchmark_latency(
    llm: Any,
    workloads: list[Workload],
    prompts: dict[str, list[dict[str, list[int]]]],
    output_len: int,
    warmups: int,
    iterations: int,
) -> list[dict[str, Any]]:
    results = []
    for workload in workloads:
        workload_prompts = prompts[workload.name]
        print(f"Latency benchmark: {workload.name}")
        for _ in range(warmups):
            _run_generation(llm, workload_prompts, output_len)
        ttft_samples = [
            _run_generation(llm, workload_prompts, 1) for _ in range(iterations)
        ]
        total_samples = [
            _run_generation(llm, workload_prompts, output_len)
            for _ in range(iterations)
        ]
        mean_ttft = statistics.fmean(ttft_samples)
        mean_total = statistics.fmean(total_samples)
        tpot = (
            (mean_total - mean_ttft) / (output_len - 1) if output_len > 1 else 0.0
        )
        results.append(
            {
                **asdict(workload),
                "output_len": output_len,
                "ttft_seconds_approx": _summary(ttft_samples),
                "total_seconds": _summary(total_samples),
                "tpot_seconds_approx": tpot,
                "generated_tokens_per_second": (
                    workload.batch_size * output_len / mean_total
                ),
                "note": (
                    "Offline approximation: TTFT is a separate max_tokens=1 run; "
                    "TPOT=(mean total - mean TTFT)/(output_len-1)."
                ),
            }
        )
    return results


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="deepseek-ai/DeepSeek-V4-Flash")
    parser.add_argument("--input-lens", type=_csv_ints, default=[4096, 8192, 16384, 32768])
    parser.add_argument("--batch-sizes", type=_csv_ints, default=[1])
    parser.add_argument("--output-len", type=int, default=200)
    parser.add_argument("--profile-decode-tokens", type=int, default=16)
    parser.add_argument("--num-warmup", type=int, default=3)
    parser.add_argument("--num-iters", type=int, default=10)
    parser.add_argument("--tensor-parallel-size", type=int, default=8)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    parser.add_argument("--max-model-len", type=int, default=None)
    parser.add_argument("--max-num-batched-tokens", type=int, default=None)
    parser.add_argument("--kv-cache-dtype", default=None)
    parser.add_argument("--attention-backend", default=None)
    parser.add_argument("--engine-args-json", default="{}")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output-dir", type=Path, default=Path("dsv4_profile"))
    parser.add_argument("--skip-latency", action="store_true")
    parser.add_argument("--skip-profile", action="store_true")
    parser.add_argument(
        "--parse-only",
        type=Path,
        default=None,
        help="Parse an existing trace directory without loading the model.",
    )
    return parser


def main() -> None:
    args = _build_parser().parse_args()
    workloads = [
        Workload(input_len, batch_size)
        for batch_size in args.batch_sizes
        for input_len in args.input_lens
    ]
    output_dir = args.output_dir.resolve()
    trace_dir = (
        args.parse_only.resolve() if args.parse_only else output_dir / "torch_traces"
    )

    if args.parse_only:
        manifest_path = trace_dir.parent / "manifest.json"
        if manifest_path.exists():
            manifest = _load_json(manifest_path)
            workloads = [Workload(**item) for item in manifest["workloads"]]
        result = parse_traces(trace_dir, workloads, output_dir)
        print(json.dumps(result["category_summary"], indent=2))
        return

    if args.skip_latency and args.skip_profile:
        raise ValueError("--skip-latency and --skip-profile cannot both be set")
    if args.profile_decode_tokens < 2:
        raise ValueError("--profile-decode-tokens must be at least 2")

    output_dir.mkdir(parents=True, exist_ok=True)
    trace_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "model": args.model,
        "workloads": [asdict(item) for item in workloads],
        "output_len": args.output_len,
        "profile_decode_tokens": args.profile_decode_tokens,
    }
    with (output_dir / "manifest.json").open("w", encoding="utf-8") as file:
        json.dump(manifest, file, indent=2)

    os.environ["VLLM_DSV4_PROFILE"] = "1"
    from vllm import LLM

    extra_args = json.loads(args.engine_args_json)
    if not isinstance(extra_args, dict):
        raise TypeError("--engine-args-json must decode to a JSON object")
    engine_args: dict[str, Any] = {
        "model": args.model,
        "skip_tokenizer_init": True,
        "tensor_parallel_size": args.tensor_parallel_size,
        "gpu_memory_utilization": args.gpu_memory_utilization,
        "enforce_eager": not args.skip_profile,
        "enable_prefix_caching": False,
        "seed": args.seed,
    }
    if args.max_model_len is not None:
        engine_args["max_model_len"] = args.max_model_len
    else:
        engine_args["max_model_len"] = max(args.input_lens) + args.output_len
    if args.max_num_batched_tokens is not None:
        engine_args["max_num_batched_tokens"] = args.max_num_batched_tokens
    if args.kv_cache_dtype is not None:
        engine_args["kv_cache_dtype"] = args.kv_cache_dtype
    if args.attention_backend is not None:
        engine_args["attention_config"] = {"backend": args.attention_backend}
    if not args.skip_profile:
        engine_args["profiler_config"] = {
            "profiler": "torch",
            "torch_profiler_dir": str(trace_dir),
            "torch_profiler_with_stack": False,
            "torch_profiler_record_shapes": False,
            "torch_profiler_with_memory": False,
            "torch_profiler_use_gzip": True,
            "torch_profiler_dump_cuda_time_total": False,
        }
    engine_args.update(extra_args)
    if not args.skip_profile:
        engine_args["enforce_eager"] = True

    print("Loading model with engine arguments:")
    print(json.dumps({key: str(value) for key, value in engine_args.items()}, indent=2))
    llm = LLM(**engine_args)
    prompts = {
        workload.name: _make_prompts(workload, args.seed) for workload in workloads
    }

    if not args.skip_latency:
        latency_results = benchmark_latency(
            llm,
            workloads,
            prompts,
            args.output_len,
            args.num_warmup,
            args.num_iters,
        )
        with (output_dir / "latency.json").open("w", encoding="utf-8") as file:
            json.dump(latency_results, file, indent=2)

    if not args.skip_profile:
        print("Profiling prefill and decode components...")
        llm.start_profile("dsv4_parts")
        for workload in workloads:
            _run_generation(
                llm, prompts[workload.name], args.profile_decode_tokens
            )
        llm.stop_profile()
        result = parse_traces(trace_dir, workloads, output_dir)
        print(json.dumps(result["category_summary"], indent=2))
        print(f"Results written to {output_dir}")


if __name__ == "__main__":
    main()
