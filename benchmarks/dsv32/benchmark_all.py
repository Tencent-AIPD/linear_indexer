#!/usr/bin/env python3
"""Kernel-level DeepSeek-V3.2 indexer comparison on captured inputs.

The parent process launches every arm in a fresh subprocess.  This keeps the
MISA and HISA TileLang modules isolated, contains a failed JIT/kernel to one
arm, and still gives every arm the exact same deterministic capture rows.

Timing starts from prepared post-RoPE FP8 Q/K and includes all method-specific
work through final Top-K indices. Capture I/O, transfers and JIT are excluded.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import importlib.util
import json
import math
import os
import statistics
import subprocess
import sys
import time
import traceback
import types
from datetime import datetime
from pathlib import Path
from typing import Any, Callable


ROOT = Path(__file__).resolve().parent
REPO_ROOT = ROOT.parents[1]
DEFAULT_CAPTURE = Path(
    REPO_ROOT / "data/dsv32_diverse_capture/"
    "prompt_books_plen065536/layer_030.csa.rank000.pt"
)
DEFAULT_VLLM_SRC = REPO_ROOT / "third_party/vllm"
DEFAULT_LINEAR_SRC = REPO_ROOT / "runtime"
DEFAULT_MISA_SRC = Path(
    REPO_ROOT / "third_party/transarch/"
    "MISA_preprint/misa_vllm_patch_1stage/misa_vllm_patch"
)
DEFAULT_HISA_SRC = REPO_ROOT / "third_party/tilelang/examples/dsa_hisa"

FIG6B_BUDGETS = (4096, 8192, 16384)
METHOD_SPECS: dict[str, dict[str, Any]] = {
    "exact_dsa": {
        "family": "exact", "label": "Exact DSA",
    },
    "linear_direct_b2048": {
        "family": "linear_direct", "budget": 2048,
        "label": "Linear direct (B=2048)",
    },
    **{
        f"linear_refined_b{budget}": {
            "family": "linear_refined", "budget": budget,
            "label": f"Linear refined (B={budget})",
        }
        for budget in FIG6B_BUDGETS
    },
    **{
        f"misa_h{heads}": {
            "family": "misa", "heads": heads,
            "label": f"MISA (h={heads})",
        }
        for heads in (4, 8, 16)
    },
    **{
        f"misa_dagger_h8_b{budget}": {
            "family": "misa_dagger", "heads": 8, "budget": budget,
            "label": f"MISA† (h=8, B={budget}; safe common rerank)",
        }
        for budget in FIG6B_BUDGETS
    },
    **{
        f"hisa_b128_m{budget // 128}": {
            "family": "hisa", "block_size": 128,
            "blocks": budget // 128, "budget": budget,
            "label": f"HISA (b=128, m={budget // 128}; B={budget})",
        }
        for budget in FIG6B_BUDGETS
    },
}
METHODS = tuple(METHOD_SPECS)
METHOD_LABELS = {
    method: str(spec["label"]) for method, spec in METHOD_SPECS.items()
}


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Compare released indexer baselines on a V3.2 capture."
    )
    parser.add_argument("--capture", type=Path, default=DEFAULT_CAPTURE)
    parser.add_argument(
        "--methods", nargs="+", choices=METHODS, default=list(METHODS)
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--rows", type=int, default=32,
                        help="number of distinct captured rows used")
    parser.add_argument(
        "--row-policy", choices=("matched", "even", "tail"),
        default="matched",
        help=(
            "matched: linspace first, then filter (paper analysis); "
            "even: filter then linspace; tail: longest eligible rows"
        ),
    )
    parser.add_argument("--min-valid", type=int, default=16385)
    parser.add_argument(
        "--timing-rows", type=int, default=0,
        help="repeat selected real rows to this M for latency; 0 keeps them",
    )
    parser.add_argument(
        "--row-multiple", type=int, default=32,
        help="pad M by repeating the final row; the full MISA sweep requires 32",
    )
    parser.add_argument(
        "--pad-entries-multiple", type=int, default=128,
        help=(
            "requested physical K alignment; combined with the 128-token "
            "HISA and 64-token MISA load constraints"
        ),
    )
    parser.add_argument("--topk", type=int, default=2048)
    parser.set_defaults(timing_boundary="e2e")
    parser.add_argument("--misa-block-size", type=int, default=1024)
    parser.add_argument("--hisa-block-size", type=int, default=128)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--vllm-src", type=Path, default=DEFAULT_VLLM_SRC)
    parser.add_argument("--linear-src", type=Path, default=DEFAULT_LINEAR_SRC)
    parser.add_argument("--misa-src", type=Path, default=DEFAULT_MISA_SRC)
    parser.add_argument("--hisa-src", type=Path, default=DEFAULT_HISA_SRC)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument(
        "--strict", action="store_true",
        help="finish all arms, then return non-zero if any arm failed",
    )
    parser.add_argument("--preflight", action="store_true")

    # Internal subprocess mode.  Kept in the same executable so the public
    # entry point stays a single script.
    parser.add_argument("--worker", choices=METHODS, default=None,
                        help=argparse.SUPPRESS)
    parser.add_argument("--worker-output", type=Path, default=None,
                        help=argparse.SUPPRESS)
    return parser


def _public_path(path: Path) -> str:
    """Publish repo-relative paths only, never local filenames outside this checkout."""
    try:
        return path.resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return "<external>"


def _jsonable_args(args: argparse.Namespace) -> dict[str, Any]:
    ignored = {"worker_output"}
    return {
        key: _public_path(value) if isinstance(value, Path) else value
        for key, value in vars(args).items()
        if key not in ignored
    }


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    os.replace(tmp, path)


def _git_info(path: Path) -> dict[str, Any]:
    def run(*parts: str) -> str | None:
        try:
            return subprocess.check_output(
                ["git", "-C", str(path), *parts],
                text=True,
                stderr=subprocess.DEVNULL,
            ).strip()
        except (OSError, subprocess.CalledProcessError):
            return None

    # A vendored directory may resolve to this checkout rather than upstream.
    top = run("rev-parse", "--show-toplevel")
    if not top or Path(top).resolve() == REPO_ROOT or not path.resolve().is_relative_to(Path(top).resolve()):
        return {"path": _public_path(path)}
    commit = run("rev-parse", "HEAD")
    status = run("status", "--porcelain", "--untracked-files=no")
    return {
        "path": _public_path(path),
        "commit": commit,
        "tracked_files_dirty": bool(status) if status is not None else None,
    }


def _package_version(name: str) -> str | None:
    try:
        from importlib.metadata import version
        return version(name)
    except Exception:
        return None


def _validate_paths(args: argparse.Namespace) -> list[str]:
    selected = {args.worker} if args.worker else set(args.methods)
    families = {METHOD_SPECS[name]["family"] for name in selected}
    required = {
        "capture": args.capture,
        "vLLM exact source": args.vllm_src / "vllm/utils/deep_gemm.py",
    }
    if families & {"linear_direct", "linear_refined", "misa_dagger"}:
        required.update({
            "Linear score kernel": args.linear_src / "linear_stage1_kernel.py",
            "Linear shortlist kernel": args.linear_src / "stage1_topb.py",
            "Linear rerank kernel": args.linear_src / "fused_stage2_kernel.py",
        })
    if families & {"misa", "misa_dagger"}:
        required.update({
            "MISA release kernel": args.misa_src / "misa_ops.py",
            "MISA block router": args.misa_src / "block_ops.py",
        })
    if "hisa" in families:
        required["HISA release wrapper"] = args.hisa_src / "hisa.py"
    return [f"{name}: {path}" for name, path in required.items()
            if not path.exists()]


def _preflight(args: argparse.Namespace) -> int:
    missing = _validate_paths(args)
    print("Static paths:")
    if missing:
        for item in missing:
            print(f"  MISSING  {item}")
    else:
        print("  PASS")
    selected = set(args.methods)
    families = {METHOD_SPECS[name]["family"] for name in selected}
    if str(args.vllm_src) not in sys.path:
        sys.path.insert(0, str(args.vllm_src))
    try:
        import torch
        print(f"torch: {torch.__version__}")
        print(f"CUDA available: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            device = torch.device(args.device)
            print(f"GPU: {torch.cuda.get_device_name(device)}")
            if torch.cuda.get_device_capability(device)[0] < 9:
                missing.append("SM90+ GPU required by the FP8 kernels")
        else:
            missing.append("CUDA-capable GPU environment")
    except Exception as error:
        print(f"torch: ERROR {type(error).__name__}: {error}")
        missing.append("working torch installation")
    packages = ["triton", "vllm"]
    if families & {"misa", "misa_dagger", "hisa"}:
        packages.append("tilelang")
    for package in packages:
        try:
            module = importlib.import_module(package)
            observed = getattr(module, "__version__", None) or \
                _package_version(package) or "unknown"
            if package == "tilelang":
                suffix = " (paper latency environment: 0.1.9)"
            else:
                suffix = ""
            print(f"{package}: {observed}{suffix}")
        except Exception as error:
            print(f"{package}: ERROR {type(error).__name__}: {error}")
            missing.append(f"importable {package}")
    return 1 if missing else 0


def _select_capture_rows(
    torch: Any,
    valid: Any,
    rows: int,
    policy: str,
    min_valid: int,
) -> Any:
    count = int(valid.numel())
    if count == 0:
        raise ValueError("capture has no query rows")
    eligible = torch.nonzero(valid >= min_valid, as_tuple=False).flatten()
    if policy == "matched":
        steps = count if rows <= 0 else min(rows, count)
        selected = torch.linspace(0, count - 1, steps=steps).long().unique()
        selected = selected[valid.index_select(0, selected) >= min_valid]
    elif policy == "even":
        if eligible.numel() == 0:
            selected = eligible
        elif rows <= 0 or rows >= eligible.numel():
            selected = eligible
        else:
            positions = torch.linspace(0, eligible.numel() - 1,
                                       steps=rows).long().unique()
            selected = eligible.index_select(0, positions)
    elif policy == "tail":
        selected = eligible if rows <= 0 else eligible[-rows:]
    else:
        raise ValueError(f"unknown row policy: {policy}")
    if selected.numel() == 0:
        raise ValueError(
            f"no rows survive policy={policy!r}, min_valid={min_valid}; "
            f"capture valid range is [{int(valid.min())}, {int(valid.max())}]"
        )
    return selected


def _repeat_and_pad_rows(
    torch: Any,
    selected: Any,
    timing_rows: int,
    row_multiple: int,
) -> Any:
    logical_rows = int(selected.numel())
    target = logical_rows
    if timing_rows > 0:
        target = max(target, timing_rows)
    tile_rows = max(1, row_multiple)
    aligned_target = math.ceil(target / tile_rows) * tile_rows

    # Keep one untouched copy first so quality is measured on the distinct
    # matched rows, then close that header to a full query tile.  Every later
    # timing tile repeats one captured row.  The released MISA sparse kernel
    # scans a tile to max(ke), so row-wise cycling would mix short and long
    # prefixes and inflate MISA work differently for h=4/8/16.  Cycling whole
    # homogeneous 32-row tiles keeps their frequency balanced (within one
    # tile) while satisfying all three block_Q values.
    header_pad = (-logical_rows) % tile_rows
    header = selected
    if header_pad:
        header = torch.cat([header, selected[-1:].expand(header_pad)])

    remaining = aligned_target - int(header.numel())
    if remaining <= 0:
        return header
    num_tiles = remaining // tile_rows
    full_cycles, extra_tiles = divmod(num_tiles, logical_rows)
    representatives = selected.repeat(full_cycles)
    if extra_tiles:
        # Spread the at-most-(n-1) extra tiles across the prefix range rather
        # than assigning all of them to the shortest rows.
        positions = (
            torch.arange(extra_tiles, device=selected.device) * logical_rows
            + logical_rows // 2
        ) // extra_tiles
        representatives = torch.cat([
            representatives, selected.index_select(0, positions.long())
        ])
    timing_tail = torch.repeat_interleave(representatives, tile_rows)
    return torch.cat([header, timing_tail])


def _required_row_multiple(methods: list[str] | tuple[str, ...]) -> int:
    required = 1
    for method in methods:
        spec = METHOD_SPECS[method]
        if spec["family"] in {"misa", "misa_dagger"}:
            # The released sparse-head kernel processes block_Q=128/h query
            # rows and makes unguarded loads within the final query tile.
            required = math.lcm(required, 128 // int(spec["heads"]))
        elif spec["family"] == "hisa":
            required = math.lcm(required, 2)
    return required


def _safe_capture_metadata(raw: dict[str, Any]) -> dict[str, Any]:
    keys = (
        "layer", "layer_idx", "compress_ratio", "rope_dim",
    )
    result: dict[str, Any] = {}
    for key in keys:
        value = raw.get(key)
        if value is None:
            continue
        if hasattr(value, "numel") and value.numel() == 1:
            value = value.item()
        if isinstance(value, (int, float, bool)):
            result[key] = value
    return result


def _load_capture(args: argparse.Namespace, torch: Any) -> dict[str, Any]:
    raw = torch.load(args.capture, map_location="cpu", weights_only=False)
    required = (
        "q_index_post_rope", "index_head_weights",
        "k_index_post_rope_dequant", "valid_entry_count",
        "production_topk_indices",
    )
    missing = [key for key in required if key not in raw]
    if missing:
        raise KeyError(f"capture is missing fields: {missing}")

    q_all = raw["q_index_post_rope"]
    weights_all = raw["index_head_weights"]
    k_cpu = raw["k_index_post_rope_dequant"]
    valid_all = raw["valid_entry_count"].long()
    truth_all = raw["production_topk_indices"].long()
    selected = _select_capture_rows(
        torch, valid_all, args.rows, args.row_policy, args.min_valid
    )
    timed = _repeat_and_pad_rows(
        torch, selected, args.timing_rows, args.row_multiple
    )

    logical_rows = int(selected.numel())
    q_cpu = q_all.index_select(0, timed).float()
    weights_cpu = weights_all.index_select(0, timed).float()
    valid_cpu = valid_all.index_select(0, timed)
    truth_cpu = truth_all.index_select(0, timed)

    original_entries = int(k_cpu.shape[0])
    requested_alignment = max(1, args.pad_entries_multiple)
    physical_alignment = math.lcm(
        requested_alignment, max(1, args.hisa_block_size), 64
    )
    padded_entries = (
        math.ceil(original_entries / physical_alignment) * physical_alignment
    )
    k_cpu = k_cpu.float()

    device = torch.device(args.device)
    q_float = q_cpu.to(device)
    weights = weights_cpu.to(device)
    k_float = k_cpu.to(device)
    valid = valid_cpu.to(device=device, dtype=torch.int32)

    fp8 = torch.float8_e4m3fn
    q_scale = q_float.abs().amax(dim=(1, 2)).clamp_min(1e-6) / 448.0
    q = (q_float / q_scale[:, None, None]).to(fp8).contiguous()
    weights = (weights * q_scale[:, None]).contiguous()
    k_scale = k_float.abs().amax(dim=-1).clamp_min(1e-6) / 448.0
    k = (k_float / k_scale[:, None]).to(fp8).contiguous()
    k_scale = k_scale.contiguous()
    # Only HISA's fine kernel needs a complete final 128-token block.  Keep
    # the active K tensor unpadded for every score/pooling path, and expose a
    # separate zero tail for HISA's speculative loads.  cu_seqlen_ke masks the
    # tail before it can affect an output score.
    if padded_entries > original_entries:
        k_hisa = torch.cat([
            k,
            torch.zeros(
                padded_entries - original_entries, k.shape[1],
                device=device, dtype=fp8,
            ),
        ]).contiguous()
        k_scales_hisa = torch.cat([
            k_scale,
            torch.zeros(
                padded_entries - original_entries,
                device=device, dtype=torch.float32,
            ),
        ]).contiguous()
    else:
        k_hisa = k
        k_scales_hisa = k_scale
    ks = torch.zeros(q.shape[0], device=device, dtype=torch.int32)
    ke = valid.contiguous()

    del q_float, k_float, q_cpu, weights_cpu, k_cpu
    torch.cuda.empty_cache()

    selection_payload = {
        "selected": selected.tolist(),
        "logical_rows": logical_rows,
        "timed_rows": int(timed.numel()),
        "original_entries": original_entries,
        "padded_entries": padded_entries,
        "physical_entry_alignment": physical_alignment,
        "valid": valid_cpu[:logical_rows].tolist(),
    }
    selection_hash = hashlib.sha256(
        json.dumps(selection_payload, sort_keys=True).encode()
    ).hexdigest()

    return {
        "q": q,
        "weights": weights,
        "k": k,
        "k_scales": k_scale,
        "k_hisa": k_hisa,
        "k_scales_hisa": k_scales_hisa,
        "ks": ks,
        "ke": ke,
        "valid_cpu": valid_cpu,
        "truth_cpu": truth_cpu,
        "logical_rows": logical_rows,
        "timed_rows": int(timed.numel()),
        "heads": int(q.shape[1]),
        "dim": int(q.shape[2]),
        "original_entries": original_entries,
        "padded_entries": padded_entries,
        "physical_entry_alignment": physical_alignment,
        "capture_metadata": _safe_capture_metadata(raw),
        "selected_capture_rows": selected.tolist(),
        "timed_capture_rows_prefix": timed[:64].tolist(),
        "selection_hash": selection_hash,
    }


def _load_exact(torch: Any, args: argparse.Namespace, data: dict[str, Any]):
    if str(args.vllm_src) not in sys.path:
        sys.path.insert(0, str(args.vllm_src))
    try:
        import vllm._custom_ops as ops
        import vllm.utils.deep_gemm as deep_gemm
    except Exception as error:
        raise RuntimeError(
            "cannot import the vLLM 0.25 exact DSA backend; run inside the "
            "same GPU environment used by vLLM and set --vllm-src"
        ) from error
    deep_gemm._lazy_init()
    if getattr(deep_gemm, "_fp8_fp4_mqa_logits_impl", None) is None:
        raise RuntimeError("DeepGEMM fp8_fp4_mqa_logits backend unavailable")

    out = torch.empty(
        data["timed_rows"], args.topk,
        device=data["q"].device, dtype=torch.int32,
    )

    def exact_core():
        return deep_gemm.fp8_fp4_mqa_logits(
            (data["q"], None),
            (data["k"], data["k_scales"]),
            data["weights"], data["ks"], data["ke"],
            clean_logits=False,
        )

    def exact_fn():
        out.fill_(-1)
        logits = exact_core()
        ops.top_k_per_row_prefill(
            logits, data["ks"], data["ke"], out,
            data["timed_rows"], logits.stride(0), logits.stride(1),
            args.topk,
        )
        return out

    return exact_fn, {
        "backend": "vLLM 0.25 DeepGEMM FP8 scorer + production prefill Top-K",
        "score_dtype": "FP8 Q/K, FP32 logits",
        "selection_backend": "vllm._custom_ops.top_k_per_row_prefill",
    }


def _load_linear_modules(args: argparse.Namespace):
    os.environ.setdefault("DSV4_TWOSTAGE_STAGE1_KERNEL", "triton")
    os.environ.setdefault("DSV4_TWOSTAGE_STAGE2_KERNEL", "triton")
    os.environ.setdefault("DSV4_TWOSTAGE_STAGE2_DOT", "auto")
    os.environ.setdefault("DSV4_TWOSTAGE_TOPB_KERNEL", "production")
    os.environ.setdefault("DSV4_TWOSTAGE_STAGE1_SCORE_DTYPE", "fp32")
    os.environ.setdefault("DSV4_TWOSTAGE_STAGE1_FOLD_BLOCK_D", "32")
    os.environ.setdefault("DSV4_TWOSTAGE_STAGE1_FOLD_BLOCK_H", "8")
    os.environ.setdefault("DSV4_TWOSTAGE_STAGE1_FOLD_WARPS", "4")
    if str(args.linear_src) not in sys.path:
        sys.path.insert(0, str(args.linear_src))
    linear = importlib.import_module("linear_stage1_kernel")
    topk = importlib.import_module("stage1_topb")
    stage2 = importlib.import_module("fused_stage2_kernel")
    return linear, topk, stage2


def _relative_indices(torch: Any, indices: Any, data: dict[str, Any]) -> Any:
    relative = indices.long() - data["ks"].long().unsqueeze(1)
    spans = (data["ke"] - data["ks"]).long().unsqueeze(1)
    valid = (relative >= 0) & (relative < spans)
    return torch.where(valid, relative, torch.full_like(relative, -1))


def _load_file_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot create module spec for {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _load_sibling_modules(
    directory: Path,
    package_name: str,
    module_names: tuple[str, ...],
    absolute_aliases: tuple[str, ...] = (),
) -> dict[str, Any]:
    """Load release files without executing their package ``__init__``.

    Some TransArch snapshots import siblings as ``block_ops`` while others
    use ``.block_ops``.  A synthetic package plus explicit top-level aliases
    supports both forms without triggering MISA's vLLM registration hook.
    """
    package = types.ModuleType(package_name)
    package.__path__ = [str(directory)]
    package.__package__ = package_name
    sys.modules[package_name] = package
    loaded: dict[str, Any] = {}
    for module_name in module_names:
        module = _load_file_module(
            f"{package_name}.{module_name}", directory / f"{module_name}.py"
        )
        loaded[module_name] = module
        if module_name in absolute_aliases:
            sys.modules[module_name] = module
    return loaded


def _make_method(
    torch: Any,
    args: argparse.Namespace,
    data: dict[str, Any],
    method: str,
    exact_fn: Callable[[], Any],
) -> tuple[Callable[[], Any], dict[str, Any]]:
    spec = METHOD_SPECS[method]
    family = str(spec["family"])

    if family == "exact":
        return exact_fn, {
            "backend": "vLLM 0.25 DeepGEMM exact DSA",
            "input_contract": "FP8 Q/K; Q scale folded into FP32 weights",
            "selection_backend": "vLLM production prefill Top-K",
        }

    if family in {"linear_direct", "linear_refined", "misa_dagger"}:
        linear, topk_ops, stage2_ops = _load_linear_modules(args)
    else:
        linear = topk_ops = stage2_ops = None

    if family == "linear_direct":
        budget = int(spec["budget"])
        if budget != args.topk:
            raise ValueError(
                f"{method} requires final Top-K={budget}; got {args.topk}"
            )
        out = torch.empty(
            data["timed_rows"], args.topk,
            device=data["q"].device, dtype=torch.int32,
        )

        def linear_direct_core():
            scores = linear.linear_prefill_scores(
                data["q"], data["k"], data["k_scales"],
                data["weights"], data["ks"], data["ke"],
            )
            if scores is None:
                raise RuntimeError(f"Linear Stage 1 failed: {linear.status()}")
            return scores

        def linear_direct():
            scores = linear_direct_core()
            candidates = topk_ops.stage1_topb_prefill(
                scores, data["ks"], data["ke"], budget,
                force_production=True, keep_local=True,
            )
            out.copy_(candidates)
            return out

        return linear_direct, {
            "backend": "project Triton sharded-fold linear scorer",
            "input_contract": "FP8 Q/K; Q scale folded into FP32 weights",
            "selection_backend": "vLLM production prefill Top-B (local int32)",
            "candidate_interface": "stage1-topb-int32-local",
            "stage1_fold": "sharded(d=32,h=8,w=4)",
            "candidate_budget": budget,
            "rerank": "none (B=K)",
        }

    if family == "linear_refined":
        budget = int(spec["budget"])
        out = torch.empty(
            data["timed_rows"], args.topk,
            device=data["q"].device, dtype=torch.int32,
        )

        def linear_refined_core():
            scores = linear.linear_prefill_scores(
                data["q"], data["k"], data["k_scales"],
                data["weights"], data["ks"], data["ke"],
            )
            if scores is None:
                raise RuntimeError(f"Linear Stage 1 failed: {linear.status()}")
            # The released vLLM prefill Top-K kernel is limited by shared
            # memory at these B>=4096 settings on H20.  Use the default torch
            # selector here; MISA† uses it at the same shortlist widths.
            candidates = torch.topk(
                scores, k=budget,
                dim=-1, largest=True, sorted=False,
            ).indices
            rerank_scores = stage2_ops.stage2_prefill_scores(
                data["q"], data["k"], data["k_scales"],
                data["weights"], candidates, data["ks"], data["ke"],
            )
            if rerank_scores is None:
                raise RuntimeError(
                    f"Linear exact rerank failed: {stage2_ops.status()}"
                )
            return rerank_scores, candidates

        def linear_refined():
            rerank_scores, candidates = linear_refined_core()
            candidate_local = candidates.long() - data["ks"].long().unsqueeze(1)
            selected = topk_ops.final_topk_prefill(
                rerank_scores, candidate_local,
                (data["ke"] - data["ks"]).long(), args.topk,
            )
            out.copy_(selected.to(torch.int32))
            return out

        return linear_refined, {
            "backend": "project Triton sharded-fold linear scorer + exact rerank",
            "input_contract": "FP8 Q/K; Q scale folded into FP32 weights",
            "selection_backend": "torch Top-B + vLLM production final Top-K",
            "candidate_interface": "stage2-global-int64",
            "stage1_fold": "sharded(d=32,h=8,w=4)",
            "candidate_budget": budget,
            "rerank": "project fused 64-head exact Triton kernel",
        }

    if family in {"misa", "misa_dagger"}:
        active_heads = int(spec["heads"])
        budget = int(spec.get("budget", args.topk))
        if args.misa_block_size != 1024:
            raise ValueError(
                "the Fig. 6(b) MISA sweep requires --misa-block-size 1024"
            )
        misa_package = f"_dsv32_misa_release_{os.getpid()}"
        misa = _load_sibling_modules(
            args.misa_src,
            misa_package,
            ("block_ops", "misa_ops"),
            absolute_aliases=("block_ops",),
        )["misa_ops"]
        def misa_scores():
            # Expand the released wrapper so its unguarded physical tile loads
            # are safe without changing the algorithm: pool the true N, pad
            # only the router's physical block tile, and scan a zero-padded
            # BF16 K buffer while retaining the true causal ends.
            q_bf16 = data["q"].float().bfloat16()
            weights_bf16 = data["weights"].bfloat16()
            # Dequantize the physically padded allocation, then give pooling
            # a true-N prefix view.  The kernel therefore computes the correct
            # ragged-block denominator while speculative tail loads remain
            # inside allocated storage.
            k_physical = data.get("ttft_misa_k")
            if k_physical is None:
                k_physical = (
                    data["k_hisa"].float()
                    * data["k_scales_hisa"].float().unsqueeze(1)
                ).bfloat16()
            k_true = k_physical[:data["original_entries"]]

            blocked_k = data.get("ttft_misa_blocks")
            if blocked_k is None:
                blocked_k = misa.block_mean_pooling_interface(
                    k_true, args.misa_block_size
                )
                if data.get("ttft_cache"):
                    data["ttft_misa_blocks"] = blocked_k
            actual_blocks = blocked_k.shape[0]
            router_tile = 128
            padded_blocks = math.ceil(actual_blocks / router_tile) * router_tile
            if padded_blocks > actual_blocks:
                blocked_k = torch.cat([
                    blocked_k,
                    torch.zeros(
                        padded_blocks - actual_blocks, blocked_k.shape[1],
                        device=blocked_k.device, dtype=blocked_k.dtype,
                    ),
                ]).contiguous()
            blocked_ks = data["ks"] // args.misa_block_size
            blocked_ke = (
                data["ke"] + args.misa_block_size - 1
            ) // args.misa_block_size
            head_scores = misa.block_mqa_attn_return_logits_interface(
                q=q_bf16,
                blocked_kv=blocked_k,
                kv_block_size=args.misa_block_size,
                weights=weights_bf16,
                cu_seqlen_blocked_ks=blocked_ks,
                cu_seqlen_blocked_ke=blocked_ke,
            )
            head_indices = torch.topk(
                head_scores, k=active_heads,
                dim=-1, largest=True, sorted=False,
            ).indices
            gather_index = head_indices.unsqueeze(-1).expand(
                -1, -1, q_bf16.shape[-1]
            )
            sparse_q = torch.gather(q_bf16, 1, gather_index)
            sparse_weights = torch.gather(weights_bf16, 1, head_indices)
            return misa.misa_mqa_sparse_head_return_logits_interface(
                q=sparse_q,
                kv=k_physical,
                weights=sparse_weights,
                cu_seqlen_ks=data["ks"],
                cu_seqlen_ke=data["ke"],
            )

        if family == "misa":
            # MISA's released scorer returns the same dense FP32 [M, N]
            # logits contract as exact DSA.  Use the same production Top-K
            # backend for both; timing MISA with torch.topk while timing DSA
            # with vLLM's optimized selector would measure an unrelated
            # framework difference rather than the indexer method.
            import vllm._custom_ops as ops
            out = torch.empty(
                data["timed_rows"], args.topk,
                device=data["q"].device, dtype=torch.int32,
            )

            def misa_single():
                logits = misa_scores()
                out.fill_(-1)
                ops.top_k_per_row_prefill(
                    logits, data["ks"], data["ke"], out,
                    data["timed_rows"], logits.stride(0), logits.stride(1),
                    args.topk,
                )
                return out

            return misa_single, {
                "backend": "TransArch MISA 1-stage TileLang release",
                "input_contract": (
                    "released wrapper dequantizes FP8 Q/K to BF16 inside "
                    "the timed region"
                ),
                "selection_backend": (
                    "vLLM production prefill Top-K (shared with Exact DSA)"
                ),
                "active_heads": active_heads,
                "router": f"block-pooled learned statistic, block={args.misa_block_size}",
                "partial_block_semantics": (
                    "official release: pool globally aligned K blocks once; "
                    "a query mask limits scored blocks but does not recompute "
                    "its final partial-block mean"
                ),
                "safe_padding": (
                    "true-N pooling; pooled router K padded to 128 rows; "
                    "BF16 sparse-scan K zero-padded to a 64-row boundary"
                ),
            }

        out = torch.empty(
            data["timed_rows"], args.topk,
            device=data["q"].device, dtype=torch.int32,
        )

        def misa_dagger_core():
            logits = misa_scores()
            candidates = torch.topk(
                logits, k=budget, dim=-1,
                largest=True, sorted=False,
            ).indices
            rerank_scores = stage2_ops.stage2_prefill_scores(
                data["q"], data["k"], data["k_scales"],
                data["weights"], candidates, data["ks"], data["ke"],
            )
            if rerank_scores is None:
                raise RuntimeError(
                    f"MISA dagger exact rerank failed: {stage2_ops.status()}"
                )
            return rerank_scores, candidates

        def misa_dagger():
            rerank_scores, candidates = misa_dagger_core()
            candidate_local = candidates.long() - data["ks"].long().unsqueeze(1)
            selected = topk_ops.final_topk_prefill(
                rerank_scores, candidate_local,
                (data["ke"] - data["ks"]).long(), args.topk,
            )
            out.copy_(selected.to(torch.int32))
            return out

        return misa_dagger, {
            "backend": (
                "TransArch MISA 1-stage TileLang release + verified common "
                "64-head exact Triton rerank"
            ),
            "input_contract": (
                "MISA stage dequantizes FP8 Q/K to BF16 in-region; exact "
                "rerank consumes the common FP8 tensors"
            ),
            "selection_backend": "torch Top-B + vLLM production final Top-K",
            "active_heads": active_heads,
            "router": f"block-pooled learned statistic, block={args.misa_block_size}",
            "candidate_budget": budget,
            "partial_block_semantics": (
                "official release: pool globally aligned K blocks once; "
                "a query mask limits scored blocks but does not recompute "
                "its final partial-block mean"
            ),
            "rerank": (
                "project fused 64-head exact Triton kernel; the public MISA "
                "2-stage rerank is intentionally not used"
            ),
            "safe_padding": (
                "true-N pooling; pooled router K padded to 128 rows; "
                "BF16 sparse-scan K zero-padded to a 64-row boundary"
            ),
        }

    if family == "hisa":
        block_size = int(spec["block_size"])
        block_topk_requested = int(spec["blocks"])
        budget = int(spec["budget"])
        if args.hisa_block_size != block_size:
            raise ValueError(
                f"{method} requires --hisa-block-size {block_size}"
            )
        if str(args.hisa_src) not in sys.path:
            sys.path.insert(0, str(args.hisa_src))
        hisa = _load_file_module(
            f"_dsv32_hisa_{os.getpid()}", args.hisa_src / "hisa.py"
        )
        hisa_clean = importlib.import_module("clean_and_maintain_logits")

        def hisa_core():
            # This is the released hisa_indexer pipeline, expanded only to
            # pad the two buffers at the TileLang kernels' physical load
            # granularities.  Pooling still sees the true N, so the ragged
            # final block keeps its correct denominator.
            # The released FP8 pooling kernel performs an unguarded 64-row
            # physical load in its final tile.  Its own tests use aligned N;
            # passing a ragged prefix (e.g. 65040 rows) can fail TileLang
            # layout inference or read beyond the view.  Pool the zero-padded
            # backing allocation, then correct the final block's scale so the
            # result is exactly the mean over the real tail.  If r real rows
            # occupy a block of size b, zero-padding produces sum(x)/b;
            # multiplying its dequantization scale by b/r recovers sum(x)/r.
            true_n = data["original_entries"]
            remainder = true_n % block_size
            pooled = data.get("ttft_hisa_blocks")
            actual_blocks = math.ceil(true_n / block_size)
            if pooled is None:
                blocked_k, blocked_scale = (
                    hisa.fp8_native_block_mean_pooling_interface(
                        data["k_hisa"], data["k_scales_hisa"], block_size
                    )
                )
                blocked_k = blocked_k[:actual_blocks]
                blocked_scale = blocked_scale[:actual_blocks]
                if remainder:
                    blocked_scale[-1].mul_(block_size / remainder)
                if data.get("ttft_cache"):
                    data["ttft_hisa_blocks"] = (blocked_k, blocked_scale)
            else:
                blocked_k, blocked_scale = pooled
            coarse_tile = 256
            padded_blocks = math.ceil(actual_blocks / coarse_tile) * coarse_tile
            if padded_blocks > actual_blocks:
                blocked_k = torch.cat([
                    blocked_k,
                    torch.zeros(
                        padded_blocks - actual_blocks, blocked_k.shape[1],
                        device=blocked_k.device, dtype=blocked_k.dtype,
                    ),
                ]).contiguous()
                blocked_scale = torch.cat([
                    blocked_scale,
                    torch.zeros(
                        padded_blocks - actual_blocks,
                        device=blocked_scale.device, dtype=blocked_scale.dtype,
                    ),
                ]).contiguous()
            blocked_ks = data["ks"] // block_size
            blocked_ke = (
                data["ke"] + block_size - 1
            ) // block_size
            block_scores = hisa.pool_mqa_attn_return_logits_fp8_interface(
                data["q"], blocked_k, blocked_scale, data["weights"],
                blocked_ks, blocked_ke,
            )
            mask_threads = 512 if padded_blocks % 512 == 0 else 256
            hisa_clean.clean_and_maintain_logits_(
                block_scores, blocked_ks, blocked_ke,
                threads=mask_threads, block_K=padded_blocks,
            )
            block_topk = min(block_topk_requested, actual_blocks)
            top_blocks = torch.topk(
                block_scores.bfloat16(), k=block_topk,
                dim=-1, sorted=False,
            ).indices
            fine_scores = (
                hisa.fp8_native_block_sparse_mqa_attn_return_logits_interface(
                    data["q"], data["k_hisa"], data["k_scales_hisa"],
                    top_blocks, block_size, data["weights"],
                    data["ks"], data["ke"],
                )
            )
            return fine_scores, top_blocks

        def hisa_release():
            fine_scores, top_blocks = hisa_core()
            final_k = min(args.topk, fine_scores.shape[-1])
            slots = torch.topk(fine_scores, k=final_k, dim=-1).indices
            absolute_blocks = torch.gather(
                top_blocks, dim=-1, index=slots // block_size
            )
            absolute = (
                absolute_blocks * block_size
                + slots % block_size
            )
            return _relative_indices(torch, absolute, data).to(torch.int32)

        return hisa_release, {
            "backend": "official tile-ai/tilelang HISA FP8 release",
            "input_contract": "FP8 Q/K with per-token FP32 K scale",
            "selection_backend": "released BF16 block Top-K + FP32 token Top-K",
            "block_size": block_size,
            "selected_blocks": block_topk_requested,
            "nominal_candidate_budget": budget,
            "boundary_semantics": (
                "release behavior: first/last valid blocks are forced before "
                "the fixed-size Top-m selection"
            ),
            "partial_block_semantics": (
                "official release: pool globally aligned K blocks once; "
                "a query mask limits scored blocks but does not recompute "
                "its final partial-block mean"
            ),
            "safe_padding": (
                "raw K zero-padded to a complete 128-token pooling/fine "
                "block; final pooled scale corrected by block_size/remainder; "
                "pooled K padded to the 256-block coarse tile; released mask "
                "kernel specialized to that exact width"
            ),
        }

    raise ValueError(f"unknown method: {method}")


def _cuda_time(torch: Any, fn: Callable[[], Any], warmup: int,
               iters: int) -> dict[str, Any]:
    if warmup < 0 or iters <= 0:
        raise ValueError("warmup must be >=0 and iters must be >0")
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    samples: list[float] = []
    for _ in range(iters):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        end.synchronize()
        samples.append(float(start.elapsed_time(end)))
    ordered = sorted(samples)
    p90 = ordered[max(0, math.ceil(0.90 * len(ordered)) - 1)]
    return {
        "median_ms": statistics.median(samples),
        "mean_ms": statistics.fmean(samples),
        "min_ms": ordered[0],
        "p90_ms": p90,
        "max_ms": ordered[-1],
        "samples_ms": samples,
    }


def _set_metrics(got: Any, ref: Any, valid: Any) -> dict[str, Any]:
    recalls: list[float] = []
    ious: list[float] = []
    output_sizes: list[int] = []
    for row in range(min(got.shape[0], ref.shape[0])):
        nv = int(valid[row])
        got_set = {int(x) for x in got[row].tolist() if 0 <= int(x) < nv}
        ref_set = {int(x) for x in ref[row].tolist() if 0 <= int(x) < nv}
        if not ref_set:
            continue
        intersection = len(got_set & ref_set)
        recalls.append(intersection / len(ref_set))
        ious.append(intersection / max(len(got_set | ref_set), 1))
        output_sizes.append(len(got_set))
    if not recalls:
        return {"rows": 0, "mean_recall": None, "mean_iou": None}
    return {
        "rows": len(recalls),
        "mean_recall": statistics.fmean(recalls),
        "min_recall": min(recalls),
        "mean_iou": statistics.fmean(ious),
        "mean_output_size": statistics.fmean(output_sizes),
    }


def _environment(torch: Any, args: argparse.Namespace) -> dict[str, Any]:
    device = torch.device(args.device)
    props = torch.cuda.get_device_properties(device)
    return {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "triton": _package_version("triton"),
        "tilelang": _package_version("tilelang"),
        "vllm": _package_version("vllm"),
        "gpu": props.name,
        "gpu_compute_capability": list(torch.cuda.get_device_capability(device)),
        "gpu_memory_bytes": int(props.total_memory),
        "cuda_visible_devices": os.getenv("CUDA_VISIBLE_DEVICES"),
    }


def _run_worker(args: argparse.Namespace) -> dict[str, Any]:
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; run this inside the H20 GPU job")
    torch.cuda.set_device(torch.device(args.device))
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    spec = METHOD_SPECS[args.worker]
    family = str(spec["family"])
    if args.topk != 2048:
        raise ValueError("the Fig. 6(b) sweep requires --topk 2048")
    data = _load_capture(args, torch)
    if data["heads"] != 64 or data["dim"] != 128:
        raise ValueError(
            f"expected V3.2 H=64,D=128, got H={data['heads']},D={data['dim']}"
        )
    if int(data["valid_cpu"][:data["logical_rows"]].min()) < args.topk:
        raise ValueError("selected row has fewer visible entries than final Top-K")
    required_rows = _required_row_multiple((args.worker,))
    if data["timed_rows"] % required_rows:
        raise ValueError(
            f"{args.worker} requires timed M divisible by {required_rows}; "
            f"got {data['timed_rows']}"
        )
    min_visible = int(data["valid_cpu"][:data["logical_rows"]].min())
    budget = int(spec.get("budget", args.topk))
    if budget > data["original_entries"]:
        raise ValueError(
            f"{args.worker} budget {budget} exceeds real key length "
            f"{data['original_entries']}"
        )
    if family in {"linear_refined", "misa_dagger"} and min_visible < budget:
        raise ValueError(
            f"{args.worker} requires every measured row to expose at least "
            f"B={budget} real entries; got {min_visible}"
        )
    if family == "hisa":
        required_visible = int(spec["block_size"]) * int(spec["blocks"])
        if min_visible < required_visible:
            raise ValueError(
                "HISA requires enough visible entries for all selected "
                f"blocks ({required_visible}); got {min_visible}"
            )

    exact_fn, exact_info = _load_exact(torch, args, data)
    # Exact output on the common re-quantized tensors is the runtime reference.
    exact_output = exact_fn()
    torch.cuda.synchronize()
    metric_rows = data["logical_rows"]
    exact_metric = exact_output[:metric_rows].long().cpu()
    capture_metric = data["truth_cpu"][:metric_rows].long()
    valid_metric = data["valid_cpu"][:metric_rows].long()

    method_fn, method_info = _make_method(
        torch, args, data, args.worker, exact_fn
    )
    # One explicit compile/probe call keeps JIT outside every timed sample.
    probe = method_fn()
    torch.cuda.synchronize()
    method_metric = probe[:metric_rows].long().cpu()
    del probe

    # Paired exact timing in every worker controls for process-to-process GPU
    # clock drift.  The standalone exact arm remains the headline baseline.
    exact_latency = _cuda_time(
        torch, exact_fn, args.warmup, args.iters
    )
    method_latency = (
        exact_latency if args.worker == "exact_dsa"
        else _cuda_time(torch, method_fn, args.warmup, args.iters)
    )

    sources = {
        "vllm": _git_info(args.vllm_src),
        "linear": {"path": _public_path(args.linear_src)},
        "misa": _git_info(args.misa_src),
        "hisa_tilelang": _git_info(args.hisa_src),
    }
    timing_view = "common_fp8_serving_e2e"
    boundary = (
        "post-RoPE quantized Q/K -> final Top-K indices; includes all "
        "method-specific pooling/routing/scoring/selection/reranking/mapping"
    )
    excluded = (
        "capture I/O, CPU-GPU transfer, Q/K quantization, projection, "
        "RoPE, cache insertion, and JIT compilation"
    )

    result = {
        "status": "ok",
        "method": args.worker,
        "label": METHOD_LABELS[args.worker],
        "method_spec": spec,
        "created_at": datetime.now().astimezone().isoformat(),
        "environment": _environment(torch, args),
        "sources": sources,
        "protocol": {
            "timing_view": timing_view,
            "timing_boundary": args.timing_boundary,
            "boundary": boundary,
            "excluded": excluded,
            "terminal_topk_timed": True,
            "quality_path_includes_terminal_topk": True,
            "capture": _public_path(args.capture),
            "capture_metadata": data["capture_metadata"],
            "row_policy": args.row_policy,
            "min_valid": args.min_valid,
            "selected_capture_rows": data["selected_capture_rows"],
            "logical_quality_rows": data["logical_rows"],
            "timed_rows": data["timed_rows"],
            "timed_capture_rows_prefix": data["timed_capture_rows_prefix"],
            "row_multiple": args.row_multiple,
            "timing_row_layout": (
                "one distinct-row header padded to row_multiple, followed by "
                "balanced homogeneous row_multiple-row tiles"
            ),
            "original_entries": data["original_entries"],
            "padded_entries": data["padded_entries"],
            "selection_hash": data["selection_hash"],
            "heads": data["heads"],
            "dimension": data["dim"],
            "topk": args.topk,
            "warmup": args.warmup,
            "iterations": args.iters,
            "reference": "exact DSA on the same re-quantized FP8 tensors",
            "quality_scope": (
                "single-capture runtime sanity check only; Figure 6(b) "
                "quality is exported from the full matched cache"
            ),
        },
        "method_details": method_info,
        "exact_details": exact_info,
        "latency_ms": method_latency,
        "paired_exact_latency_ms": exact_latency,
        "speedup_vs_paired_exact": (
            exact_latency["median_ms"] / method_latency["median_ms"]
        ),
        "quality_vs_exact": _set_metrics(
            method_metric, exact_metric, valid_metric
        ),
        "quality_vs_capture_production_topk": _set_metrics(
            method_metric, capture_metric, valid_metric
        ),
        "exact_vs_capture_production_topk": _set_metrics(
            exact_metric, capture_metric, valid_metric
        ),
        "arguments": _jsonable_args(args),
    }
    return result


def _worker_command(
    args: argparse.Namespace, method: str, output: Path
) -> list[str]:
    command = [
        sys.executable, str(Path(__file__).resolve()),
        "--worker", method,
        "--worker-output", str(output),
        "--capture", str(args.capture),
        "--device", args.device,
        "--rows", str(args.rows),
        "--row-policy", args.row_policy,
        "--min-valid", str(args.min_valid),
        "--timing-rows", str(args.timing_rows),
        "--row-multiple", str(args.row_multiple),
        "--pad-entries-multiple", str(args.pad_entries_multiple),
        "--topk", str(args.topk),
        "--misa-block-size", str(args.misa_block_size),
        "--hisa-block-size", str(args.hisa_block_size),
        "--warmup", str(args.warmup),
        "--iters", str(args.iters),
        "--seed", str(args.seed),
        "--vllm-src", str(args.vllm_src),
        "--linear-src", str(args.linear_src),
        "--misa-src", str(args.misa_src),
        "--hisa-src", str(args.hisa_src),
    ]
    return command


def _print_table(
    results: dict[str, dict[str, Any]]
) -> None:
    width = 92
    title = "END-TO-END INDEX-SELECTION LATENCY"
    print("\n" + "=" * width)
    print(
        f"{title} (single representative capture; M may contain repeated rows)"
    )
    print(
        f"{'method':53s} {'median ms':>11s} {'speedup':>9s} {'status':>10s}"
    )
    print("-" * width)
    for method in METHODS:
        if method not in results:
            continue
        row = results[method]
        if row.get("status") != "ok":
            print(
                f"{METHOD_LABELS[method]:53s} {'-':>11s} {'-':>9s} "
                f"{'ERROR':>10s}"
            )
            continue
        latency = row["latency_ms"]["median_ms"]
        speedup = row["speedup_vs_paired_exact"]
        print(
            f"{row['label']:53s} {latency:11.4f} {speedup:8.3f}x "
            f"{'ok':>10s}"
        )
    print("=" * width)
    print("Speedup uses an exact DSA timing paired inside each isolated worker.")
    print(
        "Recall/IoU are intentionally omitted here. Use "
        "fig6b_matched_quality_*.json for the 1,464-file / 28,548-row "
        "Figure 6(b) quality values."
    )


def _run_parent(args: argparse.Namespace) -> int:
    missing = _validate_paths(args)
    if missing:
        raise FileNotFoundError("missing required inputs:\n  " + "\n  ".join(missing))
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output = args.output or REPO_ROOT / "results/baselines/runs" / f"all_baselines_{timestamp}.json"
    output = output.resolve()
    worker_dir = output.parent / f"{output.stem}_workers"
    worker_dir.mkdir(parents=True, exist_ok=True)

    aggregate: dict[str, Any] = {
        "status": "running",
        "created_at": datetime.now().astimezone().isoformat(),
        "arguments": _jsonable_args(args),
        "method_order": list(args.methods),
        "method_specs": {
            method: METHOD_SPECS[method] for method in args.methods
        },
        "methods": {},
    }
    _atomic_json(output, aggregate)

    for index, method in enumerate(args.methods, 1):
        print(f"\n[{index}/{len(args.methods)}] {METHOD_LABELS[method]}", flush=True)
        worker_output = worker_dir / f"{method}.json"
        if worker_output.exists():
            worker_output.unlink()
        started = time.time()
        completed = subprocess.run(_worker_command(args, method, worker_output))
        if worker_output.exists():
            try:
                result = json.loads(worker_output.read_text())
            except Exception as error:
                result = {
                    "status": "error", "method": method,
                    "label": METHOD_LABELS[method],
                    "error": f"cannot parse worker JSON: {error}",
                }
        else:
            result = {
                "status": "error", "method": method,
                "label": METHOD_LABELS[method],
                "error": f"worker exited {completed.returncode} without JSON",
            }
        result["worker_returncode"] = completed.returncode
        result["worker_wall_seconds"] = time.time() - started
        if completed.returncode != 0 and result.get("status") == "ok":
            result["status"] = "error"
            result["error"] = (
                f"worker returned non-zero exit code {completed.returncode}"
            )
        aggregate["methods"][method] = result
        _atomic_json(output, aggregate)

    hashes = {
        row.get("protocol", {}).get("selection_hash")
        for row in aggregate["methods"].values()
        if row.get("status") == "ok"
    }
    hashes.discard(None)
    aggregate["common_input_check"] = {
        "passed": len(hashes) <= 1,
        "selection_hashes": sorted(hashes),
    }
    failures = [
        method for method, row in aggregate["methods"].items()
        if row.get("status") != "ok"
    ]
    aggregate["failed_methods"] = failures
    aggregate["status"] = "ok" if not failures else "partial"
    aggregate["finished_at"] = datetime.now().astimezone().isoformat()
    _atomic_json(output, aggregate)
    _print_table(aggregate["methods"])
    print(f"\nSaved: {output}")
    if failures:
        print("Failed arms: " + ", ".join(failures))
    return 2 if args.strict and failures else 0


def main() -> int:
    args = _parser().parse_args()
    if args.worker is None:
        args.row_multiple = math.lcm(
            max(1, args.row_multiple),
            _required_row_multiple(tuple(args.methods)),
        )
    if args.preflight:
        return _preflight(args)
    if args.worker:
        if args.worker_output is None:
            raise ValueError("internal --worker requires --worker-output")
        try:
            result = _run_worker(args)
            _atomic_json(args.worker_output, result)
            print(
                f"{result['label']}: {result['latency_ms']['median_ms']:.4f} ms, "
                f"{result['speedup_vs_paired_exact']:.3f}x, "
                f"recall={result['quality_vs_exact']['mean_recall']:.4f}",
                flush=True,
            )
            return 0
        except BaseException as error:
            result = {
                "status": "error",
                "method": args.worker,
                "label": METHOD_LABELS[args.worker],
                "created_at": datetime.now().astimezone().isoformat(),
                "error_type": type(error).__name__,
                "error": "See worker stderr for diagnostics.",
                "arguments": _jsonable_args(args),
            }
            _atomic_json(args.worker_output, result)
            traceback.print_exc(file=sys.stderr)
            return 1
    return _run_parent(args)


if __name__ == "__main__":
    raise SystemExit(main())
