#!/usr/bin/env python3
"""Compute the Appendix-E mechanism signatures on DeepSeek-V4.1 captures.

The six primary quantities match Table 5 of the Linear Indexer paper:

  R_direct  direct linear Top-K recall against the production Top-K;
  C_cone    fraction of keys in the positive half-space of the mean key;
  rho_a,p   correlation between head/mean-key alignment and sign frequency;
  P_PD/ND   fraction of sign-polarized heads;
  A_wp      fraction of polarized heads whose weight sign is opposite;
  rho_PD,ND mean per-query Spearman rank correlation between PD/ND scores.

For V4.1 reindex layers, R_direct uses the native production HSI candidate
mask.  The remaining five geometry statistics use all causally visible keys,
matching the definitions used for the V4 and V3.2 columns in Table 5.  Both
Pearson and Spearman versions of rho_a,p are retained in the JSON output;
the paper's existing Table-5 values correspond to Pearson correlation.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from pathlib import Path
from typing import Any, Iterable

import numpy as np

try:
    import torch
except ImportError:  # Plot-only mode does not require the V4.1 runtime.
    torch = None


K_NATIVE = 512
PD_THRESHOLD = 0.9
ND_THRESHOLD = 0.1


def finite_mean(values: Iterable[float]) -> float:
    data = np.asarray(list(values), dtype=np.float64)
    return float(np.nanmean(data)) if data.size else float("nan")


def rankdata_ordinal(x: np.ndarray) -> np.ndarray:
    """Match the double-argsort rank convention used by the V4/V3.2 code."""
    return np.argsort(np.argsort(x)).astype(np.float64)


def correlation(a: np.ndarray, b: np.ndarray, *, rank: bool = False) -> float:
    if rank:
        a, b = rankdata_ordinal(a), rankdata_ordinal(b)
    if a.size < 2 or np.std(a) == 0 or np.std(b) == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def spearman_torch(a: torch.Tensor, b: torch.Tensor) -> float:
    ra = torch.argsort(torch.argsort(a)).float()
    rb = torch.argsort(torch.argsort(b)).float()
    ra = ra - ra.mean()
    rb = rb - rb.mean()
    denom = ra.norm() * rb.norm()
    if float(denom.item()) == 0.0:
        return float("nan")
    return float(((ra * rb).sum() / denom).item())


def native_hsi_mask(
    blocks: torch.Tensor,
    valid: torch.Tensor,
    n_entries: int,
    block_size: int,
    device: torch.device,
) -> torch.Tensor:
    """Expand per-row HSI block IDs into a boolean entry mask."""
    rows = blocks.shape[0]
    mask = torch.zeros((rows, n_entries), dtype=torch.bool, device=device)
    if not blocks.numel():
        return mask
    blocks = blocks.to(device=device, dtype=torch.long)
    offsets = torch.arange(block_size, device=device, dtype=torch.long)
    indices = blocks[:, :, None] * block_size + offsets[None, None, :]
    valid_indices = (blocks[:, :, None] >= 0) & (indices < n_entries)
    safe_indices = indices.clamp(0, max(0, n_entries - 1)).reshape(rows, -1)
    mask.scatter_(1, safe_indices, valid_indices.reshape(rows, -1))
    causal = torch.arange(n_entries, device=device)[None, :] < valid[:, None]
    return mask & causal


def recall_from_indices(predicted: torch.Tensor, reference: torch.Tensor, n: int) -> float:
    pred = {int(x) for x in predicted.detach().cpu().tolist() if 0 <= int(x) < n}
    ref = {int(x) for x in reference.detach().cpu().tolist() if 0 <= int(x) < n}
    if not ref:
        return float("nan")
    return len(pred & ref) / len(ref)


def parse_domain(prompt_id: str) -> str:
    match = re.match(r"prompt_(.+)_plen\d+$", prompt_id)
    return match.group(1) if match else prompt_id


def process_file(
    path: Path,
    *,
    device: torch.device,
    nrows: int,
    row_chunk: int,
) -> dict[str, Any]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if int(payload.get("schema_version", -1)) != 2:
        raise RuntimeError(f"Unsupported capture schema: {path}")

    prompt_id = str(payload["prompt_id"])
    layer_id = int(payload["layer_id"])
    layer_mode = str(payload["layer_mode"])
    block_size = int(payload.get("candidate_block_size") or 8)

    q_all = payload["q_index_post_rope_quant_dequant"]
    w_all = payload["index_head_weights_effective"]
    valid_all = payload["valid_entry_count"].long()
    reference_all = payload["production_topk_indices"].long()
    blocks_all = payload["candidate_blocks"].long()
    total_rows = int(q_all.shape[0])
    row_ids = torch.linspace(0, total_rows - 1, steps=min(nrows, total_rows)).long().unique()

    q = q_all[row_ids].to(device=device, dtype=torch.float32)
    weights = w_all[row_ids].to(device=device, dtype=torch.float32)
    valid = valid_all[row_ids].to(device=device, dtype=torch.long)
    reference = reference_all[row_ids].to(device=device, dtype=torch.long)
    blocks = blocks_all[row_ids]

    keys = payload["k_index_post_rope_quant"].to(device=device, dtype=torch.float32)
    key_scale = payload["k_index_scale"].to(device=device, dtype=torch.float32)
    keys.mul_(key_scale[:, None])
    n_entries = int(keys.shape[0])
    n_heads = int(q.shape[1])

    mu = keys.mean(dim=0)
    mu_hat = mu / mu.norm().clamp_min(1e-12)
    cone = float(((keys @ mu_hat) > 0).float().mean().item())
    q_hat = q / q.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    a_h = (q_hat @ mu_hat).mean(dim=0)
    w_tilde = weights.mean(dim=0) / weights.abs().mean(dim=0).clamp_min(1e-12)

    causal = torch.arange(n_entries, device=device)[None, :] < valid[:, None]
    if layer_mode == "reindex":
        retrieval_mask = native_hsi_mask(blocks, valid, n_entries, block_size, device)
    else:
        retrieval_mask = causal

    key_t = keys.T.contiguous()
    positive = torch.zeros(n_heads, dtype=torch.float64, device=device)
    denominator = 0
    direct_recalls: list[float] = []
    x_chunks: list[tuple[int, torch.Tensor]] = []

    for start in range(0, q.shape[0], row_chunk):
        end = min(start + row_chunk, q.shape[0])
        x = torch.matmul(q[start:end], key_t)
        vm = causal[start:end]
        positive += ((x > 0) & vm[:, None, :]).sum(dim=(0, 2)).double()
        denominator += int(vm.sum().item())

        folded = (x * weights[start:end, :, None]).sum(dim=1)
        masked = folded.masked_fill(~retrieval_mask[start:end], -torch.inf)
        predicted = torch.topk(masked, K_NATIVE, dim=1, sorted=False).indices
        for local_row in range(end - start):
            row = start + local_row
            if int(retrieval_mask[row].sum().item()) < K_NATIVE:
                continue
            direct_recalls.append(
                recall_from_indices(predicted[local_row], reference[row], int(valid[row].item()))
            )
        x_chunks.append((start, x))

    p_h = positive / max(denominator, 1)
    pd = p_h > PD_THRESHOLD
    nd = p_h < ND_THRESHOLD
    polarized = pd | nd
    p_polar = float(polarized.float().mean().item())
    if bool(polarized.any().item()):
        opposite = torch.sign(w_tilde[polarized]) == -torch.sign(2 * p_h[polarized] - 1)
        a_wp = float(opposite.float().mean().item())
    else:
        a_wp = float("nan")

    pd_ids = torch.nonzero(pd, as_tuple=False).flatten()
    nd_ids = torch.nonzero(nd, as_tuple=False).flatten()
    rho_rows: list[float] = []
    if pd_ids.numel() and nd_ids.numel():
        for start, x in x_chunks:
            wc = weights[start : start + x.shape[0]]
            pd_score = (x[:, pd_ids, :] * wc[:, pd_ids, None]).sum(dim=1)
            nd_score = (x[:, nd_ids, :] * wc[:, nd_ids, None]).sum(dim=1)
            for local_row in range(x.shape[0]):
                row = start + local_row
                n = int(valid[row].item())
                if n < K_NATIVE:
                    continue
                rho_rows.append(spearman_torch(pd_score[local_row, :n], nd_score[local_row, :n]))

    p_np = p_h.float().cpu().numpy()
    a_np = a_h.float().cpu().numpy()
    record = {
        "prompt_id": prompt_id,
        "domain": parse_domain(prompt_id),
        "layer_id": layer_id,
        "layer_mode": layer_mode,
        "compress_ratio": int(payload.get("compress_ratio", 0)),
        "queries": int(q.shape[0]),
        "native_budget": K_NATIVE,
        "r_direct": finite_mean(direct_recalls),
        "c_cone": cone,
        "rho_a_p": correlation(a_np, p_np, rank=False),
        "rho_a_p_spearman": correlation(a_np, p_np, rank=True),
        "p_pd_nd": p_polar,
        "a_wp": a_wp,
        "rho_pd_nd": finite_mean(rho_rows),
        "p_h": p_np.tolist(),
        "a_h": a_np.tolist(),
        "w_tilde": w_tilde.float().cpu().numpy().tolist(),
    }

    del payload, q, weights, keys, key_t, causal, retrieval_mask, x_chunks
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return record


PRIMARY_FIELDS = ("r_direct", "c_cone", "rho_a_p", "p_pd_nd", "a_wp", "rho_pd_nd")


def aggregate(records: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "files": len(records),
        "layers": sorted({int(x["layer_id"]) for x in records}),
        **{field: finite_mean(float(x[field]) for x in records) for field in PRIMARY_FIELDS},
        "rho_a_p_spearman": finite_mean(float(x["rho_a_p_spearman"]) for x in records),
    }


def build_summaries(records: list[dict[str, Any]]) -> dict[str, Any]:
    groups = {
        "all": records,
        "full_scan_L2_L20": [x for x in records if x["layer_mode"] != "reindex"],
        "reindex_L24_L36": [x for x in records if x["layer_mode"] == "reindex"],
        "pre20_L2_L14": [x for x in records if int(x["layer_id"]) < 20],
        "layer20_candidate_source": [x for x in records if int(x["layer_id"]) == 20],
        "post20_L24_L36": [x for x in records if int(x["layer_id"]) > 20],
    }
    by_layer = {
        str(layer): aggregate([x for x in records if int(x["layer_id"]) == layer])
        for layer in sorted({int(x["layer_id"]) for x in records})
    }
    by_domain = {
        domain: aggregate([x for x in records if x["domain"] == domain])
        for domain in sorted({str(x["domain"]) for x in records})
    }
    return {
        "groups": {name: aggregate(rows) for name, rows in groups.items()},
        "by_layer": by_layer,
        "by_domain": by_domain,
    }


def save_csv(records: list[dict[str, Any]], path: Path) -> None:
    fields = [
        "prompt_id", "domain", "layer_id", "layer_mode", "compress_ratio",
        "queries", "native_budget", *PRIMARY_FIELDS, "rho_a_p_spearman",
    ]
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for record in records:
            writer.writerow({field: record[field] for field in fields})


def plot_layerwise(records: list[dict[str, Any]], output_dir: Path) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise RuntimeError(
            "matplotlib is required for the Figure-12-style plot. Install it in "
            "the V4.1 venv with: uv pip install --python $V41_PYTHON matplotlib"
        ) from exc

    # Match the deliberately plain Matplotlib styling used by Figs. 11/12.
    plt.rcParams.update({
        "font.family": "sans-serif",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })
    domains = sorted({str(x["domain"]) for x in records})
    layers = sorted({int(x["layer_id"]) for x in records})
    colors = plt.get_cmap("tab20")
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))

    for ax in axes:
        ax.axvspan(22, max(layers) + 2, color="#F3F3F3", zorder=0)
        ax.axvline(20, color="#888888", lw=0.8, ls="--", zorder=1)
        ax.set_xticks(layers)
        ax.set_xlabel("layer")

    for index, domain in enumerate(domains):
        selected = [x for x in records if x["domain"] == domain]
        lookup = {int(x["layer_id"]): x for x in selected}
        recall = [float(lookup[layer]["r_direct"]) for layer in layers]
        polarized = [float(lookup[layer]["p_pd_nd"]) for layer in layers]
        color = colors(index)
        axes[0].plot(layers, recall, marker=".", ms=4, lw=1, color=color, label=domain)
        axes[1].plot(layers, polarized, marker=".", ms=4, lw=1, color=color, label=domain)

    axes[0].set_title("recall@512 vs layer (64K)")
    axes[1].set_title("head polarization vs layer (64K)")
    axes[0].set_ylabel("fold recall@512")
    axes[1].set_ylabel("PD + ND fraction")
    axes[0].legend(fontsize=6, ncol=2)
    axes[1].legend(fontsize=6, ncol=2)
    fig.tight_layout()
    fig.savefig(output_dir / "fig_v41_recall_pol_vs_layer.pdf", bbox_inches="tight")
    fig.savefig(output_dir / "fig_v41_recall_pol_vs_layer.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def latex_value(field: str, value: float) -> str:
    if field in {"c_cone"}:
        return f"{value:.4f}".lstrip("0")
    sign = "+" if field == "rho_pd_nd" and value >= 0 else ""
    return sign + f"{value:.3f}".lstrip("0")


def write_table_rows(summary: dict[str, Any], path: Path) -> None:
    groups = summary["groups"]
    columns = [groups["all"], groups["full_scan_L2_L20"], groups["reindex_L24_L36"]]
    labels = {
        "r_direct": r"$R_{\mathrm{direct}}$",
        "c_cone": r"$C_{\mathrm{cone}}$",
        "rho_a_p": r"$\rho_{a,p}$",
        "p_pd_nd": r"$P_{\mathrm{PD/ND}}$",
        "a_wp": r"$A_{\mathrm{wp}}$",
        "rho_pd_nd": r"$\rho_{\mathrm{PD,ND}}$",
    }
    lines = [
        r"Native budget $K$ & 512 & 512 & 512 \\",
        *[
            labels[field] + " & " + " & ".join(latex_value(field, float(col[field])) for col in columns) + r" \\" 
            for field in PRIMARY_FIELDS
        ],
    ]
    path.write_text("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=None)
    default_device = (
        "cuda" if torch is not None and torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--device", default=default_device)
    parser.add_argument("--rows", type=int, default=32)
    parser.add_argument("--row-chunk", type=int, default=4)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--plot-only",
        action="store_true",
        help="Regenerate the layer-wise PDF/PNG from cached JSON records.",
    )
    args = parser.parse_args()

    output_dir = args.output_dir or (args.capture_dir / "analysis" / "mechanism_signatures")
    output_dir.mkdir(parents=True, exist_ok=True)
    records_path = output_dir / "mechanism_signatures_v41.json"
    records: list[dict[str, Any]] = []
    if args.resume and records_path.exists():
        records = json.loads(records_path.read_text())

    if args.plot_only:
        if not records:
            raise FileNotFoundError(
                f"Plot-only mode requires cached records at {records_path}"
            )
        plot_layerwise(records, output_dir)
        print(f"Regenerated figure in {output_dir}")
        return

    if torch is None:
        raise RuntimeError("PyTorch is required unless --plot-only is used")

    completed = {(x["prompt_id"], int(x["layer_id"])) for x in records}

    files = sorted(args.capture_dir.glob("prompt_*/*.csa2.rank000.pt"))
    if not files:
        raise FileNotFoundError(f"No V4.1 captures found below {args.capture_dir}")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")

    for index, path in enumerate(files, start=1):
        prompt_id = path.parent.name
        layer_id = int(re.search(r"layer_(\d+)", path.name).group(1))
        if (prompt_id, layer_id) in completed:
            continue
        print(f"[{index}/{len(files)}] {prompt_id} layer {layer_id}", flush=True)
        record = process_file(
            path,
            device=device,
            nrows=args.rows,
            row_chunk=args.row_chunk,
        )
        records.append(record)
        records_path.write_text(json.dumps(records, indent=2))

    records.sort(key=lambda x: (str(x["domain"]), int(x["layer_id"])))
    records_path.write_text(json.dumps(records, indent=2))
    save_csv(records, output_dir / "mechanism_signatures_v41.csv")
    summary = build_summaries(records)
    (output_dir / "mechanism_summary_v41.json").write_text(json.dumps(summary, indent=2))
    write_table_rows(summary, output_dir / "table5_v41_rows.tex")
    plot_layerwise(records, output_dir)

    print("\nDeepSeek-V4.1 mechanism signatures (32 sampled rows per file)")
    print(f"{'group':<24} {'files':>5} {'Rdir':>7} {'Ccone':>8} {'rho_ap':>8} "
          f"{'Ppol':>7} {'Awp':>7} {'rhoPN':>8}")
    for name in ("all", "full_scan_L2_L20", "reindex_L24_L36"):
        item = summary["groups"][name]
        print(
            f"{name:<24} {item['files']:5d} {item['r_direct']:7.3f} "
            f"{item['c_cone']:8.4f} {item['rho_a_p']:8.3f} "
            f"{item['p_pd_nd']:7.3f} {item['a_wp']:7.3f} "
            f"{item['rho_pd_nd']:+8.3f}"
        )
    print(f"Saved outputs to {output_dir}")


if __name__ == "__main__":
    main()
