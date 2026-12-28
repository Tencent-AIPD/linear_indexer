"""Convert explicit experiment summaries into portable, prompt-free paper inputs."""
import argparse
import json
from pathlib import Path
from statistics import mean

METHODS = {"exact_dsa", "linear_direct_b2048", "misa_h8", "hisa_b128_m64"}
LENGTHS = {"32768", "65536", "131072"}
# Keep only the public fields. Do not copy paths, command lines or per-prompt data.
FIELDS = {
    "v32_128k": "files domains layers mechanism_rows exact_dsa_reference row_invariants signature_64k signature_128k signature_valid_file_counts proposals_64k proposals_128k sanity prefix_bins notes",
    "v4_groups": "files means mean_head_counts by_layer",
    "mid_alignment": "files context query_rows_per_file signature_sha256 definition aggregation appendix_POL_crosscheck groups",
    "v41_priority": "layers payload_fields",
    "joint_regressions": "features targets datasets validation",
    "qsa": "status complete_suite budgets_blocks sanity all_rows common_nontrivial_rows nontrivial_definition notes",
    "qsa_sign": "status capture_run_id capture_manifest_sha256 analysis_code_sha256 n_query_layers n_prompts selection ground_truth sanity rank_buckets sign_diagnostics notes",
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def ttft(parts):
    out = {}
    for part in parts:
        require(not out.keys() & part.keys(), "duplicate timing arm")
        for method, lengths in part.items():
            require(set(lengths) == LENGTHS, f"incomplete lengths: {method}")
            out[method] = {}
            for length, row in lengths.items():
                require(row["trials"] == 3 and
                        0 < row["min_ms"] <= row["median_ttft_ms"] <= row["max_ms"],
                        f"invalid timing: {method}/{length}")
                keys = ["median_ttft_ms", "min_ms", "max_ms", "trials"]
                if "speedup" in row:
                    keys.append("speedup")
                out[method][length] = {k: row[k] for k in keys}
    require(set(out) == METHODS, "expected four timing arms")
    return out


def quality(paths):
    out = {}
    for path in paths:
        method, sep, suffix = path.parent.name.partition("_r1_")
        require(sep and method in METHODS, f"expected METHOD_r1_BENCHMARK/summary.json: {path}")
        group = out.setdefault(method, {})
        for label, row in json.loads(path.read_text()).items():
            bench, task, length = label.split("/")
            require(length == "131072" and bench in {"longbench2", "ruler"}
                    and suffix.startswith(bench) and task not in group, label)
            if task == "macro":
                require(row["tasks"] == 13, "expected 13 RULER tasks")
                keys = ["tasks", "score"]
            else:
                require(row["n"] == (316 if bench == "longbench2" else 50), label)
                keys = ["n", "score", "length_finish_rate", "empty_rate", "extract_fail_rate"]
            group[task] = {k: row[k] for k in keys}
    require(set(out) == METHODS, "expected four quality arms")
    for arm in out.values():
        require(arm.keys() == out["exact_dsa"].keys() and len(arm) == 15
                and "longbench2" in arm, "incomplete or unmatched task set")
        scores = [r["score"] for t, r in arm.items() if t not in {"macro", "longbench2"}]
        require(abs(mean(scores) - arm["macro"]["score"]) < 1e-9, "macro mismatch")
    return out


def convert(kind, paths):
    if kind == "v32_quality":
        return quality(paths)
    if kind == "v32_ttft":
        return ttft([json.loads(p.read_text()) for p in paths])
    require(len(paths) == 1, "expected one source")
    data = json.loads(paths[0].read_text())
    if kind == "v41_boundary":
        return data["layers"]
    if kind in FIELDS:
        if kind.startswith("qsa"):
            require(data["status"] == "passed", "QSA sanity checks failed")
        return {k: data[k] for k in FIELDS[kind].split()}
    require(bool(data), "empty source")
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=[*FIELDS, "v32_quality", "v32_ttft", "v41_boundary",
                                         "v41_replay", "regressions"])
    parser.add_argument("sources", nargs="+", type=Path)
    parser.add_argument("--out", required=True, type=Path, help="destination directory")
    parser.add_argument("--check", action="store_true", help="compare without writing")
    a = parser.parse_args()
    result = convert(a.kind, a.sources)
    target = a.out / (a.kind + ".json")
    if a.kind == "regressions":
        target = a.out / "recall_k_sweep_20261110" / target.name
    if a.check:
        require(result == json.loads(target.read_text()), f"differs: {target}")
    else:
        payload = json.dumps(result, allow_nan=False, indent=2) + "\n"
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("x") as stream:
            stream.write(payload)
    print(target)


if __name__ == "__main__":
    main()
