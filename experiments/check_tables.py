"""Regenerate accepted-paper table values from compact summaries (stdlib only)."""
import argparse
import json
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1] / "results/extended"


def read(name):
    return json.loads((ROOT / (name + ".json")).read_text())


def main():
    times, quality = read("v32_ttft"), read("v32_quality")
    for method in ("exact_dsa", "hisa_b128_m64", "misa_h8", "linear_direct_b2048"):
        for n in ("32768", "65536", "131072"):
            row = times[method][n]
            assert row["trials"] == 3
            ms = row["median_ttft_ms"]
            ratio = times["exact_dsa"][n]["median_ttft_ms"] / ms
            print("T1", method, n, f"{ms/1000:.2f}s {ratio:.2f}x")
        q = quality[method]
        tasks = {k: v["score"] for k, v in q.items() if k not in ("macro", "longbench2")}
        assert len(tasks) == 13 and all(q[k]["n"] == 50 for k in tasks)
        assert abs(mean(tasks.values()) - q["macro"]["score"]) < 1e-9
        assert q["longbench2"]["n"] == 316
        print("T3", method, f"{mean(tasks.values()):.3f}", round(q["longbench2"]["score"]*316), "/316")
        print("T21", method, tasks)
    print("T5", read("v4_groups")["means"])
    d = read("v32_128k")
    print("T9", d["signature_64k"], d["signature_128k"])
    for lo in (64, 96):
        bins = [v for k, v in d["prefix_bins"].items() if int(k.split("-")[0]) >= lo]
        for arm in ("lin1", "lin2_k4096", "lin2_k8192", "lin2_k16384"):
            hits = sum(b[arm]["rows"] * b[arm]["recall"] for b in bins)
            print("T9", lo, arm, f"{hits/sum(b[arm]['rows'] for b in bins):.2%}")
    for row in read("v41_replay"):
        if row["layer"] == 24:
            print("T10", row["source_setting"], row["budget"], row["pool_coverage"], row["final_recall"])
    for name, data in read("joint_regressions")["datasets"].items():
        for target in ("score_corr", "recall_K512"):
            fit = data["fixed_pool_over4096"]["targets"][target]
            joint = fit["joint"]
            print("T11", name, target, joint["r2_in_sample"], joint["leave_one_layer_out"]["r2"])
    print("T12", read("v41_priority")["layers"]["24"]["means"])
    for row in read("qsa")["common_nontrivial_rows"]:
        assert row["n_rows"] == 12528
        print("T13", row["B_blocks"], f"{row['final_recall']:.2%}")
    print("T13", read("qsa_sign")["sign_diagnostics"][0])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    ROOT = parser.parse_args().root
    main()
