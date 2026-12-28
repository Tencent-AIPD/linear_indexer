"""Table 16: average over files after per-query, per-head sink exclusion."""
import argparse
import json
from pathlib import Path
from statistics import mean


def summarize(rows):
    pairs = {(r["domain"], r["layer"]) for r in rows}
    domains, layers = [set(x) for x in zip(*pairs)]
    if (len(domains), len(layers), len(pairs), len(rows)) != (12, 21, 252, 252):
        raise ValueError("expected a complete 12-domain x 21-layer grid")
    if any(r["length"] != 65536 or r["queries_sampled"] != 32 or not r["queries_valid"]
           for r in rows):
        raise ValueError("expected full 64K capture, not smoke or partial records")

    def average(key):
        values = [r[key] for r in rows]
        if not all(-1e-5 <= v <= 1.00001 for v in values):
            raise ValueError(key)
        return round(mean(values), 9)

    result = {
        "protocol": dict(capture="dsv4_attention_fidelity_capture", context_length=65536,
                         domains=12, layers=21, capture_pairs=252, queries_per_pair=32,
                         definition="For each head, retained exact-key probability mass is divided by total exact-key probability mass; the unchanged sink is excluded from the mass normalization."),
        "mean_reference_sink_mass": average("reference_sink_mass"),
        "budgets": {},
    }
    for b in (512, 1024, 2048, 4096):
        tag = f"compressed_B{b}_"
        mass = average(tag + "mass")
        row = {"retained_mass": mass}
        row.update(set_recall=round(average(tag + "set_recall"), 3),
                       paper_value=round(mass, 3))
        result["budgets"][str(b)] = row
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("records", type=Path)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    result = summarize(json.loads(a.records.read_text()))
    a.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
