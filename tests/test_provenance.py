"""CPU-only tests for the public result builders."""
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.build_inputs import compact
from scripts.export_results import ttft, METHODS, LENGTHS
from analysis.retrieval.summarize_fidelity import summarize


class ProvenanceTest(unittest.TestCase):
    def test_timing_groups(self):
        row = dict(trials=3, min_ms=1, median_ttft_ms=2, max_ms=3)
        arms = {m: dict.fromkeys(LENGTHS, row) for m in METHODS}
        self.assertEqual(ttft([arms]), arms)
        with self.assertRaises(ValueError):
            ttft([arms, arms])
        with self.assertRaises(ValueError):
            ttft([dict(arms, unknown=next(iter(arms.values())))])
        next(iter(arms.values())).popitem()
        with self.assertRaises(ValueError):
            ttft([arms])

    def test_capture_grid(self):
        scores = {f"compressed_B{b}_{key}": 0.75
                  for b in (512, 1024, 2048, 4096)
                  for key in ("mass", "set_recall")}
        rows = [dict(domain=d, layer=l, length=65536, queries_sampled=32,
                     queries_valid=32, reference_sink_mass=0.1, **scores)
                for d in range(12) for l in range(21)]
        self.assertEqual(summarize(rows)["budgets"]["512"]["retained_mass"], 0.75)
        for bad in (rows[:-1], rows[:-1] + rows[:1], [dict(rows[0], length=4096)] + rows[1:]):
            with self.assertRaises(ValueError):
                summarize(bad)

    def test_baseline_export(self):
        path = ROOT / "results/baselines/source/misa_baseline_matched.json"
        self.assertEqual(compact(path)["per_file"], json.loads(path.read_text())["per_file"])
