"""CPU checks for public benchmark records and paired timing."""
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from benchmarks.dsv32 import benchmark_all as v32
from benchmarks.dsv4.benchmark_e2e_server import validate_pair
from scripts import check_provenance
from evaluation.aggregate_downstream import collapse_repeats
from benchmarks.dsv4.prompt_bank import PromptBank
from tempfile import TemporaryDirectory


def suite(**changes):
    row = dict(n_ok=3, n_fail=0, ttft_ms=2.0, provenance="example",
               prompt_tokens=512, completion_tokens=1, body_sha256="a" * 64)
    row.update(changes)
    return dict(max_new=1, concurrency=1, lengths=[512], rows=[row])


class ReleaseChecks(unittest.TestCase):
    def test_paired_repeats(self):
        rows = [dict(benchmark="longbench2", arm=arm, repeat=i, task="code",
                     id="doc", score=float(i == 1))
                for arm in ("exact", "B2048", "B1024", "B512")
                for i in range(1, 4 if arm == "exact" else 2)]
        scores, _ = collapse_repeats(rows, "longbench2")
        self.assertEqual(scores["exact"][("code", "doc")], 1 / 3)
        for bad in (rows[1:], rows + rows[:1], rows[:-1] + [dict(rows[-1], id="other")]):
            with self.assertRaises(ValueError):
                collapse_repeats(bad, "longbench2")

    def test_prompt_bank(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "samples.jsonl"
            path.write_text("".join(json.dumps(dict(length=n, prompt_id=str(n),
                prompt_token_ids=[n] * n)) + "\n" for n in (2, 4)))
            bank = PromptBank([path])
            self.assertEqual(bank.get(2), ([2, 2], "2[:2]"))
            self.assertEqual(bank.get(5), ([4, 4, 4, 4, 2], "4+2[:5]"))
            with self.assertRaises(ValueError):
                bank.get(7)

    def test_paired_timing(self):
        self.assertEqual(validate_pair(suite(), suite(ttft_ms=1))[0], [512])

    def test_invalid_pairs(self):
        for change in (dict(n_fail=1), dict(n_ok=2), dict(ttft_ms=0),
                       dict(ttft_ms=float("nan")), dict(ttft_ms=float("inf")),
                       dict(prompt_tokens=128), dict(completion_tokens=2),
                       dict(provenance="different"), dict(body_sha256=None)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                validate_pair(suite(), suite(**change))

    def test_partial_sweeps(self):
        for rows in ([], [None], [None, None]):
            with self.assertRaises(ValueError):
                validate_pair(suite(), dict(suite(), rows=rows))
        repeated = dict(suite(), lengths=[512, 512], rows=suite()["rows"] * 2)
        with self.assertRaises(ValueError):
            validate_pair(repeated, repeated)

    def test_unavailable_input(self):
        with patch.object(check_provenance.subprocess, "check_output", return_value=b"absent.json\0"):
            with self.assertRaisesRegex(ValueError, "missing tracked result"):
                list(check_provenance.inventory())

    def test_public_metadata(self):
        self.assertEqual(v32._public_path(Path("/outside/checkout")), "<external>")
        self.assertEqual(v32._safe_capture_metadata({"layer": 2, "note": "text"}), {"layer": 2})
        with patch.object(v32.subprocess, "check_output", return_value=str(v32.REPO_ROOT)):
            self.assertEqual(v32._git_info(v32.REPO_ROOT / "runtime"), {"path": "runtime"})
        path = v32.REPO_ROOT / "results/baselines/appendix_latency_64k.json"
        for method in json.loads(path.read_text())["methods"].values():
            self.assertFalse({"hostname", "python_executable"} & method["environment"].keys())
            self.assertEqual(set(method["sources"]["linear"]), {"path"})
