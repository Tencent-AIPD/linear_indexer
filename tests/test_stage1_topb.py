# SPDX-License-Identifier: Apache-2.0
"""CUDA correctness tests for prefill Top-B and final Top-K selection."""

from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RUNTIME_DIR = PROJECT_ROOT / "runtime"
if str(RUNTIME_DIR) not in sys.path:
    sys.path.insert(0, str(RUNTIME_DIR))

try:
    import torch
except ModuleNotFoundError as error:
    raise unittest.SkipTest("requires PyTorch") from error

os.environ["DSV4_TWOSTAGE_TOPB_KERNEL"] = "production"

from stage1_topb import (  # noqa: E402
    _torch_final_topk,
    final_topk_prefill,
    stage1_topb_prefill,
    status,
)


@unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
class Stage1TopBTest(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(2026)
        self.device = torch.device("cuda")

    def assert_same_candidates(
        self, got: torch.Tensor, reference: torch.Tensor
    ) -> None:
        """Candidate order is irrelevant; compare sets row by row."""
        self.assertEqual(got.shape, reference.shape)
        for row in range(got.shape[0]):
            got_set = {int(value) for value in got[row].tolist() if value >= 0}
            ref_set = {
                int(value) for value in reference[row].tolist() if value >= 0
            }
            self.assertEqual(got_set, ref_set, msg=f"row={row}")

    def test_prefill_global_indices(self) -> None:
        rows, entries, budget = 9, 389, 53
        scores = torch.randn(rows, entries, device=self.device)
        starts = torch.arange(
            rows, device=self.device, dtype=torch.int32
        ) * 3
        ends = starts + 211

        got = stage1_topb_prefill(scores, starts, ends, budget)
        entry_ids = torch.arange(entries, device=self.device).unsqueeze(0)
        valid = (entry_ids >= starts.unsqueeze(1)) & (
            entry_ids < ends.unsqueeze(1)
        )
        reference = torch.topk(
            scores.masked_fill(~valid, float("-inf")), budget, dim=1
        ).indices
        self.assertEqual(status(), "production-ready")
        self.assert_same_candidates(got, reference)

    def test_prefill_local_int32_indices(self) -> None:
        rows, entries, budget = 9, 389, 53
        scores = torch.randn(rows, entries, device=self.device)
        starts = torch.arange(
            rows, device=self.device, dtype=torch.int32
        ) * 3
        ends = starts + 211

        got = stage1_topb_prefill(
            scores, starts, ends, budget, keep_local=True
        )
        entry_ids = torch.arange(entries, device=self.device).unsqueeze(0)
        valid = (entry_ids >= starts.unsqueeze(1)) & (
            entry_ids < ends.unsqueeze(1)
        )
        global_reference = torch.topk(
            scores.masked_fill(~valid, float("-inf")), budget, dim=1
        ).indices
        local_reference = (
            global_reference - starts.to(torch.long).unsqueeze(1)
        )
        self.assertEqual(got.dtype, torch.int32)
        self.assert_same_candidates(got, local_reference)

    def test_prefill_writes_local_indices_into_supplied_output(self) -> None:
        rows, entries, budget = 7, 257, 41
        scores = torch.randn(rows, entries, device=self.device)
        starts = torch.arange(
            rows, device=self.device, dtype=torch.int32
        ) * 2
        ends = starts + 193
        out = torch.empty(
            rows, budget, dtype=torch.int32, device=self.device
        )

        got = stage1_topb_prefill(
            scores,
            starts,
            ends,
            budget,
            keep_local=True,
            out=out,
        )
        reference = stage1_topb_prefill(
            scores, starts, ends, budget, keep_local=True
        )
        self.assertEqual(got.data_ptr(), out.data_ptr())
        self.assert_same_candidates(got, reference)

    def _masked_stage2_scores(
        self, rows: int, width: int, valid_counts: torch.Tensor
    ) -> torch.Tensor:
        scores = torch.randn(rows, width, device=self.device)
        slots = torch.arange(width, device=self.device).unsqueeze(0)
        in_range = slots < valid_counts.unsqueeze(1)
        scores = torch.where(
            in_range, scores, torch.full_like(scores, float("-inf"))
        )
        holes = torch.rand(rows, width, device=self.device) < 0.3
        return torch.where(
            holes & in_range, torch.full_like(scores, float("-inf")), scores
        )

    def _final_inputs(self):
        rows, width, topk = 16, 2048, 512
        valid_counts = torch.randint(
            100, width * 2, (rows,), device=self.device
        )
        scores = self._masked_stage2_scores(rows, width, valid_counts)
        positions = (
            torch.arange(width, device=self.device)
            .unsqueeze(0)
            .expand(rows, -1)
            .contiguous()
        )
        return scores, positions, valid_counts, topk

    def test_final_topk_prefill_matches_torch(self) -> None:
        scores, positions, valid_counts, topk = self._final_inputs()
        got = final_topk_prefill(
            scores, positions, valid_counts, topk, force_production=True
        )
        reference = _torch_final_topk(
            scores, positions, topk, valid_counts
        )
        self.assert_same_candidates(got, reference)

if __name__ == "__main__":
    unittest.main()
