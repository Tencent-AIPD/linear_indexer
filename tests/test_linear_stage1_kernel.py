# SPDX-License-Identifier: Apache-2.0
"""CUDA correctness test for the prefill Linear Indexer Stage-1 kernel."""

from __future__ import annotations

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

from linear_stage1_kernel import linear_prefill_scores, status


_HAS_KERNEL = torch.cuda.is_available() and status().startswith("triton-ready")


@unittest.skipUnless(_HAS_KERNEL, "requires CUDA and Triton")
class LinearStage1KernelTest(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(2026)
        self.device = torch.device("cuda")
        self.fp8 = torch.float8_e4m3fn
        self.rows = 19
        self.heads = 64
        self.dim = 128
        q_f32 = torch.randn(
            self.rows, self.heads, self.dim, device=self.device
        )
        self.q = q_f32.clamp(-4.0, 4.0).to(self.fp8)
        self.weights = torch.randn(
            self.rows, self.heads, device=self.device, dtype=torch.float32
        ) * 0.02

    def _folded_q(self) -> torch.Tensor:
        return torch.einsum(
            "th,thd->td", self.weights, self.q.float()
        )

    def test_prefill_scores_and_topb(self) -> None:
        entries = 259
        k = torch.randn(entries, self.dim, device=self.device).clamp(
            -4.0, 4.0
        ).to(self.fp8)
        scales = torch.rand(entries, device=self.device) * 0.02 + 0.005
        ks = torch.arange(self.rows, device=self.device, dtype=torch.int32) * 3
        ke = torch.minimum(
            ks + 97 + torch.arange(
                self.rows, device=self.device, dtype=torch.int32
            ) * 7,
            torch.full((self.rows,), entries, device=self.device, dtype=torch.int32),
        )

        got = linear_prefill_scores(
            self.q, k, scales, self.weights, ks, ke
        )
        self.assertIsNotNone(got)
        q_eff = self._folded_q().to(torch.float16).float()
        ref = 0.5 * (q_eff @ k.float().to(torch.float16).float().T)
        ref *= scales.unsqueeze(0)
        ids = torch.arange(entries, device=self.device).unsqueeze(0)
        valid = (ids >= ks.unsqueeze(1)) & (ids < ke.unsqueeze(1))
        ref.masked_fill_(~valid, float("-inf"))

        finite = torch.isfinite(ref)
        torch.testing.assert_close(
            got[finite], ref[finite], rtol=2e-2, atol=2e-2
        )
        self.assertTrue(torch.isneginf(got[~finite]).all())
        budget = 32
        got_top = got.topk(budget, dim=1).indices
        ref_top = ref.topk(budget, dim=1).indices
        recall = (
            (got_top.unsqueeze(2) == ref_top.unsqueeze(1))
            .any(dim=2)
            .float()
            .mean()
        )
        self.assertGreaterEqual(float(recall), 0.99)



if __name__ == "__main__":
    unittest.main()
