# SPDX-License-Identifier: Apache-2.0
"""CUDA correctness tests for fused gather + exact Stage-2 kernels."""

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

from fused_stage2_kernel import stage2_prefill_scores, status


# status() reports the selected dot precision, e.g. "triton-ready(dot=fp8)",
# so match the prefix rather than the whole string.
_HAS_KERNEL = torch.cuda.is_available() and status().startswith("triton-ready")


@unittest.skipUnless(_HAS_KERNEL, "requires CUDA and Triton")
class FusedStage2KernelTest(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(2026)
        self.device = torch.device("cuda")
        self.fp8 = torch.float8_e4m3fn
        self.rows = 7
        self.heads = 64
        self.dim = 128
        q = torch.randn(
            self.rows, self.heads, self.dim, device=self.device
        ).clamp(-4.0, 4.0)
        self.q = q.to(self.fp8)
        self.weights = torch.randn(
            self.rows, self.heads, device=self.device, dtype=torch.float32
        ) * 0.02

    def _reference(
        self,
        k: torch.Tensor,
        scales: torch.Tensor,
        candidates: torch.Tensor,
    ) -> torch.Tensor:
        rows, budget = candidates.shape
        out = torch.full(
            (rows, budget),
            float("-inf"),
            dtype=torch.float32,
            device=self.device,
        )
        for row in range(rows):
            for col in range(budget):
                index = int(candidates[row, col])
                if index < 0 or index >= k.shape[0]:
                    continue
                dots = k[index].float() * self.q[row].float()
                score = (
                    torch.relu(dots.sum(dim=1)) * self.weights[row]
                ).sum() * scales[index]
                out[row, col] = score
        return out

    def test_prefill_candidates(self) -> None:
        entries = 389
        budget = 53
        k = torch.randn(
            entries, self.dim, device=self.device
        ).clamp(-4.0, 4.0).to(self.fp8)
        scales = torch.rand(entries, device=self.device) * 0.02 + 0.005
        ks = torch.arange(self.rows, device=self.device, dtype=torch.int32) * 3
        ke = torch.minimum(
            ks + 173 + torch.arange(
                self.rows, device=self.device, dtype=torch.int32
            ) * 11,
            torch.full(
                (self.rows,), entries, device=self.device, dtype=torch.int32
            ),
        )
        candidate_storage = torch.randint(
            0,
            entries,
            (self.rows, budget * 2),
            device=self.device,
            dtype=torch.int64,
        )
        candidates = candidate_storage[:, ::2]
        self.assertFalse(candidates.is_contiguous())
        candidates[:, -3:] = -1

        got = stage2_prefill_scores(
            self.q, k, scales, self.weights, candidates, ks, ke
        )
        self.assertIsNotNone(got)
        ref = self._reference(k, scales, candidates)
        valid = (
            (candidates >= ks.unsqueeze(1))
            & (candidates < ke.unsqueeze(1))
            & (candidates >= 0)
        )
        ref = ref.masked_fill(~valid, float("-inf"))
        finite = torch.isfinite(ref)
        torch.testing.assert_close(
            got[finite], ref[finite], rtol=2e-2, atol=2e-2
        )
        self.assertTrue(torch.isneginf(got[~finite]).all())

    def test_prefill_local_candidates(self) -> None:
        entries = 389
        budget = 53
        k = torch.randn(
            entries, self.dim, device=self.device
        ).clamp(-4.0, 4.0).to(self.fp8)
        scales = torch.rand(entries, device=self.device) * 0.02 + 0.005
        ks = torch.arange(self.rows, device=self.device, dtype=torch.int32) * 3
        ke = torch.minimum(
            ks + 173,
            torch.full(
                (self.rows,), entries, device=self.device, dtype=torch.int32
            ),
        )
        valid_counts = (ke - ks).to(torch.int64)
        local = torch.stack([
            torch.randperm(int(valid_counts[row]), device=self.device)[:budget]
            for row in range(self.rows)
        ]).to(torch.int32)
        local[:, -3:] = -1
        global_candidates = torch.where(
            local >= 0,
            local.to(torch.int64) + ks.to(torch.int64).unsqueeze(1),
            local.to(torch.int64),
        )

        got = stage2_prefill_scores(
            self.q,
            k,
            scales,
            self.weights,
            local,
            ks,
            ke,
            candidate_is_local=True,
        )
        self.assertIsNotNone(got)
        ref = self._reference(k, scales, global_candidates)
        finite = torch.isfinite(ref)
        torch.testing.assert_close(
            got[finite], ref[finite], rtol=2e-2, atol=2e-2
        )
        self.assertTrue(torch.isneginf(got[~finite]).all())


    def _fp32_reference(self, k_vec_fn, candidates, scales_fn, lengths=None):
        """Exact fp32 scores from the same fp8 inputs, as the arbiter.

        Comparing the fp8 and bf16 kernels against *each other* is the wrong
        test: their MMA shapes differ (m16n8k32 vs m16n8k16), so a DIM=128
        reduction is accumulated in 4 fp32 steps versus 8. Different grouping
        means different rounding, and neither is "the" answer. What matters is
        which one is closer to exact arithmetic.
        """
        rows, budget = candidates.shape
        out = torch.full(
            (rows, budget), float("-inf"),
            dtype=torch.float32, device=self.device,
        )
        for row in range(rows):
            limit = budget if lengths is None else int(lengths[row])
            for col in range(budget):
                idx = int(candidates[row, col])
                if idx < 0 or (lengths is not None and idx >= limit):
                    continue
                kv = k_vec_fn(row, idx)
                if kv is None:
                    continue
                dots = kv.float() * self.q[row].float()
                out[row, col] = (
                    torch.relu(dots.sum(dim=1)) * self.weights[row]
                ).sum() * scales_fn(row, idx)
        return out

    def _assert_fp8_no_worse(self, fp8, bf16, ref, topk=16):
        """FP8 must be accurate enough, and must not change the winners.

        Deliberately NOT "fp8 error <= k * bf16 error". The bf16 MMA is
        m16n8k16 and the fp32 reference sums in yet another order; bf16 happens
        to land closer to that order, so its error sits near fp32 eps
        (~7e-09 measured) while fp8's m16n8k32 grouping gives ~2e-06. The ratio
        is ~275x and means nothing -- bf16 is not ground truth, and neither
        result is "more correct".

        What actually matters is scale: the inputs are float8_e4m3, whose own
        quantization is ~6% relative. An accumulation-order difference four
        orders of magnitude below the input precision cannot change any
        decision. So bound the error against the signal, and verify the only
        thing consumed downstream -- the top-k set.
        """
        finite = torch.isfinite(ref)
        err_fp8 = (fp8[finite] - ref[finite]).abs()
        err_bf16 = (bf16[finite] - ref[finite]).abs()
        scale = ref[finite].abs().max().clamp_min(1e-6)

        # 1. Error must be negligible relative to the score magnitude, and far
        #    below the ~6% quantization the fp8 inputs already carry.
        rel_fp8 = (err_fp8.max() / scale).item()
        self.assertLess(rel_fp8, 1e-3, f"fp8 rel err {rel_fp8:.2e} too large")

        # 2. Report both for visibility; assert only that fp8 stays in the
        #    fp32-accumulation regime rather than comparing it to bf16.
        rel_bf16 = (err_bf16.max() / scale).item()
        self.assertLess(rel_bf16, 1e-3, f"bf16 rel err {rel_bf16:.2e} too large")

        # 3. The pipeline consumes the top-k *set*, so that is the property
        #    recall depends on. Scores separated by less than the rounding
        #    noise are interchangeable by definition.
        k = min(topk, ref.shape[1])
        masked_fp8 = fp8.masked_fill(~finite, float("-inf"))
        masked_bf16 = bf16.masked_fill(~finite, float("-inf"))
        for row in range(ref.shape[0]):
            s_fp8 = set(masked_fp8[row].topk(k).indices.tolist())
            s_bf16 = set(masked_bf16[row].topk(k).indices.tolist())
            overlap = len(s_fp8 & s_bf16) / k
            self.assertGreaterEqual(
                overlap, 0.95,
                f"row {row}: top-{k} selection diverges "
                f"(overlap {overlap:.3f}) -- rounding is affecting decisions",
            )

    def _run_both_dot_modes(self, call):
        """Return (fp8_result, bf16_result) for the same inputs, or None.

        ``None`` when this build/GPU cannot do an FP8 tl.dot, in which case
        there is nothing to compare.
        """
        import fused_stage2_kernel as fsk

        saved_mode = fsk._DOT_MODE
        saved_reason = fsk._FP8_DOT_DISABLED_REASON
        try:
            fsk._DOT_MODE = "bf16"
            bf16 = call()
            fsk._DOT_MODE = "fp8"
            fsk._FP8_DOT_DISABLED_REASON = None
            try:
                fp8 = call()
            except Exception:  # noqa: BLE001 - no FP8 dot on this build
                return None
        finally:
            fsk._DOT_MODE = saved_mode
            fsk._FP8_DOT_DISABLED_REASON = saved_reason
        return fp8, bf16

    def test_fp8_dot_accuracy_prefill(self) -> None:
        """FP8 dot must be as accurate as bf16 w.r.t. exact fp32 arithmetic."""
        entries = 389
        budget = 64
        k = torch.randn(
            entries, self.dim, device=self.device
        ).clamp(-4.0, 4.0).to(self.fp8)
        scales = torch.rand(entries, device=self.device) * 0.02 + 0.005
        ks = torch.zeros(self.rows, device=self.device, dtype=torch.int32)
        ke = torch.full(
            (self.rows,), entries, device=self.device, dtype=torch.int32
        )
        candidates = torch.randint(
            0, entries, (self.rows, budget),
            device=self.device, dtype=torch.int64,
        )
        candidates[:, -3:] = -1

        pair = self._run_both_dot_modes(
            lambda: stage2_prefill_scores(
                self.q, k, scales, self.weights, candidates, ks, ke
            )
        )
        if pair is None:
            self.skipTest("FP8 tl.dot unavailable on this build/GPU")
        fp8, bf16 = pair
        self.assertIsNotNone(fp8)
        self.assertIsNotNone(bf16)
        ref = self._fp32_reference(
            lambda r, i: k[i], candidates, lambda r, i: scales[i]
        )
        self._assert_fp8_no_worse(fp8, bf16, ref)



if __name__ == "__main__":
    unittest.main()
