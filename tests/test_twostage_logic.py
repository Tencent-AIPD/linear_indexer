# SPDX-License-Identifier: Apache-2.0
"""CPU-only tests for the public prefill runtime's routing and algebra."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RUNTIME_DIR = PROJECT_ROOT / "runtime"
if str(RUNTIME_DIR) not in sys.path:
    sys.path.insert(0, str(RUNTIME_DIR))

# Make importing the module independent of a caller's serving configuration.
os.environ.pop("DSV4_TWOSTAGE_BUDGET_JSON", None)
os.environ["DSV4_TWOSTAGE_DEFAULT_B"] = "2048"

try:
    import torch
except ModuleNotFoundError:
    torch = None
    sys.modules["torch"] = types.ModuleType("torch")

import twostage_indexer as runtime


class RuntimeConfigurationTest(unittest.TestCase):
    def test_budget_dependent_exact_dispatch(self) -> None:
        self.assertEqual(runtime._dispatch_threshold(512), 0)
        self.assertEqual(runtime._dispatch_threshold(1024), 2048)
        self.assertEqual(runtime._dispatch_threshold(2048), 4096)

    def test_only_paper_budgets_are_accepted(self) -> None:
        for budget in (512, 1024, 2048):
            self.assertEqual(runtime._validate_budget(budget), budget)
        for budget in (256, 4096, 8192):
            with self.assertRaises(ValueError):
                runtime._validate_budget(budget)

    def test_fixed_per_layer_budget_config(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "budget.json"
            path.write_text(
                json.dumps(
                    {"default": 512, "per_layer": {"2": 1024, "4": 2048}}
                )
            )
            budget = runtime._Budget(path=path, default_budget=512)
        self.assertEqual(budget.for_layer(2), 1024)
        self.assertEqual(budget.for_layer(4), 2048)
        self.assertEqual(budget.for_layer(6), 512)
        with self.assertRaisesRegex(ValueError, "parsed layer"):
            budget.for_layer(None)

    def test_default_budget_without_layer_map(self) -> None:
        budget = runtime._Budget(path="", default_budget=512)
        self.assertEqual(budget.for_layer(None), 512)
        self.assertEqual(budget.for_layer(42), 512)

    def test_exploratory_budget_formats_are_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "adaptive.json"
            path.write_text(json.dumps({"budget": {"2": [512, 1024]}}))
            with self.assertRaisesRegex(ValueError, "unsupported budget"):
                runtime._Budget(path=path)

    def test_partial_map_and_invalid_overrides(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "budget.json"
            path.write_text('{"per_layer":{"4":512}}')
            policy = runtime._Budget(path, default_budget=1024)
            self.assertEqual(policy.for_layer(4), 512)
            self.assertEqual(policy.for_layer(6), 1024)
            for layer, value in [("-2", 512), ("02", 512), ("4", 512.5), ("4", 4096)]:
                path.write_text(json.dumps({"per_layer": {layer: value}}))
                with self.assertRaises(ValueError):
                    runtime._Budget(path)

    def test_layer_id_parser(self) -> None:
        self.assertEqual(runtime._layer_id("model.layers.42.indexer"), 42)
        self.assertIsNone(runtime._layer_id("indexer"))

    def test_only_pure_prefill_is_eligible(self) -> None:
        metadata = lambda prefill, decode: types.SimpleNamespace(
            num_prefills=prefill, num_decodes=decode
        )
        self.assertTrue(runtime._is_pure_prefill(metadata(1, 0)))
        self.assertFalse(runtime._is_pure_prefill(metadata(0, 1)))
        self.assertFalse(runtime._is_pure_prefill(metadata(1, 1)))
        self.assertFalse(runtime._is_pure_prefill(None))
        self.assertFalse(runtime._is_pure_prefill(object()))

    def test_patch_keeps_unsupported_calls_on_exact_path(self) -> None:
        class SparseAttnIndexer:
            def forward_cuda(self, *args):
                return "exact"

        class Logger:
            def info(self, _message):
                pass

        sparse_module = types.SimpleNamespace(SparseAttnIndexer=SparseAttnIndexer)
        vllm_module = types.ModuleType("vllm")
        logger_module = types.ModuleType("vllm.logger")
        logger_module.init_logger = lambda _name: Logger()
        saved_vllm = sys.modules.get("vllm")
        saved_logger = sys.modules.get("vllm.logger")
        saved_enabled, saved_applied = runtime._ENABLED, runtime._APPLIED
        try:
            sys.modules["vllm"] = vllm_module
            sys.modules["vllm.logger"] = logger_module
            runtime._ENABLED = True
            runtime._APPLIED = False
            original = SparseAttnIndexer.forward_cuda
            runtime.apply_patch(sparse_module)
            self.assertIsNot(SparseAttnIndexer.forward_cuda, original)
            # Tuple q_quant denotes an unsupported FP4 call and must stay exact.
            self.assertEqual(
                SparseAttnIndexer().forward_cuda(None, (None, None), None, None),
                "exact",
            )
        finally:
            runtime._ENABLED, runtime._APPLIED = saved_enabled, saved_applied
            if saved_vllm is None:
                sys.modules.pop("vllm", None)
            else:
                sys.modules["vllm"] = saved_vllm
            if saved_logger is None:
                sys.modules.pop("vllm.logger", None)
            else:
                sys.modules["vllm.logger"] = saved_logger


@unittest.skipIf(torch is None, "requires PyTorch")
class RetrievalAlgebraTest(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(2027)

    def test_relu_difference_is_linear_score(self) -> None:
        rows, heads, dim, entries = 5, 64, 16, 37
        q = torch.randn(rows, heads, dim)
        weights = torch.randn(rows, heads)
        keys = torch.randn(entries, dim)
        dots = torch.einsum("thd,ed->the", q, keys)
        via_relu = 0.5 * (
            torch.einsum("the,th->te", dots.relu(), weights)
            - torch.einsum("the,th->te", (-dots).relu(), weights)
        )
        folded = 0.5 * torch.einsum("thd,th->td", q, weights) @ keys.T
        torch.testing.assert_close(via_relu, folded)

    def test_direct_rerank_cannot_change_selected_set(self) -> None:
        rows, entries, topk = 4, 97, 16
        linear_scores = torch.randn(rows, entries)
        candidates = linear_scores.topk(topk, dim=1, sorted=False).indices
        exact_candidate_scores = torch.randn(rows, topk)
        order = exact_candidate_scores.topk(topk, dim=1, sorted=False).indices
        reranked = candidates.gather(1, order)
        for row in range(rows):
            self.assertEqual(
                set(candidates[row].tolist()), set(reranked[row].tolist())
            )

    def test_refined_mode_selects_exact_topk_within_proposal(self) -> None:
        rows, entries, budget, topk = 3, 83, 32, 8
        proposal_scores = torch.randn(rows, entries)
        exact_scores = torch.randn(rows, entries)
        candidates = proposal_scores.topk(
            budget, dim=1, sorted=False
        ).indices
        restricted = exact_scores.gather(1, candidates)
        slots = restricted.topk(topk, dim=1, sorted=False).indices
        selected = candidates.gather(1, slots)
        for row in range(rows):
            candidate_set = set(candidates[row].tolist())
            expected = {
                index
                for index in sorted(
                    candidate_set,
                    key=lambda item: float(exact_scores[row, item]),
                    reverse=True,
                )[:topk]
            }
            self.assertEqual(set(selected[row].tolist()), expected)


if __name__ == "__main__":
    unittest.main()
