# SPDX-License-Identifier: Apache-2.0
"""Auto-applied prefill-only Linear Indexer patch.

Python imports ``sitecustomize`` at interpreter startup whenever this
directory is on PYTHONPATH — including vLLM EngineCore/TP worker
subprocesses, so the patch propagates without modifying vLLM sources.

Active only when DSV4_TWOSTAGE=1; otherwise completely inert.

The patch is not applied at startup (importing vLLM here would create a
circular import). Instead, a post-import hook patches
``SparseAttnIndexer.forward_cuda`` after its module finishes loading normally.
"""

import importlib.abc
import importlib.machinery
import os
import sys

_TARGETS = {
    "vllm.model_executor.layers.sparse_attn_indexer": "apply_patch",
}


class _ApplyOnImport(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        callback_name = _TARGETS.get(fullname)
        if callback_name is None or fullname in sys.modules:
            return None
        spec = importlib.machinery.PathFinder.find_spec(fullname, path)
        if spec is None or spec.loader is None:
            return None
        loader = spec.loader
        if not hasattr(loader, "exec_module"):
            return None
        original_exec_module = loader.exec_module

        def exec_module(module):
            original_exec_module(module)
            try:
                import twostage_indexer

                getattr(twostage_indexer, callback_name)(module)
            except Exception as error:  # noqa: BLE001
                print(
                    f"[linear_indexer] {fullname} patch failed to apply: {error}",
                    file=sys.stderr,
                )
                raise

        loader.exec_module = exec_module
        return spec


if os.getenv("DSV4_TWOSTAGE", "0") == "1":
    sys.meta_path.insert(0, _ApplyOnImport())
