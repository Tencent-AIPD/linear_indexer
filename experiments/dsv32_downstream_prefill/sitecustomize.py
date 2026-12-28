"""Install only in this launcher's processes, including spawned TP workers."""
import importlib.abc
import importlib.machinery
import os
import sys


class IndexerHook(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname not in ('vllm.model_executor.layers.sparse_attn_indexer',
                            'vllm.distributed.device_communicators.cuda_wrapper'):
            return None
        spec = importlib.machinery.PathFinder.find_spec(fullname, path)
        if spec is None or spec.loader is None:
            raise ImportError(f'Cannot locate {fullname}')
        original = spec.loader.exec_module

        def execute(module):
            original(module)
            if fullname.endswith('.cuda_wrapper'):
                from cudart_compat import install
            else:
                from online_indexer import install
            install(module)  # Intentionally fail closed; never swallow patch errors.

        spec.loader.exec_module = execute
        return spec


if os.getenv('DSV32_EVAL_ENABLE') == '1':
    sys.meta_path.insert(0, IndexerHook())
