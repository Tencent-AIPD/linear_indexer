"""Opt-in worker import hook; never edits the installed vLLM package."""
import os
if os.environ.get('QSA_CAPTURE_ENABLE') == '1':
    import importlib.abc
    import importlib.machinery
    import sys

    class QSAHook(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path=None, target=None):
            if fullname != 'vllm.models.qwen4_exp.nvidia.indexer_qsa':
                return None
            spec = importlib.machinery.PathFinder.find_spec(fullname, path)
            if spec is None or spec.loader is None:
                raise RuntimeError('Pinned QSA implementation is missing')
            original = spec.loader

            class Loader(importlib.abc.Loader):
                def create_module(self, spec):
                    return original.create_module(spec) if hasattr(original, 'create_module') else None

                def exec_module(self, module):
                    original.exec_module(module)
                    from capture_hook import install
                    install(module)

            spec.loader = Loader()
            return spec

    sys.meta_path.insert(0, QSAHook())
