"""Scoped workaround for vLLM mistaking TileLang's cudart stub for CUDA RT.

Only cuda_wrapper's library resolver is replaced. No CUDA functions are called
by detection, and no kernel, allocator cleanup, or upstream file is changed.
"""
import ctypes
import json
import os
from pathlib import Path
import re


_CUDART_NAME = re.compile(r'libcudart(?:-[A-Za-z0-9_-]+)?\.so(?:\.\d+)*\Z')


def is_runtime_path(path):
    return bool(_CUDART_NAME.fullmatch(Path(path).name))


def mapped_runtimes(maps_text):
    """Preserve mapping order, reject stubs, similarly named dirs and deleted DSOs."""
    result = []
    for line in maps_text.splitlines():
        parts = line.split(None, 5)
        if len(parts) != 6:
            continue
        path = parts[5]
        if path.startswith('/') and is_runtime_path(path) and path not in result:
            result.append(path)
    return result


def select_runtime(required_symbols):
    paths = mapped_runtimes(Path('/proc/self/maps').read_text())
    override = os.environ.get('VLLM_CUDART_SO_PATH')
    # Match vLLM's existing loaded-library-first semantics, but never accept a stub.
    if override and override not in paths:
        paths.append(override)
    failures = []
    for path in paths:
        if not is_runtime_path(path):
            failures.append(f'{path}: not a CUDA runtime filename')
            continue
        try:
            lib = ctypes.CDLL(path)
            missing = [name for name in required_symbols if not hasattr(lib, name)]
            if missing:
                failures.append(f'{path}: missing {missing}')
                continue
        except OSError as error:
            failures.append(f'{path}: {error}')
            continue
        return path
    raise RuntimeError('No usable CUDA runtime found; refusing TileLang/stub libraries. '
                       'Set VLLM_CUDART_SO_PATH to a real compatible libcudart.so if necessary. '
                       + '; '.join(failures))


def install(module):
    if getattr(module, '_dsv32_cudart_fix_installed', False):
        return
    original = module.find_loaded_library
    required = tuple(item.name for item in module.CudaRTLibrary.exported_functions)
    if 'cudaDeviceReset' not in required:
        raise RuntimeError('Unexpected vLLM CudaRTLibrary API; review compatibility patch')
    logged = set()

    def find_loaded_library(name):
        if name != 'libcudart':
            return original(name)
        path = select_runtime(required)
        if path not in logged:
            print(f'[dsv32-cudart] pid={os.getpid()} selected real runtime: {path}', flush=True)
            logged.add(path)
        return path

    module.find_loaded_library = find_loaded_library
    module._dsv32_cudart_fix_installed = True


def main():
    # Reproduce the relevant import order without loading weights or resetting CUDA.
    import torch
    import tilelang
    from vllm.distributed.device_communicators import cuda_wrapper
    install(cuda_wrapper)
    library = cuda_wrapper.CudaRTLibrary()
    print(json.dumps({'status': 'passed', 'torch': torch.__version__,
                      'tilelang': getattr(tilelang, '__version__', 'unknown'),
                      'runtime': library.lib._name,
                      'symbols_checked': sorted(library.funcs),
                      'cuda_functions_invoked': False}, indent=2))


if __name__ == '__main__':
    main()
