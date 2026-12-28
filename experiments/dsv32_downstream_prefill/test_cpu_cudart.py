import os
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import cudart_compat as compat


def mapping(path, address='1000-2000'):
    return f'{address} r-xp 00000000 00:00 1 {path}\n'


class CudartTests(unittest.TestCase):
    def test_real_names(self):
        for name in ('libcudart.so', 'libcudart.so.13', 'libcudart.so.12.8',
                     'libcudart-abc123.so.11.0'):
            self.assertTrue(compat.is_runtime_path('/lib/'+name))
        for name in ('libcudart_stub.so', 'libcudart.so.13 (deleted)',
                     'libcudart_bad.so', 'libcuda.so', 'libcudart.so.backup'):
            self.assertFalse(compat.is_runtime_path('/lib/'+name))

    def test_maps_dedup_and_no_substring_confusion(self):
        text = (mapping('/tilelang/libcudart_stub.so')
                + mapping('/directory/libcudart/not_cuda.so')
                + mapping('/cuda/libcudart.so.13') * 2
                + mapping('/cuda/libcudart.so.12 (deleted)'))
        self.assertEqual(compat.mapped_runtimes(text), ['/cuda/libcudart.so.13'])

    def test_stub_first_and_no_cuda_call(self):
        def never_call():
            raise AssertionError('CUDA function must not be called during lookup')
        lib = NS(cudaDeviceReset=never_call, cudaMalloc=never_call)
        text = mapping('/tilelang/libcudart_stub.so') + mapping('/cuda/libcudart.so.13')
        with patch.object(compat.Path, 'read_text', return_value=text), \
             patch.object(compat.ctypes, 'CDLL', return_value=lib) as load, \
             patch.dict(os.environ, {}, clear=True):
            self.assertEqual(compat.select_runtime(('cudaDeviceReset','cudaMalloc')), '/cuda/libcudart.so.13')
            load.assert_called_once_with('/cuda/libcudart.so.13')

    def test_reject_missing_symbol(self):
        with patch.object(compat.Path, 'read_text', return_value=mapping('/cuda/libcudart.so.13')), \
             patch.object(compat.ctypes, 'CDLL', return_value=NS()), \
             patch.dict(os.environ, {}, clear=True):
            with self.assertRaisesRegex(RuntimeError, 'missing'):
                compat.select_runtime(('cudaDeviceReset',))

    def test_fallback_and_bad_override(self):
        with patch.object(compat.Path, 'read_text', return_value=mapping('/tilelang/libcudart_stub.so')), \
             patch.object(compat.ctypes, 'CDLL', return_value=NS(cudaDeviceReset=object())), \
             patch.dict(os.environ, {'VLLM_CUDART_SO_PATH':'/cuda/libcudart.so.13'}, clear=True):
            self.assertEqual(compat.select_runtime(('cudaDeviceReset',)), '/cuda/libcudart.so.13')
        with patch.object(compat.Path, 'read_text', return_value=''), \
             patch.dict(os.environ, {'VLLM_CUDART_SO_PATH':'/tilelang/libcudart_stub.so'}, clear=True):
            with self.assertRaisesRegex(RuntimeError, 'refusing'):
                compat.select_runtime(('cudaDeviceReset',))

    def test_loaded_runtime_precedes_fallback(self):
        with patch.object(compat.Path, 'read_text', return_value=mapping('/loaded/libcudart.so.13')), \
             patch.object(compat.ctypes, 'CDLL', return_value=NS(cudaDeviceReset=object())), \
             patch.dict(os.environ, {'VLLM_CUDART_SO_PATH':'/elsewhere/libcudart.so.12'}, clear=True):
            self.assertEqual(compat.select_runtime(('cudaDeviceReset',)), '/loaded/libcudart.so.13')

    def test_unloadable_library_fails_closed(self):
        with patch.object(compat.Path, 'read_text', return_value=mapping('/cuda/libcudart.so.13')), \
             patch.object(compat.ctypes, 'CDLL', side_effect=OSError('cannot load')), \
             patch.dict(os.environ, {}, clear=True):
            with self.assertRaisesRegex(RuntimeError, 'cannot load'):
                compat.select_runtime(('cudaDeviceReset',))

    def test_scoped_idempotent_patch(self):
        original = lambda name: 'original:'+name
        module = NS(find_loaded_library=original,
                    CudaRTLibrary=NS(exported_functions=[NS(name='cudaDeviceReset')]))
        compat.install(module)
        first = module.find_loaded_library
        compat.install(module)
        self.assertIs(module.find_loaded_library, first)
        self.assertEqual(first('libamdhip64'), 'original:libamdhip64')
        with patch.object(compat, 'select_runtime', return_value='/cuda/libcudart.so.13') as choose:
            self.assertEqual(first('libcudart'), '/cuda/libcudart.so.13')
            choose.assert_called_once_with(('cudaDeviceReset',))

    def test_import_hook_installs_after_module_execution(self):
        from sitecustomize import IndexerHook
        module = NS()
        def execute(mod):
            mod.find_loaded_library = lambda name: 'stub'
            mod.CudaRTLibrary = NS(exported_functions=[NS(name='cudaDeviceReset')])
        spec = NS(loader=NS(exec_module=execute))
        with patch('importlib.machinery.PathFinder.find_spec', return_value=spec):
            found = IndexerHook().find_spec('vllm.distributed.device_communicators.cuda_wrapper')
            found.loader.exec_module(module)
        self.assertTrue(module._dsv32_cudart_fix_installed)


if __name__ == '__main__':
    unittest.main()
