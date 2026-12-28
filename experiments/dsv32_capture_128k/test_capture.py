import json
import shutil
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import collect_128k
from build_dataset import builder
from common import LENGTH, atomic_json, load_records, manifest_dataset, model_config, sha256


def record():
    return {'prompt_id': 'prompt_books_plen131072', 'length': LENGTH,
            'prompt_token_ids': [1]*LENGTH, 'query_positions': [2047, LENGTH-1]}


class ProtocolTests(unittest.TestCase):
    def test_dataset_validation(self):
        with tempfile.TemporaryDirectory() as t:
            p = Path(t)/'data.jsonl'
            r = record()
            p.write_text(json.dumps(r)+'\n')
            self.assertEqual(load_records(p)[0]['length'], LENGTH)
            r['prompt_token_ids'].pop()
            p.write_text(json.dumps(r)+'\n')
            with self.assertRaises(ValueError): load_records(p)

    def test_original_sampler(self):
        q = builder._query_positions(LENGTH, 128, 20260810)
        self.assertEqual(len(q), 128)
        self.assertEqual(q, sorted(set(q)))
        self.assertEqual(q, builder._query_positions(LENGTH, 128, 20260810))
        self.assertGreater(q[-1], 120000)
        self.assertGreaterEqual(q[0], 2047)

    def test_control_disabled(self):
        with tempfile.TemporaryDirectory() as t:
            p = Path(t)/'control.json'
            collect_128k.control(p, record(), Path(t))
            self.assertTrue(json.loads(p.read_text())['enabled'])
            collect_128k.control(p)
            self.assertFalse(json.loads(p.read_text())['enabled'])

    def test_failed_initialization_recorded(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t).resolve()
            dataset = root/'data.jsonl'
            dataset.write_text(json.dumps(record())+'\n')
            atomic_json(dataset.with_suffix('.manifest.json'), {
                'dataset_sha256': sha256(dataset), 'config_sha256': 'testhash', 'model': str(root)})
            a = types.SimpleNamespace(dataset=dataset, output_dir=root/'captures',
                                      max_prompts=1, model=str(root), tp=8,
                                      gpu_memory_utilization=.94, chunk=2048)
            def fail(**kw): raise RuntimeError('simulated OOM')
            fake = types.SimpleNamespace(LLM=fail, SamplingParams=lambda **kw: kw)
            with patch.dict('sys.modules', {'vllm': fake}), patch.dict('os.environ', {'VLLM_SPARSE_INDEXER_MAX_LOGITS_MB': '256'}):
                with self.assertRaisesRegex(RuntimeError, 'simulated OOM'):
                    collect_128k.collect(a, {'model_config_sha256': 'testhash'})
            self.assertEqual(json.loads((a.output_dir/'manifest.json').read_text())['status'], 'failed')
            self.assertFalse(json.loads((a.output_dir/'capture_control.json').read_text())['enabled'])
            with self.assertRaises(FileExistsError):
                collect_128k.collect(a, {'model_config_sha256': 'testhash'})

    def test_wrong_model_rejected(self):
        with tempfile.TemporaryDirectory() as t:
            (Path(t)/'config.json').write_text('{}')
            with self.assertRaises(ValueError): model_config(t)

    def test_success_with_progress_disabled(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t).resolve()
            dataset = root/'data.jsonl'
            dataset.write_text(json.dumps(record())+'\n')
            atomic_json(dataset.with_suffix('.manifest.json'), {
                'dataset_sha256': sha256(dataset), 'config_sha256': 'testhash', 'model': str(root)})
            a = types.SimpleNamespace(dataset=dataset, output_dir=root/'captures',
                                      max_prompts=1, model=str(root), tp=8,
                                      gpu_memory_utilization=.94, chunk=2048, progress_interval=0)
            generated = []
            fake_llm = types.SimpleNamespace(generate=lambda *args, **kw: generated.append((args,kw)))
            fake = types.SimpleNamespace(LLM=lambda **kw: fake_llm, SamplingParams=lambda **kw: kw)
            def verify(root, r, callback):
                callback(61,61)
                return {'prompt_id': r['prompt_id'], 'layers': 61}
            with patch.dict('sys.modules', {'vllm': fake}), patch.dict('os.environ', {'VLLM_SPARSE_INDEXER_MAX_LOGITS_MB': '256'}), patch('verify_capture.verify_prompt', side_effect=verify):
                collect_128k.collect(a, {'model_config_sha256': 'testhash'})
            self.assertEqual(len(generated), 1)
            self.assertEqual(json.loads((a.output_dir/'manifest.json').read_text())['status'], 'complete')
            self.assertFalse(json.loads((a.output_dir/'capture_control.json').read_text())['enabled'])


class LocalIOTests(unittest.TestCase):
    @staticmethod
    def copy_helper(command, check):
        shutil.copytree(command[3], command[5], dirs_exist_ok=True)

    def test_incomplete_helper_copy_rejected(self):
        from local_io import checked_copy
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            source = root/'source'
            source.mkdir()
            (source/'tensor.pt').write_bytes(b'test')
            with patch('local_io.subprocess.run'):
                with self.assertRaisesRegex(RuntimeError, 'Incomplete copy'):
                    checked_copy(source, root/'target', Path('helper.py'))

    def test_prepare_reuse_and_corruption(self):
        from local_io import prepare
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            source = root/'shared'
            (source/'math_hendrycks/algebra').mkdir(parents=True)
            (source/'longbench_data.zip').write_bytes(b'archive')
            (source/'math_hendrycks/algebra/data.parquet').write_bytes(b'parquet')
            out = root/'local'
            with patch('local_io.subprocess.run', side_effect=self.copy_helper) as helper:
                prepare(out, source, Path('helper.py'))
                prepare(out, source, Path('helper.py'))
                self.assertEqual(helper.call_count, 1)
                (out/'sources/longbench_data.zip').write_bytes(b'corrupt')
                with self.assertRaisesRegex(ValueError, 'incomplete'):
                    prepare(out, source, Path('helper.py'))

    def test_export_provenance_and_guards(self):
        from local_io import export_run
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            run = root/'run'
            (run/'captures').mkdir(parents=True)
            dataset = root/'dataset.jsonl'
            dataset.write_text(json.dumps(record())+'\n')
            atomic_json(dataset.with_suffix('.manifest.json'), {'dataset_sha256': sha256(dataset)})
            manifest = {'status': 'capturing', 'dataset': str(dataset), 'dataset_sha256': sha256(dataset)}
            atomic_json(run/'captures/manifest.json', manifest)
            atomic_json(run/'captures/verification.json', {'status': 'verified'})
            target = root/'exported'
            with self.assertRaisesRegex(ValueError, 'completed'):
                export_run(run, target, Path('helper.py'))
            manifest['status'] = 'complete'
            atomic_json(run/'captures/manifest.json', manifest)
            with patch('local_io.subprocess.run', side_effect=self.copy_helper):
                export_run(run, target, Path('helper.py'))
            self.assertTrue((run/'captures/manifest.json').exists())
            self.assertEqual(manifest_dataset(manifest, target/'captures'), target/'data/dataset.jsonl')
            with self.assertRaises(FileExistsError):
                export_run(run, target, Path('helper.py'))
            with self.assertRaises(ValueError):
                export_run(run, run/'nested', Path('helper.py'))


class TensorTests(unittest.TestCase):
    def test_progress_partial_then_complete(self):
        try:
            import torch
        except ImportError:
            self.skipTest('CPU torch is needed for progress tests')
        from progress import Snapshot
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            r = record()
            d = root/r['prompt_id']
            d.mkdir()
            s = Snapshot(root, r)
            self.assertEqual(s.read()['rows'], 0)
            p = d/'layer_000.csa.rank000.pt'
            torch.save({'sampled_query_positions': torch.tensor([2047])}, p)
            self.assertEqual(s.read()['rows'], 1)
            self.assertEqual(s.read()['layers'], 0)
            tmp = d/'sample.tmp'
            torch.save({'sampled_query_positions': torch.tensor(r['query_positions'])}, tmp)
            tmp.replace(p)
            self.assertEqual(s.read()['layers'], 1)
            self.assertEqual(s.read()['rows'], 2)

    def test_complete_and_corrupt_capture(self):
        try:
            import torch
        except ImportError:
            self.skipTest('CPU torch is needed for tensor schema test')
        from verify_capture import verify_prompt
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            r = record()
            r['query_positions'] = [2047]
            d = root/r['prompt_id']
            d.mkdir()
            payload = {'prompt_id': r['prompt_id'], 'compress_ratio': 1,
                       'sampled_query_positions': torch.tensor([2047]),
                       'valid_entry_count': torch.tensor([2048]),
                       'q_index_post_rope': torch.zeros(1,64,128),
                       'k_index_post_rope_dequant': torch.zeros(2048,128),
                       'index_head_weights': torch.zeros(1,64),
                       'production_topk_indices': torch.arange(2048).reshape(1,-1),
                       'production_scores': torch.zeros(1,2048)}
            for i in range(61): torch.save(payload, d/f'layer_{i:03d}.csa.rank000.pt')
            self.assertEqual(verify_prompt(root, r)['layers'], 61)
            payload['production_topk_indices'][0,0] = 2048
            torch.save(payload, d/'layer_060.csa.rank000.pt')
            with self.assertRaisesRegex(ValueError, 'noncausal'):
                verify_prompt(root, r)


if __name__ == '__main__': unittest.main()
