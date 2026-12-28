"""Official input protocol and isolated-launcher regression checks, no GPU."""
import json
import os
from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace
import unittest

from common import ROOT
from official_prompt import (REFERENCE, SPECIAL, encoding_provenance, render_prompt,
                             validate_official_checkpoint, validate_tokenizer)


class OfficialTests(unittest.TestCase):
    def test_non_thinking_single_user(self):
        for text in ('hello', '中文\nAnswer:', ''):
            self.assertEqual(render_prompt(text),
                             '<｜begin▁of▁sentence｜><｜User｜>'+text+'<｜Assistant｜></think>')

    def test_special_ids_and_bos(self):
        def encode(text, add_special_tokens):
            self.assertFalse(add_special_tokens)
            return [SPECIAL[text]] if text in SPECIAL else [0,128803,33310,128804,128799]
        result = validate_tokenizer(SimpleNamespace(encode=encode))
        self.assertEqual(result['token_ids'].count(0), 1)
        self.assertEqual(result['token_ids'][-1], 128799)
        with self.assertRaises(ValueError):
            validate_tokenizer(SimpleNamespace(encode=lambda *a, **kw: [99]))

    def test_metadata_and_exp_guard(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'DeepSeek-V3.2'
            path.mkdir()
            (path/'config.json').write_text((REFERENCE/'config.json').read_text())
            (path/'generation_config.json').write_text(json.dumps({'eos_token_id':1}))
            validate_official_checkpoint(path)
            (path/'generation_config.json').write_text(json.dumps({'eos_token_id':2}))
            with self.assertRaises(ValueError): validate_official_checkpoint(path)
            with self.assertRaises(ValueError): validate_official_checkpoint(Path(tmp)/'DeepSeek-V3.2-Exp')
            with self.assertRaises(ValueError): validate_official_checkpoint(Path(tmp)/'DeepSeek-V3.2-Speciale')

    def test_reference_hashes(self):
        p = encoding_provenance()
        self.assertEqual(p['thinking_mode'], 'chat')
        self.assertFalse(p['tokenizer_add_special_tokens'])
        self.assertIn('encoding_dsv32.py', p['reference_files'])
        self.assertIn('LICENSE', p['reference_files'])

    def run_launcher(self, root, mode):
        env = os.environ.copy()
        for key in ('DSV32_LOG_WRAPPED','MODEL','OUT','METHODS','GPU_MEMORY_UTILIZATION',
                    'VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS'):
            env.pop(key, None)
        env.update(LOG_DIR=root, DATA_PYTHON_BIN='/definitely/missing/data-python')
        return subprocess.run(['bash',str(ROOT/'run_eval.sh'),mode], env=env,
                              capture_output=True,text=True,timeout=20)

    def test_launcher_isolation_and_logs(self):
        with tempfile.TemporaryDirectory() as tmp:
            for _ in range(2):
                r = self.run_launcher(tmp,'help')
                self.assertEqual(r.returncode,0,r.stderr)
                self.assertIn(f'MODEL={ROOT.parents[1]}/models/DeepSeek-V3.2 OUT={ROOT.parents[1]}/runs/quality32',r.stdout)
                self.assertIn('GPU_MEMORY_UTILIZATION=0.95',r.stdout)
            logs = list(Path(tmp).glob('dsv32_prefill_*.log.*'))
            self.assertEqual(len(logs),2)
            self.assertTrue(all('command_exit=0 tee_exit=0' in p.read_text() for p in logs))

    def test_launcher_propagates_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            r = self.run_launcher(tmp,'prompt-check')
            self.assertEqual(r.returncode,2)
            log = next(Path(tmp).glob('*.log.*')).read_text()
            self.assertIn('Data Python unavailable:',log)
            self.assertIn('command_exit=2 tee_exit=0',log)


if __name__ == '__main__':
    unittest.main()
