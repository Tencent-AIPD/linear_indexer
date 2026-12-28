import ast
import json
import tempfile
import unittest
import os
import sys
import types
from unittest.mock import patch
from pathlib import Path
from collections import UserDict

from build_dataset import tokenized
from common import ROOT, fingerprint, load_reference, summary, validate_model
from evaluate import iter_records, verify_hooks
from lb2_data import configurations, iter_documents, source_manifest, select_snapshot, REVISION


class Tests(unittest.TestCase):
    def test_tokenizer_output_normalization(self):
        class ArrayLike:
            def tolist(self): return [[11, 22, 33]]
        for output in ([11,22,33], UserDict(input_ids=[11,22,33], attention_mask=[1,1,1]),
                       UserDict(input_ids=ArrayLike()), [[11,22,33]]):
            with self.subTest(output=output):
                def render(prompt, **kwargs):
                    self.assertFalse(kwargs['add_special_tokens'])
                    self.assertEqual(prompt, '<｜begin▁of▁sentence｜><｜User｜>hello<｜Assistant｜></think>')
                    return output
                ids = tokenized(types.SimpleNamespace(encode=render), 'hello')
                self.assertEqual(ids, [11,22,33])
                self.assertEqual(len(ids), 3)
                self.assertEqual(fingerprint({'ids':ids}), fingerprint({'ids':[11,22,33]}))
                self.assertEqual(json.loads(json.dumps(ids)), [11,22,33])

    def test_tokenizer_rejects_invalid_ids(self):
        for output in ([], [[1],[2]], [1.5], [True], [-1], 'text'):
            tokenizer = types.SimpleNamespace(encode=lambda *args, **kw: output)
            with self.subTest(output=output), self.assertRaises(ValueError):
                tokenized(tokenizer, 'hello')

    def test_local_cache_priority_and_fallback(self):
        with tempfile.TemporaryDirectory() as d:
            roots = [Path(d)/'host', Path(d)/'shared']
            snapshots = [r/'datasets--recursal--longbench-v2/snapshots'/REVISION for r in roots]
            for root in snapshots:
                p = root/'data/example/train-00000.parquet'
                p.parent.mkdir(parents=True); p.touch()
            with patch.dict(os.environ, {}, clear=True), patch('lb2_data.hub_roots', return_value=roots):
                self.assertEqual(select_snapshot({'example':{}}), snapshots[0])
                (snapshots[0]/'data/example/train-00000.parquet').unlink()
                self.assertEqual(select_snapshot({'example':{}}), snapshots[1])
                with patch.dict(os.environ, {'LONGBENCH2_SNAPSHOT':str(snapshots[0])}):
                    with self.assertRaises(FileNotFoundError): select_snapshot({'example':{}})

    def test_lb2_all_configs(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            for i in range(20):
                (root/f'{i:02d}.yaml').touch()
            def read(p):
                return {'dataset_name':p.stem,'dataset_path':'recursal/longbench-v2','test_split':'train'}
            configs=configurations(root,read)
            self.assertEqual(len(configs),20)
            with patch.dict(os.environ,{'LONGBENCH2_SOURCE':'local','LONGBENCH2_SNAPSHOT':d}):
                with self.assertRaises(FileNotFoundError): source_manifest(configs)

    def test_lb2_explicit_config_and_completeness(self):
        calls=[]
        def load(dataset,name,split,revision):
            calls.append((dataset,name,split,revision))
            n=28 if name=='19' else 25
            return [{'_id':f'{name}-{i}','context':'x','question':'?',
                     'choices':['a','b','c','d'],'answer':0} for i in range(n)]
        fake=types.ModuleType('datasets'); fake.load_dataset=load
        configs={f'{i:02d}':{} for i in range(20)}
        source={'mode':'hf','revision':'pinned','expected_rows':503}
        with patch.dict(sys.modules,{'datasets':fake}):
            rows=list(iter_documents(configs,source))
            self.assertEqual(len(rows),503)
            self.assertEqual(len(calls),20)
            self.assertEqual([c[1] for c in calls],list(configs))
            with self.assertRaises(ValueError): list(iter_documents({'00':{}},source))

    def test_parse(self):
        for p in ROOT.glob('*.py'):
            ast.parse(p.read_text(),filename=str(p))

    def test_methods(self):
        specs=load_reference().METHOD_SPECS
        self.assertEqual(specs['hisa_b128_m64']['budget'],8192)
        self.assertEqual(specs['misa_h8']['heads'],8)
        self.assertEqual(specs['linear_direct_b2048']['budget'],2048)

    def test_hash_records(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'data.jsonl'
            record={'id':'a','prompt_token_ids':[1,2]}
            record['record_sha256']=fingerprint(record)
            p.write_text(json.dumps(record)+'\n')
            self.assertEqual(list(iter_records(p))[0]['id'],'a')
            record['prompt_token_ids']=[3]
            p.write_text(json.dumps(record)+'\n')
            with self.assertRaises(ValueError): list(iter_records(p))

    def test_macro_not_micro(self):
        rows=[dict(benchmark='ruler',task=t,length_label=65536,score=s,
                   text='answer',finish_reason='stop') for t,s in [('a',1),('a',1),('b',0)]]
        self.assertEqual(summary(rows)['ruler/macro/65536']['score'],.5)

    def test_hooks_fail_closed(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'worker_1.json'
            r={'method':'misa_h8','scope':'prefill_only_native_dsa_decode',
               'decode_method':'exact_dsa','misa_pooling':'official_global_block_mean',
               'layers':{f'layer{i}':dict(prefill=1,decode=1,custom_prefill=1,
                    native_prefill=0,native_decode=1,custom_decode=0) for i in range(61)}}
            p.write_text(json.dumps(r))
            self.assertEqual(verify_hooks(Path(d),'misa_h8',1)['decode_method'],'exact_dsa')
            with self.assertRaises(RuntimeError): verify_hooks(Path(d),'misa_h8',8)
            r['layers']['layer0']['decode']=0
            p.write_text(json.dumps(r))
            with self.assertRaises(RuntimeError): verify_hooks(Path(d),'misa_h8',1)

    def test_model_no_rope_override(self):
        with tempfile.TemporaryDirectory() as d:
            cfg={'num_hidden_layers':61,'index_n_heads':64,'index_head_dim':128,
                 'index_topk':2048,'kv_lora_rank':512,'max_position_embeddings':163840,
                 'quantization_config':{'quant_method':'fp8'}}
            p=Path(d)/'config.json'; p.write_text(json.dumps(cfg))
            validate_model(d)
            cfg['max_position_embeddings']=131072; p.write_text(json.dumps(cfg))
            with self.assertRaises(ValueError): validate_model(d)


if __name__=='__main__': unittest.main()
