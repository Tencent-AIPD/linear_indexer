"""Prefill-only dispatch and fail-closed coverage tests; no model/GPU needed."""
import importlib.util
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

from evaluate import verify_hooks
import online_indexer as online


class PrefillContracts(unittest.TestCase):
    def test_hook_rejects_custom_decode_and_wrong_prefill(self):
        for method in online.METHODS:
            with self.subTest(method=method), tempfile.TemporaryDirectory() as temp:
                native = method == 'exact_dsa'
                r={'method':method,'scope':online.SCOPE,'decode_method':'exact_dsa',
                   'misa_pooling':'official_global_block_mean',
                   'layers':{f'L{i}':dict(prefill=1,decode=1,native_prefill=int(native),
                        custom_prefill=int(not native),native_decode=1,custom_decode=0) for i in range(61)}}
                p=Path(temp)/'worker_1.json'
                p.write_text(json.dumps(r))
                self.assertEqual(verify_hooks(Path(temp),method,1)['decode_method'],'exact_dsa')
                for field,value in [('custom_decode',1),('native_decode',0),
                                    ('native_prefill',int(not native))]:
                    old=r['layers']['L0'][field];r['layers']['L0'][field]=value
                    p.write_text(json.dumps(r))
                    with self.assertRaises(RuntimeError):verify_hooks(Path(temp),method,1)
                    r['layers']['L0'][field]=old
                r['scope']='prefill_and_decode';p.write_text(json.dumps(r))
                with self.assertRaises(RuntimeError):verify_hooks(Path(temp),method,1)

    @unittest.skipUnless(importlib.util.find_spec('torch'),'requires CPU torch')
    def test_native_decode_never_calls_custom_selector_or_cache_ops(self):
        import torch
        for method in online.METHODS:
            with self.subTest(method=method), tempfile.TemporaryDirectory() as temp:
                state={'native':0,'insert':0,'gather':0,'selected':[],'initialized':0}
                sentinel=object()
                def native(*args):
                    state['native']+=1
                    return sentinel
                class Dummy:
                    forward_cuda=staticmethod(native)
                class Selection:
                    def __init__(self,*args):state['initialized']+=1
                    def select(self,q,k,sf,w,ks,ke):
                        state['selected'].append((len(q),len(k),ks.tolist(),ke.tolist()))
                        ids=torch.arange(2048,dtype=torch.int32)[None,:]
                        return torch.where(ids<ke[:,None],ids,-1)
                def insert(*args):state['insert']+=1
                def gather(cache,keys,sf,bt,cu):
                    state['gather']+=1
                    self.assertEqual(cu.tolist(),[0,len(keys)])
                    keys.zero_();sf.view(torch.float32).fill_(1)
                context=NS(attn_metadata={})
                module=NS(SparseAttnIndexer=Dummy,get_forward_context=lambda:context,
                          ops=NS(indexer_k_quant_and_cache=insert,cp_gather_indexer_k_quant_cache=gather))
                with patch.dict(os.environ,{'DSV32_EVAL_METHOD':method,'DSV32_EVAL_STATS':temp}), \
                     patch.object(online,'Selector',Selection), \
                     patch.object(online,'Table10MisaSelector',Selection), \
                     patch.object(online,'Table10HisaSelector',Selection):
                    online.install(module)
                    obj=Dummy();obj.k_cache=NS(prefix='L0',kv_cache=torch.zeros(1))
                    obj.use_fp4_cache=False;obj.dcp_world_size=1;obj.topk_tokens=2048
                    obj.skip_k_cache_insert=False;obj.quant_block_size=128;obj.scale_fmt='float32'
                    obj.topk_indices_buffer=torch.empty(4,2048,dtype=torch.int32)
                    context.attn_metadata={'L0':NS(num_prefills=0,num_decodes=1)}
                    def call(rows):
                        return obj.forward_cuda(torch.zeros(rows,1),torch.zeros(rows,64,128),
                                                torch.zeros(rows,128),torch.zeros(rows,64))
                    # Decode before selector initialization must still be purely native.
                    self.assertIs(call(1),sentinel)
                    self.assertEqual(state,dict(native=1,insert=0,gather=0,selected=[],initialized=0))
                    chunks=[]
                    for lo,hi in [(0,2),(2,4)]:
                        chunks.append(NS(local_total_seq_lens=7,num_reqs=1,
                              token_start=lo,token_end=hi,block_table=torch.zeros(1,1,dtype=torch.int32),
                              local_cu_seq_lens=torch.tensor([0,7],dtype=torch.int32),
                              cu_seqlen_ks=torch.zeros(2,dtype=torch.int32),
                              cu_seqlen_ke=torch.tensor([lo+4,lo+5],dtype=torch.int32)))
                    context.attn_metadata={'L0':NS(num_prefills=1,num_decodes=0,num_prefill_tokens=4,
                                                  slot_mapping=torch.arange(4),prefill=NS(chunks=chunks))}
                    call(4)
                    if method == 'exact_dsa':
                        self.assertEqual(state['selected'],[])
                        self.assertEqual(state['insert'],0)
                    else:
                        expected=[(4,7,[0,0,0,0],[4,5,6,7])] if method != 'linear_direct_b2048' else \
                                 [(2,7,[0,0],[4,5]),(2,7,[0,0],[6,7])]
                        self.assertEqual(state['selected'],expected)
                        self.assertEqual(state['insert'],1)
                        self.assertEqual(state['gather'],len(expected))
                    before=dict(state)
                    context.attn_metadata={'L0':NS(num_prefills=0,num_decodes=1)}
                    self.assertIs(call(1),sentinel)
                    self.assertEqual(state,{**before,'native':before['native']+1})
                    report=json.loads(next(Path(temp).glob('worker_*.json')).read_text())
                    self.assertEqual(report['scope'],online.SCOPE)
                    self.assertGreater(report['layers']['L0']['native_decode'],0)
                    self.assertEqual(report['layers']['L0']['custom_decode'],0)


if __name__=='__main__':unittest.main()
