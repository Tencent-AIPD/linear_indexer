import copy
import importlib.util
import inspect
import json
import os
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import torch
from analyze import analyze_chunk, summarize
from capture_hook import gather_keys
from common import check_chunk, verify_prompt


def fixture(positions=(2047,4095,4096), prompt='test', layer=3):
    g=torch.Generator().manual_seed(123)
    p=torch.tensor(positions)
    visible=(p+1)//4
    q=torch.randn(len(p),4,128,generator=g).bfloat16()
    k=torch.randn(int(visible.max()),128,generator=g).bfloat16()
    logits=torch.einsum('rhd,nd->rhn',q.float(),k.float()).relu().sum(1)
    blocks=torch.full((len(p),512),-1,dtype=torch.int32)
    packed=torch.full((len(p),2052),-1,dtype=torch.int32)
    for i,v in enumerate(visible.tolist()):
        logits[i,v:]=float('-inf')
        ids=logits[i,:v].topk(min(512,v),sorted=False).indices
        blocks[i,:len(ids)]=ids.int()
        tokens=torch.cat([(ids[:,None]*4+torch.arange(4)).flatten(),torch.arange(v*4,int(p[i])+1)])
        packed[i,:len(tokens)]=tokens.int()
        packed[i,-1]=len(tokens)
    return dict(q=q,keys=k,positions=p,visible_blocks=visible,native_scores=logits,
                native_blocks=blocks,native_tokens=packed,token_topk=2048,compress_ratio=4,
                prompt_id=prompt,layer=layer,run_id='unit')


class QSACaptureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_native_reconstruction_and_full_budget_refinement(self):
        c=fixture()
        rows,diag=analyze_chunk(c,[512,1024,2048],'cpu')
        self.assertTrue(all(d['exact_reconstruction_recall']==1 for d in diag))
        self.assertTrue(all(d['native_topk_tie_valid'] for d in diag))
        self.assertTrue(all(r['final_recall']==1 for r in rows if r['B_blocks']>=1024))
        self.assertTrue(all(r['proposal_recall']+1e-8>=r['final_recall'] for r in rows))

    def test_bad_visibility_rejected(self):
        c=fixture()
        c['visible_blocks'][0]+=1
        with self.assertRaises(ValueError): check_chunk(c)

    def test_tail_and_count_column(self):
        c=fixture((4094,4095,4096,4097))
        check_chunk(c)
        c['native_tokens'][-1,-1]-=1
        with self.assertRaises(ValueError): check_chunk(c)

    def test_duplicate_or_future_native_ids_rejected(self):
        for mode in ['duplicate','future']:
            c=fixture()
            c['native_blocks'][0,0]=c['native_blocks'][0,1] if mode=='duplicate' else 512
            with self.assertRaises(ValueError): check_chunk(c)

    def test_paged_keys_gather(self):
        cache=torch.arange(5*4*128).reshape(5,4,1,128)
        table=torch.tensor([[3,1,4]])
        actual=gather_keys(cache,table,9)
        expect=torch.cat([cache[3,:,0],cache[1,:,0],cache[4,:1,0]])
        self.assertTrue(torch.equal(actual,expect))

    def test_manifest_requires_every_sample_once(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            c=fixture()
            torch.save(c,root/'chunk.pt')
            r=dict(prompt_id='test',query_positions=c['positions'].tolist())
            self.assertEqual(verify_prompt(root,r,[3],'unit'),['chunk.pt'])
            with self.assertRaises(ValueError): verify_prompt(root,r,[3,7],'unit')
            torch.save(c,root/'duplicate.pt')
            with self.assertRaises(ValueError): verify_prompt(root,r,[3],'unit')

    def test_weight_free_decomposition(self):
        c=fixture()
        x=c['q'][0].float()@c['keys'].float().T
        self.assertTrue(torch.allclose(x.relu().sum(0),.5*(x.sum(0)+x.abs().sum(0)),atol=1e-4))
        self.assertTrue(torch.allclose(x.sum(0),c['q'][0].float().sum(0)@c['keys'].float().T,atol=1e-4))

    def test_analysis_cli_end_to_end(self):
        from analyze import main
        from common import write_json
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            prompt=root/'captures'/'test'
            prompt.mkdir(parents=True)
            c=fixture()
            torch.save(c,prompt/'chunk.pt')
            write_json(prompt/'complete.json',dict(prompt_id='test',query_positions=c['positions'].tolist(),
                       domain='unit',layers=[3],files=['chunk.pt']))
            write_json(root/'captures'/'manifest.json',dict(run_id='unit',expected_prompt_count=1))
            with patch.object(sys,'argv',['analyze.py','--capture',str(root/'captures'),'--output',str(root/'analysis'),'--device','cpu']):
                main()
            result=json.loads((root/'analysis'/'summary.json').read_text())
            self.assertEqual(result['status'],'passed')
            self.assertTrue(result['complete_suite'])
            self.assertEqual(result['all_rows'][0]['n_rows'],3)
            self.assertEqual(result['common_nontrivial_rows'],[])

    def test_tie_aware_sanity(self):
        c=fixture()
        c['q'].zero_()
        for i,v in enumerate(c['visible_blocks'].tolist()): c['native_scores'][i,:v]=0
        _,d=analyze_chunk(c,[512],'cpu')
        self.assertTrue(all(x['native_topk_tie_valid'] for x in d))

    def test_live_hook_taps_original_without_mutation(self):
        # Fake CPU implementation of the reviewed vLLM signatures. The hook
        # must capture workspace logits before reuse, preserve original output,
        # and collect separate chunks without overwriting files.
        import capture_hook
        c=fixture((4094,4095,4096))
        cache=c['keys'].reshape(-1,1,1,128).clone()
        table=torch.arange(len(cache)).view(1,-1)
        ops=types.ModuleType('vllm.models.qwen4_exp.nvidia.ops.qsa_indexer')
        def _prefill_logits(q,k_cache,page_table,query_start_loc,visible_blocks,logits_workspace,max_query_len,logits_width,query_offset,num_queries):
            view=logits_workspace[:num_queries*logits_width].view(num_queries,logits_width)
            view.copy_(c['native_scores'][query_offset:query_offset+num_queries])
            return view
        def qsa_select_paged_prefill(q,k_cache,page_table,query_start_loc,visible_blocks,token_topk,compress_ratio,max_query_len,block_indices,max_seq_len):
            workspace=torch.empty(2*len(cache))
            for start in range(0,len(q),2):
                n=min(2,len(q)-start)
                values=ops._prefill_logits(q,k_cache,page_table,query_start_loc,visible_blocks,workspace,max_query_len,len(cache),start,n)
                for j in range(n):
                    v=int(visible_blocks[start+j])
                    block_indices[start+j].copy_(values[j,:v].topk(512,sorted=False).indices)
        ops._prefill_logits=_prefill_logits
        ops.qsa_select_paged_prefill=qsa_select_paged_prefill
        class QSAIndexer:
            layer_id=3
            prefix='model.layers.3.self_attn.indexer'
            skip_topk=False
            def _metadata(self):
                m=types.SimpleNamespace(num_actual_tokens=3,num_decode_tokens=0,block_table=table,logical_positions=c['positions'])
                return m,m
            def forward(self,projected_qk,positions,**kwargs):
                out=torch.empty(3,512,dtype=torch.int32)
                ops.qsa_select_paged_prefill(c['q'],cache,table,torch.tensor([0,3]),c['visible_blocks'],2048,4,3,out,4097)
                self.blocks=out
                return c['native_tokens'].clone(),None
        module=types.ModuleType('fake_indexer')
        module.QSAIndexer=QSAIndexer
        op_parent=types.ModuleType('vllm.models.qwen4_exp.nvidia.ops')
        op_parent.qsa_indexer=ops
        packages={name:types.ModuleType(name) for name in ['vllm','vllm.models','vllm.models.qwen4_exp','vllm.models.qwen4_exp.nvidia']}
        packages['vllm.models.qwen4_exp.nvidia.ops']=op_parent
        with tempfile.TemporaryDirectory() as tmp, patch.dict(sys.modules,packages), patch('common.runtime_info',return_value={}):
            path=Path(tmp)/'control.json'
            path.write_text(json.dumps(dict(enabled=True,run_id='unit',output=tmp,prompt_id='test',query_positions=c['positions'].tolist())))
            original_q=c['q'].clone()
            with patch.dict(os.environ,{'QSA_CAPTURE_CONTROL':str(path)}):
                capture_hook.install(module)
                returned=module.QSAIndexer().forward(None,None)[0]
            self.assertTrue(torch.equal(returned,c['native_tokens']))
            self.assertTrue(torch.equal(c['q'],original_q))
            captured=torch.load(next((Path(tmp)/'test').glob('*.pt')),weights_only=True)
            self.assertTrue(torch.equal(captured['native_scores'],c['native_scores']))
            self.assertTrue(torch.equal(captured['keys'],c['keys']))
            self.assertIsNone(capture_hook._context.get())


if __name__=='__main__':
    unittest.main()
