import http.server
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import threading
import unittest
from unittest.mock import patch

from benchmark_ttft import (make_prompt, stream_ttft, summarize, compilation_config,
                            server_command, verify_hooks, verify_execution, prepare_prompts,
                            runtime_env)
from common import atomic_json, fingerprint, sha, gpu_check_name


class TestTTFT(unittest.TestCase):
    def test_tie_gate_requires_complete_strict_evidence(self):
        from check_diagnostics import tie_report_passes
        flags=('same_head_set','same_head_order','router_bitwise_equal','logits_bitwise_equal',
               'reference_valid_topk','candidate_valid_topk','exact_cutoff_tie_only',
               'repeat_reference_valid_topk','repeat_candidate_valid_topk')
        row={key:True for key in flags}
        row.update(query_row=3,logits_nonfinite_ref=0,logits_nonfinite_candidate=0,
                   reference_repeat_same_set=False,candidate_repeat_same_set=False)
        report={'failed_rows':1,'traced_rows':1,'rows':[row]}
        self.assertTrue(tie_report_passes(report,[3]))
        for flag in flags:
            self.assertFalse(tie_report_passes(dict(report,rows=[dict(row,**{flag:False})]),[3]))
        self.assertFalse(tie_report_passes(report,[3,4]))
        self.assertFalse(tie_report_passes(dict(report,rows=[row,row],failed_rows=2,traced_rows=2),[3,4]))
        self.assertFalse(tie_report_passes(dict(report,rows=[dict(row,logits_nonfinite_ref=1)]),[3]))
        self.assertFalse(tie_report_passes({},[]))

    @unittest.skipUnless(importlib.util.find_spec('torch'), 'requires CPU torch')
    def test_tie_verification_covers_more_than_16_rows(self):
        import torch
        from check_diagnostics import diagnose_misa, tie_report_passes
        m=17
        q=torch.arange(128,dtype=torch.float32).reshape(1,64,2).expand(m,-1,-1)
        weights=torch.ones(m,64);ends=torch.full((m,),2052)
        expected=torch.arange(2048).expand(m,-1)
        actual=torch.arange(4,2052).expand(m,-1)
        trace={'logits':torch.ones(2052),'router':torch.arange(64,dtype=torch.float32),
               'sparse_q':q[0,:8],'sparse_weights':weights[0,:8]}
        args=(q,None,None,weights,None,ends)
        calls=[]
        def replay(selector, replay_args, row_ids):
            self.assertIs(replay_args,args)
            calls.append((selector,len(row_ids)))
            return {i:trace for i in row_ids}, expected if selector=='ref' else actual
        with patch('check_diagnostics.trace_misa_rows',side_effect=replay):
            report=diagnose_misa(torch,'ref','got',args,expected,actual,[2044/2048]*m,all_rows=True)
        self.assertEqual(calls,[('ref',16),('got',16),('ref',1),('got',1)])
        self.assertTrue(tie_report_passes(report,list(range(m))))
        self.assertEqual(len(report['rows']),m)

    @unittest.skipUnless(importlib.util.find_spec('torch'), 'requires CPU torch')
    def test_misa_failure_score_diagnostics(self):
        import torch
        from check_diagnostics import analyze_row
        q=torch.arange(128,dtype=torch.float32).reshape(64,2)
        weights=torch.ones(64)
        trace={'logits':torch.ones(2050),'router':torch.arange(64,dtype=torch.float32),
               'sparse_q':q[:8],'sparse_weights':weights[:8]}
        ref=torch.arange(2048);got=torch.arange(2,2050)
        result=analyze_row(torch,trace,trace,ref,got,2050,q,weights)
        self.assertTrue(result['exact_cutoff_tie_only'])
        self.assertTrue(result['same_head_set'])
        self.assertEqual(result['reference_only'],[0,1])
        changed=dict(trace,logits=trace['logits'].clone())
        changed['logits'][2049]=1.001
        self.assertFalse(analyze_row(torch,trace,changed,ref,got,2050,q,weights)['exact_cutoff_tie_only'])
        invalid=dict(trace,logits=trace['logits'].clone())
        invalid['logits'][2049]=2
        result=analyze_row(torch,invalid,invalid,ref,got,2050,q,weights)
        self.assertFalse(result['reference_valid_topk'])
        self.assertFalse(result['exact_cutoff_tie_only'])
        duplicate=got.clone();duplicate[0]=duplicate[1]
        self.assertFalse(analyze_row(torch,trace,trace,ref,duplicate,2050,q,weights)['candidate_valid_topk'])
        out_of_range=got.clone();out_of_range[0]=2050
        self.assertFalse(analyze_row(torch,trace,trace,ref,out_of_range,2050,q,weights)['exact_cutoff_tie_only'])
        nan_trace=dict(trace,logits=trace['logits'].clone())
        nan_trace['logits'][2049]=float('nan')
        self.assertFalse(analyze_row(torch,nan_trace,nan_trace,ref,got,2050,q,weights)['exact_cutoff_tie_only'])

    @unittest.skipUnless(importlib.util.find_spec('torch'), 'requires CPU torch')
    def test_trace_preserves_query_batch(self):
        import torch
        from check_diagnostics import trace_misa_rows
        call_sizes=[]
        def loader():
            def router(q,**kw):return q[:,:,0]
            def scorer(q,weights,**kw):
                call_sizes.append(len(q))
                return q[:,0,:]
            return {'misa_ops':SimpleNamespace(block_mqa_attn_return_logits_interface=router,
                                             misa_mqa_sparse_head_return_logits_interface=scorer)}
        class FakeSelector:
            def __init__(self):
                self.data={};self.fn=None
                self.ref=SimpleNamespace(_load_sibling_modules=loader,_make_method=self.make)
            def make(self):
                module=self.ref._load_sibling_modules()['misa_ops']
                def fn():
                    q=self.data['q']
                    module.block_mqa_attn_return_logits_interface(q=q)
                    return module.misa_mqa_sparse_head_return_logits_interface(q=q,weights=torch.ones(len(q),2))
                return fn,{}
            def select(self,q):
                out=[]
                for first in range(0,len(q),2):
                    self.data['q']=q[first:first+2]
                    if self.fn is None:self.fn,_=self.ref._make_method()
                    out.append(self.fn())
                return torch.cat(out)
        selector=FakeSelector()
        q=torch.arange(12,dtype=torch.float32).reshape(3,2,2)
        records,out=trace_misa_rows(selector,(q,),[2])
        self.assertEqual(call_sizes,[2,1])
        self.assertEqual(set(records),{2})
        self.assertTrue(torch.equal(records[2]['logits'],q[2,0]))
        self.assertTrue(torch.equal(out,q[:,0]))
        self.assertIsNone(selector.fn)
        self.assertIs(selector.ref._load_sibling_modules,loader)

    def test_misa_table10_layout(self):
        from prefill_indexer import coalesced_misa_layout
        def chunk(lo,hi,n=131072,reqs=1):
            return SimpleNamespace(token_start=lo,token_end=hi,local_total_seq_lens=n,num_reqs=reqs)
        chunks=[chunk(i,i+512) for i in range(0,2048,512)]
        self.assertEqual(coalesced_misa_layout(chunks,2048),(131072,2048))
        for bad in ([], [chunk(0,512),chunk(1024,2048)],
                    [chunk(0,512),chunk(512,2048,n=65536)], [chunk(0,2048,reqs=2)]):
            with self.assertRaises(ValueError):coalesced_misa_layout(bad,2048)
        with self.assertRaises(ValueError):coalesced_misa_layout(chunks,4096)

    def test_misa_table10_tile_and_guard(self):
        from prefill_indexer import Selector, Table10MisaSelector
        selector=Table10MisaSelector.__new__(Table10MisaSelector)
        selector.method='misa_h8';selector.tile=512;selector.fn=object()
        self.assertFalse(selector.causal_misa)
        with patch.object(Selector,'select',return_value='ok') as parent, \
             patch.dict('os.environ',{'MISA_TABLE10_MAX_LOGITS_MB':'1024'}):
            q=SimpleNamespace(shape=(2048,64,128));k=SimpleNamespace(shape=(131072,128))
            self.assertEqual(selector.select(q,k,None,None,None,None),'ok')
            self.assertEqual(selector.tile,2048)
            self.assertIsNone(selector.fn)
            q.shape=(17,64,128)
            selector.select(q,k,None,None,None,None)
            self.assertEqual(selector.tile,32)  # Never pad 17 actual rows to 8192.
            q.shape=(8192,64,128)
            with self.assertRaises(ValueError):selector.select(q,k,None,None,None,None)
            self.assertEqual(parent.call_count,2)

    def test_misa_profile_gate(self):
        self.assertEqual(gpu_check_name('misa_h8',512,'table10'),'misa_h8_rows512_table10.json')
        self.assertEqual(gpu_check_name('hisa_b128_m64',512,'table10'),'hisa_b128_m64_rows512.json')
        with tempfile.TemporaryDirectory() as temp:
            d=Path(temp)
            record={'method':'misa_h8','prefill_layers':list(range(61)),
                    'prefill_rows_by_key_length':{'65536':[2048]},'indexer_rows':512,
                    'misa_pooling':'official_global_block_mean',
                    'selector_query_policy':'whole_prefill',
                    'selector_rows_by_key_length':{'65536':[2048]}}
            atomic_json(d/'worker_0.json',record)
            verify_hooks(d,'misa_h8',1,65536,2048,512,misa_profile='table10')
            with self.assertRaises(RuntimeError):verify_hooks(d,'misa_h8',1,65536,2048,512)
            record['selector_rows_by_key_length']['65536']=[512]
            atomic_json(d/'worker_0.json',record)
            with self.assertRaises(RuntimeError):
                verify_hooks(d,'misa_h8',1,65536,2048,512,misa_profile='table10')

    def test_hisa_whole_prefill_tile(self):
        from prefill_indexer import Selector, Table10HisaSelector
        selector=Table10HisaSelector.__new__(Table10HisaSelector)
        selector.method='hisa_b128_m64';selector.tile=512;selector.fn=object()
        with patch.object(Selector,'select',return_value='ok') as parent:
            q=SimpleNamespace(shape=(2048,64,128));k=SimpleNamespace(shape=(131072,128))
            self.assertEqual(selector.select(q,k,None,None,None,None),'ok')
            self.assertEqual(selector.tile,2048)
            self.assertIsNone(selector.fn)
            cached=object();selector.fn=cached
            selector.select(q,k,None,None,None,None)
            self.assertIs(selector.fn,cached)
            q.shape=(17,64,128)
            selector.select(q,k,None,None,None,None)
            self.assertEqual(selector.tile,18)  # HISA needs 2-query alignment, not 8192.
            self.assertIsNone(selector.fn)
            for rows in (0,8193):
                q.shape=(rows,64,128)
                with self.assertRaises(ValueError):selector.select(q,k,None,None,None,None)
            q.shape=(2048,64,128);selector.method='misa_h8'
            with self.assertRaises(ValueError):selector.select(q,k,None,None,None,None)
            self.assertEqual(parent.call_count,3)

    def test_hisa_profile_gate(self):
        from prefill_indexer import hisa_profile
        self.assertEqual(gpu_check_name('hisa_b128_m64',512,'causal','table10'),
                         'hisa_b128_m64_rows512_table10.json')
        self.assertEqual(gpu_check_name('misa_h8',512,'causal','table10'),'misa_h8_rows512.json')
        with self.assertRaises(ValueError):gpu_check_name('hisa_b128_m64',512,'causal','bad')
        with patch.dict('os.environ',{'HISA_PROFILE':'table10'}):self.assertEqual(hisa_profile(),'table10')
        with patch.dict('os.environ',{'HISA_PROFILE':'bad'}):
            with self.assertRaises(ValueError):hisa_profile()
        with tempfile.TemporaryDirectory() as temp:
            d=Path(temp)
            record={'method':'hisa_b128_m64','prefill_layers':list(range(61)),
                    'prefill_rows_by_key_length':{'131072':[2048]},'indexer_rows':512,
                    'misa_pooling':'causal_visible_prefix_mean','hisa_profile':'table10',
                    'selector_query_policy':'whole_prefill',
                    'selector_rows_by_key_length':{'131072':[2048]}}
            atomic_json(d/'worker_0.json',record)
            verify_hooks(d,'hisa_b128_m64',1,131072,2048,512,hisa_profile='table10')
            with self.assertRaises(RuntimeError):verify_hooks(d,'hisa_b128_m64',1,131072,2048,512)
            for field, value in (('selector_rows_by_key_length',{'131072':[512]}),
                                 ('selector_query_policy','fixed_tile'),('hisa_profile','tiled')):
                bad=dict(record);bad[field]=value
                atomic_json(d/'worker_0.json',bad)
                with self.assertRaises(RuntimeError):
                    verify_hooks(d,'hisa_b128_m64',1,131072,2048,512,hisa_profile='table10')

    @unittest.skipUnless(importlib.util.find_spec('torch'), 'torch unavailable')
    def test_hisa_whole_prefill_invokes_one_core(self):
        import torch
        from prefill_indexer import Table10HisaSelector
        selector=Table10HisaSelector.__new__(Table10HisaSelector)
        selector.torch=torch;selector.method='hisa_b128_m64';selector.tile=512
        selector.fn=None;selector.data={};selector.args=None
        sizes=[]
        def make(*args):
            def fn():
                sizes.append(selector.data['q'].shape[0])
                return torch.arange(2048,dtype=torch.int32).expand(selector.data['timed_rows'],2048)
            return fn,'fake'
        selector.ref=SimpleNamespace(_load_exact=lambda *a:(None,None),_make_method=make)
        k=torch.zeros(4097,128,dtype=torch.float8_e4m3fn)
        for rows in (2048,17,2048):
            q=torch.zeros(rows,64,128,dtype=torch.float8_e4m3fn)
            out=selector.select(q,k,torch.ones(4097),torch.ones(rows,64),
                                torch.zeros(rows,dtype=torch.int32),torch.full((rows,),4097,dtype=torch.int32))
            self.assertEqual(out.shape,(rows,2048))
            self.assertTrue(torch.equal(out[0],torch.arange(2048,dtype=torch.int32)))
        self.assertEqual(sizes,[2048,18,2048])

    def test_nonces(self):
        base = list(range(4096))
        prompts = [make_prompt(base, i) for i in range(1,40)]
        self.assertEqual(len({tuple(x[:64]) for x in prompts}),40-1)
        self.assertTrue(all(len(x)==4096 and x[13:]==base[13:] and x[0]==0 for x in prompts))
        self.assertEqual(prompts[0],make_prompt(base,1))
        self.assertEqual(base,list(range(4096)))

    def test_config(self):
        a = SimpleNamespace(port=1234,model=Path('/model'),tp=8,lengths=[32768,131072],
                            chunk=8192,memory=.95,prefix_cache=False,execution='decode_graph',graph_max_size=64)
        cmd = server_command(a,'x')
        self.assertEqual(cmd[cmd.index('--max-num-batched-tokens')+1], '8192')
        self.assertIn('--no-enable-log-requests',cmd)
        self.assertNotIn('--disable-log-requests',cmd)
        self.assertIn('--no-enable-prefix-caching',cmd)
        self.assertNotIn('--enforce-eager',cmd)
        self.assertEqual(json.loads(cmd[-1]),compilation_config('decode_graph'))
        a.execution='v4_graph'
        self.assertEqual(json.loads(server_command(a,'x')[-1])['max_cudagraph_capture_size'],64)
        a.execution='eager'
        self.assertIn('--enforce-eager',server_command(a,'x'))

    def test_v4_graph_and_unchanged_pooling(self):
        config = compilation_config('v4_graph')
        self.assertEqual(config['mode'],0)
        self.assertEqual(config['cudagraph_mode'],'FULL_AND_PIECEWISE')
        self.assertEqual(config['max_cudagraph_capture_size'],64)
        self.assertEqual(config['cudagraph_capture_sizes'],[1,2,4,8,16,24,32,40,48,56,64])
        original = compilation_config('v4_graph',512)
        self.assertEqual(len(original['cudagraph_capture_sizes']),51)
        self.assertEqual(original['max_cudagraph_capture_size'],512)
        self.assertEqual(compilation_config('v4_graph',32)['cudagraph_capture_sizes'][-1],32)
        with self.assertRaises(ValueError):compilation_config('v4_graph',65)
        self.assertEqual(runtime_env('v4_graph'),{'VLLM_USE_BREAKABLE_CUDAGRAPH':'1'})
        self.assertEqual(runtime_env('decode_graph'),{'VLLM_USE_BREAKABLE_CUDAGRAPH':'0'})
        from prefill_indexer import Selector, MISA_POOLING
        from quality_reference import Selector as QualitySelector
        self.assertIs(Selector._causal_misa_loader,QualitySelector._causal_misa_loader)
        self.assertEqual(MISA_POOLING,'causal_visible_prefix_mean')

    def test_summary(self):
        r = lambda times: {'measurements':{'4096':[{'ttft_ms':t,'input_sha256':str(i)} for i,t in enumerate(times)]}}
        result=summarize({'exact_dsa':r([10,20,90]),'misa_h8':r([5,10,30])})
        self.assertEqual(result['misa_h8']['4096']['speedup'],2)
        bad=r([5,10,30]);bad['measurements']['4096'][0]['input_sha256']='different'
        with self.assertRaises(AssertionError):
            summarize({'exact_dsa':r([10,20,90]),'misa_h8':bad})

    def test_sparse_prefill_graph(self):
        config = compilation_config('prefill_graph')
        self.assertEqual(config['cudagraph_capture_sizes'],[1,2048])
        self.assertEqual(config['max_cudagraph_capture_size'],2048)
        self.assertEqual(config['cudagraph_mode'],'FULL_AND_PIECEWISE')
        self.assertEqual(config['mode'],0)
        self.assertEqual(runtime_env('prefill_graph'),{'VLLM_USE_BREAKABLE_CUDAGRAPH':'1'})
        a = SimpleNamespace(port=1234,model=Path('/model'),tp=8,lengths=[8192,131072],
                            chunk=2048,memory=.97,prefix_cache=True,
                            execution='prefill_graph',graph_max_size=64)
        self.assertEqual(json.loads(server_command(a,'x')[-1]),config)
        a.chunk=4096
        with self.assertRaises(ValueError):server_command(a,'x')

    def test_prefill_graph_dispatch_gate(self):
        with tempfile.TemporaryDirectory() as temp:
            d=Path(temp)
            record={'method':'exact_dsa','prefill_layers':list(range(61)),
                    'prefill_rows_by_key_length':{'8192':[2048]},'indexer_rows':512,
                    'misa_pooling':'causal_visible_prefix_mean'}
            for modes in (None,['NONE'],['NONE','PIECEWISE'],['FULL'],['PIECEWISE']):
                record['runtime_modes_by_key_length']={} if modes is None else {'8192':modes}
                atomic_json(d/'worker_0.json',record)
                if modes == ['PIECEWISE']:
                    verify_hooks(d,'exact_dsa',1,8192,2048,512,require_prefill_graph=True)
                else:
                    with self.assertRaises(RuntimeError):
                        verify_hooks(d,'exact_dsa',1,8192,2048,512,require_prefill_graph=True)

    def test_coverage_and_execution(self):
        with tempfile.TemporaryDirectory() as temp:
            d=Path(temp)
            for i in range(8):
                atomic_json(d/f'worker_{i}.json',{'method':'misa_h8','prefill_layers':list(range(61)),
                            'prefill_rows_by_key_length':{'65536':[8192]}, 'indexer_rows':512,
                            'misa_pooling':'causal_visible_prefix_mean'})
            self.assertEqual(verify_hooks(d,'misa_h8',8)['workers'],8)
            verify_hooks(d,'misa_h8',8,65536,8192,512)
            with self.assertRaises(RuntimeError):verify_hooks(d,'misa_h8',8,65536,2048,512)
            with self.assertRaises(RuntimeError):verify_hooks(d,'hisa_b128_m64',8)
            log=d/'server.log';log.write_text('FULL_DECODE_ONLY\nGraph capturing finished in 1 secs')
            verify_execution(log,'decode_graph')
            with self.assertRaises(RuntimeError):verify_execution(log,'v4_graph')
            log.write_text('FULL_AND_PIECEWISE\nVLLM_USE_BREAKABLE_CUDAGRAPH=1\n'
                           'Capturing CUDA graphs (mixed prefill-decode, PIECEWISE)\n'
                           'Capturing CUDA graphs (decode, FULL)\nGraph capturing finished')
            verify_execution(log,'v4_graph')
            verify_execution(log,'prefill_graph')
            log.write_text('Skipping CUDA graph capture')
            with self.assertRaises(RuntimeError):verify_execution(log,'decode_graph')

    def test_preparation(self):
        with tempfile.TemporaryDirectory() as temp:
            d=Path(temp);model=d/'model';model.mkdir()
            (model/'config.json').write_text('{}');(model/'tokenizer.json').write_text('{}')
            records=[]
            for i,n in enumerate([20,30]):
                r={'benchmark':'longbench2','id':str(i),'prompt_token_ids':[i+3]*n}
                r['record_sha256']=fingerprint(r);records.append(r)
            data=d/'dataset.jsonl'
            data.write_text(''.join(json.dumps(r)+'\n' for r in records))
            atomic_json(data.with_suffix('.manifest.json'),{'sha256':sha(data),'provenance':{
                'model':str(model.resolve()),'config_sha256':sha(model/'config.json'),
                'tokenizer_files':{'tokenizer.json':sha(model/'tokenizer.json')}}})
            prompts,_=prepare_prompts(data,model,[16,40])
            self.assertEqual(prompts[16]['ids'],[4]*16)
            self.assertEqual(prompts[40]['ids'],[4]*30+[3]*10)
            self.assertTrue(prompts[40]['concatenated'])
            with self.assertRaises(ValueError):prepare_prompts(data,model,[51])

    def _stream(self, token=True,cached=0):
        events=[{'choices':[{'text':'','token_ids':[]}]}]
        if token:events.append({'choices':[{'text':'A'}]})
        events.append({'choices':[],'usage':{'prompt_tokens':14,'completion_tokens':1,
                                           'prompt_tokens_details':{'cached_tokens':cached}}})
        class Handler(http.server.BaseHTTPRequestHandler):
            def do_POST(self):
                payload=json.loads(self.rfile.read(int(self.headers['Content-Length'])))
                assert payload['max_tokens']==1 and 'return_token_ids' not in payload
                assert payload['ignore_eos'] and payload['temperature']==0
                body=b''.join(b'data: '+json.dumps(e).encode()+b'\n\n' for e in events)+b'data: [DONE]\n\n'
                self.send_response(200);self.send_header('Content-Length',str(len(body)));self.end_headers()
                self.wfile.write(body)
            def log_message(self,*args):pass
        server=http.server.HTTPServer(('127.0.0.1',0),Handler)
        thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
        try:return stream_ttft(server.server_port,'test',[100]*14)
        finally:server.shutdown();server.server_close();thread.join()

    def test_stream_first_nonempty_text(self):
        result=self._stream()
        self.assertEqual(result['text'],'A')
        self.assertGreaterEqual(result['request_ms'],result['ttft_ms'])

    def test_empty_stream_rejected(self):
        with self.assertRaises(RuntimeError):self._stream(token=False)

    def test_cached_prompt_rejected(self):
        with self.assertRaises(RuntimeError):self._stream(cached=64)


if __name__=='__main__':unittest.main()
