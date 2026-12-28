"""Isolated quality evaluation: TTFT-matched proposals in prefill, native DSA decode.

The quality and TTFT launchers share selectors but install separate worker hooks.
"""
import os
from pathlib import Path

from common import atomic_json
from prefill_indexer import (METHODS, Selector, Table10MisaSelector,
                             Table10HisaSelector, coalesced_prefill_layout)

SCOPE = 'prefill_only_native_dsa_decode'


def install(module):
    import torch
    cls = module.SparseAttnIndexer
    if getattr(cls, '_dsv32_prefill_eval_installed', False):
        return
    method = os.environ['DSV32_EVAL_METHOD']
    if method not in METHODS:
        raise ValueError(f'Unsupported prefill evaluation method: {method}')
    original = cls.forward_cuda
    selector = None
    stats = {'method':method, 'pid':os.getpid(), 'layers':{}, 'scope':SCOPE,
             'misa_pooling':'official_global_block_mean',
             'hisa_pooling':'official_global_block_mean',
             'decode_method':'exact_dsa',
             'selector_query_policy':('whole_prefill' if method in ('misa_h8','hisa_b128_m64')
                                      else 'fixed_tile'),
             'prefill_rows_by_key_length':{}}
    folder = Path(os.environ['DSV32_EVAL_STATS'])
    folder.mkdir(parents=True,exist_ok=True)
    stats_file = folder/f'worker_{os.getpid()}.json'

    def record(prefix, phase, native):
        counts = stats['layers'].setdefault(prefix,dict(prefill=0,decode=0,
                    native_prefill=0,custom_prefill=0,native_decode=0,custom_decode=0))
        dispatch = ('native_' if native else 'custom_') + phase
        counts[phase] += 1
        counts[dispatch] += 1
        if counts[phase] == 1 or counts[dispatch] == 1:
            atomic_json(stats_file,stats)

    def forward(self, hidden_states, q_quant, k, weights):
        nonlocal selector
        metadata = module.get_forward_context().attn_metadata
        if not isinstance(metadata,dict):
            reserve = torch.empty(512*1024*1024,dtype=torch.uint8,device=hidden_states.device)
            result = original(self,hidden_states,q_quant,k,weights)
            del reserve
            return result
        prefix = self.k_cache.prefix
        md = metadata[prefix]
        if self.use_fp4_cache or isinstance(q_quant,tuple) or self.dcp_world_size != 1:
            raise RuntimeError('Requires FP8 index cache, DCP=1 and non-speculative eager execution')
        if self.topk_tokens != 2048 or md.num_prefills + md.num_decodes != 1:
            raise RuntimeError('Requires one active request and K=2048')
        phase = 'prefill' if md.num_prefills else 'decode'
        if phase == 'decode' or method == 'exact_dsa':
            # Must happen before custom cache insertion/gather/selection.
            # Native implementation owns ALL decode work, not just final Top-K.
            result = original(self,hidden_states,q_quant,k,weights)
            record(prefix,phase,native=True)
            return result
        if selector is None:
            factory = {'misa_h8':Table10MisaSelector,
                       'hisa_b128_m64':Table10HisaSelector}.get(method,Selector)
            selector = factory(method,512)  # Matches TTFT Linear tiling.
        cache = self.k_cache.kv_cache
        if not self.skip_k_cache_insert:
            module.ops.indexer_k_quant_and_cache(k[:md.slot_mapping.shape[0]],cache,
                                                md.slot_mapping,self.quant_block_size,self.scale_fmt)
        out = self.topk_indices_buffer
        out[:hidden_states.shape[0]].fill_(-1)

        def gathered(n,block_table,cu_lens):
            keys = torch.empty((n,128),dtype=q_quant.dtype,device=q_quant.device)
            sf = torch.empty((n,4),dtype=torch.uint8,device=q_quant.device)
            module.ops.cp_gather_indexer_k_quant_cache(cache,keys,sf,block_table,cu_lens)
            return keys,sf

        chunks = md.prefill.chunks
        n,rows = coalesced_prefill_layout(chunks,md.num_prefill_tokens)
        seen = stats['prefill_rows_by_key_length'].setdefault(str(n),[])
        if rows not in seen:
            seen.append(rows)
        if method in ('misa_h8','hisa_b128_m64'):
            keys,sf = gathered(n,chunks[0].block_table,chunks[0].local_cu_seq_lens)
            starts = torch.cat([c.cu_seqlen_ks for c in chunks])
            ends = torch.cat([c.cu_seqlen_ke for c in chunks])
            selected = selector.select(q_quant[:rows],keys,sf,weights[:rows],starts,ends)
            out[:rows,:2048].copy_(selected)
        else:
            for chunk in chunks:
                keys,sf = gathered(int(chunk.local_total_seq_lens),chunk.block_table,chunk.local_cu_seq_lens)
                lo,hi = chunk.token_start,chunk.token_end
                selected = selector.select(q_quant[lo:hi],keys,sf,weights[lo:hi],
                                           chunk.cu_seqlen_ks,chunk.cu_seqlen_ke)
                out[lo:hi,:2048].copy_(selected)
        record(prefix,phase,native=False)
        return out

    cls.forward_cuda = forward
    cls._dsv32_prefill_eval_installed = True
    atomic_json(stats_file,stats)
    print(f'[dsv32-prefill-eval] {method}: custom prefill; native exact DSA decode; pid={os.getpid()}',flush=True)
