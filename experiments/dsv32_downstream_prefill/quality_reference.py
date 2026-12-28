"""Quality-only eager integration. Batch=1, DCP=1, FP8, no speculation.

Reuses the captured-input benchmark's released MISA/HISA kernels and default
Linear Indexer kernels. Decode gathers the index cache and uses the same method
as prefill: it never silently falls back to exact DSA for generated tokens.
This adapter is NOT a latency implementation.
"""
import math
import os
from pathlib import Path
from types import SimpleNamespace

from common import atomic_json, load_reference, source_paths


class Selector:
    def __init__(self, method, tile=128):
        import torch
        self.torch = torch
        self.ref = load_reference()
        if method not in self.ref.METHOD_SPECS:
            raise ValueError(f'Unknown method {method}')
        self.method, self.tile = method, tile
        if tile < 32 or tile % 32:
            raise ValueError('Indexer tile must be a positive multiple of 32')
        paths = source_paths()
        self.args = SimpleNamespace(vllm_src=paths['vllm'], linear_src=paths['linear'],
                                    misa_src=paths['misa'], hisa_src=paths['hisa'],
                                    topk=2048, misa_block_size=1024, hisa_block_size=128)
        self.data = {}
        self.fn = self.exact = None
        self._causal_misa_loader()

    def _causal_misa_loader(self):
        """Reuse official complete-block router, add only visible partial mean.

        The offline reference pools all supplied keys. In chunked prefill a
        query's last block can contain future keys. Passing complete blocks to
        the release kernel and adding a causal partial-block contribution avoids
        that look-ahead. The routed-head statistic remains sum |w*ReLU(qk)|.
        """
        original_load = self.ref._load_sibling_modules

        def load(*args, **kwargs):
            modules = original_load(*args, **kwargs)
            if 'misa_ops' not in modules:
                return modules
            misa = modules['misa_ops']
            native_router = misa.block_mqa_attn_return_logits_interface

            def causal_router(q, blocked_kv, kv_block_size, weights,
                              cu_seqlen_blocked_ks, cu_seqlen_blocked_ke, **kw):
                torch = self.torch
                ends = self.data['ke'].long()
                # Exclude the current block (also for aligned ends), then add
                # its exact visible prefix. q and weights have release BF16 dtype.
                last = (ends - 1)//kv_block_size
                scores = native_router(q=q, blocked_kv=blocked_kv,
                                       kv_block_size=kv_block_size, weights=weights,
                                       cu_seqlen_blocked_ks=cu_seqlen_blocked_ks,
                                       cu_seqlen_blocked_ke=last.to(torch.int32), **kw)
                mean = self.partial_prefix[ends-1] / ((ends-1) % kv_block_size + 1)[:, None]
                mean = mean.bfloat16().float()
                contrib = ((q.float()*mean[:, None, :]).sum(-1).relu()*weights.float()).abs()
                return scores + contrib

            misa.block_mqa_attn_return_logits_interface = causal_router
            return modules
        self.ref._load_sibling_modules = load

    def select(self, q, k, scales, weights, starts, ends):
        torch = self.torch
        n, rows = k.shape[0], q.shape[0]
        if q.shape[1:] != (64, 128) or k.shape[1] != 128:
            raise ValueError('Expected V3.2 [M,64,128] Q and [N,128] K')
        if q.dtype != torch.float8_e4m3fn or k.dtype != q.dtype:
            raise ValueError('Only native FP8 e4m3fn input is supported')
        if bool((starts != 0).any()) or bool(((ends < 1) | (ends > n)).any()):
            raise ValueError('Batch=1 requires zero starts and valid causal ends')
        scales = scales.contiguous().view(torch.float32).reshape(-1)
        if scales.numel() != n:
            raise ValueError('Expected one FP32 scale per index key')
        natural = torch.arange(2048, device=q.device, dtype=torch.int32)[None, :]
        if n <= 2048:
            return torch.where(natural < ends[:, None], natural, -1)
        pad = (-n) % 128
        kp = torch.cat([k, torch.zeros((pad,128), device=k.device, dtype=k.dtype)]) if pad else k
        sp = torch.cat([scales, torch.zeros(pad, device=k.device)]) if pad else scales
        self.data.update(k=k, k_scales=scales, k_hisa=kp, k_scales_hisa=sp,
                         original_entries=n, timed_rows=self.tile)
        if self.ref.METHOD_SPECS[self.method]['family'] in ('misa', 'misa_dagger'):
            # Same BF16 dequantization as the released wrapper, but prefix
            # sums are FP32 and reset at each 1024-entry block.
            x = (kp.float()*sp[:, None]).bfloat16().float()
            x = torch.nn.functional.pad(x, (0,0,0,(-len(x)) % 1024))
            self.partial_prefix = x.reshape(-1,1024,128).cumsum(1).reshape(-1,128)
            del x
        output = torch.empty((rows,2048), dtype=torch.int32, device=q.device)
        for first in range(0, rows, self.tile):
            count = min(self.tile, rows-first)
            ix = torch.arange(first, first+self.tile, device=q.device).clamp_max(first+count-1)
            self.data.update(q=q[ix].contiguous(), weights=weights[ix].contiguous(),
                             ks=starts[ix].contiguous(), ke=ends[ix].contiguous())
            if self.fn is None:
                self.exact, _ = self.ref._load_exact(torch, self.args, self.data)
                self.fn, self.backend = self.ref._make_method(
                    torch, self.args, self.data, self.method, self.exact)
            spec = self.ref.METHOD_SPECS[self.method]
            # If B covers all physical keys, refinement is exactly DSA. No
            # change to direct/MISA; HISA's released implementation clamps m.
            full_refinement = spec['family'] in ('linear_refined','misa_dagger') and n <= spec['budget']
            selected = (self.exact() if full_refinement else self.fn())[:count]
            valid_end = ends[first:first+count, None]
            selected = torch.where((selected >= 0) & (selected < valid_end), selected, -1)
            selected = torch.where(valid_end <= 2048,
                                   torch.where(natural < valid_end, natural, -1), selected)
            output[first:first+count].copy_(selected)
        return output


def install(module):
    import torch
    cls = module.SparseAttnIndexer
    if getattr(cls, '_dsv32_downstream_installed', False):
        return
    method = os.environ['DSV32_EVAL_METHOD']
    if method not in load_reference().METHOD_SPECS:
        raise ValueError(method)
    original = cls.forward_cuda
    selector = None
    stats = {'method': method, 'pid': os.getpid(), 'layers': {},
             'scope': 'both_prefill_and_decode', 'causal_misa_partial_block': True}
    stats_dir = Path(os.environ['DSV32_EVAL_STATS'])
    stats_dir.mkdir(parents=True, exist_ok=True)
    stats_file = stats_dir/f'worker_{os.getpid()}.json'

    def record(prefix, phase):
        entry = stats['layers'].setdefault(prefix, {'prefill':0,'decode':0})
        entry[phase] += 1
        # First call in each phase/layer proves coverage without per-token IO.
        if entry[phase] == 1:
            atomic_json(stats_file, stats)

    def forward(self, hidden_states, q_quant, k, weights):
        nonlocal selector
        metadata = module.get_forward_context().attn_metadata
        if not isinstance(metadata, dict):
            # Reserve identical additional adapter workspace for all arms.
            reserve = torch.empty(512*1024*1024, device=hidden_states.device, dtype=torch.uint8)
            result = original(self, hidden_states, q_quant, k, weights)
            del reserve
            return result
        prefix = self.k_cache.prefix
        md = metadata[prefix]
        if self.use_fp4_cache or isinstance(q_quant, tuple) or self.dcp_world_size != 1:
            raise RuntimeError('Requires FP8 index cache, DCP=1, and non-speculative eager execution')
        if self.topk_tokens != 2048 or md.num_prefills + md.num_decodes != 1:
            raise RuntimeError('Only one active request with K=2048 is supported')
        phase = 'prefill' if md.num_prefills else 'decode'
        if method == 'exact_dsa':
            result = original(self, hidden_states, q_quant, k, weights)
            record(prefix, phase)
            return result
        if selector is None:
            selector = Selector(method, int(os.environ.get('INDEXER_ROWS','128')))
        cache = self.k_cache.kv_cache
        if not self.skip_k_cache_insert:
            module.ops.indexer_k_quant_and_cache(k[:md.slot_mapping.shape[0]], cache,
                                                md.slot_mapping, self.quant_block_size, self.scale_fmt)
        out = self.topk_indices_buffer
        out[:hidden_states.shape[0]].fill_(-1)

        def gathered(n, block_table, cu_lens):
            keys = torch.empty((n,128), dtype=q_quant.dtype, device=q_quant.device)
            sf = torch.empty((n,4), dtype=torch.uint8, device=q_quant.device)
            module.ops.cp_gather_indexer_k_quant_cache(cache, keys, sf, block_table, cu_lens)
            return keys, sf.view(torch.float32).reshape(-1)

        if phase == 'prefill':
            for chunk in md.prefill.chunks:
                n = int(chunk.local_total_seq_lens)
                if n <= 0:
                    raise RuntimeError('Unexpected empty single-request prefix')
                keys, sf = gathered(n, chunk.block_table, chunk.local_cu_seq_lens)
                lo, hi = chunk.token_start, chunk.token_end
                selected = selector.select(q_quant[lo:hi], keys, sf, weights[lo:hi],
                                           chunk.cu_seqlen_ks, chunk.cu_seqlen_ke)
                out[lo:hi,:2048].copy_(selected)
        else:
            dec = md.decode
            if md.num_decode_tokens != 1 or dec.seq_lens.numel() != 1:
                raise RuntimeError('Speculative/multi-query decoding is not supported')
            n = int(dec.seq_lens.reshape(-1)[0].item())
            cu = torch.tensor([0,n], dtype=torch.int32, device=q_quant.device)
            keys, sf = gathered(n, dec.block_table[:1], cu)
            selected = selector.select(q_quant[:1], keys, sf, weights[:1], cu[:1], cu[1:])
            out[:1,:2048].copy_(selected)
        record(prefix, phase)
        return out

    cls.forward_cuda = forward
    cls._dsv32_downstream_installed = True
    atomic_json(stats_file, stats)
    print(f'[dsv32-eval] installed {method}; eager both-phase adapter; pid={os.getpid()}', flush=True)
