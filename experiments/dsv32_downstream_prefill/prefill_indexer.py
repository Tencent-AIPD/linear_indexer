"""TTFT-only adapter: eager prefill, unchanged native decode, batch=1.

Scoring semantics match the frozen quality adapter, including causal MISA routing.
No tensor-to-host validation in timed prefill; validation is done by GPU checks.
"""
import os
from pathlib import Path

from common import atomic_json
from quality_reference import Selector as QualitySelector

METHODS = ('exact_dsa', 'misa_h8', 'hisa_b128_m64', 'linear_direct_b2048')
MISA_POOLING = 'causal_visible_prefix_mean'
MISA_TABLE10_POOLING = 'official_global_block_mean'


def misa_profile():
    profile = os.environ.get('MISA_PROFILE', 'causal')
    if profile not in ('causal', 'table10'):
        raise ValueError(f'Unknown MISA_PROFILE={profile}')
    return profile


def hisa_profile():
    profile = os.environ.get('HISA_PROFILE', 'tiled')
    if profile not in ('tiled', 'table10'):
        raise ValueError(f'Unknown HISA_PROFILE={profile}')
    return profile


def coalesced_prefill_layout(chunks, num_prefill_tokens):
    """B1/DCP1 only; CPU metadata checks, no GPU->CPU synchronization."""
    if not chunks:
        raise ValueError('Missing prefill chunks')
    n = int(chunks[0].local_total_seq_lens)
    cursor = 0
    for chunk in chunks:
        if (chunk.num_reqs != 1 or int(chunk.local_total_seq_lens) != n
                or chunk.token_start != cursor or chunk.token_end <= cursor):
            raise ValueError('Cannot coalesce non-contiguous or multi-request metadata')
        cursor = chunk.token_end
    if cursor != num_prefill_tokens or not 0 < cursor <= 8192:
        raise ValueError('Coalescing requires all actual prefill rows, at most 8192')
    return n, cursor


coalesced_misa_layout = coalesced_prefill_layout  # Backward-compatible diagnostic API.


class Selector(QualitySelector):
    causal_misa = True

    def select(self, q, k, scales, weights, starts, ends):
        torch = self.torch
        n, rows = k.shape[0], q.shape[0]
        if q.shape[1:] != (64,128) or k.shape[1:] != (128,):
            raise ValueError('Expected V3.2 Q[M,64,128], K[N,128]')
        if q.dtype != torch.float8_e4m3fn or k.dtype != q.dtype:
            raise ValueError('Requires FP8 e4m3fn Q/K')
        scales = scales.contiguous().view(torch.float32).reshape(-1)
        if scales.numel() != n or starts.shape != (rows,) or ends.shape != (rows,):
            raise ValueError('Invalid scale/causal metadata shapes')
        natural = torch.arange(2048, device=q.device, dtype=torch.int32)[None,:]
        if n <= 2048:
            return torch.where(natural < ends[:,None], natural, -1)
        pad = (-n) % 128
        kp = torch.cat([k, torch.zeros((pad,128), device=k.device, dtype=k.dtype)]) if pad else k
        sp = torch.cat([scales, torch.zeros(pad, device=k.device)]) if pad else scales
        self.data.update(k=k, k_scales=scales, k_hisa=kp, k_scales_hisa=sp,
                         original_entries=n, timed_rows=self.tile, ttft_cache=True)
        # Clear per-chunk caches: never reuse K/preprocessing across layers or requests.
        for key in ('ttft_misa_k', 'ttft_misa_blocks', 'ttft_hisa_blocks'):
            self.data.pop(key, None)
        if self.method == 'misa_h8':
            physical = (kp.float()*sp[:,None]).bfloat16()
            self.data['ttft_misa_k'] = physical
            if self.causal_misa:
                x = torch.nn.functional.pad(physical.float(), (0,0,0,(-len(physical)) % 1024))
                self.partial_prefix = x.reshape(-1,1024,128).cumsum(1).reshape(-1,128)
        output = torch.empty((rows,2048), dtype=torch.int32, device=q.device)
        for first in range(0, rows, self.tile):
            count = min(self.tile, rows-first)
            # Contiguous views for complete tiles; only pad the final query tile.
            def slice_rows(x):
                view = x[first:first+count]
                if count != self.tile:
                    view = torch.cat([view, view[-1:].expand(self.tile-count, *view.shape[1:])])
                return view.contiguous()
            self.data.update(q=slice_rows(q), weights=slice_rows(weights),
                             ks=slice_rows(starts), ke=slice_rows(ends))
            if self.fn is None:
                self.exact, _ = self.ref._load_exact(torch, self.args, self.data)
                self.fn, self.backend = self.ref._make_method(
                    torch, self.args, self.data, self.method, self.exact)
            selected = self.fn()[:count]
            end = ends[first:first+count,None]
            selected = torch.where((selected >= 0) & (selected < end), selected, -1)
            selected = torch.where(end <= 2048, torch.where(natural < end, natural, -1), selected)
            output[first:first+count].copy_(selected)
        return output


class Table10MisaSelector(Selector):
    """Original Table-10 pooling/router/scorer/Top-K, all real rows per call.

    No causal-router patch and no artificial padding to 8192 queries.
    Only a ragged last query tile is padded to the kernel's 16-query granularity.
    """
    causal_misa = False

    def _causal_misa_loader(self):
        pass

    def select(self, q, k, scales, weights, starts, ends):
        if self.method != 'misa_h8':
            raise ValueError('Table10MisaSelector is only for misa_h8')
        rows = int(q.shape[0])
        if not 0 < rows <= 8192:
            raise ValueError('Expected 1..8192 actual query rows')
        tile = ((rows + 15)//16)*16
        cap = int(os.environ.get('MISA_TABLE10_MAX_LOGITS_MB', '1024'))
        if cap <= 0 or tile * int(k.shape[0]) * 4 > cap*1024*1024:
            raise ValueError('MISA Table10 dense logits exceed MISA_TABLE10_MAX_LOGITS_MB; '
                             'whole-prefill scoring requires the full query chunk')
        if tile != self.tile:
            self.tile = tile
            self.fn = None  # The reference closure owns a row-sized Top-K buffer.
        return super().select(q, k, scales, weights, starts, ends)


class Table10HisaSelector(Selector):
    """Same released HISA pipeline; one call for all actual prefill rows.

    Preserve pooling, boundary blocks, BF16 block Top-K, FP32 final Top-K,
    and existing safe key-tail padding. Only query batching changes.
    """

    def select(self, q, k, scales, weights, starts, ends):
        if self.method != 'hisa_b128_m64':
            raise ValueError('Table10HisaSelector is only for hisa_b128_m64')
        rows = int(q.shape[0])
        if not 0 < rows <= 8192:
            raise ValueError('Expected 1..8192 actual query rows')
        # Official coarse scorer processes 128/64=2 queries per tile.
        tile = ((rows + 1)//2)*2
        if tile != self.tile:
            self.tile = tile
            self.fn = None  # Rebuild row-sized buffers/closures.
        return super().select(q, k, scales, weights, starts, ends)


def install(module):
    import torch
    cls = module.SparseAttnIndexer
    if getattr(cls, '_dsv32_ttft_installed', False):
        return
    method = os.environ['DSV32_TTFT_METHOD']
    table10_misa = method == 'misa_h8' and misa_profile() == 'table10'
    table10_hisa = method == 'hisa_b128_m64' and hisa_profile() == 'table10'
    whole_prefill = table10_misa or table10_hisa
    if method not in METHODS:
        raise ValueError(method)
    original = cls.forward_cuda
    selector = None
    buffers = {}
    layers = set()
    shapes = {}
    scheduler_shapes = {}
    runtime_modes = {}
    stats_dir = Path(os.environ['DSV32_TTFT_STATS'])
    stats_dir.mkdir(parents=True, exist_ok=True)
    max_n = int(os.environ.get('DSV32_TTFT_MAX_LEN', '131584'))

    def record(prefix, md):
        changed = prefix not in layers
        layers.add(prefix)
        total_rows = 0
        if not md.prefill.chunks:
            raise RuntimeError('Missing prefill metadata chunks')
        for chunk in md.prefill.chunks:
            n = str(int(chunk.local_total_seq_lens))
            rows = int(chunk.token_end - chunk.token_start)
            seen = shapes.setdefault(n, set())
            changed = changed or rows not in seen
            seen.add(rows)
            total_rows += rows
        seen_total = scheduler_shapes.setdefault(n, set())
        changed = changed or total_rows not in seen_total
        seen_total.add(total_rows)
        mode = module.get_forward_context().cudagraph_runtime_mode
        seen_modes = runtime_modes.setdefault(n, set())
        mode_name = getattr(mode, 'name', str(mode))
        changed = changed or mode_name not in seen_modes
        seen_modes.add(mode_name)
        if changed:
            atomic_json(stats_dir/f'worker_{os.getpid()}.json', {
                'pid':os.getpid(), 'method':method, 'prefill_layers':sorted(layers),
                'query_rows_by_key_length':{n:sorted(rows) for n,rows in shapes.items()},
                'prefill_rows_by_key_length':{n:sorted(rows) for n,rows in scheduler_shapes.items()},
                'runtime_modes_by_key_length':{n:sorted(modes) for n,modes in runtime_modes.items()},
                'indexer_rows':int(os.environ.get('INDEXER_ROWS','512')),
                'misa_pooling':MISA_TABLE10_POOLING if table10_misa else MISA_POOLING,
                'misa_profile':misa_profile(),
                'hisa_profile':hisa_profile(),
                'selector_query_policy':'whole_prefill' if whole_prefill else 'fixed_tile',
                'selector_rows_by_key_length':(
                    {n:sorted(rows) for n,rows in scheduler_shapes.items()} if whole_prefill else
                    {n:sorted({min(int(os.environ.get('INDEXER_ROWS','512')), r) for r in rows})
                     for n,rows in shapes.items()}),
                'decode':'native_exact_dsa', 'scope':'prefill_only'})

    def forward(self, hidden_states, q_quant, k, weights):
        nonlocal selector
        md_all = module.get_forward_context().attn_metadata
        if not isinstance(md_all, dict):
            # Same reserve for every arm during vLLM's memory profiling.
            reserve = torch.empty(512*1024*1024, dtype=torch.uint8, device=hidden_states.device)
            result = original(self, hidden_states, q_quant, k, weights)
            del reserve
            return result
        md = md_all[self.k_cache.prefix]
        if not md.num_prefills:
            # Includes native decode graph capture/replay. No Python-side CUDA reads or IO.
            return original(self, hidden_states, q_quant, k, weights)
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError('TTFT custom prefill must remain eager; use FULL_DECODE_ONLY or eager')
        if md.num_prefills != 1 or md.num_decodes or self.dcp_world_size != 1:
            raise RuntimeError('TTFT adapter requires one prefill request and DCP=1')
        if self.use_fp4_cache or isinstance(q_quant, tuple) or self.topk_tokens != 2048:
            raise RuntimeError('Requires native FP8 V3.2 K=2048')
        record(self.k_cache.prefix, md)  # New layers/shapes only; completed during warmup.
        if method == 'exact_dsa':
            return original(self, hidden_states, q_quant, k, weights)
        if selector is None:
            selector_cls = (Table10MisaSelector if table10_misa else
                            Table10HisaSelector if table10_hisa else Selector)
            selector = selector_cls(method, int(os.environ.get('INDEXER_ROWS','512')))
        cache = self.k_cache.kv_cache
        if not self.skip_k_cache_insert:
            module.ops.indexer_k_quant_and_cache(k[:md.slot_mapping.shape[0]], cache,
                                                md.slot_mapping, self.quant_block_size, self.scale_fmt)
        key = (q_quant.device, q_quant.dtype)
        if key not in buffers:
            buffers[key] = (torch.empty((max_n,128), dtype=q_quant.dtype, device=q_quant.device),
                            torch.empty((max_n,4), dtype=torch.uint8, device=q_quant.device))
        out = self.topk_indices_buffer
        out[:hidden_states.shape[0]].fill_(-1)
        if whole_prefill:
            # Bypass native dense-logits metadata splitting for this opt-in
            # whole-prefill experiment. Gather/preprocess the common prefix
            # once and preserve each query's original causal scoring bounds.
            chunks = md.prefill.chunks
            n, rows = coalesced_prefill_layout(chunks, md.num_prefill_tokens)
            if not 0 < n <= max_n:
                raise RuntimeError(f'Invalid whole-prefill key prefix {n}')
            keys, sf = (x[:n] for x in buffers[key])
            module.ops.cp_gather_indexer_k_quant_cache(cache, keys, sf,
                                                      chunks[0].block_table, chunks[0].local_cu_seq_lens)
            starts = torch.cat([c.cu_seqlen_ks for c in chunks])
            ends = torch.cat([c.cu_seqlen_ke for c in chunks])
            selected = selector.select(q_quant[:rows], keys, sf, weights[:rows], starts, ends)
            out[:rows,:2048].copy_(selected)
            return out
        for chunk in md.prefill.chunks:
            n = int(chunk.local_total_seq_lens)
            if not 0 < n <= max_n:
                raise RuntimeError(f'Invalid single-request key length {n}')
            keys, sf = (x[:n] for x in buffers[key])
            module.ops.cp_gather_indexer_k_quant_cache(cache, keys, sf,
                                                      chunk.block_table, chunk.local_cu_seq_lens)
            lo, hi = chunk.token_start, chunk.token_end
            selected = selector.select(q_quant[lo:hi], keys, sf, weights[lo:hi],
                                       chunk.cu_seqlen_ks, chunk.cu_seqlen_ke)
            out[lo:hi,:2048].copy_(selected)
        return out

    # Same breakable-graph boundary as vLLM's native sparse-indexer op.
    # The function writes self.topk_indices_buffer in-place. Do not capture
    # request-dependent Python metadata or fresh output addresses in a graph.
    from vllm.compilation.breakable_cudagraph import eager_break_during_capture
    cls.forward_cuda = eager_break_during_capture(forward)
    cls._dsv32_ttft_installed = True
    print(f'[dsv32-ttft] {method}: custom eager prefill; native DSA decode; pid={os.getpid()}', flush=True)
