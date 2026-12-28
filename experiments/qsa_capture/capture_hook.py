"""Read-only taps of production QSA inputs, native logits and selected indices.

Rank 0 only, one request, chunked eager prefill. Original kernels are called
unchanged; captured scores are copied before the logits workspace is reused.
"""
from __future__ import annotations
from contextvars import ContextVar
import functools
import inspect
import json
import os
from pathlib import Path

_context = ContextVar('qsa_capture_context', default=None)


def gather_keys(cache, table, count):
    import torch
    if cache.ndim != 4 or cache.shape[2:] != (1, 128) or table.shape[0] != 1:
        raise ValueError('Unexpected native QSA cache layout / multiple requests')
    logical = torch.arange(count, device=cache.device)
    pages = table[0].index_select(0, logical // cache.shape[1]).long()
    if (pages < 0).any() or (pages >= cache.shape[0]).any():
        raise ValueError('Invalid physical page table')
    # BF16 is the enforced capture dtype; no conversion before reading cache.
    return cache[pages, logical % cache.shape[1], 0, :]


def install(module):
    import torch
    from common import runtime_info, check_chunk
    if getattr(module, '_qsa_capture_installed', False):
        return
    runtime_info()  # Fail closed on source/version drift, independently in each worker.
    from vllm.models.qwen4_exp.nvidia.ops import qsa_indexer as ops
    original_forward = module.QSAIndexer.forward
    original_select = ops.qsa_select_paged_prefill
    original_logits = ops._prefill_logits
    select_signature = inspect.signature(original_select)
    logits_signature = inspect.signature(original_logits)

    @functools.wraps(original_logits)
    def logits(*args, **kwargs):
        result = original_logits(*args, **kwargs)
        ctx = _context.get()
        if ctx is not None and ctx.get('select') is not None:
            b = logits_signature.bind(*args, **kwargs).arguments
            offset, count = b['query_offset'], b['num_queries']
            for row in ctx['select']['rows']:
                if offset <= row < offset + count:
                    visible = int(ctx['select']['visible_cpu'][row])
                    ctx['select']['scores'][row] = result[row-offset, :visible].detach().float().cpu().clone()
        return result

    @functools.wraps(original_select)
    def select(*args, **kwargs):
        ctx = _context.get()
        if ctx is None:
            return original_select(*args, **kwargs)
        b = select_signature.bind(*args, **kwargs).arguments
        if ctx.get('select') is not None:
            raise RuntimeError('Unexpected multiple prefill selector calls')
        positions = ctx['positions']
        if len(positions) != b['q'].shape[0] or b['page_table'].shape[0] != 1:
            raise RuntimeError('Capture supports one prefill request only')
        selected = [i for i, p in enumerate(positions.tolist()) if p in ctx['wanted']]
        if not selected:
            return original_select(*args, **kwargs)
        if b['q'].dtype != torch.bfloat16 or b['k_cache'].dtype != torch.bfloat16:
            raise RuntimeError('This protocol requires BF16 indexer Q/K (weight FP8 is independent)')
        visible_cpu = b['visible_blocks'].detach().cpu().long()
        if not torch.equal(visible_cpu, (positions+1)//b['compress_ratio']):
            raise RuntimeError('QSA query positions do not match native block visibility')
        state = dict(rows=selected, visible_cpu=visible_cpu, scores={})
        ctx['select'] = state
        result = original_select(*args, **kwargs)
        if set(state['scores']) != set(selected):
            raise RuntimeError('Missing native logits; hook did not intercept all sampled rows')
        idx = torch.tensor(selected, device=b['q'].device, dtype=torch.long)
        nkeys = int(visible_cpu[selected].max())
        scores = torch.full((len(selected), nkeys), float('-inf'))
        for j, row in enumerate(selected):
            scores[j, :len(state['scores'][row])] = state['scores'][row]
        state['capture'] = dict(
            schema=1, run_id=ctx['control']['run_id'], prompt_id=ctx['control']['prompt_id'],
            layer=ctx['layer'], prefix=ctx['prefix'], rank=0,
            positions=positions[selected], visible_blocks=visible_cpu[selected],
            q=b['q'].index_select(0, idx).detach().cpu().clone(),
            keys=gather_keys(b['k_cache'], b['page_table'], nkeys).detach().cpu().clone(),
            native_scores=scores,
            native_blocks=b['block_indices'].index_select(0, idx).detach().cpu().clone(),
            token_topk=b['token_topk'], compress_ratio=b['compress_ratio'],
            score_scale_note='vLLM native unscaled sum_h ReLU(q_h dot k); common positive scale does not affect ranking',
        )
        return result

    @functools.wraps(original_forward)
    def forward(self, *args, **kwargs):
        if torch.distributed.is_initialized() and torch.distributed.get_rank() != 0:
            return original_forward(self, *args, **kwargs)
        control_path = os.environ.get('QSA_CAPTURE_CONTROL')
        control = json.loads(Path(control_path).read_text()) if control_path else {}
        if not control.get('enabled'):
            return original_forward(self, *args, **kwargs)
        metadata = self._metadata()
        if metadata is None:
            raise RuntimeError('Enabled capture received profiling/no metadata')
        raw, compressed = metadata
        if compressed.num_decode_tokens or compressed.block_table.shape[0] != 1 or self.skip_topk:
            raise RuntimeError('Only non-speculative single-request prefill capture is supported')
        ctx = dict(control=control, wanted=set(control['query_positions']), layer=int(self.layer_id),
                   prefix=self.prefix, positions=compressed.logical_positions[:raw.num_actual_tokens].detach().cpu().long())
        token = _context.set(ctx)
        try:
            result = original_forward(self, *args, **kwargs)
            state = ctx.get('select')
            if state is not None:
                c = state['capture']
                idx = torch.tensor(state['rows'], device=result[0].device)
                c['native_tokens'] = result[0].index_select(0, idx).detach().cpu().clone()
                check_chunk(c)
                directory = Path(control['output']) / control['prompt_id']
                directory.mkdir(parents=True, exist_ok=True)
                path = directory / f'L{self.layer_id:03d}_p{int(c["positions"][0]):06d}_{int(c["positions"][-1]):06d}.pt'
                if path.exists():
                    raise FileExistsError(f'Refusing to overwrite capture: {path}')
                tmp = path.with_suffix('.tmp')
                torch.save(c, tmp)
                tmp.replace(path)
                print(f'[QSA capture] {path.name}: {len(idx)} rows, {len(c["keys"])} keys', flush=True)
            return result
        finally:
            _context.reset(token)

    ops._prefill_logits = logits
    ops.qsa_select_paged_prefill = select
    module.QSAIndexer.forward = forward
    module._qsa_capture_installed = True
