"""MISA exact-cutoff tie verification. Never installed in serving/timing runs."""


def trace_misa_rows(selector, args, row_ids):
    """Replay the ORIGINAL query batch shape; copy only selected rows to CPU.

    Looking at isolated queries would change the very kernel shape under test.
    Wrap the scorer/router calls used by select() instead of recomputing scores
    after Top-K. No extra tensors are retained in the serving implementation.
    """
    rows = int(args[0].shape[0])
    wanted = set(row_ids)
    records, active = {}, {}
    cursor = 0
    old_load = selector.ref._load_sibling_modules
    old_make = selector.ref._make_method

    def loader(*a, **kw):
        modules = old_load(*a, **kw)
        if 'misa_ops' not in modules:
            return modules
        module = modules['misa_ops']
        router = module.block_mqa_attn_return_logits_interface
        scorer = module.misa_mqa_sparse_head_return_logits_interface

        def traced_router(*ra, **rk):
            scores = router(*ra, **rk)
            for global_row, local_row in active.items():
                records.setdefault(global_row,{})['router'] = scores[local_row].detach().float().cpu()
            return scores

        def traced_scorer(*sa, **sk):
            scores = scorer(*sa, **sk)
            q = sk['q'] if 'q' in sk else sa[0]
            weights = sk['weights'] if 'weights' in sk else sa[2]
            for global_row, local_row in active.items():
                record = records.setdefault(global_row,{})
                record['logits'] = scores[local_row].detach().float().cpu()
                record['sparse_q'] = q[local_row].detach().float().cpu()
                record['sparse_weights'] = weights[local_row].detach().float().cpu()
            return scores

        module.block_mqa_attn_return_logits_interface = traced_router
        module.misa_mqa_sparse_head_return_logits_interface = traced_scorer
        return modules

    def make(*a, **kw):
        fn, backend = old_make(*a, **kw)
        def traced_fn():
            nonlocal cursor
            count = int(selector.data['q'].shape[0])
            active.clear()
            active.update({i:i-cursor for i in wanted if cursor <= i < min(cursor+count,rows)})
            out = fn()
            cursor += count
            return out
        return traced_fn, backend

    selector.ref._load_sibling_modules = loader
    selector.ref._make_method = make
    selector.fn = None
    try:
        output = selector.select(*args).detach().cpu()
        return records, output
    finally:
        selector.ref._load_sibling_modules = old_load
        selector.ref._make_method = old_make
        selector.fn = None  # Discard closures containing instrumentation.


def analyze_row(torch, ref_trace, got_trace, ref_ids, got_ids, end, q, weights):
    """Report exact comparisons and margins; no tolerance-based pass override."""
    r = ref_trace['logits'][:end]
    g = got_trace['logits'][:end]
    ref_set = set(ref_ids[ref_ids >= 0].tolist())
    got_set = set(got_ids[got_ids >= 0].tolist())
    lost, added = sorted(ref_set-got_set), sorted(got_set-ref_set)
    k = min(2048,end)
    finite = torch.isfinite(r) & torch.isfinite(g)
    cutoff_r = torch.topk(r,k).values[-1].item()
    cutoff_g = torch.topk(g,k).values[-1].item()
    differing = lost+added
    equal = torch.equal(r,g)

    def head_ids(trace):
        # Recover actual routed heads from the q/weight tensors passed to scorer,
        # rather than re-running Top-8 (which could itself break ties differently).
        matches = ((q[:,None,:] == trace['sparse_q'][None,:,:]).all(-1)
                   & (weights[:,None] == trace['sparse_weights'][None,:]))
        if not bool((matches.sum(0) == 1).all()):
            return None
        return matches.to(torch.int32).argmax(0).tolist()

    rh, gh = head_ids(ref_trace), head_ids(got_trace)
    def valid_topk(scores, raw_ids):
        valid = raw_ids[raw_ids >= 0]
        ids = set(valid.tolist())
        if (raw_ids.numel() != 2048 or bool((raw_ids < -1).any())
                or valid.numel() != k or len(ids) != k
                or any(i < 0 or i >= end for i in ids)
                or not bool(torch.isfinite(scores).all())):
            return False
        index = torch.tensor(sorted(ids),dtype=torch.long)
        mask = torch.ones(end,dtype=torch.bool);mask[index]=False
        return not bool(mask.any()) or bool(scores[index].min() >= scores[mask].max())

    return {
        'visible_keys':end, 'intersection':len(ref_set & got_set),
        'reference_only':lost, 'candidate_only':added,
        'reference_actual_heads':rh, 'candidate_actual_heads':gh,
        'same_head_set':rh is not None and gh is not None and set(rh)==set(gh),
        'same_head_order':rh is not None and rh==gh,
        'router_bitwise_equal':torch.equal(ref_trace['router'],got_trace['router']),
        'router_max_abs_diff':(ref_trace['router']-got_trace['router']).abs().max().item(),
        'logits_bitwise_equal':equal,
        'logits_nonfinite_ref':int((~torch.isfinite(r)).sum()),
        'logits_nonfinite_candidate':int((~torch.isfinite(g)).sum()),
        'logits_max_abs_diff':(r[finite]-g[finite]).abs().max().item() if bool(finite.any()) else None,
        'cutoff_reference':cutoff_r, 'cutoff_candidate':cutoff_g,
        'reference_valid_topk':valid_topk(r,ref_ids),
        'candidate_valid_topk':valid_topk(g,got_ids),
        'exact_cutoff_tie_only':bool(differing) and equal
            and valid_topk(r,ref_ids) and valid_topk(g,got_ids)
            and all(r[i].item()==cutoff_r for i in differing),
        'differing_scores':[{'key':i,'reference':r[i].item() if 0 <= i < end else None,
                            'candidate':g[i].item() if 0 <= i < end else None} for i in differing],
    }


def tie_report_passes(report, required_rows):
    """Fail closed on missing, duplicate, sampled or incompletely checked rows."""
    rows = report.get('rows',[])
    ids = [r.get('query_row') for r in rows]
    required = set(required_rows)
    if (not required or len(ids) != len(required) or set(ids) != required
            or report.get('failed_rows') != len(required)
            or report.get('traced_rows') != len(required)):
        return False
    flags = ('same_head_set','same_head_order','router_bitwise_equal',
             'logits_bitwise_equal','reference_valid_topk','candidate_valid_topk',
             'exact_cutoff_tie_only','repeat_reference_valid_topk','repeat_candidate_valid_topk')
    return all(all(row.get(flag) is True for flag in flags)
               and row.get('logits_nonfinite_ref') == 0
               and row.get('logits_nonfinite_candidate') == 0 for row in rows)


def diagnose_misa(torch, reference, candidate, args, expected, actual, recalls, all_rows=False):
    bad = [i for i,r in enumerate(recalls) if r < .999]
    chosen = sorted(bad,key=lambda i:recalls[i])
    if not all_rows:
        chosen = chosen[:16]
    report = {'failed_rows':len(bad),'traced_rows':len(chosen),'rows':[]}
    q, _, _, weights, _, ends = args
    # Bound CPU score storage, not coverage: every required row is checked.
    # Each replay still uses the ORIGINAL full query batch shape.
    for start in range(0,len(chosen),16):
        batch = chosen[start:start+16]
        ref_traces, ref_repeat = trace_misa_rows(reference,args,batch)
        got_traces, got_repeat = trace_misa_rows(candidate,args,batch)
        for i in batch:
            extra = (int(ends[i]), q[i].float().bfloat16().float().cpu(), weights[i].bfloat16().float().cpu())
            row = analyze_row(torch,ref_traces[i],got_traces[i],expected[i].cpu(),actual[i].cpu(),*extra)
            repeated = analyze_row(torch,ref_traces[i],got_traces[i],ref_repeat[i],got_repeat[i],*extra)
            row.update(query_row=i,set_agreement=recalls[i],
                       repeat_reference_valid_topk=repeated['reference_valid_topk'],
                       repeat_candidate_valid_topk=repeated['candidate_valid_topk'],
                       reference_repeat_same_set=torch.equal(ref_repeat[i].sort().values,expected[i].cpu().sort().values),
                       candidate_repeat_same_set=torch.equal(got_repeat[i].sort().values,actual[i].cpu().sort().values))
            report['rows'].append(row)
        del ref_traces, got_traces, ref_repeat, got_repeat
    return report
