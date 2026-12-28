"""Single-GPU correctness gate against the untimed reference integration.

Tests unaligned key/query lengths, row tiling, stale-cache invalidation,
causal/unique output indices, and agreement with the frozen quality reference.
Does not load model weights or claim end-to-end graph validation.
"""
import argparse
import json
import time
from pathlib import Path

from common import atomic_json, sha, fingerprint, source_hashes, source_paths


def source_signature():
    hashes = source_hashes()
    paths = source_paths()
    for group in ('linear','misa','hisa'):
        hashes.update({f'{group}/{p.name}':sha(p) for p in paths[group].glob('*.py')})
    hashes['vllm/sparse_attn_indexer.py'] = sha(paths['vllm']/'vllm/model_executor/layers/sparse_attn_indexer.py')
    hashes['vllm/mla/indexer.py'] = sha(paths['vllm']/'vllm/v1/attention/backends/mla/indexer.py')
    hashes['vllm/breakable_cudagraph.py'] = sha(paths['vllm']/'vllm/compilation/breakable_cudagraph.py')
    return fingerprint(hashes)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--method',required=True)
    ap.add_argument('--rows',type=int,default=512)
    ap.add_argument('--misa-profile',choices=['causal','table10'],default='causal')
    ap.add_argument('--hisa-profile',choices=['tiled','table10'],default='tiled')
    ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--diagnostic-dir',type=Path)
    a = ap.parse_args()
    import torch
    from quality_reference import Selector as Reference
    from prefill_indexer import (Selector, Table10MisaSelector, Table10HisaSelector,
                                 METHODS, MISA_POOLING, MISA_TABLE10_POOLING)
    if a.method not in METHODS:
        raise ValueError(a.method)
    torch.manual_seed(912)
    table10 = a.method == 'misa_h8' and a.misa_profile == 'table10'
    table10_hisa = a.method == 'hisa_b128_m64' and a.hisa_profile == 'table10'
    class OfficialReference(Reference):
        def _causal_misa_loader(self):
            pass  # Unmodified Table-10 global-block router, tiled oracle.
    ref_cls = OfficialReference if table10 else Reference
    candidate_cls = (Table10MisaSelector if table10 else
                     Table10HisaSelector if table10_hisa else Selector)
    reference, candidate = ref_cls(a.method,128), candidate_cls(a.method,a.rows)
    cases = []
    shapes = [(41,3),(2065,17),(4097,a.rows+1),(12289,17),(12289,17)]
    if table10 or table10_hisa:
        shapes += [(65536,2048),(131072,2048)]
    for n, m in shapes:
        # Last same-shape case uses new random keys: catches stale preprocessing.
        q = torch.randn(m,64,128,device='cuda').to(torch.float8_e4m3fn)
        k = torch.randn(n,128,device='cuda').to(torch.float8_e4m3fn)
        sf = torch.rand(n,device='cuda')+.5
        w = torch.randn(m,64,device='cuda')
        ke = torch.linspace(1,n,m,device='cuda').to(torch.int32)
        ks = torch.zeros_like(ke)
        args = q,k,sf,w,ks,ke
        expected = reference.select(*args).clone()
        actual = candidate.select(*args).clone()
        torch.cuda.synchronize()
        recalls = []
        for row, ref, end in zip(actual,expected,ke.tolist()):
            for selection in (row,ref):
                valid = selection[selection >= 0]
                assert selection.numel() == 2048 and bool((selection >= -1).all())
                assert valid.numel() == min(2048,end)
                assert valid.unique().numel() == valid.numel()
                assert bool((valid < end).all())
            valid = row[row >= 0]
            recall = torch.isin(valid,ref[ref>=0]).float().mean().item()
            recalls.append(recall)
        validation = 'set_agreement'
        verification_path = None
        if min(recalls) < .999:
            failure = {'status':'checking','method':a.method,'misa_profile':a.misa_profile,
                       'hisa_profile':a.hisa_profile,
                       'n':n,'rows':m,'min_set_agreement':min(recalls),
                       'failed_query_rows':[i for i,r in enumerate(recalls) if r < .999],
                       'previous_cases':cases,'source_signature':source_signature(),
                       'torch':torch.__version__,'device':torch.cuda.get_device_name()}
            directory = a.diagnostic_dir or a.output.parent
            path = directory/f'{a.method}_{a.misa_profile}_verification_{time.time_ns()}.json'
            verification_path = str(path)
            directory.mkdir(parents=True,exist_ok=True)
            atomic_json(path,failure)
            print(f'SET CHECK BELOW 0.999: {n=} {m=} min={min(recalls)}; '
                  f'verifying every failing row; report={path}',flush=True)
            tie_verified = False
            if table10:
                try:
                    from check_diagnostics import diagnose_misa, tie_report_passes
                    failure['diagnostics'] = diagnose_misa(torch,reference,candidate,args,expected,actual,recalls,
                                                           all_rows=True)
                    tie_verified = tie_report_passes(failure['diagnostics'],failure['failed_query_rows'])
                except Exception as error:
                    failure['diagnostic_error'] = repr(error)
            failure['status'] = 'passed_exact_cutoff_ties' if tie_verified else 'failed'
            atomic_json(path,failure)
            if not tie_verified:
                print(f'CHECK FAILED: {path}; no pass certificate written',flush=True)
                raise AssertionError((a.method,n,min(recalls),str(path)))
            validation = 'exact_cutoff_ties'
            print(f'TIE CHECK PASSED: all {len(failure["failed_query_rows"])} failing rows have '
                  f'identical routing/scores and valid exact-cutoff selections; report={path}',flush=True)
        cases.append({'n':n,'rows':m,'min_set_agreement':min(recalls),
                      'mean_set_agreement':sum(recalls)/len(recalls),
                      'validation':validation,'verification_report':verification_path})
    result = {'method':a.method,'status':'passed','indexer_rows':a.rows,
              'misa_pooling':MISA_TABLE10_POOLING if table10 else MISA_POOLING,
              'misa_profile':'table10' if table10 else 'causal',
              'hisa_profile':'table10' if table10_hisa else 'tiled',
              'validation_policy':'set agreement >=0.999; MISA table10 may pass exhaustive exact-cutoff tie verification',
              'source_signature':source_signature(), 'torch':torch.__version__,
              'device':torch.cuda.get_device_name(), 'cases':cases}
    a.output.parent.mkdir(parents=True,exist_ok=True)
    atomic_json(a.output,result)
    print(json.dumps(result,indent=2),flush=True)


if __name__ == '__main__':
    main()
