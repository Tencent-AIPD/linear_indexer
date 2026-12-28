"""Cross-check the new fast proposal analysis against the old 64K implementation."""
import argparse
import json
import shutil
import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from analyze_128k import baseline, metrics, proposal_rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--file', type=Path, required=True)
    ap.add_argument('--scratch', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    with tempfile.TemporaryDirectory(prefix='validate-', dir=a.scratch) as tmp:
        p = Path(tmp)/a.file.parent.name/a.file.name
        p.parent.mkdir()
        shutil.copy2(a.file, p)
        new = proposal_rows(p)
        baseline.MIN_NV = 16385
        original = torch.load
        def safe_load(*args, **kw):
            kw.update(weights_only=True, mmap=True)
            return original(*args, **kw)
        with patch.object(torch, 'load', safe_load):
            old = baseline.process_file(p)
    errors = []
    checks = []
    for arm in new[0]['methods']:
        values = [r['methods'][arm] for r in new if not r['methods'][arm]['saturated']]
        assert old[f'{arm}_n'] == len(values)
        for metric in ('recall', 'iou', 'cost', 'ncand'):
            observed = float(np.mean([v[metric] for v in values]))
            expected = old[f'{arm}_{metric}']
            delta = abs(observed-expected)
            checks.append({'arm': arm, 'metric': metric, 'delta': delta})
            if delta > (1e-4 if metric in ('recall', 'iou') else 1e-6):
                errors.append(checks[-1])
    assert metrics(torch.arange(2048), set(range(2048))) == {'recall': 1., 'iou': 1.}
    assert metrics(torch.arange(2048,4096), set(range(2048))) == {'recall': 0., 'iou': 0.}
    a.out.write_text(json.dumps({'file': str(a.file), 'rows': len(new), 'checks': checks, 'errors': errors}, indent=2))
    print(f'{len(checks)} legacy metric checks, {len(errors)} failures', flush=True)
    if errors:
        raise AssertionError(errors)


if __name__ == '__main__':
    main()
