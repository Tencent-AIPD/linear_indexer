"""Summarize only completed, compatible full runs; flag missing tasks."""
import argparse
import json
from pathlib import Path


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root',type=Path,required=True)
    a=ap.parse_args()
    fingerprint=None
    print('method\trepeat\tLB2 n\tLB2 acc\tRULER 64K\tRULER 128K')
    for p in sorted(a.root.glob('*/manifest.json')):
        m=json.loads(p.read_text())
        if m['status']!='complete':
            print(f'SKIP {p.parent.name}: {m["status"]}')
            continue
        settings=m['settings']
        this=(settings['dataset_sha256'],settings['model_config_sha256'])
        if fingerprint is not None and this!=fingerprint:
            raise ValueError('Do not compare different datasets/checkpoints in one table')
        fingerprint=this
        r=json.loads((p.parent/'summary.json').read_text())
        lb=r.get('longbench2/longbench2/131072',{})
        vals=[]
        for length in (65536,131072):
            item=r.get(f'ruler/macro/{length}',{})
            if item.get('tasks')!=13:
                raise ValueError(f'{p.parent.name}: missing RULER tasks at {length}')
            vals.append(f'{item["score"]:.4f}')
        print(f'{settings["method"]}\t{settings["repeat"]}\t{lb.get("n")}\t{lb.get("score",float("nan")):.4f}\t'+ '\t'.join(vals))


if __name__=='__main__':
    main()
