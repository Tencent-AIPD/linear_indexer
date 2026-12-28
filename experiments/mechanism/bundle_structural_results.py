#!/usr/bin/env python3
"""Read small result JSONs concurrently on the shared filesystem; no raw tensors."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path


def load(path):
    content=path.read_bytes();d=json.loads(content)
    return {k:v for k,v in d.items() if k!='per_query'}|dict(
        filename=path.name,sha256=hashlib.sha256(content).hexdigest())


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--results',type=Path,required=True)
    ap.add_argument('--datasets',nargs='+',default=['pilot','v4diverse','v41'])
    a=ap.parse_args()
    for ds in a.datasets:
        folder=a.results/(ds+'_structure');paths=sorted(folder.glob('prompt_*.json'))
        with ThreadPoolExecutor(16) as pool:records=list(pool.map(load,paths))
        out=folder/'means_bundle.json'
        out.write_text(json.dumps(dict(dataset=ds,files=len(records),captures=records),indent=2,allow_nan=False)+'\n')
        print(ds,len(records),str(out),flush=True)


if __name__=='__main__':main()
