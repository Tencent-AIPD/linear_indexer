"""Stage inputs on the GPU node and export only completed runs. Never deletes sources."""
import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from common import atomic_json, sha256


def inventory(root):
    return {str(p.relative_to(root)): p.stat().st_size for p in root.rglob('*') if p.is_file()}


def checked_copy(source, target, helper):
    expected = inventory(source)
    if not expected:
        raise ValueError(f'No input files: {source}')
    subprocess.run([sys.executable, str(helper), '-s', str(source), '-t', str(target)], check=True)
    # An external helper prints errors but may exit 0. Independently verify
    # every expected relative filename/size before declaring success.
    actual = inventory(target)
    if any(actual.get(k) != v for k, v in expected.items()):
        raise RuntimeError(f'Incomplete copy to {target}; partial data retained, source untouched')


def prepare(out, source_root, helper):
    out.mkdir(parents=True, exist_ok=True)
    destination = out/'sources'
    if destination.exists():
        manifest = json.loads((destination/'source_manifest.json').read_text())
        if any(not (destination/k).is_file() or (destination/k).stat().st_size != size
               or sha256(destination/k) != manifest['sha256'][k]
               for k, size in manifest['files'].items()):
            raise ValueError('Local input cache is incomplete; use a fresh OUT')
        print(f'Reusing local sources: {destination}', flush=True)
        return
    stage = Path(tempfile.mkdtemp(prefix='.sources-copy-', dir=out))
    # The helper accepts directories only. Copy the single archive directly;
    # use the requested helper for the tree of MATH parquet files.
    shutil.copy2(source_root/'longbench_data.zip', stage/'longbench_data.zip')
    checked_copy(source_root/'math_hendrycks', stage/'math_hendrycks', helper)
    hashes = {}
    for relative in inventory(stage):
        digest = sha256(stage/relative)
        if digest != sha256(source_root/relative):
            raise ValueError(f'Source staging hash mismatch: {relative}')
        hashes[relative] = digest
    atomic_json(stage/'source_manifest.json', {'source_root': str(source_root),
                                             'files': inventory(stage), 'sha256': hashes})
    stage.rename(destination)
    print(f'Sources staged on GPU local disk: {destination}', flush=True)


def export_run(run, target, helper):
    run, target = run.resolve(), target.resolve()
    if target == run or run in target.parents or target in run.parents:
        raise ValueError('Source and target must be separate, non-nested directories')
    if target.exists():
        raise FileExistsError(f'Export target exists; choose a new TARGET: {target}')
    manifest = json.loads((run/'captures/manifest.json').read_text())
    verification = json.loads((run/'captures/verification.json').read_text())
    if manifest['status'] != 'complete' or verification['status'] != 'verified':
        raise ValueError('Only a completed, verified run may be exported')
    dataset = Path(manifest['dataset'])
    if sha256(dataset) != manifest['dataset_sha256']:
        raise ValueError('Dataset provenance mismatch')
    before = inventory(run)
    target.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=f'.{target.name}.copy-', dir=target.parent))
    checked_copy(run, stage, helper)
    if inventory(run) != before:
        raise RuntimeError('Source changed during export; partial copy retained, not published')
    (stage/'data').mkdir(exist_ok=True)
    shutil.copy2(dataset, stage/'data'/dataset.name)
    shutil.copy2(dataset.with_suffix('.manifest.json'), stage/'data'/dataset.with_suffix('.manifest.json').name)
    atomic_json(stage/'export_manifest.json', {'source_run': str(run),
                                             'dataset_relative': 'data/'+dataset.name,
                                             'copy_validation': 'file names and byte sizes; not full tensor checksums',
                                             'source_retained': True})
    stage.rename(target)
    print(f'Export verified (file sizes): {target}\nLocal source retained: {run}', flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('mode', choices=['prepare', 'export'])
    ap.add_argument('--out', type=Path, default=Path(__file__).resolve().parents[2] / 'runs/cap32')
    ap.add_argument('--source-root', type=Path)
    ap.add_argument('--copy-helper', type=Path, required=True)
    ap.add_argument('--run-dir', type=Path)
    ap.add_argument('--target', type=Path)
    a = ap.parse_args()
    if a.mode == 'prepare':
        if a.source_root is None:
            ap.error('prepare requires --source-root')
        prepare(a.out, a.source_root, a.copy_helper)
    else:
        if a.run_dir is None or a.target is None:
            ap.error('export requires --run-dir and --target')
        export_run(a.run_dir, a.target, a.copy_helper)


if __name__ == '__main__':
    main()
