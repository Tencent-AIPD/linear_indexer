"""Read-only capture progress. Also attaches to already-running old collectors."""
import argparse
import json
import pickletools
import struct
import threading
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from common import load_records, manifest_dataset


def read_positions(path):
    """Read the known first int64 tensor, WITHOUT unpickling/executing anything.

    Fail closed on other layouts. The original hook saves this vector first
    with torch.save's default protocol 2. Other tensors are never materialized.
    """
    with zipfile.ZipFile(path) as archive:
        name = next(n for n in archive.namelist() if n.endswith('/data.pkl'))
        if archive.getinfo(name).file_size > 2*1024*1024:
            raise ValueError('Unexpectedly large capture metadata')
        ops = [(op.name, arg) for op, arg, _ in pickletools.genops(archive.read(name))
               if op.name not in ('BINPUT', 'LONG_BINPUT', 'MEMOIZE', 'FRAME')]
        index = next(i for i, (_, arg) in enumerate(ops) if arg == 'sampled_query_positions')
        part = ops[index+1:index+16]
        fixed = {0: ('GLOBAL', 'torch._utils _rebuild_tensor_v2'), 1: ('MARK', None),
                 2: ('MARK', None), 3: ('BINUNICODE', 'storage'),
                 4: ('GLOBAL', 'torch LongStorage'), 6: ('BINUNICODE', 'cpu'),
                 8: ('TUPLE', None), 9: ('BINPERSID', None),
                 12: ('TUPLE1', None), 14: ('TUPLE1', None)}
        if len(part) != 15 or any(part[i] != v for i,v in fixed.items()):
            raise ValueError('Unrecognized position metadata layout; no pickle execution allowed')
        if part[5][0] != 'BINUNICODE' or not str(part[5][1]).isdigit():
            raise ValueError('Invalid storage key')
        if any(part[i][0] not in ('BININT', 'BININT1', 'BININT2', 'LONG1') for i in (7,10,11,13)):
            raise ValueError('Invalid vector shape metadata')
        count, offset, length, stride = (part[i][1] for i in (7,10,11,13))
        if not (0 <= length <= count <= 4096 and offset == 0 and stride == 1):
            raise ValueError('Position vector must be small and contiguous')
        prefix = name[:-len('data.pkl')]
        storage = prefix+'data/'+part[5][1]
        if archive.getinfo(storage).file_size != count*8:
            raise ValueError('Position storage length mismatch')
        order = archive.read(prefix+'byteorder')
        if order not in (b'little', b'big'):
            raise ValueError('Invalid byte order')
        raw = archive.read(storage)
        values = struct.unpack(('<' if order == b'little' else '>') + f'{count}q', raw)
        return set(values[:length])


def bar(done, total, width=24):
    fraction = min(1., done / max(total, 1))
    n = int(width * fraction)
    return '[' + '#' * n + '-' * (width - n) + f'] {100*fraction:5.1f}%'


class Snapshot:
    def __init__(self, root, record):
        self.directory = Path(root) / record['prompt_id']
        self.expected = set(record['query_positions'])
        self.cache = {}

    def read(self):
        # Bounded parallel metadata I/O avoids serial shared-filesystem latency.
        # No torch import, unpickling, large tensor reads, or CUDA operations.
        def inspect(layer):
            path = self.directory / f'layer_{layer:03d}.csa.rank000.pt'
            try:
                stat = path.stat()
                signature = (stat.st_ino, stat.st_size, stat.st_mtime_ns)
                cached = self.cache.get(layer)
                if cached is None or cached[0] != signature:
                    positions = read_positions(path)
                    count = len(positions & self.expected)
                    self.cache[layer] = (signature, count)
                return self.cache[layer][1], 0
            except FileNotFoundError:
                return 0, 0
            except Exception:
                # Files are atomically replaced by the hook. A transient read
                # failure is retried next time and not counted as completion.
                return self.cache.get(layer, (None, 0))[1], 1
        with ThreadPoolExecutor(max_workers=4) as pool:
            results = list(pool.map(inspect, range(61)))
        counts = [r[0] for r in results]
        errors = sum(r[1] for r in results)
        return {'rows': sum(counts), 'total': 61*len(self.expected),
                'layers': sum(c == len(self.expected) for c in counts),
                'min_rows': min(counts), 'max_rows': max(counts),
                'queries': len(self.expected), 'read_errors': errors}


def line(state, label, elapsed):
    text = (f'[capture {label}] {bar(state["rows"], state["total"])} '
            f'samples {state["rows"]}/{state["total"]} | '
            f'layers with all samples {state["layers"]}/61 | '
            f'rows/layer {state["min_rows"]}-{state["max_rows"]}/{state["queries"]} | '
            f'watch elapsed {int(elapsed)}s')
    if state['read_errors']:
        text += f' | read retries {state["read_errors"]}'
    return text


class CaptureProgress:
    """Nonfatal, throttled background display for future capture runs."""
    def __init__(self, root, record, label, interval=10):
        self.snapshot = Snapshot(root, record)
        self.label = label
        self.interval = interval
        self.stop = threading.Event()
        self.thread = None

    def __enter__(self):
        if self.interval <= 0:
            return self
        self.thread = threading.Thread(target=self._watch, daemon=True)
        self.thread.start()
        return self

    def _watch(self):
        start = time.monotonic()
        while not self.stop.is_set():
            try:
                state = self.snapshot.read()
                if not self.stop.is_set():
                    print(line(state, self.label, time.monotonic()-start), flush=True)
            except Exception as exc:
                print(f'[progress unavailable] {type(exc).__name__}: {exc}', flush=True)
            if self.stop.wait(self.interval):
                break

    def __exit__(self, *args):
        self.stop.set()
        if self.thread is not None:
            self.thread.join(timeout=2)


def verify_progress(label):
    def callback(done, total):
        if done == 1 or done % 5 == 0 or done == total:
            print(f'[verify {label}] {bar(done, total)} layers {done}/{total}', flush=True)
    return callback


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--capture-dir', type=Path, required=True,
                    help='runs/TIMESTAMP_MODE/captures (not its parent)')
    ap.add_argument('--interval', type=float, default=10)
    ap.add_argument('--once', action='store_true')
    a = ap.parse_args()
    if a.interval <= 0:
        ap.error('--interval must be positive')
    manifest_path = a.capture_dir/'manifest.json'
    manifest = json.loads(manifest_path.read_text())
    records = load_records(manifest_dataset(manifest, a.capture_dir), manifest.get('max_prompts'))
    snapshots = {r['prompt_id']: Snapshot(a.capture_dir, r) for r in records}
    start = time.monotonic()
    print('Read-only monitor; sample progress is NOT elapsed-time progress. '
          'Sample counts track saved data only; generation and verification are separate stages.', flush=True)
    while True:
        manifest = json.loads(manifest_path.read_text())
        stage = manifest['status']
        done = len(manifest.get('verified_prompts', []))
        print(f'[run] stage={stage} | verified prompts {done}/{len(records)}', flush=True)
        pid = manifest.get('current_prompt')
        if pid in snapshots:
            print(line(snapshots[pid].read(), pid, time.monotonic()-start), flush=True)
        if a.once or stage in ('complete', 'failed'):
            break
        time.sleep(a.interval)
    if stage == 'failed':
        print('Capture failed; inspect run.log and manifest.error. This monitor did not modify the run.')
        raise SystemExit(1)


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print('\nMonitor stopped; capture is unaffected.')
