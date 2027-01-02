"""Optional buffered timing trace for the native scan benchmark on macOS."""
import ctypes
import json
import os
import sys
from pathlib import Path
import subprocess
import tempfile
import threading
import time


import torch
from torch.utils._python_dispatch import TorchDispatchMode


class Transfers(TorchDispatchMode):
    """Logical main-thread ATen transfers, excluding shared DLPack views."""
    observes_transfers = True

    def __init__(self):
        super().__init__()
        self.sites = {} if os.getenv('BASICMODEL_TRANSFER_SITES') == '1' else None
        self.take()

    def add(self, source, target, size):
        if source == target or not size:
            return
        if self.sites is not None and 'cpu' in (source, target):
            frame = sys._getframe(1)
            while frame and '/bin/' not in frame.f_code.co_filename:
                frame = frame.f_back
            if frame:
                key = f'{source} {Path(frame.f_code.co_filename).name}:{frame.f_lineno} {frame.f_code.co_name}'
                n, total = self.sites.get(key, (0, 0))
                self.sites[key] = n + 1, total + size
        if source == 'cpu':
            self.counts['uploads'] += 1
            self.counts['upload_bytes'] += size
        elif target == 'cpu':
            self.counts['readbacks'] += 1
            self.counts['readback_bytes'] += size

    def take(self):
        old = getattr(self, 'counts', None)
        if self.sites is not None:
            if old is not None:
                old['sites'] = self.sites
            self.sites = {}
        self.counts = dict(uploads=0, upload_bytes=0, readbacks=0, readback_bytes=0)
        return old

    def __torch_dispatch__(self, op, types, args=(), kwargs=None):
        out = op(*args, **(kwargs or {}))
        if op == torch.ops.aten._local_scalar_dense.default:
            self.add(args[0].device.type, 'cpu', args[0].element_size())
        elif op in (torch.ops.aten._to_copy.default, torch.ops.aten.copy_.default):
            src = args[0] if op == torch.ops.aten._to_copy.default else args[1]
            self.add(src.device.type, out.device.type, out.numel() * out.element_size())
        return out


class Timing:
    def __init__(self, path):
        self.path = path
        self.transfers = Transfers()
        self.brick = -1
        self.events = []
        self.buffers = []
        import mlx.core as mx
        root = Path(mx.__file__).resolve().parent
        with tempfile.TemporaryDirectory() as folder:
            library = Path(folder) / "metal_timing.dylib"
            subprocess.run(["clang++", "-std=c++20", "-fblocks", "-O2", "-dynamiclib",
                            "-I" + str(root / "include"), "-I" + str(root / "include/metal_cpp"),
                            str(Path(__file__).with_name("metal_timing.cpp")), "-L" + str(root / "lib"),
                            "-lmlx", "-framework", "Foundation", "-framework", "Metal",
                            "-Wl,-rpath," + str(root / "lib"), "-o", str(library)], check=True)
            self.lib = ctypes.CDLL(str(library))
        self.lib.sample_buffer.restype = ctypes.c_void_p
        self.lib.read_buffer.argtypes = (ctypes.c_void_p, ctypes.POINTER(ctypes.c_double))
        self.lib.read_buffer.restype = None

    def mark(self, event, **fields):
        if event == "eval_end":
            self.transfers.take()
        if event == "scan_begin":
            self.mark("transfers", **self.transfers.take())
        self.events.append(dict(event=event, brick=self.brick, time_ns=time.perf_counter_ns(),
                                thread=threading.current_thread().name, cpu_ns=time.thread_time_ns(), **fields))

    def sample(self, tick):
        handle = self.lib.sample_buffer()
        if handle:
            self.buffers.append((self.brick, tick, handle))
        self.mark("mlx_submit", tick=tick)

    def collect(self):
        # Called outside timing, after the benchmark's normal synchronization.
        # Sample one real command buffer per submission, never infer busy time
        # from the gaps between them.
        times = (ctypes.c_double * 2)()
        for brick, tick, handle in self.buffers:
            self.lib.read_buffer(handle, times)
            if 0 < times[0] <= times[1]:
                self.events.append(dict(event="metal_sample", brick=brick, tick=tick,
                                        time_ns=round(times[0]*1e9), end_ns=round(times[1]*1e9)))
            else:
                self.mark("metal_timestamp_unavailable", tick=tick)
        self.buffers.clear()

    def close(self):
        self.collect()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("w", buffering=256 * 1024) as out:
            for event in sorted(self.events, key=lambda row: row["time_ns"]):
                out.write(json.dumps(event) + "\n")
        report = gap_report(summarize(self.events))
        if report:
            print('BREAK', json.dumps(report), flush=True)


def gap_report(rows):
    """Descriptive only. Neither interval participates in the speed gate."""
    from statistics import mean
    gaps = [row for row in rows if 'between_scans_cpu_ms' in row]
    if not gaps:
        return {}
    result = dict(gaps=len(gaps), cpu_reference_ms=100)
    for key in ('between_scans_cpu_ms', 'between_scans_ms', 'between_batches_cpu_ms',
                'between_batches_ms', 'readbacks', 'readback_bytes', 'uploads', 'upload_bytes'):
        if all(key in row for row in gaps):
            result[key] = round(mean(row[key] for row in gaps), 2)
    return result


def summarize(events):
    """One row per brick. Hardware starts are samples, eval_end bounds completion."""
    from collections import defaultdict
    bricks = defaultdict(list)
    for event in events:
        if event['brick'] >= 0:
            bricks[event['brick']].append(event)
    previous = None
    for index, group in sorted(bricks.items()):
        t = {e['event']: e['time_ns'] for e in group}
        if 'brick_end' not in t:
            continue
        samples = [e for e in group if e['event'] == 'metal_sample']
        submits = [e for e in group if e['event'] == 'mlx_submit']
        result = dict(brick=index, scan_begin_ns=t['scan_begin'],
                      first_gpu_sample_ns=samples[0]['time_ns'] if samples else None,
                      eval_complete_ns=t['eval_end'])
        cpu = {e['event']: e['cpu_ns'] for e in group if 'cpu_ns' in e}
        if previous is not None:
            for item in group:
                if item['event'] == 'transfers':
                    for key in ('uploads', 'upload_bytes', 'readbacks', 'readback_bytes'):
                        result[key] = item[key]
            result['between_scans_cpu_ms'] = (cpu['scan_begin'] - prior_cpu['eval_end']) / 1e6
            result['between_batches_cpu_ms'] = (cpu['brick_begin'] - prior_cpu['brick_end']) / 1e6
            result['between_scans_ms'] = (t['scan_begin'] - previous['eval_end']) / 1e6
            result['between_batches_ms'] = (t['brick_begin'] - previous['brick_end']) / 1e6
        previous, prior_cpu = t, cpu
        for key, start, stop in (
                ('opening', 'brick_begin', 'record_begin'),
                ('record', 'record_begin', 'record_end'),
                ('bind', 'record_end', 'scan_begin'),
                ('scan', 'scan_begin', 'eval_end'),
                ('before_commit', 'eval_end', 'commit_begin'),
                ('commit', 'commit_begin', 'commit_end'),
                ('after_commit', 'commit_end', 'brick_end'),
                ('worker', 'next_prep_begin', 'next_prep_end')):
            if start in t and stop in t:
                if start in cpu and stop in cpu:
                    result[key + '_cpu_ms'] = (cpu[stop] - cpu[start]) / 1e6
                result[key + '_ms'] = (t[stop] - t[start]) / 1e6
        if 'worker_ms' in result:
            result['sampled_overlap_ms'] = sum(
                max(0, min(e['end_ns'], t['next_prep_end']) -
                    max(e['time_ns'], t['next_prep_begin'])) for e in samples) / 1e6
        # Submission cadence includes host encoding and queue backpressure.
        # The short final group includes the drain. Never call it kernel time.
        last_tick = 0
        groups = {}
        for i, event in enumerate(submits):
            tick = event['tick']
            end = submits[i+1]['time_ns'] if i+1 < len(submits) else t['eval_end']
            groups[f'{last_tick+1}-{tick}'] = (end - event['time_ns']) / (tick - last_tick) / 1e6
            last_tick = tick
        result['submission_ms_per_round'] = groups
        yield result


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=summarize.__doc__)
    parser.add_argument('trace', type=Path)
    with parser.parse_args().trace.open() as source:
        for row in summarize(map(json.loads, source)):
            print(json.dumps(row))
