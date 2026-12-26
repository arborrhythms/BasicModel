"""Optional buffered timing trace for the native scan benchmark on macOS."""
import ctypes
import json
from pathlib import Path
import subprocess
import tempfile
import threading
import time


class Timing:
    def __init__(self, path):
        self.path = path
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
        if previous is not None:
            result['between_scans_ms'] = (t['scan_begin'] - previous['eval_end']) / 1e6
            result['between_batches_ms'] = (t['brick_begin'] - previous['brick_end']) / 1e6
        previous = t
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
