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
