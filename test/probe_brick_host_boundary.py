"""Fail on a host read during a measured training brick.

Forward arguments to bench_sentence_speed.py, or pass --tree-pump to run
bench_tree_pump.py with its own arguments. Use --cpu-shortcuts
only for the separate CPU schedule diagnostic. For MPS Inductor,
--aten-census observes runtime operators without changing Dynamo guards.
It requires the Xcode command line tools and a release build of PyTorch.
The default follows accelerator rules on CPU. No parameters or optimizer
choices are changed by this probe.
"""
from contextlib import contextmanager, nullcontext
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

from BreakPacket import BreakPacket
from HostReads import HostReads, accelerator_rules
import bench_sentence_speed


def metal_observer(directory):
    import ctypes
    from pathlib import Path
    import subprocess
    import torch

    root = Path(torch.__file__).parent
    source = Path(__file__).with_name('brick_transfers.cpp')
    library = Path(directory) / 'brick_transfers.dylib'
    subprocess.run(['clang++', '-O2', '-DNDEBUG', '-std=c++20', '-dynamiclib',
                    f'-I{root}/include', f'-L{root}/lib', f'-Wl,-rpath,{root}/lib',
                    '-ltorch_cpu', '-lc10', str(source), '-o', str(library)], check=True)
    observer = ctypes.CDLL(str(library))
    observer.read_count.restype = ctypes.c_long
    # Fail closed if this version of ATen stops reporting native reads.
    sample = torch.ones(2, device='mps')
    check = HostReads()
    with runtime_reads(check, observer):
        sample.tolist()
        observer.set_phase(1)
        sample[0].item()
        observer.set_phase(2)
        sample.nonzero()
    for phase, kind in zip(('brick', 'packet', 'after'),
                           ('copy_to_cpu', 'scalar', 'data_dependent_size'), strict=True):
        if not check.reads[phase, 'ATen', kind]:
            raise RuntimeError(f'MPS census did not detect {kind}')
    return observer


@contextmanager
def runtime_reads(census, observer):
    observer.start_observing()
    try:
        yield
    finally:
        observer.stop_observing()
    for phase, label in enumerate(('brick', 'packet', 'after')):
        for kind, name in enumerate(('copy_to_cpu', 'scalar', 'data_dependent_size')):
            count = observer.read_count(phase, kind)
            if count:
                census.reads[label, 'ATen', name] = count


def main():
    tree = '--tree-pump' in sys.argv
    if tree:
        sys.argv.remove('--tree-pump')
        import bench_tree_pump
    aten = '--aten-census' in sys.argv
    if aten:
        sys.argv.remove('--aten-census')
    cpu = '--cpu-shortcuts' in sys.argv
    if cpu:
        sys.argv.remove('--cpu-shortcuts')
    original, read = BreakPacket.brick, BreakPacket.read
    counts = []
    warm = True

    @contextmanager
    def measured(self, streams, device):
        nonlocal warm
        if self.device is not None or self.eager:
            with original(self, streams, device):
                yield self
            return
        if warm:
            warm = False
            with original(self, streams, device):
                yield self
            return
        census = HostReads()

        def transfer():
            if observer:
                observer.set_phase(1)
            census.phase = 'packet'
            try:
                return read(self)
            finally:
                if observer:
                    observer.set_phase(2)
                census.phase = 'after'

        if observer and not str(device).startswith('mps'):
            raise ValueError('--aten-census requires MPS')
        reads = runtime_reads(census, observer) if observer else census
        with patch.object(self, 'read', transfer), (nullcontext() if cpu else accelerator_rules()), reads:
            with original(self, streams, device):
                yield self
        counts.append(census)
        print('Reads before / at / after packet', *(census.count(p) for p in ('brick', 'packet', 'after')))
        for site, n in census.reads.most_common():
            print(n, *site)

    with TemporaryDirectory() as output, patch.object(BreakPacket, 'brick', measured):
        observer = metal_observer(output) if aten else None
        args = list(sys.argv)
        defaults = () if tree else (('--output', output), ('--mode', 'steady'))
        for key, value in defaults:
            if not any(arg == key or arg.startswith(key + '=') for arg in args):
                args.extend((key, value))
        with patch.object(sys, 'argv', args):
            benchmark = bench_tree_pump if tree else bench_sentence_speed
            benchmark.main()
    if not counts:
        raise AssertionError('No training brick measured after warmup')
    for census in counts:
        census.assert_boundary()


if __name__ == '__main__':
    main()
