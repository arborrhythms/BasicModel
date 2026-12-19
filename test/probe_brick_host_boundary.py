"""Fail on a host read during a measured training brick.

Forward arguments to bench_sentence_speed.py, or pass --tree-pump to run
bench_tree_pump.py with its own arguments. Use --cpu-shortcuts
only for the separate CPU schedule diagnostic. For MPS Inductor,
--aten-census observes runtime operators without changing Dynamo guards.
Add --queue-audit to require zero producer reads and one asynchronous delivery.
Add --solve-audit to guard every full training batch including admission.
Use --decomposition-audit on CPU or MPS to count the custom Jacobi path.
The native audit requires Python 3.12 or newer, the Xcode command line tools and a release build of PyTorch.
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


def native_observer(directory, *, metal=True):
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
    if not metal:
        return observer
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


@contextmanager
def solver_audit(observer):
    """Count native factorization and iterative code, even via imported aliases."""
    import ctypes
    import inspect
    import torch
    import Layers
    import SigmaPi4
    from Models import BasicModel
    observer.solver_count.restype = ctypes.c_long
    observer.begin_solver_audit()
    try:
        unit = torch.eye(2, device='cpu')
        torch.linalg.solve(unit, unit)
        torch.linalg.svdvals(unit)
    finally:
        observer.end_solver_audit()
    if not all(observer.solver_count(i) for i in range(2)):
        raise RuntimeError('ATen failed to detect the control solve and SVD')

    mon = sys.monitoring
    tool = next(i for i in range(5, -1, -1) if mon.get_tool(i) is None)
    mon.use_tool_id(tool, 'BasicModel solver audit')
    seen = []
    batches = []
    codes = set()
    def record(code, offset):
        seen.append(code.co_qualname)

    original = BasicModel.runBatch
    running = False
    def counts():
        return (observer.solver_count(0), len(seen), observer.solver_count(1))

    def audited(model, *args, **kwargs):
        nonlocal running
        if not running:
            seen.clear()
            observer.begin_solver_audit()
            running = True
        before = counts()
        result = original(model, *args, **kwargs)
        change = tuple(end - start for end, start in zip(counts(), before))
        print('Full batch direct / iterative / native decompositions', *change, flush=True)
        if any(change):
            raise AssertionError((change, set(seen)))
        batches.append(change)
        return result

    try:
        mon.register_callback(tool, mon.events.PY_START, record)
        watched = ('cgls_solve_free', 'linear_cgls_solve_free', '_cgls_linear_no_grad',
                   '_cg_spd_linear_no_grad', 'householder_masked_pcg', 'unit_solve',
                   'unit_triangular_inverse', '_solve_ldu', '_solve_reverse')
        for mod in (Layers, SigmaPi4):
            for obj in [mod] + [cls for cls in vars(mod).values()
                                if inspect.isclass(cls) and cls.__module__ == mod.__name__]:
                for name in watched:
                    func = vars(obj).get(name)
                    if inspect.isfunction(func):
                        codes.add(inspect.unwrap(func).__code__)
        for code in codes:
            mon.set_local_events(tool, code, mon.events.PY_START)
        with patch.object(BasicModel, 'runBatch', audited):
            yield
        if running and any(counts()):
            raise AssertionError(('post-initialization calls including consolidation', counts(), set(seen)))
        if len(batches) < 2:
            raise AssertionError('expected at least warmup and steady training batches')
    finally:
        if running:
            observer.end_solver_audit()
        for code in codes:
            mon.set_local_events(tool, code, 0)
        mon.register_callback(tool, mon.events.PY_START, None)
        mon.free_tool_id(tool)


@contextmanager
def decomposition_audit(*, local_only=False):
    """Include preparation, learning, admission and work between bricks.

    A Python profile hook at the actual rotation routine catches aliases
    and the eager body of a compiled custom op. Initialization is reported
    separately, never exempt the first training batch.
    """
    import SigmaPiOperator
    from Models import BasicModel
    mon = sys.monitoring
    tool = next(i for i in range(5, -1, -1) if mon.get_tool(i) is None)
    mon.use_tool_id(tool, 'BasicModel decomposition audit')
    code = SigmaPiOperator._basis.__code__
    view_code = SigmaPiOperator.row_inverse.__code__
    views = 0
    calls = 0
    started = None
    batches = 0
    def enter(code, offset):
        nonlocal calls, views
        if code is view_code:
            views += 1
        else:
            calls += 1
    original = BasicModel.runBatch
    def audited(model, *args, **kw):
        nonlocal batches, started
        if local_only and not getattr(model, 'no_backprop', False):
            return original(model, *args, **kw)
        if started is None:
            started = calls
            print('Initialization Jacobi calls', started, flush=True)
        before, before_views = calls, views
        result = original(model, *args, **kw)
        batches += 1
        print('Full batch Jacobi calls', calls - before, 'row inverse calls', views - before_views, flush=True)
        return result
    try:
        mon.register_callback(tool, mon.events.PY_START, enter)
        mon.set_local_events(tool, code, mon.events.PY_START)
        mon.set_local_events(tool, view_code, mon.events.PY_START)
        with patch.object(BasicModel, 'runBatch', audited):
            yield
        if local_only and started is None:
            return
        if batches < 2:
            raise AssertionError('expected warmup and steady batches')
        if calls != started:
            raise AssertionError(f'{calls-started} Jacobi calls after initialization')
    finally:
        mon.set_local_events(tool, code, 0)
        mon.set_local_events(tool, view_code, 0)
        mon.register_callback(tool, mon.events.PY_START, None)
        mon.free_tool_id(tool)


@contextmanager
def queue_audit(observer):
    """Measure the consumer independently, including the actual MPS copy."""
    from time import perf_counter_ns
    from BreakPacket import _Delivery
    submit, receive = _Delivery.prefetch, _Delivery.values
    transfers = []
    def prefetch(delivery):
        census = HostReads()
        with runtime_reads(census, observer) if observer else nullcontext():
            start = perf_counter_ns()
            submit(delivery)
            end = perf_counter_ns()
        if observer and (census.count() != 1 or census.reads['brick', 'ATen', 'copy_to_cpu'] != 1):
            raise AssertionError(('expected one queued device copy', census.reads))
        if delivery.payload.device.type in ('mps', 'cuda') and delivery.ready is None:
            raise AssertionError('missing asynchronous completion event')
        transfers.append((id(delivery), start, end))
    def values(delivery):
        if not transfers or transfers[0][0] != id(delivery):
            raise AssertionError('synchronous or out-of-order delivery')
        _, start, end = transfers.pop(0)
        wait = perf_counter_ns()
        data = receive(delivery)
        done = perf_counter_ns()
        print('Queued delivery bytes / submit ms / interval ms / wait+decode ms',
              delivery.payload.nbytes, (end-start)/1e6, (wait-end)/1e6, (done-wait)/1e6)
        return data
    with patch.object(_Delivery, 'prefetch', prefetch), patch.object(_Delivery, 'values', values):
        yield
    if transfers:
        raise AssertionError('undrained device queue')


def main():
    queued = '--queue-audit' in sys.argv
    if queued:
        sys.argv.remove('--queue-audit')
    check_frames = '--decomposition-audit' in sys.argv
    if check_frames:
        sys.argv.remove('--decomposition-audit')
    tree = '--tree-pump' in sys.argv
    if tree:
        sys.argv.remove('--tree-pump')
        import bench_tree_pump
    aten = '--aten-census' in sys.argv
    if aten:
        sys.argv.remove('--aten-census')
    audit = '--solve-audit' in sys.argv
    if audit:
        sys.argv.remove('--solve-audit')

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
        submitted = self.enqueued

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
        if queued and (self.enqueued != submitted + 1 or census.reads):
            raise AssertionError(('expected one queued packet and no producer reads', census.reads))
        counts.append(census)
        print('Reads before / at / after packet', *(census.count(p) for p in ('brick', 'packet', 'after')))
        for site, n in census.reads.most_common():
            print(n, *site)

    with TemporaryDirectory() as output, patch.object(BreakPacket, 'brick', measured):
        observer = native_observer(output) if aten else None
        solver = observer if aten else native_observer(output, metal=False) if audit else None
        args = list(sys.argv)
        defaults = () if tree else (('--output', output), ('--mode', 'steady'))
        for key, value in defaults:
            if not any(arg == key or arg.startswith(key + '=') for arg in args):
                args.extend((key, value))
        with patch.object(sys, 'argv', args), (solver_audit(solver) if audit else nullcontext()):
            benchmark = bench_tree_pump if tree else bench_sentence_speed
            with decomposition_audit(local_only=not check_frames) if check_frames or audit else nullcontext():
                with queue_audit(observer) if queued else nullcontext():
                    benchmark.main()
    if not counts:
        raise AssertionError('No training brick measured after warmup')
    for census in counts:
        census.assert_boundary()


if __name__ == '__main__':
    main()
