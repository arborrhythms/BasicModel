"""One private CPU admission in flight, one live training transaction.

The worker owns the producer cursor while its future is outstanding. It never
receives a model, an open packet, a live ring or accelerator storage. Only the
owner binds the resulting programs to committed tensors.
"""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import partial
import time

import torch


def layout(values):
    return tuple((x.shape, x.stride(), x.dtype, x.device) for x in values)


def record(fn, specs):
    """Trace pure tensor bookkeeping on meta with the worker's dispatch stack."""
    from MLXTraining import Page
    args = tuple(torch.empty_strided(shape, stride, dtype=dtype, device='meta')
                 for shape, stride, dtype, _ in specs)
    page = Page(None, resident=True)
    with page:
        for arg in args:
            page.node(arg)
        result = fn(*args)
        page.graph.output(tuple(page.node(x) for x in result) if isinstance(result, tuple)
                          else page.node(result))
    if page.written or page.draws or len(page.inputs) != len(args):
        raise ValueError('admission must be pure, with explicit tensor inputs')
    # Factory instructions were recorded on meta. Target the actual queue
    # only when the owner calls the resulting FX module after commit.
    for i, item in enumerate(page.graph.slots):
        if item is not None:
            op, a, kw = item
            if kw and kw.get('device') == torch.device('meta'):
                page.graph.slots[i] = op, a, dict(kw, device=specs[0][-1])
    return page.graph.module()


@dataclass
class Prepared:
    brick: object
    plan: object
    meta: torch.Tensor
    pitch: int
    surfaces: list
    counts: list
    admission: object
    packet: object
    started: float
    finished: float

    def stage(self, replay, page):
        ring = replay.committed
        if ring is None or replay.pending is not None:
            raise RuntimeError('lookahead consumed outside the commit boundary')
        values = (page, self.meta.to(page.device), ring.data, ring.boundary, ring.read,
                  ring.written, ring.stopped, ring.fault)
        data, boundary, written, ok, source = self.admission(*values)
        replay.dynamic = replay.drain_on_first = False
        replay.admitted = None
        replay.pending = ring._replace(data=data, boundary=boundary, written=written), ok
        return source


class Ahead:
    """The current and pending slots exchange ownership at take(), never at launch."""
    def __init__(self, producer, plan_options):
        from InputWorkers import SentenceSlabs
        from data import Data
        self.producer = producer
        self.slabs = None
        workers = producer.workers
        if (workers.device.type == 'mps' and workers.model_transfer
                and getattr(workers.encode, '__func__', None) is Data.stringTensor):
            self.slabs = SentenceSlabs(int(workers.encode.__self__.inputLength))
        self.options = plan_options
        self.pool = ThreadPoolExecutor(1, thread_name_prefix='BrickAdmission')
        self.future = None
        self.program = self.pack = None

    def close(self):
        self.pool.shutdown(wait=True, cancel_futures=True)
        self.future = None

    def submit(self, ring, pack_layout):
        if self.future is not None:
            raise RuntimeError('second outstanding admission')
        specs = layout((ring.data, ring.boundary, ring.read, ring.written, ring.stopped, ring.fault))
        self.future = self.pool.submit(self._prepare, specs, pack_layout)

    def overlap(self, end):
        # Do not wait for a slow delivery or surface a later brick's error here.
        if not self.future.done() or self.future.exception() is not None:
            return 0.
        slot = self.future.result()
        return max(0., min(end, slot.finished) - slot.started) if slot is not None else 0.

    def take(self):
        future, self.future = self.future, None
        return None if future is None else future.result()

    @torch.no_grad()
    def _prepare(self, specs, pack_layout):
        from BasicPercepts import surface_counts
        from BreakPacket import pack_values
        from ContinuousBrick import sentence_metadata, stage_sentences
        from StreamBrick import build_lane_stream_plan
        import DebugTrace
        trace = DebugTrace.timing
        started = time.perf_counter()
        if trace is not None:
            trace.mark("next_prep_begin", target=trace.brick + 1)
        self.producer.fill(slabs=self.slabs)
        if self.producer.pending is None:
            return None
        brick, rows, _ = self.producer.pending
        plan = build_lane_stream_plan(brick, **self.options)
        meta, pitch = sentence_metadata(brick, self.producer.depth, 'cpu')
        surfaces = [s.encode('ascii', 'replace').decode('ascii') for lane in brick.lane_texts for s in lane]
        counts = surface_counts(surfaces)
        # InputWorkers uses its own executor. No transfer or device event
        # is issued by this worker.
        host, _, _ = rows.delivery.result()
        device = specs[0][-1]
        page = host.view(len(brick.lane_texts), self.producer.depth, -1)
        inputs = tuple((*spec[:3], device) for spec in layout((page, meta))) + specs
        if trace is not None:
            trace.mark("next_inputs_ready")
        key = inputs, pitch
        if trace is not None:
            trace.mark('next_fx_begin')
        if self.program is None or self.program[0] != key:
            self.program = key, record(partial(stage_sentences, pitch=pitch), inputs)
        if pack_layout is not None and all(s[-1] == device for s in pack_layout[1]):
            if self.pack is None or self.pack[0] != pack_layout:
                groups, ports = pack_layout
                self.pack = pack_layout, record(partial(pack_values, groups, torch.device('meta')), ports)
        if trace is not None:
            trace.mark("next_fx_end")
            trace.mark("next_prep_end", target=trace.brick + 1)
        return Prepared(brick, plan, meta, pitch, surfaces, counts, self.program[1],
                        self.pack, started, time.perf_counter())
