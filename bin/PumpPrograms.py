"""Three separately compiled tensor programs for a sentence-ring transaction.

The packet and its publication callbacks belong to the enclosing transaction.
The round VM binds live tensor ports and issues no scalar predicates.
An optional Python adapter dispatches precompiled Inductor regions.
"""
import hashlib
import os
import weakref
from collections import OrderedDict
from contextvars import ContextVar

import torch
from torch.utils._python_dispatch import TorchDispatchMode, _get_current_dispatch_mode, _pop_mode_temporarily
from torch.utils._pytree import tree_flatten, tree_unflatten


# Dynamo cannot run a fullgraph region under a Python dispatch observer.
# Treat each existing compiled kernel as an opaque call with explicit live
# tensor arguments. Bindings are local to this transaction and execution
# thread. No model or activation survives the interval in the registry.
_calls = ContextVar('pump_regions')
_library = torch.library.Library('basicmodel', 'FRAGMENT')
_library.define('pump_region(Tensor[] args, int site) -> Tensor[]')


def _call_region(args, site):
    return _calls.get()[site](args)


_library.impl('pump_region', _call_region, 'CompositeExplicitAutograd')


def region(compiled):
    def call(*args, **kwargs):
        if torch.compiler.is_compiling():
            return compiled(*args, **kwargs)
        observer = _get_current_dispatch_mode()
        if not isinstance(observer, Recorder):
            return compiled(*args, **kwargs)
        with _pop_mode_temporarily():
            result = compiled(*args, **kwargs)
        return observer.region(compiled, (args, kwargs), result)
    return call


def start(present: torch.Tensor, count: torch.Tensor, budget: int,
          current: torch.Tensor, percepts: int, feedback_width: int):
    """Allocate only. Even the very first opening belongs to round()."""
    live = present & (count > 0)
    pos = torch.zeros_like(count)
    history = torch.zeros((budget + 1, count.size(0)), dtype=torch.bool, device=count.device)
    history[0].copy_(live)
    segments = torch.zeros_like(history, dtype=torch.long)
    streams = (pos, pos.clone(), ~live, torch.zeros((), dtype=torch.bool, device=count.device),
               history, segments, pos.clone())
    b = count.size(0)
    pump = (current.new_zeros((percepts, b, 2)), torch.zeros_like(current.transpose(0, 1)),
            current.new_zeros((b, feedback_width)), torch.full_like(count, -1),
            torch.zeros_like(current), count.new_zeros((b, 2)))
    return streams, pump


def end(stopped: torch.Tensor, completed: torch.Tensor, count: torch.Tensor,
        history: torch.Tensor, segments: torch.Tensor, cutoff: torch.Tensor,
        read: torch.Tensor, boundary: torch.Tensor, reset: torch.Tensor,
        sent: torch.Tensor, received: torch.Tensor):
    # An unfinished FIFO may be returned only after the last open sentence
    # finishes in the drain. An absent lane consumes nothing.
    used = history[:-1].long().sum(0)
    valid = stopped & (completed >= count.clamp_max(1)) & (completed <= count)
    valid = valid & ((completed == count) | (used >= cutoff))
    # Every segment has one opening and one close, including one-tick
    # episodes. The first column is the first real command.
    openings = history[0].long() + ((segments[1:-1] != segments[:-2]) & history[1:-1]).long().sum(0)
    valid = valid & (openings == completed) & (sent == received)
    following = read + completed
    from ContinuousBrick import lane_read
    last = lane_read(boundary, ((following-1) % boundary.size(1))[:, None])[:, 0]
    next_reset = torch.where(completed > 0, last == 2, reset)
    sequence = sent + (completed > 0).long()
    return valid, used, following, next_reset, sequence


class Recorder(TorchDispatchMode):
    """Lower one actual stabilized round to an ATen graph.

    Parameters, mutable journals and other external tensors are input ports.
    Only immutable operator arguments become IR constants. Recording executes
    the tick once, including exploration and local proposals.
    """
    def __init__(self, state):
        super().__init__()
        self.graph = torch._C.Graph()
        self.device_type = state[0].device.type
        self.inputs = []
        self.refs = {}
        self.constants = {}
        self.regions = []
        for x in state:
            self.tensor(x)

    def region(self, compiled, arguments, result):
        flat, layout = tree_flatten(arguments)
        positions = [i for i, v in enumerate(flat) if torch.is_tensor(v)]
        args = [self.tensor(flat[i]) for i in positions]
        for i in positions:
            flat[i] = None
        # Explicit ATen ops already contain autocast conversions. The
        # opaque Inductor region instead owns its original precision scope,
        # including disabled autocast inside local-learning contractions.
        device = self.device_type
        enabled = torch.is_autocast_enabled(device)
        dtype = torch.get_autocast_dtype(device)

        # Resolve the common flat ABI once at recording time. Do not walk
        # both pytrees for every kernel invocation on every replay tick.
        positional, named = arguments
        direct = not named and all(torch.is_tensor(v) for v in positional)
        single = torch.is_tensor(result)
        sequence = isinstance(result, (tuple, list)) and all(torch.is_tensor(v) for v in result)

        def invoke(tensors):
            if direct:
                a, k = tensors, named
            else:
                for i, value in zip(positions, tensors, strict=True):
                    flat[i] = value
                a, k = tree_unflatten(flat, layout)
                for i in positions:
                    flat[i] = None
            with torch.autocast(device, dtype=dtype, enabled=enabled):
                out = compiled(*a, **k)
            if single:
                return [out]
            if sequence:
                return list(out)
            return [x for x in tree_flatten(out)[0] if torch.is_tensor(x)]
        values, _ = tree_flatten(result)
        outputs = [x for x in values if torch.is_tensor(x)]
        site = self.graph.insertConstant(len(self.regions))
        self.regions.append(invoke)
        tensors = torch._C.ListType.ofTensors()
        packed = self.node('prim::ListConstruct', args, [tensors])[0]
        called = self.node('basicmodel::pump_region', [packed, site], [tensors])[0]
        parts = self.node('prim::ListUnpack', [called], [torch._C.TensorType.get()]*len(outputs))
        for part, out in zip(parts, outputs, strict=True):
            self.refs[id(out)] = weakref.ref(out), part
        return result

    def tensor(self, x):
        entry = self.refs.get(id(x))
        if entry is not None and entry[0]() is x:
            return entry[1]
        arg = self.graph.addInput()
        self.inputs.append(x)
        self.refs[id(x)] = weakref.ref(x), arg
        return arg

    def node(self, kind, args, types):
        node = self.graph.create(kind, args, len(types))
        self.graph.insertNode(node)
        return [v.setType(t) for v, t in zip(node.outputs(), types, strict=True)]

    def argument(self, x, typ):
        if torch.is_tensor(x):
            return self.tensor(x)
        if isinstance(x, (list, tuple)):
            if isinstance(typ, torch._C.OptionalType):
                typ = typ.getElementType()
            # Admission-dependent ATen extents are host metadata already
            # known at bind time. Never specialize the VM on their values.
            if typ.getElementType() == torch._C.IntType.get() and all(type(v) is int for v in x):
                self.inputs.append(list(x))
                return self.graph.addInput().setType(typ)
            args = [self.argument(v, typ.getElementType()) for v in x]
            return self.node('prim::ListConstruct', args, [typ])[0]
        if isinstance(x, torch.memory_format):
            x = (torch.contiguous_format, torch.preserve_format, torch.channels_last,
                 torch.channels_last_3d).index(x)
        if isinstance(x, bool) and str(typ) in ('number', 'Optional[number]'):
            x = int(x)
        key = (type(x), x)
        if key not in self.constants:
            self.constants[key] = self.graph.insertConstant(x)
        return self.constants[key]

    def __torch_dispatch__(self, op, types, args=(), kwargs=None):
        if op is torch.ops.aten._local_scalar_dense.default:
            raise RuntimeError('scalar predicate in round program')
        schema = op._schema
        kwargs = kwargs or {}
        ports = []
        for i, a in enumerate(schema.arguments):
            value = args[i] if i < len(args) else kwargs.get(a.name, a.default_value)
            # Seat/table ceilings change with admission. Like shape-list
            # ports these are already host metadata, constant within a loop.
            if schema.name in ('aten::clamp', 'aten::clamp_max') and a.name == 'max' and type(value) is int:
                self.inputs.append(value)
                ports.append(self.graph.addInput().setType(torch._C.IntType.get()))
            else:
                ports.append(self.argument(value, a.type))
        # TorchScript treats bool scalars as ints. Keep logical operands
        # boolean, otherwise a mask can silently become an index vector.
        if schema.name.startswith('aten::bitwise_') and len(args) == 2 and isinstance(args[1], bool):
            ports[1] = self.tensor(torch.tensor(args[1], device=args[0].device))
        result = op(*args, **kwargs)
        outputs = self.node(schema.name, ports, [a.type for a in schema.returns])
        for v, x in zip(outputs, (result,) if len(outputs) == 1 else (result or ()), strict=True):
            if torch.is_tensor(x):
                self.refs[id(x)] = weakref.ref(x), v
            elif isinstance(x, (list, tuple)):
                parts = self.node('prim::ListUnpack', [v], [v.type().getElementType()]*len(x))
                for part, out in zip(parts, x, strict=True):
                    self.refs[id(out)] = weakref.ref(out), part
            else:
                raise RuntimeError(f'non-tensor round result {op}')
        return result

    def compile(self, state):
        output = [self.tensor(x) for x in state]
        result = self.node('prim::TupleConstruct', output,
                           [torch._C.TupleType([x.type() for x in output])])[0]
        self.graph.registerOutput(result)
        # No weight, address or mutable journal is a constant. Key by the
        # complete instruction stream, including exact Python constants
        # (the printed IR can round floats). Rebind all tensor ports.
        key = hashlib.sha256(str(self.graph).encode())
        key.update(repr(tuple(self.constants)).encode())
        return bind_round(self.graph, (key.digest(), len(state)))


_programs = OrderedDict()


def bind_round(graph, signature):
    if signature in _programs:
        _programs.move_to_end(signature)
        return _programs[signature]
    fn = compile_round(graph, signature[1])
    _programs[signature] = fn
    if len(_programs) > 8:
        _programs.popitem(last=False)
    return fn


def compile_round(body, width):
    """One native loop with a host-known trip count and a device carry.

    The same callable runs one tick or many. Parameters and destination
    journals stay fixed across ticks. No device predicate reaches Python.
    """
    graph = torch._C.Graph()
    count = graph.addInput().setType(torch._C.IntType.get())
    ports = [graph.addInput().setType(x.type()) for x in body.inputs()]
    always = graph.insertConstant(True)
    loop = graph.create('prim::Loop', [count, always, *ports[:width]], width)
    graph.insertNode(loop)
    block = loop.addBlock()
    block.addInputToBlock().setType(torch._C.IntType.get())
    tensor = torch._C.TensorType.get()
    state = [block.addInputToBlock().setType(tensor) for _ in range(width)]
    with graph.insert_point_guard(block.returnNode()):
        result, = graph.insertGraph(body, [*state, *ports[width:]])
    block.registerOutput(always)
    for value in result.node().inputs():
        block.registerOutput(value)
    outputs = [value.setType(tensor) for value in loop.outputs()]
    out = graph.insertNode(graph.create('prim::TupleConstruct', outputs))
    graph.registerOutput(out.output().setType(result.type()))
    return torch._C._create_function_from_graph('round', graph)


def run(step, initial, budget, session, packet):
    """Bind lazy destinations on the first tick, record the second and
    dispatch the same native program for the remaining ticks."""
    if os.getenv("BASICMODEL_REQUIRE_NATIVE_ROUND") == "1":
        raise RuntimeError("recorded round VM reached during native parity gate")
    state = step(initial)
    if budget < 2:
        return state
    journal = session.strokes is not None
    if journal:
        cursor = torch.tensor([session.stroke_count], device=session.strokes.device)
        session.stroke_count = cursor
    owner = session.model._concept_owner()
    store = owner._concept_allocator.layer(0)
    samples = {layer._graph_matrix.op: getattr(layer._graph_matrix.op, 'sample_count', 0)
               for layer in (owner.order_zero, *store.orders, *store.field_pi)
               if hasattr(layer, '_graph_matrix')}
    failures = packet._fold()
    state = tuple(x.clone() for x in state)
    record = Recorder(state)
    with record:
        state = step(state)
        if packet._pending:
            merged = packet._fold()
            if failures is None or merged.shape != failures.shape:
                raise RuntimeError('unreserved checks in round')
            failures.copy_(merged)
            packet._failed = failures
    for op, seen in samples.items():
        op.sample_count = seen + (budget-1)*(getattr(op, 'sample_count', 0)-seen)
    round_program = record.compile(state)
    fixed = tuple(record.inputs[len(state):])
    token = _calls.set(record.regions)
    del record
    try:
        return replay(round_program, state, fixed, budget, session, cursor if journal else None)
    finally:
        _calls.reset(token)


def replay(round_program, state, fixed, budget, session, cursor):
    journal = cursor is not None
    # Keep the same 16-tick local motor reductions as eager training.
    # Flushing the journal neither publishes weights nor reads the GPU.
    chunk = len(session.strokes) if journal else budget
    tick = 2
    interval = (int(os.getenv('BASICMODEL_MPS_SUBMIT_EVERY', '0'))
                if state[0].device.type == 'mps' else 0)
    with torch.jit.optimized_execution(False):
        while tick < budget:
            count = min(chunk - tick % chunk, budget - tick)
            if interval > 0:
                # Submit preceding Metal commands without reading or waiting
                # on the event. Keep the same motor reductions across cuts.
                if tick % interval == 0:
                    torch.mps.event.Event().record()
                count = min(count, interval - tick % interval)
            with torch.autocast(state[0].device.type, enabled=False):
                state = round_program(count, *state, *fixed)
            tick += count
            if journal and tick % chunk == 0:
                session.stroke_count = chunk
                session.flush_strokes()
                cursor.zero_()
                session.stroke_count = cursor
    if journal:
        session.stroke_count = budget % chunk
    return state
