"""Bind the recurrent pump to current tensors at each admission.

The scan backends leave opening and checked publication eager. The
whole-brick backends record both around a single recurrent submodule.
The host still owns address admission, validation and durable writes.
"""
from contextlib import nullcontext, contextmanager
from functools import lru_cache
import hashlib
import operator
import os
from pathlib import Path
import tempfile
import time
import weakref

import torch
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_map_only


def lower(graph, inputs, path):
    from BrickEngine import write_delegate
    from MLXWrites import rules
    from PumpExport import decompositions
    loops = [child for child in graph.modules() if hasattr(child, "lowering")]
    for loop in loops:
        loop.lowering = True
    try:
        ep = torch.export.export(graph, inputs, strict=False).run_decompositions({})
    finally:
        for loop in loops:
            loop.lowering = False
    write_delegate(ep.run_decompositions({**decompositions(), **rules()}), path)


class Runtime:
    """One bounded cache per training model. Never retain example values."""
    def __init__(self):
        self.key = self.program = self.method = None

    def __getstate__(self):
        # Only the model owns checkpoint state. Recompile after restore.
        return dict(key=None, program=None, method=None)

    @staticmethod
    def signature(graph, inputs):
        code = '\n'.join(m.code for m in graph.modules() if isinstance(m, torch.fx.GraphModule))
        return (hashlib.sha256(code.encode()).digest(),
               tuple(m.count for m in graph.modules() if hasattr(m, 'count') and hasattr(m, 'lowering')),
               # A size-one axis may retain any stride after contiguous().
               # Restoring the same dense layout from its shape is equivalent.
               tuple((x.dtype, x.shape, None if x.is_contiguous() else x.stride()) for x in inputs))

    def prepare(self, graph, inputs):
        key = self.signature(graph, inputs)
        if self.key != key:
            from executorch.runtime import Runtime as ET
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / 'training.pte'
                lower(graph, inputs, path)
                program = ET.get().load_program(path.read_bytes())
                method = program.load_method('forward')
                if method is None:
                    raise RuntimeError('MLX training method missing')
                self.program, self.method, self.key = program, method, key
        return self.method

    def __call__(self, graph, inputs):
        previous = self.method
        start = time.perf_counter()
        cpu = time.process_time()
        method = self.prepare(graph, inputs)
        bound = time.perf_counter()
        caller = time.thread_time()
        execution_cpu = time.process_time()
        trained = method.execute(inputs)
        self.last_call = dict(rebuilt=method is not previous, prepare_s=bound-start,
                              execute_s=time.perf_counter()-bound,
                              caller_execute_s=time.thread_time()-caller,
                              process_execute_s=time.process_time()-execution_cpu,
                              process_cpu_s=time.process_time()-cpu)
        return trained


class BoundRing:
    """Fixed-layout duplex ring. Only the initial bind sees a graph.

    A transition receives the live ring, then the delivery tensors, and
    returns a ring and fixed-width tensor receipts. All ring outputs become
    the next inputs. Leave the host checkpoint untouched on execution error.
    """
    def __init__(self, transition, ring, delivery):
        from torch.utils._pytree import tree_flatten, tree_unflatten
        from torch.fx.experimental.proxy_tensor import make_fx
        from PumpExport import decompositions
        self.state, self.layout = tree_flatten(ring)
        self.width = len(self.state)
        fields, self.delivery_layout = tree_flatten(delivery)
        self.signature = tuple((x.shape, x.dtype) for x in fields)
        self.state_signature = tuple((x.shape, x.dtype) for x in self.state)
        self.state = [x.contiguous() for x in self.state]
        # Initial offers often reuse the queue's data or written cursor.
        # They are separate ports on later submits. make_fx would bind two
        # uses of one example object to only the last placeholder.
        inputs = tuple(x.clone(memory_format=torch.contiguous_format) for x in (*self.state, *fields))

        def bind(*args):
            current = tree_unflatten(args[:self.width], self.layout)
            request = tree_unflatten(args[self.width:], self.delivery_layout)
            next_ring, *reports = transition(current, *request)
            values, layout = tree_flatten(next_ring)
            if layout != self.layout:
                raise ValueError('ring layout changed')
            return (*values, *reports)

        graph = make_fx(bind, decomposition_table=decompositions())(*inputs)
        if any(n.op == 'get_attr' for n in graph.graph.nodes):
            raise ValueError('pass all ring weights and tables as explicit tensors')
        self.runtime = Runtime()
        self.method = self.runtime.prepare(graph, inputs)

    def submit(self, *delivery):
        fields = self.delivery_layout.flatten_up_to(delivery)
        if tuple((x.shape, x.dtype) for x in fields) != self.signature:
            raise ValueError('delivery must fit the fixed ring slots')
        out = self.method.execute((*self.state, *(x.contiguous() for x in fields)))
        next_state = out[:self.width]
        if tuple((x.shape, x.dtype) for x in next_state) != self.state_signature:
            raise ValueError('incompatible published ring')
        self.state = next_state
        return out[self.width:]

    def snapshot(self):
        from torch.utils._pytree import tree_unflatten
        return tree_unflatten([x.clone() for x in self.state], self.layout)


def _map(fn, obj):
    # Dispatcher arguments are almost entirely flat tensor tuples. Avoid
    # flattening and reconstructing a PyTreeSpec for each ATen operation.
    if torch.is_tensor(obj):
        return fn(obj)
    kind = type(obj)
    if kind is tuple or kind is list:
        return kind(_map(fn, item) for item in obj)
    if kind is dict:
        return {k: _map(fn, item) for k, item in obj.items()}
    if isinstance(obj, (list, tuple, dict)):
        return tree_map_only(torch.Tensor, fn, obj)
    return obj


def _shape(x):
    """Metadata for an ATen shape probe, never an accelerator allocation."""
    return torch.empty_strided(x.shape, x.stride(), dtype=x.dtype, device='meta')


@lru_cache(maxsize=4096)
def _pointwise_spec(op, default_dtype, *layout):
    # Only pure, flat ATen pointwise calls. Never retain a port or storage.
    args = [torch.empty_strided(size, stride, dtype=dtype, device='meta')
            if tag == 'tensor' else size for tag, size, stride, dtype in layout]
    y = op(*args)
    return y.shape, y.stride(), y.dtype


# Single-output, value-independent ATen layouts. Views must still run on
# their original storage, including on a hit. Never cache tensors or a Page.
_LAYOUT_OPS = frozenset((
    torch.ops.aten.scalar_tensor.default, torch.ops.aten.gather.default,
    torch.ops.aten.index_select.default, torch.ops.aten.mm.default,
    torch.ops.aten.any.dim, torch.ops.aten.sum.dim_IntList,
    torch.ops.aten._to_copy.default, torch.ops.aten.new_zeros.default,
    torch.ops.aten.clone.default, torch.ops.aten.amax.default,
    torch.ops.aten.index_copy.default, torch.ops.aten.index_add.default,
    torch.ops.aten.cat.default, torch.ops.aten.stack.default,
    torch.ops.aten.flip.default, torch.ops.aten.amin.default,
    torch.ops.aten.sum.default, torch.ops.aten.mean.dim,
    torch.ops.aten.argmax.default, torch.ops.aten.cumsum.default,
))


@lru_cache(maxsize=4096)
def _layout_spec(op, default_dtype, layout, options):
    def meta(spec):
        tag, size, stride, dtype = spec
        if tag == 'tensor':
            return torch.empty_strided(size, stride, dtype=dtype, device='meta')
        if tag == 'tensors':
            return [meta(item) for item in size]
        return size
    args = [meta(item) for item in layout]
    kwargs = dict(options)
    if 'device' in kwargs:
        kwargs['device'] = torch.device('meta')
    result = op(*args, **kwargs)
    return result.shape, result.stride(), result.dtype


@lru_cache(maxsize=1024)
def _result_kind(op):
    # Inspect immutable ATen metadata once, without retaining any page ports.
    returns = op._schema.returns
    if any(ret.alias_info for ret in returns):
        return 'view'
    if op in _LAYOUT_OPS:
        return 'layout'
    if (torch.Tag.pointwise in op.tags and len(returns) == 1
            and returns[0].type.kind() == 'TensorType'):
        return 'pointwise'
    return 'other'


def _argument_layout(x):
    if type(x) in (list, tuple) and x and torch.is_tensor(x[0]):
        # A cat/stack key must never retain the actual page inputs.
        return ('tensors', tuple(map(_argument_layout, x)), None, None)
    if torch.is_tensor(x):
        return ('tensor', x.shape, x.stride(), x.dtype)
    return (type(x), tuple(x) if type(x) is list else x, None, None)


def _scan_draws(draws, count):
    """Keep the generator order identical across ticks and draw families."""
    samples = {n: [x] for n, x, _ in draws}
    if not samples:
        return {}
    for _ in range(count - 1):
        for n, _, draw in draws:
            samples[n].append(draw())
    return {key: torch.stack(rows) for key, rows in samples.items()}


@lru_cache(maxsize=1024)
def _dispatch_flags(op):
    """Cache immutable dispatcher metadata only, never page tensors or draws."""
    schema = op._schema
    mutable = schema.is_mutable
    alias = schema.arguments[0].alias_info if mutable and schema.arguments else None
    return (torch.Tag.nondeterministic_seeded in op.tags, torch.Tag.inplace_view in op.tags,
            mutable, alias is not None and alias.is_write)


# Products autocast runs in reduced precision (see :meth:`Page.__torch_dispatch__`).
_AUTOCAST_PRODUCTS = frozenset((
    torch.ops.aten.mm.default, torch.ops.aten.bmm.default, torch.ops.aten.mv.default,
    torch.ops.aten.addmm.default, torch.ops.aten.baddbmm.default, torch.ops.aten.addmv.default,
))


class Page(TorchDispatchMode):
    """Keep ordinary Python bookkeeping, replacing ATen evaluation by FX nodes.

    Pending tensors have storage so the original view/alias relationships
    survive. No user of the page may read them before the packet barrier.
    """
    records_page = True

    def __init__(self, execute, *, resident=False):
        super().__init__()
        self.execute = execute
        self.resident = resident or getattr(execute, 'backend', None) == 'mlx-brick'
        if self.resident:
            from ResidentMLX import Directory
            self.graph = Directory()
        else:
            self.graph = torch.fx.Graph()
        self.modules = {}
        self.inputs = {}
        self.values = {}
        self.input_storage = set()
        self.written = set()
        self.draws = []
        self.done = False
        self.materialized = False
        self.wave_plan = None
        self._fake = None

    def _placeholder(self, meta):
        device = next(iter(self.inputs.values())).device if self.inputs else torch.device('cpu')
        if self._fake is not None:
            from torch._subclasses.fake_tensor import FakeTensor
            return FakeTensor(self._fake, meta, device)
        # Escaping outer outputs are destinations for checked publication.
        return torch.empty_strided(meta.shape, meta.stride(), dtype=meta.dtype, device=device)

    def node(self, x):
        entry = self.values.get(id(x))
        if entry is not None and entry[0]() is x:
            return entry[1]
        if x.device.type != 'cpu' and os.getenv('MODEL_COMPILE', '').lower() == 'mlx':
            raise ValueError('ExecuTorch expects CPU staging tensors')
        if not x.numel() and self.execute is not None:
            # PyTorch and the MLX runtime disagree about contiguous strides
            # for [N,0]. No mutable bytes cross the boundary for these slots.
            node = self.graph.call_function(torch.ops.aten.full.default, (list(x.shape), 0),
                                            {'dtype': x.dtype, 'device': x.device})
            self.values[id(x)] = weakref.ref(x), node
            return node
        if self.resident:
            node = self.graph.source()
        else:
            name = 'input_' + str(len(self.inputs))
            with self.graph.inserting_before(next(iter(self.graph.nodes), None)):
                node = self.graph.placeholder(name)
        self.inputs[node] = x
        self.input_storage.add(x.untyped_storage()._cdata)
        self.values[id(x)] = weakref.ref(x), node
        return node

    def __torch_dispatch__(self, op, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if self.done:
            return op(*args, **kwargs)
        if op is torch.ops.aten._local_scalar_dense.default:
            raise RuntimeError('host read during MLX page construction')
        # ATen decompositions (notably scalar_tensor for where) can
        # infer the backing meta device. Record the execution device.
        if self._fake is not None and kwargs.get('device') == torch.device('meta'):
            kwargs = dict(kwargs, device=next(iter(self.inputs.values())).device)
        random, inplace_view, mutable, writes_first = _dispatch_flags(op)
        # Exploration draws and tensor literals are external input slots.
        if random:
            if mutable:
                if op not in (torch.ops.aten.exponential_.default, torch.ops.aten.uniform_.default):
                    raise ValueError(f'unsupported random mutation {op}')
                # Exploration is a real input port, even if its destination
                # is a metadata-only temporary in the recorded body.
                def draw():
                    dst = args[0]
                    device = getattr(dst, 'fake_device', dst.device)
                    sample = torch.empty_strided(dst.shape, dst.stride(), device=device, dtype=dst.dtype)
                    return op(sample, *args[1:], **kwargs)
                sample = draw()
                if self.execute is None:
                    self.draws.append((self.node(sample), sample, draw))
                return self.__torch_dispatch__(torch.ops.aten.copy_.default, types, (args[0], sample))
            sample = op(*args, **kwargs)
            if self.execute is None:
                self.draws.append((self.node(sample), sample, lambda: op(*args, **kwargs)))
            return sample
        if op is torch.ops.aten.lift_fresh.default:
            return op(*args, **kwargs)
        # Avoid walking the outer pair and the usually empty kwargs dict
        # for every ATen instruction in the recording.
        if op in _AUTOCAST_PRODUCTS:
            low = {x.dtype for x in args if torch.is_tensor(x) and x.dtype in (torch.bfloat16, torch.float16)}
            if len(low) == 1 and any(torch.is_tensor(x) and x.dtype == torch.float32 for x in args):
                # Eager refuses a mixed product, so this one comes from autocast,
                # which casts the real operands but not a recorded placeholder.
                # Cast the rest as autocast casts them, or MLX promotes to float32.
                low, = low
                args = tuple(self.__torch_dispatch__(torch.ops.aten._to_copy.default, types, (x,), {'dtype': low})
                             if torch.is_tensor(x) and x.dtype == torch.float32 else x for x in args)
        a = tuple(self.node(x) if isinstance(x, torch.Tensor) else _map(self.node, x) for x in args)
        k = _map(self.node, kwargs) if kwargs else kwargs
        n = self.graph.call_function(op, a, k)
        if inplace_view:
            return op(*args, **kwargs)
        if mutable:
            if writes_first:
                destination = args[0]
            elif op in (torch.ops.aten.mul.out, torch.ops.aten.sub.out, torch.ops.aten.cat.out):
                # Pre-sized field tiles and the motor journal use out= views.
                destination = kwargs['out']
            else:
                raise ValueError(f'unsupported out operation {op}')
            # Only input storage is kept alive until publication. A dead
            # temporary's address can be recycled for a fresh exploration
            # draw, which must never be mistaken for a mutable carry.
            storage = destination.untyped_storage()._cdata
            if storage in self.input_storage:
                self.written.add(storage)
            return destination
        kind = _result_kind(op)
        if kind == 'view':
            # View construction changes only size, offset and stride.
            result = op(*args, **kwargs)
        elif self.resident and (kind == 'layout' or (
                kind == 'pointwise' and not kwargs and
                all(torch.is_tensor(x) or type(x) in (bool, int, float) for x in args))):
            if kind == 'layout':
                size, stride, dtype = _layout_spec(op, torch.get_default_dtype(),
                    tuple(map(_argument_layout, args)), tuple(kwargs.items()))
            else:
                size, stride, dtype = _pointwise_spec(op, torch.get_default_dtype(),
                                                      *map(_argument_layout, args))
            if self._fake is None:
                # Native recording already knows this layout. Avoid making
                # a second, transient meta tensor just to unpack it.
                device = next(iter(self.inputs.values())).device if self.inputs else torch.device('cpu')
                result = torch.empty_strided(size, stride, dtype=dtype, device=device)
            else:
                result = self._placeholder(torch.empty_strided(size, stride, dtype=dtype, device='meta'))
        else:
            ma, mk = _map(_shape, (args, kwargs))
            if 'device' in mk:
                mk['device'] = torch.device('meta')
            result = _map(self._placeholder, op(*ma, **mk))
        self._record_result(result, n)
        return result

    def _record_result(self, value, node):
        # A recursive local function here created one self-referencing
        # closure per dispatch, retaining the page and all of its ports.
        if torch.is_tensor(value):
            self.values[id(value)] = weakref.ref(value), node
        elif isinstance(value, (tuple, list)):
            for i, part in enumerate(value):
                self._record_result(part, self.graph.call_function(operator.getitem, (node, i)))

    def bounded(self, step, initial, count, *, runtime_limit=False):
        """Record a pure recurrence without reading its state.

        With runtime_limit the first carry is a scalar upper bound. The
        caller guarantees that subsequent steps are identities on every
        output, so fixed-count replay and native execution agree.
        """
        if runtime_limit and (initial[0].ndim or initial[0].dtype not in (torch.int32, torch.int64)):
            raise ValueError('runtime limit requires a scalar integer first carry')
        from torch.utils._python_dispatch import _pop_mode_temporarily
        from torch._subclasses.fake_tensor import FakeTensorMode
        from MLXScan import Rounds
        nested = Page(None, resident=self.resident)
        nested._fake = FakeTensorMode() if self.resident else None
        with _pop_mode_temporarily(), nested:
            for value in initial:
                nested.node(value)
            result = tuple(step(initial))
            if nested.written or nested.draws:
                raise ValueError('bounded recurrence must be pure and deterministic')
            if len(result) != len(initial) or any(
                    a.shape != b.shape or a.dtype != b.dtype
                    for a, b in zip(initial, result, strict=True)):
                raise ValueError('unstable bounded recurrence carry')
            nested.graph.output(tuple(nested.node(x) for x in result))
        inputs = {id(x): node for node, x in nested.inputs.items()}
        changing = set(map(id, initial))
        fixed = tuple(x for x in nested.inputs.values() if id(x) not in changing)
        order = tuple(inputs[id(x)] for x in (*initial, *fixed))
        if self.resident:
            name = 'bounded_' + str(len(self.graph.programs))
            self.graph.programs[name] = (nested.graph, order, count, len(initial), runtime_limit)
        else:
            graph, remap = torch.fx.Graph(), {}
            for old in order:
                remap[old] = graph.placeholder(old.name)
            for node in nested.graph.nodes:
                if node.op != 'placeholder':
                    remap[node] = graph.node_copy(node, remap.__getitem__)
            name = 'bounded_' + str(len(self.modules))
            self.modules[name] = Rounds(torch.fx.GraphModule(nested.modules, graph), count, len(initial), runtime_limit=runtime_limit)
        call = self.graph.call_module(name, tuple(self.node(x) for x in (*initial, *fixed)))
        outputs = []
        for i, x in enumerate(initial):
            with _pop_mode_temporarily():
                out = torch.empty_like(x, memory_format=torch.contiguous_format)
            self.values[id(out)] = weakref.ref(out), self.graph.call_function(operator.getitem, (call, i))
            outputs.append(out)
        return tuple(outputs)

    def repeat(self, step, initial, count, session, *, standalone=False):
        """Record one stabilized round. State and learning buffers travel together."""
        started = time.thread_time() if standalone else None
        outside = nullcontext if standalone else torch.utils._python_dispatch._pop_mode_temporarily
        with outside():
            from MLXScan import Rounds

        journal = session is not None and session.strokes is not None
        if journal:
            offset = session.stroke_count
            storage = session.strokes.new_zeros(count + offset, *session.strokes.shape[1:])
            storage[:offset].copy_(session.strokes[:offset])
            session.strokes = storage
            session.stroke_count = torch.tensor([offset], device=storage.device)
        # Only the physical scan inputs and the published outputs need
        # storage. The nested round is a description, never an execution.
        virtual = self.resident and not standalone
        if virtual:
            from torch._subclasses.fake_tensor import FakeTensorMode
            self._fake = FakeTensorMode()
        try:
            current = tuple(x.clone(memory_format=torch.contiguous_format) for x in initial)
        finally:
            metadata, self._fake = self._fake, None
        import BreakPacket
        packet = BreakPacket.current()
        failures = packet._fold() if packet is not None else None
        # The frozen bank stores the sums on device and a static sample
        # count in its layout. Account for every invocation of this body.
        samples_before = {}
        if session is not None:
            owner = session.model._concept_owner()
            store = owner._concept_allocator.layer(0)
            for layer in (owner.order_zero, *store.orders, *store.field_pi):
                if hasattr(layer, '_graph_matrix'):
                    op = layer._graph_matrix.op
                    samples_before[op] = getattr(op, 'sample_count', 0)
        native_scan = standalone and getattr(self.execute, 'backend', None) == 'mlx-native'
        nested = Page(None, resident=self.resident or native_scan)
        nested._fake = metadata
        # A scan updates private accumulators. LocalLearning.commit publishes
        # learned weights only after replay, so operators are fixed in this scan.
        nested.fixed_operators = True
        with outside(), nested:
            for x in current:
                nested.node(x)
            after = step(current)
            if not nested.resident:
                # The next FX iteration uses the contiguous layouts recorded
                # at entry, including for carries returned as transposed views.
                after = tuple(x.contiguous() for x in after)
            for op, seen in samples_before.items():
                added = getattr(op, 'sample_count', 0) - seen
                if added:
                    if not seen:
                        raise ValueError('uninitialized sample accumulator in recurrent body')
                    op.sample_count = seen + count * added
            if packet is not None and packet._pending:
                merged = packet._fold()
                if failures is None or merged.shape != failures.shape:
                    raise ValueError('round introduced unreserved packet checks')
                failures.copy_(merged)
                packet._failed = failures
            changed = tuple(x for x in nested.inputs.values()
                            if x.untyped_storage()._cdata in nested.written)
            ports = (*current, *changed)
            if len(set(map(id, ports))) != len(ports):
                raise ValueError('in-place update of a loop carry')
            values = (*after, *changed)
            if any(x.shape != y.shape or x.dtype != y.dtype
                   for x, y in zip(values, ports, strict=True)):
                raise ValueError('unstable MLX round carry')
            nested.graph.output(tuple(nested.node(x) for x in values))
        if not nested.resident:
            torch.fx.GraphModule(nested.modules, nested.graph)
            nested.graph.eliminate_dead_code()
        inputs = {id(x): node for node, x in nested.inputs.items()}
        changing = set(map(id, ports))
        if any(id(sample) in changing for _, sample, _ in nested.draws):
            raise ValueError('exploration draw used as mutable scan state')
        fixed = tuple(x for n, x in nested.inputs.items() if (nested.resident or n.users) and id(x) not in changing)
        # Preserve interleaved sampling order. Only the rows change with
        # the scan cursor, never the state or the exploration distribution.
        with outside():
            arrays = _scan_draws(nested.draws, count)
        # Placeholders must follow the explicit carry first, regardless of
        # the order in which the body encountered external tensors.
        if nested.resident:
            name = 'rounds_0'
            if native_scan:
                from ResidentMLX import Directory
                self.graph = Directory()
            self.graph.bind_loop(nested.graph, inputs, ports, fixed, arrays, count)
            if arrays:
                cursor = torch.zeros(1, dtype=torch.long, device=current[0].device)
                fixed = tuple(arrays.get(inputs[id(x)], x) for x in fixed)
                args = (*ports, cursor)
            else:
                args = ports
        else:
            g = torch.fx.Graph()
            remap = {}
            for x in (*ports, *fixed):
                old = inputs[id(x)]
                remap[old] = g.placeholder(old.name)
            if arrays:
                counter = g.placeholder('draw_cursor')
                for x in fixed:
                    if inputs[id(x)] in arrays:
                        old = inputs[id(x)]
                        row = g.call_function(torch.ops.aten.index_select.default, (remap[old], 0, counter))
                        remap[old] = g.call_function(torch.ops.aten.squeeze.dim, (row, 0))
                g.call_function(torch.ops.aten.add_.Scalar, (counter, 1))
            for node in nested.graph.nodes:
                if node.op != 'placeholder':
                    remap[node] = g.node_copy(node, remap.__getitem__)
            name = 'rounds_' + str(len(self.modules))
            if arrays:
                cursor = torch.zeros(1, dtype=torch.long, device=current[0].device)
                first_fixed = list(g.nodes)[len(ports)]
                first_fixed.prepend(counter)
                output = next(n for n in g.nodes if n.op == 'output')
                output.args = ((*output.args[0], counter),)
                fixed = tuple(arrays.get(inputs[id(x)], x) for x in fixed)
            args = (*ports, cursor) if arrays else ports
            self.modules[name] = Rounds(torch.fx.GraphModule(nested.modules, g), count, len(args))
        if standalone:
            admission_cpu = time.thread_time() - started
            # The stroke journal belongs exclusively to this scan. Its
            # returned value can be consumed directly by flush_strokes.
            private = storage if native_scan and journal else None
            result, returned = self._execute_scan(name, (*args, *fixed), ports, len(current), private)
            if private is not None:
                storage = returned
            if native_scan and hasattr(self.execute, 'last_call'):
                self.execute.last_call['admit_cpu_s'] = admission_cpu
        else:
            loop = self.graph.call_module(name, tuple(self.node(x) for x in (*args, *fixed)))
            if virtual:
                # These private clones feed the marker only. A trace or
                # retained frame can keep them alive through flush, but
                # no fake carry is a writable publication destination.
                for x in current:
                    self.values.pop(id(x), None)
            result = []
            for i, x in enumerate(ports):
                item = self.graph.call_function(operator.getitem, (loop, i))
                if i < len(current):
                    with torch.utils._python_dispatch._pop_mode_temporarily():
                        out = torch.empty_like(initial[i] if virtual else x, memory_format=torch.contiguous_format)
                    self.values[id(out)] = weakref.ref(out), item
                    result.append(out)
                else:
                    self.graph.call_function(torch.ops.aten.copy_.default, (self.node(x), item))
                    storage_id = x.untyped_storage()._cdata
                    if storage_id in self.input_storage:
                        self.written.add(storage_id)
        if journal:
            for group in storage.split(16):
                session.strokes, session.stroke_count = group, len(group)
                session.flush_strokes()
            session.strokes = None
        return tuple(result)

    def _record_waves(self, ports, count):
        """Record a pure EOS transform once, separate from the word program."""
        durations, width, finish = self.wave_plan
        self.wave_plan = None
        if sum(durations) != count or min(durations) < 0:
            raise ValueError('wave schedule does not cover the recorded scan')
        boundary = Page(None, resident=True)
        current = ports[:width]
        with boundary:
            for x in current:
                boundary.node(x)
            result = finish(current)
            if boundary.written or boundary.draws:
                raise ValueError('sentence boundary must be pure')
            changed = []
            for i, (x, y) in enumerate(zip(current, result, strict=True)):
                if x.shape != y.shape or x.dtype != y.dtype:
                    raise ValueError(f'unstable sentence boundary port {i}')
                if x is not y:
                    changed.append(i)
            boundary.graph.output(tuple(boundary.node(result[i]) for i in changed))
        graph, sources = boundary.graph.prune()
        sources = boundary.graph.sources if sources is None else sources
        positions = {id(x): i for i, x in enumerate(current)}
        inputs = tuple(boundary.inputs[node] for node in sources)
        # Keep captured constants separate from the recurrent state.
        fixed = tuple(x.detach().contiguous() for x in inputs if id(x) not in positions)
        indices = tuple(positions.get(id(x)) for x in inputs)
        return durations, graph, indices, tuple(changed), fixed

    def _execute_scan(self, name, arguments, ports, width, private):
        """Lower just one recurrent body. Setup and publication remain eager."""
        live = [i for i, x in enumerate(ports) if x.numel()]
        # Native scan binds ports directly in carry order. No FX wrapper,
        # placeholder reconstruction or generated Python on cache hits.
        direct = getattr(self.execute, 'backend', None) == 'mlx-native'
        if direct:
            originals = arguments
        else:
            loop = self.graph.call_module(name, tuple(self.node(x) for x in arguments))
            self.graph.output(tuple(self.graph.call_function(operator.getitem, (loop, i)) for i in live))
            module = torch.fx.GraphModule(self.modules, self.graph)
            originals = (self.inputs[n] for n in self.graph.nodes if n.op == 'placeholder')
        # repeat() already cloned the first width carry tensors into
        # private contiguous storage. Only the external accumulators still
        # need isolation before the native runtime can donate its inputs.
        writable = {id(x) for x in (ports[width:] if direct else ports) if x is not private}
        inputs = tuple(x.detach().clone(memory_format=torch.contiguous_format)
                       if id(x) in writable else x.detach().contiguous()
                       for x in originals)
        with torch.autocast(inputs[0].device.type, enabled=False):
            if direct:
                if self.wave_plan is not None:
                    self.graph.waves = self._record_waves(ports, self.graph.rounds[-2])
                result = self.execute.scan(self.graph, inputs, live)
            else:
                result = self.execute(module, inputs)
        values = list(ports)
        for i, y in zip(live, result, strict=True):
            if y.shape != ports[i].shape or y.dtype != ports[i].dtype:
                raise ValueError('incompatible MLX scan output')
            values[i] = y
        # Only private round accumulators are written here. Weight publication
        # stays behind the ordinary checked LocalLearning.commit barrier.
        for x, y in zip(ports[width:], values[width:], strict=True):
            if x is private:
                private = y
            elif 0 not in x.stride():
                x.copy_(y)
            else:
                slices = tuple(slice(0, 1) if stride == 0 else slice(None) for stride in x.stride())
                x[slices].copy_(y[slices])
        return values[:width], private

    def flush(self, packet, updates):
        if self.done:
            raise RuntimeError('multiple publications in one MLX page')
        self.done = True
        delivery = packet._delivery
        if delivery is None:
            raise RuntimeError('MLX requires a queued packet')
        # Materialize the outputs still held by the host (including closure
        # receipts), not the full activation history. Input mutations are
        # applied to private copies until the checks authorize publication.
        outputs = [(x, node) for node, x in self.inputs.items()
                   if x.untyped_storage()._cdata in self.written]
        # The Python equipment that built the round may still form cycles
        # around dead FX temporaries. Resolve reachability once at the close,
        # before freezing the publication ABI, never inside the recurrent scan.
        import gc
        gc.collect()
        for ref, node in self.values.values():
            x = ref()
            if x is not None and x.numel() and node not in self.inputs:
                outputs.append((x, node))
        live = {id(x) for x, _ in outputs}
        if any(value.numel() and id(value) not in live for value in updates.values()):
            raise RuntimeError('MLX lost a local weight proposal')
        # The weak-reference table is keyed by Python id. Reclamation
        # reuses insertion positions and used to permute published ports
        # across identical traces. Use the instruction order on both sides.
        if self.resident:
            outputs.sort(key=lambda pair: pair[1])
            self.graph.output(tuple(node for _, node in outputs))
            # DLPack shares storage. MLX can lower a snapshot (even a
            # clone of a dtype view) to the original array. Publishing a
            # write before that receipt would turn prior state into next
            # state. Isolate writable storage only, including its views.
            with torch.utils._python_dispatch._pop_mode_temporarily(), torch.autocast(delivery.payload.device.type, enabled=False):
                inputs = tuple(
                    x.detach().clone(memory_format=torch.contiguous_format)
                    if x.untyped_storage()._cdata in self.written else x.detach().contiguous()
                    for x in self.inputs.values())
                results = self.graph.run(self.execute, inputs)
        else:
            ordinal = {node: i for i, node in enumerate(self.graph.nodes)}
            outputs.sort(key=lambda pair: ordinal[pair[1]])
            self.graph.output(tuple(node for _, node in outputs))
            module = torch.fx.GraphModule(self.modules, self.graph)
            self.graph.eliminate_dead_code()
            for node in list(self.inputs):
                if not node.users:
                    self.graph.erase_node(node)
            module.recompile()
            originals = tuple(self.inputs[n] for n in self.graph.nodes if n.op == 'placeholder')
            inputs = tuple(x.detach().clone(memory_format=torch.contiguous_format) for x in originals)
            with torch.utils._python_dispatch._pop_mode_temporarily(), torch.autocast(delivery.payload.device.type, enabled=False):
                results = self.execute(module, inputs)
        native_valid = None
        if getattr(self.execute, 'backend', None) == 'mlx-brick':
            results, native_valid = results[:-1], results[-1].to(delivery.payload.device)
            results = tuple(x.to(target.device) for x, (target, _) in zip(results, outputs, strict=True))
        pairs = list(zip(outputs, results, strict=True))
        for (target, _), value in pairs:
            if target.shape != value.shape or target.dtype != value.dtype:
                raise ValueError('MLX returned an incompatible state tensor')
        for (target, _), value in pairs:
            if target is delivery.payload:
                target.copy_(value)
                break
        else:
            raise RuntimeError('MLX packet was not a computed output')
        payload = delivery.payload
        if native_valid is not None:
            def invalid():
                raise RuntimeError('MLX brick assertion or index overflow')
            i = delivery.width + len(delivery.flags)
            delivery.flags.append(invalid)
            delivery.payload = torch.cat((payload[:i], (~native_valid).long().reshape(1), payload[i:]))
        failed = delivery.payload[:delivery.width + len(delivery.flags)].any()
        queued = getattr(packet, 'mlx_page', None) is self
        if queued:
            self.materialized = True
            delivery.prefetch()
        elif failed:
            packet.drain()
        for (target, node), value in pairs:
            if target is payload:
                continue
            # A broadcast aliases one physical cell along every expanded axis.
            slices = tuple(slice(0, 1) if stride == 0 else slice(None) for stride in target.stride())
            if queued and node in self.inputs:
                if target.device != failed.device:
                    # Host-owned bookkeeping is visible only after successful
                    # packet delivery. Do not pull the predicate back early.
                    packet.after_checks(lambda dst=target[slices], src=value[slices]: dst.copy_(src))
                    continue
                value = torch.where(failed, target, value)
            target[slices].copy_(value[slices])


@contextmanager
def recording_only():
    """Collect, while a brick is recorded, only what the recording made.

    A resident brick's recording makes some hundred thousand short-lived
    Python objects beside the model's millions. Each full collection during
    it, and the one at its publication boundary (:meth:`Page.flush`), walked
    them all: about 1.3 s of a 6 s brick. What lived before the page is set
    aside until it closes, and automatic collection waits for the boundary.
    """
    import gc
    collecting = gc.isenabled()
    gc.disable()
    gc.freeze()
    try:
        yield
    finally:
        gc.unfreeze()
        if collecting:
            gc.enable()


def run(model, call):
    packet = model.environment.packet
    if not (model.no_backprop
            and model.attention.network.sigma_pi_critic and getattr(model, '_packed_replay', None)
            and not packet.eager):
        raise ValueError('compiled training requires noBackprop, sigmaPiCostCritic and a sentence ring')
    if getattr(model, '_mlx_runtime', None) is None:
        backend = os.getenv('MODEL_COMPILE', '').lower()
        if backend in ('inductor-round', 'inductor-brick', 'mlx-brick'):
            from CompiledBrick import Engine
            model._mlx_runtime = Engine(backend)
        elif backend == 'mlx-native':
            from NativeScan import NativeRuntime
            model._mlx_runtime = NativeRuntime()
        else:
            model._mlx_runtime = Runtime()
    policy = model.omission
    if policy._next_draw[:2] != (id(policy.rates), policy.rates._version):
        policy._next_draw = (id(policy.rates), policy.rates._version, bool(policy.rates.any()))
    from HostReads import accelerator_rules
    whole = getattr(model._mlx_runtime, 'backend', None) in ('mlx-brick', 'inductor-brick')
    page = Page(model._mlx_runtime)
    clock = getattr(model, 'when_encoding', None)
    if clock is not None and call['batch_override'][0].device.type == 'mps':
        clock.prepare_fine_phases(call['batch_override'][0].device)
    if whole:
        # The symbol address directory is a topology/admission input.
        # Its CPU lookup cannot run against deferred FX placeholders.
        from ModelAttention import prepare_symbol_bank
        prepare_symbol_bank(model._concept_owner(), call['batch_override'][0].device)
        # On MPS a cold tree flag snapshot calls tolist() through a device
        # copy. Inside Page that copy has only placeholder storage, so it can
        # spuriously enable act and change the motor reconstruction RNG draw.
        model.attention.control.enabled_tree_operators()
        model.attention.control.parts_of_speech.prepare_values()
        model.present()
        # ReferenceClose needs the revision of retained idea orders. A
        # cold order lookup enumerates variable-length relation edges,
        # which cannot be performed on the page's meta placeholders.
        components = getattr(model._concept_owner(), 'components', None)
        if components is not None:
            store = components.reference_close.store
            if store is not None:
                store.prepare_observations()
        packet.mlx_page = page
    packet.mlx_scan = page
    try:
        with accelerator_rules(), recording_only() if whole else nullcontext(), page if whole else nullcontext():
            result = model._run_batch_once(**call)
            if not page.modules and getattr(page.execute, 'backend', None) == 'inductor-round':
                raise RuntimeError('training did not reach the compiled round')
            if whole and not page.materialized:
                raise RuntimeError('compiled brick missed the publication boundary')
            return result
    except BaseException:
        if whole and not page.materialized:
            # No compiled output exists. Never decode placeholder storage
            # as if it contained a real model fault or a valid delivery.
            packet._was_read = True
            packet._delivery = None
        raise
    finally:
        packet.mlx_scan = None
        if whole:
            packet.mlx_page = None


class ReferenceScan:
    """CPU scan runner with the same signature checks as the native method."""
    key = None

    def __call__(self, graph, inputs):
        key = Runtime.signature(graph, inputs)
        self.last_call = dict(reference=True, rebuilt=key != self.key,
                              wrapper_nodes=len(graph.graph.nodes),
                              body_nodes=len(graph.rounds_0.step.graph.nodes),
                              ticks=graph.rounds_0.count, ports=len(inputs))
        self.key = key
        return graph(*inputs)


class BankLayout:
    """Fixed dtype slabs. Each program has its own constant address directory."""
    def __init__(self, layouts):
        self.dtypes = sorted({dtype for layout in layouts for dtype, _ in layout}, key=str)
        self.capacities = [0] * len(self.dtypes)
        self.directories = []
        for layout in layouts:
            offsets = [0] * len(self.dtypes)
            directory = []
            for dtype, shape in layout:
                bank = self.dtypes.index(dtype)
                size = shape.numel()
                directory.append((bank, offsets[bank], size, tuple(shape)))
                offsets[bank] += size
            self.directories.append(directory)
            self.capacities = list(map(max, self.capacities, offsets))

    def pack(self, case, values):
        parts = [[] for _ in self.dtypes]
        for value, (bank, _, _, _) in zip(values, self.directories[case], strict=True):
            parts[bank].append(value.reshape(-1))
        banks = []
        for dtype, size, pieces in zip(self.dtypes, self.capacities, parts, strict=True):
            used = sum(x.numel() for x in pieces)
            if used < size:
                pieces.append(torch.zeros(size-used, dtype=dtype))
            banks.append(torch.cat(pieces))
        return banks

    def unpack(self, case, banks):
        return tuple(banks[i].narrow(0, start, size).reshape(shape)
                     for i, start, size, shape in self.directories[case])


class AdmittedPage(torch.nn.Module):
    """One delegate entry with two admitted bodies and a fixed tensor ABI."""
    def __init__(self, cases):
        super().__init__()
        self.paths = torch.nn.ModuleList([g for g, _, _ in cases])
        self.inputs = BankLayout([layout for _, layout, _ in cases])
        self.outputs = BankLayout([layout for _, _, layout in cases])
        self.lowering = False

    def path(self, index, banks):
        # Page input aliases have already been resolved in flush. Give
        # each mutable port private storage for functionalization.
        args = self.inputs.unpack(index, banks)
        result = self.paths[index](*(x.clone() for x in args))
        return self.outputs.pack(index, result)

    def forward(self, selector, *banks):
        if not self.lowering:
            # CPU reference. The index is supplied by the host binder.
            return self.path(int(selector), banks)
        from MLXScan import admit_begin, admit_else, admit_end
        first = self.path(0, admit_begin(selector, list(banks)))
        second = self.path(1, admit_else(first, list(banks)))
        return admit_end(selector, first, second)


class Admission:
    """Rehearse two arrivals on a disposable student, then seal the plan.

    No parameters, examples or output tensors cross the rehearsal boundary.
    Unknown programs fail before execution rather than reusing a stale binding.
    """
    def __init__(self):
        self.cases = {}
        self.page = None
        self.runtime = None

    def seal(self, *, reference=False):
        if len(self.cases) != 2:
            raise ValueError('expected two distinct admitted page signatures')
        self.page = AdmittedPage(list(self.cases.values()))
        self.runtime = None if reference else Runtime()
        return self

    @staticmethod
    def pad_indices(graph, inputs):
        """Idempotent membership lists may vary in length and iteration order.

        Repeating a live address has exactly the same effect for an index
        fill. A zero sentinel would invent membership. Never pad a list
        that also participates in an additive update or any other use.
        """
        result = list(inputs)
        ports = (n for n in graph.graph.nodes if n.op == 'placeholder')
        for i, (node, x) in enumerate(zip(ports, inputs, strict=True)):
            if (x.ndim != 1 or not x.numel() or x.dtype != torch.long or not node.users
                    or not all(u.target is torch.ops.aten.index_fill_.int_Scalar
                               and u.args[2] is node for u in node.users)):
                continue
            capacity = max(64, 1 << (len(x) - 1).bit_length())
            if len(x) < capacity:
                result[i] = torch.cat((x, x[:1].expand(capacity - len(x))))
        return tuple(result)

    def __call__(self, graph, inputs):
        start = time.perf_counter()
        inputs = self.pad_indices(graph, inputs)
        key = hashlib.sha256(repr(Runtime.signature(graph, inputs)).encode()).hexdigest()
        if self.page is None:
            if key not in self.cases and len(self.cases) == 2:
                raise ValueError('admission full')
            result = graph(*inputs)
            def layout(tensors):
                return tuple((x.dtype, x.shape) for x in tensors)
            self.cases[key] = (graph, layout(inputs), layout(result))
            return result
        if key not in self.cases:
            # A changed program cannot safely reuse the old port layout.
            def mismatch(case):
                previous, layout, _ = case
                for i, (a, b) in enumerate(zip(previous.graph.nodes, graph.graph.nodes)):
                    if a.op == 'output' and b.op == 'output':
                        old, new = (set(n.name for n in v.all_input_nodes) for v in (a, b))
                        if old != new:
                            return ('outputs', sorted(old ^ new)[:8])
                    if a.format_node() != b.format_node():
                        return (i, a.format_node()[:160], b.format_node()[:160])
                return ('ports', len(layout), len(inputs))
            raise ValueError('training page outside the admitted layout',
                             [mismatch(case) for case in self.cases.values()])
        case = list(self.cases).index(key)
        args = (torch.tensor([case], dtype=torch.int32), *self.page.inputs.pack(case, inputs))
        bound = time.perf_counter()
        if self.runtime is None:
            outputs = self.page(*args)
            stats = dict(reference=True)
        else:
            outputs = self.runtime(self.page, args)
            stats = self.runtime.last_call
        loops = [m for m in graph.modules() if hasattr(m, 'lowering') and hasattr(m, 'step')]
        self.last_call = dict(stats, admission=case, bind_s=bound-start, banks=len(args),
                              scans=[(m.count, len(m.step.graph.nodes), m.width) for m in loops],
                              source_ports=len(inputs), bytes=sum(x.nbytes for x in args))
        return self.page.outputs.unpack(case, outputs)

    def save(self, path):
        """Write a disposable plan with no pickled functions or model data."""
        import json
        def layout(items):
            return [(str(dtype), list(shape)) for dtype, shape in items]
        records = [(key, _recipe(graph), layout(inputs), layout(outputs))
                   for key, (graph, inputs, outputs) in self.cases.items()]
        Path(path).write_text(json.dumps(records))

    @classmethod
    def load(cls, path, *, reference=False):
        import json
        def layout(items):
            return tuple((getattr(torch, dtype.split('.')[1]), torch.Size(shape)) for dtype, shape in items)
        admitted = cls()
        for key, record, inputs, outputs in json.loads(Path(path).read_text()):
            admitted.cases[key] = (_restore(record), layout(inputs), layout(outputs))
        return admitted.seal(reference=reference)


class ScanCatalog(Admission):
    """Two admitted layouts, compiled independently, never concatenated.

    Rehearsal transports tensor-free recipes. Shape literals in views,
    workspace widths and the scan clock can differ between admissions.
    Never use padding that would introduce extra learning observations.
    """
    def seal(self, *, reference=False):
        self.methods = {}
        for key, (module, layout, _) in self.cases.items():
            if not hasattr(module, 'rounds_0') or len(list(module.children())) != 1:
                raise ValueError('expected one isolated scan')
            runner = ReferenceScan() if reference else Runtime()
            inputs = tuple(torch.empty(shape, dtype=dtype) for dtype, shape in layout)
            if reference:
                runner.key = Runtime.signature(module, inputs)
            else:
                runner.prepare(module, inputs)
            self.methods[key] = runner
        return self

    def __call__(self, graph, inputs):
        if not hasattr(self, 'methods'):
            return super().__call__(graph, inputs)
        key = hashlib.sha256(repr(Runtime.signature(graph, inputs)).encode()).hexdigest()
        if key not in self.methods:
            def difference(module, layout):
                a, b = module.rounds_0, graph.rounds_0
                if a.count != b.count:
                    return ('ticks', a.count, b.count)
                for i, ((dtype, shape), value) in enumerate(zip(layout, inputs)):
                    if dtype != value.dtype or shape != value.shape:
                        return ('input', i, dtype, shape, value.dtype, value.shape)
                for old, new in ((module, graph), (a.step, b.step)):
                    for x, y in zip(old.graph.nodes, new.graph.nodes):
                        if x.format_node() != y.format_node():
                            return (x.format_node()[:180], y.format_node()[:180])
                return ('ports', len(layout), len(inputs))
            raise ValueError('round outside the admitted scan layouts',
                             [difference(m, layout) for m, layout, _ in self.cases.values()])
        module = self.cases[key][0]
        runner = self.methods[key]
        result = runner(module, inputs)
        self.last_call = dict(runner.last_call, admission=list(self.methods).index(key),
                              methods=len(self.methods), wrapper_nodes=len(graph.graph.nodes),
                              body_nodes=len(module.rounds_0.step.graph.nodes),
                              ticks=module.rounds_0.count, ports=len(inputs))
        return result


def _recipe(module):
    """Encode only the FX vocabulary emitted by Page, including nested scans."""
    def arg(value):
        if isinstance(value, torch.fx.Node):
            return {'node': value.name}
        if isinstance(value, tuple):
            return {'tuple': list(map(arg, value))}
        if isinstance(value, list):
            return list(map(arg, value))
        if isinstance(value, torch.device):
            return {'device': str(value)}
        if isinstance(value, (torch.dtype, torch.layout, torch.memory_format)):
            return {'torch': str(value).split('.')[1]}
        if value is None or isinstance(value, (int, float, str)):
            return value
        raise TypeError(type(value))
    children = {name: (child.count, child.width, _recipe(child.step))
                for name, child in module.named_children()}
    nodes = [(n.op, 'getitem' if n.target is operator.getitem else str(n.target),
              n.name, arg(n.args), {k: arg(v) for k, v in n.kwargs.items()})
             for n in module.graph.nodes]
    return children, nodes


def _restore(record):
    from MLXScan import Rounds
    children, nodes = record
    modules = {name: Rounds(_restore(step), count, width)
               for name, (count, width, step) in children.items()}
    graph = torch.fx.Graph()
    known = {}
    def arg(v):
        if isinstance(v, list):
            return list(map(arg, v))
        if not isinstance(v, dict):
            return v
        if 'node' in v:
            return known[v['node']]
        if 'tuple' in v:
            return tuple(map(arg, v['tuple']))
        if 'device' in v:
            return torch.device(v['device'])
        return getattr(torch, v['torch'])
    for op, target, name, args, kwargs in nodes:
        if op == 'call_function':
            if target == 'getitem':
                target = operator.getitem
            else:
                namespace, packet, overload = target.split('.')
                if namespace != 'aten':
                    raise ValueError(namespace)
                target = getattr(getattr(torch.ops.aten, packet), overload)
        elif op not in ('call_module', 'placeholder', 'output'):
            raise ValueError(op)
        known[name] = graph.create_node(op, target, arg(args), {k: arg(v) for k,v in kwargs.items()}, name)
    return torch.fx.GraphModule(modules, graph)
