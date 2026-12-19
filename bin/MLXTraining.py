"""Late-bound training pages. Build tensor metadata on the host, run math once.

A page may have new lexical addresses, changed table sizes and a different
schedule. Bind by actual tensor identity on every page. Only reuse a method
when both the computation and the input layout match.
"""
import hashlib
import operator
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
    loops = [child for child in graph.children() if hasattr(child, "lowering")]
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

    def prepare(self, graph, inputs):
        """Bind once, before the first delivery. Subsequent calls take tensors."""
        code = '\n'.join(m.code for m in graph.modules() if isinstance(m, torch.fx.GraphModule))
        key = (hashlib.sha256(code.encode()).digest(),
               tuple(m.count for m in graph.children() if hasattr(m, 'lowering')),
               tuple((x.dtype, x.shape, x.stride()) for x in inputs))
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
        trained = method.execute(inputs)
        self.last_call = dict(rebuilt=method is not previous, prepare_s=bound-start,
                              execute_s=time.perf_counter()-bound,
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
    return tree_map_only(torch.Tensor, fn, obj)


def _shape(x, device):
    return torch.empty_strided(x.shape, x.stride(), dtype=x.dtype, device=device)


class Page(TorchDispatchMode):
    """Keep ordinary Python bookkeeping, replacing ATen evaluation by FX nodes.

    Pending tensors have storage so the original view/alias relationships
    survive. No user of the page may read them before the packet barrier.
    """
    def __init__(self, execute):
        super().__init__()
        self.execute = execute
        self.graph = torch.fx.Graph()
        self.modules = {}
        self.inputs = {}
        self.values = {}
        self.input_storage = set()
        self.written = set()
        self.draws = []
        self.done = False

    def node(self, x):
        entry = self.values.get(id(x))
        if entry is not None and entry[0]() is x:
            return entry[1]
        if x.device.type != 'cpu':
            raise ValueError('ExecuTorch expects CPU staging tensors')
        if not x.numel() and self.execute is not None:
            # PyTorch and the MLX runtime disagree about contiguous strides
            # for [N,0]. No mutable bytes cross the boundary for these slots.
            node = self.graph.call_function(torch.ops.aten.full.default, (list(x.shape), 0),
                                            {'dtype': x.dtype, 'device': x.device})
            self.values[id(x)] = weakref.ref(x), node
            return node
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
        schema = op._schema
        # Exploration draws and tensor literals are external input slots.
        if torch.Tag.nondeterministic_seeded in op.tags:
            if schema.is_mutable:
                if op is not torch.ops.aten.exponential_.default:
                    raise ValueError(f'unsupported random mutation {op}')
                sample = torch.empty_like(args[0]).exponential_(*args[1:], **kwargs)
                if self.execute is None:
                    self.draws.append((self.node(sample), sample,
                                       lambda: torch.empty_like(sample).exponential_(*args[1:], **kwargs)))
                return self.__torch_dispatch__(torch.ops.aten.copy_.default, types, (args[0], sample))
            sample = op(*args, **kwargs)
            if self.execute is None:
                self.draws.append((self.node(sample), sample, lambda: op(*args, **kwargs)))
            return sample
        if op is torch.ops.aten.lift_fresh.default:
            return op(*args, **kwargs)
        a, k = _map(self.node, (args, kwargs))
        n = self.graph.call_function(op, a, k)
        if torch.Tag.inplace_view in op.tags:
            return op(*args, **kwargs)
        if schema.is_mutable:
            if schema.arguments[0].alias_info and schema.arguments[0].alias_info.is_write:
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
        if any(ret.alias_info for ret in schema.returns):
            # View construction changes only size, offset and stride.
            result = op(*args, **kwargs)
        else:
            ma, mk = _map(lambda x: _shape(x, 'meta'), (args, kwargs))
            if 'device' in mk:
                mk['device'] = torch.device('meta')
            result = _map(lambda x: _shape(x, 'cpu'), op(*ma, **mk))
        def record(value, node):
            if torch.is_tensor(value):
                self.values[id(value)] = weakref.ref(value), node
            elif isinstance(value, (tuple, list)):
                for i, part in enumerate(value):
                    record(part, self.graph.call_function(operator.getitem, (node, i)))
        record(result, n)
        return result

    def repeat(self, step, initial, count, session):
        """Record one stabilized round. State and learning buffers travel together."""
        with torch.utils._python_dispatch._pop_mode_temporarily():
            from MLXScan import Rounds

        journal = session is not None and session.strokes is not None
        if journal:
            offset = session.stroke_count
            storage = session.strokes.new_zeros(count + offset, *session.strokes.shape[1:])
            storage[:offset].copy_(session.strokes[:offset])
            session.strokes = storage
            session.stroke_count = torch.tensor([offset], device=storage.device)
        current = tuple(x.clone(memory_format=torch.contiguous_format) for x in initial)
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
        nested = Page(None)
        with torch.utils._python_dispatch._pop_mode_temporarily(), nested:
            for x in current:
                nested.node(x)
            after = step(current)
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
        nested.graph.eliminate_dead_code()
        inputs = {id(x): node for node, x in nested.inputs.items()}
        changing = set(map(id, ports))
        if any(id(sample) in changing for _, sample, _ in nested.draws):
            raise ValueError('exploration draw used as mutable scan state')
        fixed = tuple(x for n, x in nested.inputs.items() if n.users and id(x) not in changing)
        # Preserve interleaved sampling order. Only the rows change with
        # the scan cursor, never the state or the exploration distribution.
        with torch.utils._python_dispatch._pop_mode_temporarily():
            samples = {n: [x] for n, x, _ in nested.draws}
            for _ in range(count-1):
                for n, _, draw in nested.draws:
                    samples[n].append(draw())
            arrays = {key: torch.stack(rows) for key, rows in samples.items()}
        # Placeholders must follow the explicit carry first, regardless of
        # the order in which the body encountered external tensors.
        g = torch.fx.Graph()
        remap = {}
        for x in (*ports, *fixed):
            old = inputs[id(x)]
            remap[old] = g.placeholder(old.name)
        if samples:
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
        if samples:
            cursor = torch.zeros(1, dtype=torch.long)
            first_fixed = list(g.nodes)[len(ports)]
            first_fixed.prepend(counter)
            output = next(n for n in g.nodes if n.op == 'output')
            output.args = ((*output.args[0], counter),)
            fixed = tuple(arrays.get(inputs[id(x)], x) for x in fixed)
        args = (*ports, cursor) if samples else ports
        self.modules[name] = Rounds(torch.fx.GraphModule({}, g), count, len(args))
        loop = self.graph.call_module(name, tuple(self.node(x) for x in (*args, *fixed)))
        result = []
        for i, x in enumerate(ports):
            item = self.graph.call_function(operator.getitem, (loop, i))
            if i < len(current):
                with torch.utils._python_dispatch._pop_mode_temporarily():
                    out = torch.empty_like(x)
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
        for ref, node in self.values.values():
            x = ref()
            if x is not None and x.numel() and node not in self.inputs:
                outputs.append((x, node))
        live = {id(x) for x, _ in outputs}
        if any(value.numel() and id(value) not in live for value in updates.values()):
            raise RuntimeError('MLX lost a local weight proposal')
        self.graph.output(tuple(node for _, node in outputs))
        module = torch.fx.GraphModule(self.modules, self.graph)
        self.graph.eliminate_dead_code()
        for node in list(self.inputs):
            if not node.users:
                self.graph.erase_node(node)
        module.recompile()
        originals = tuple(self.inputs[n] for n in self.graph.nodes if n.op == 'placeholder')
        inputs = tuple(x.detach().clone(memory_format=torch.contiguous_format) for x in originals)
        with torch.utils._python_dispatch._pop_mode_temporarily(), torch.autocast("cpu", enabled=False):
            results = self.execute(module, inputs)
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
        if delivery.payload[:delivery.width + len(delivery.flags)].any():
            packet.drain()
        for (target, _), value in pairs:
            if target is delivery.payload:
                continue
            # A broadcast aliases one physical cell along every expanded axis.
            slices = tuple(slice(0, 1) if stride == 0 else slice(None) for stride in target.stride())
            target[slices].copy_(value[slices])


def run(model, call):
    packet = model.environment.packet
    if not (model.no_backprop and model.single_pump and model.sparse_graph
            and model.attention_network.sigma_pi_critic and getattr(model, '_packed_replay', None)
            and not packet.eager):
        raise ValueError('MLX requires singlePump, sparseGraph, noBackprop, sigmaPiCostCritic and a sentence ring')
    if getattr(model, '_mlx_runtime', None) is None:
        model._mlx_runtime = Runtime()
    policy = model.omission
    if policy._next_draw[:2] != (id(policy.rates), policy.rates._version):
        policy._next_draw = (id(policy.rates), policy.rates._version, bool(policy.rates.any()))
    page = Page(model._mlx_runtime)
    packet.mlx_page = page
    try:
        from HostReads import accelerator_rules
        with accelerator_rules(), page:
            result = model._run_batch_once(**call)
        if not page.done:
            raise RuntimeError('training brick did not reach the MLX barrier')
        return result
    except BaseException:
        # Shape-only packet checks have no values if tracing was interrupted.
        if not page.done:
            packet._was_read = True
        packet._delivery = None
        raise
    finally:
        packet.mlx_page = None
