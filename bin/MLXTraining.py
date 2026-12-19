"""Late-bound training pages. Build tensor metadata on the host, run math once.

A page may have new lexical addresses, changed table sizes and a different
schedule. Bind by actual tensor identity on every page. Only reuse a method
when both the computation and the input layout match.
"""
import hashlib
import operator
from pathlib import Path
import tempfile
import weakref

import torch
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_map_only


def lower(graph, inputs, path):
    from BrickEngine import write_delegate
    from MLXWrites import rules
    from PumpExport import decompositions
    ep = torch.export.export(graph, inputs, strict=False).run_decompositions({})
    write_delegate(ep.run_decompositions({**decompositions(), **rules()}), path, native_layout=True)


class Runtime:
    """One bounded cache per training model. Never retain example values."""
    def __init__(self):
        self.key = self.program = self.method = None

    def __getstate__(self):
        # Only the model owns checkpoint state. Recompile after restore.
        return dict(key=None, program=None, method=None)

    def __call__(self, graph, inputs):
        key = (hashlib.sha256(graph.code.encode()).digest(),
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
        return self.method.execute(inputs)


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
        self.inputs = {}
        self.values = {}
        self.written = set()
        self.done = False

    def node(self, x):
        entry = self.values.get(id(x))
        if entry is not None and entry[0]() is x:
            return entry[1]
        if x.device.type != 'cpu':
            raise ValueError('ExecuTorch expects CPU staging tensors')
        name = 'input_' + str(len(self.inputs))
        with self.graph.inserting_before(next(iter(self.graph.nodes), None)):
            node = self.graph.placeholder(name)
        self.inputs[node] = x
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
                return self.__torch_dispatch__(torch.ops.aten.copy_.default, types, (args[0], sample))
            return op(*args, **kwargs)
        if op is torch.ops.aten.lift_fresh.default:
            return op(*args, **kwargs)
        a, k = _map(self.node, (args, kwargs))
        n = self.graph.call_function(op, a, k)
        if torch.Tag.inplace_view in op.tags:
            return op(*args, **kwargs)
        if schema.is_mutable:
            if not schema.arguments[0].alias_info or not schema.arguments[0].alias_info.is_write:
                raise ValueError(f'unsupported out operation {op}')
            self.written.add(args[0].untyped_storage()._cdata)
            return args[0]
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
            if x is not None and node not in self.inputs:
                outputs.append((x, node))
        live = {id(x) for x, _ in outputs}
        if any(id(value) not in live for value in updates.values()):
            raise RuntimeError('MLX lost a local weight proposal')
        self.graph.output(tuple(node for _, node in outputs))
        self.graph.eliminate_dead_code()
        for node in list(self.inputs):
            if not node.users:
                self.graph.erase_node(node)
        module = torch.fx.GraphModule({}, self.graph)
        originals = tuple(self.inputs[n] for n in self.graph.nodes if n.op == 'placeholder')
        inputs = tuple(x.detach().clone(memory_format=torch.contiguous_format) for x in originals)
        with torch.utils._python_dispatch._pop_mode_temporarily():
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
