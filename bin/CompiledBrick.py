"""One executable per admitted tensor program. No per-operator compilation."""
import time

import torch

from MLXTraining import Runtime


def _metal_predicate(x, dim=None, keepdim=False, *, all_true=False):
    """Avoid Metal any's string-typed threadgroup accumulator in a fused mask."""
    match = (x == 0) if all_true else (x != 0)
    if isinstance(dim, (list, tuple)) and not dim:
        return x.bool().to(torch.uint8 if x.dtype == torch.uint8 else torch.bool)
    count = match.sum(dim=dim, keepdim=keepdim, dtype=torch.int32)
    value = (count == 0) if all_true else (count != 0)
    return value.byte() if x.dtype == torch.uint8 else value


def metal_predicates(module):
    """Rewrite reductions in the admitted FX graph before AOT decomposition."""
    aten = torch.ops.aten
    changed = False
    for node in module.graph.nodes:
        if node.target in (aten.any.default, aten.any.dim, aten.any.dims,
                           aten.all.default, aten.all.dim, aten.all.dims):
            node.kwargs = dict(node.kwargs, all_true=node.target.overloadpacket is aten.all)
            node.target = _metal_predicate
            changed = True
    if changed:
        module.recompile()


class Engine:
    def __init__(self, backend):
        if backend not in ('inductor-round', 'inductor-brick', 'mlx-brick'):
            raise ValueError(backend)
        self.backend = backend
        self.methods = {}
        self.round_methods = {}
        from NativeScan import _layout_limit
        self.capacity = _layout_limit() if backend == 'mlx-brick' else 4

    def __call__(self, graph, inputs):
        loops = [node for node in graph.graph.nodes if node.op == 'call_module']
        if len(loops) != 1 or loops[0].target != 'rounds_0':
            raise ValueError('expected exactly one admitted round loop')
        rounds = graph.rounds_0
        whole = self.backend != 'inductor-round'
        module = graph if whole else rounds.step
        if not whole:
            # Page omits zero-size inputs from its boundary.
            bindings = dict(zip((n for n in graph.graph.nodes if n.op == 'placeholder'), inputs, strict=True))
            for node in graph.graph.nodes:
                if node.op == 'call_module':
                    break
                if node.op == 'call_function':
                    if node.target != torch.ops.aten.full.default:
                        raise ValueError(node.target)
                    bindings[node] = node.target(*node.args, **node.kwargs)
            inputs = tuple(bindings[n] for n in node.args)
        key = (tuple(x.device for x in inputs), Runtime.signature(module, inputs))
        rebuilt = key not in self.methods
        prepared = time.perf_counter()
        if rebuilt:
            if self.backend.startswith('inductor') and any(t.device.type == 'mps' for t in inputs):
                metal_predicates(rounds.step)
                from util import configure_metal_fusion
                configure_metal_fusion(torch._inductor.config, lambda msg: None)
            if len(self.methods) >= self.capacity:
                del self.methods[next(iter(self.methods))]
            if whole:
                fn = compile_brick(graph, inputs, self.backend, round_methods=self.round_methods)
            else:
                fn = torch._inductor.compile(module, list(inputs))
            self.methods[key] = fn
        fn = self.methods[key]
        start = time.perf_counter()
        if whole:
            result = fn(*inputs)
        else:
            state, fixed = inputs[:rounds.width], inputs[rounds.width:]
            for _ in range(rounds.count):
                state = fn(*state, *fixed)
            result = [state[n.args[1]] for n in graph.graph.output_node().args[0]]
        self.last_call = dict(unit=self.backend, rebuilt=rebuilt, ticks=rounds.count,
                              nodes=len(module.graph.nodes), prepare_s=start - prepared, execute_s=time.perf_counter() - start)
        self.last_call.update(getattr(fn, "timings", {}))
        return result


class Loop(torch.nn.Module):
    """One FX subgraph for the entire round, including its credit writes."""
    def __init__(self, rounds):
        super().__init__()
        self.step, self.count, self.width = rounds.step, rounds.count, rounds.width

    def forward(self, *args):
        width = self.width

        def condition(t, *state):
            return t < self.count

        def body(t, *ports):
            # AOT requires the carried inputs and outputs not to alias.
            # Only the mutable set needs private storage.
            current = tuple(x.clone() for x in ports[:width])
            result = self.step(*current, *ports[width:])
            return (t + 1, *(x.clone(memory_format=torch.contiguous_format) for x in result))

        # Inductor can lower while_loop to a host wrapper. The trip
        # count is static. Keep its scalar on CPU so wrapper control
        # never waits for a device predicate. All lane masks stay live.
        clock = torch.zeros((), dtype=torch.int64, device="cpu")
        # Views in different ports may share backing storage. The higher
        # order operator requires independent ports even for read-only inputs.
        state = tuple(x.clone(memory_format=torch.contiguous_format) for x in args[:width])
        fixed = tuple(x.clone() for x in args[width:])
        return torch.ops.higher_order.while_loop(condition, body, (clock, *state), fixed)[1:]


def _cpu_inner_fusion(nodes):
    # The CPU outer-loop buffer rewriter in torch 2.15 can look up a
    # removed buffer after combining reductions across loop boundaries.
    # Retain vector and pointwise fusion inside the original loop nests.
    from torch._inductor.codegen.cpp import OuterLoopFusedSchedulerNode
    return [inner for n in nodes for inner in
            (n.get_outer_nodes() if isinstance(n, OuterLoopFusedSchedulerNode) else (n,))]


def compile_brick(graph, inputs, backend, *, round_methods=None):
    if backend == 'inductor-brick':
        graph.rounds_0 = Loop(graph.rounds_0)
        from torch._subclasses.fake_tensor import FakeTensorMode
        from torch.fx.experimental.symbolic_shapes import ShapeEnv
        # The loop fake kernel requires a shape environment even at fixed sizes.
        mode = FakeTensorMode(shape_env=ShapeEnv(), static_shapes=True)
        options = ({"_post_fusion_custom_pass": _cpu_inner_fusion}
                   if all(x.device.type == "cpu" for x in inputs) else {})
        return torch._inductor.compile(graph, [mode.from_tensor(x) for x in inputs], options=options)
    from NativeScan import compile_page
    return compile_page(graph, inputs, round_methods=round_methods)
