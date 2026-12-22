"""Export boundary for staged attention rounds and their local learning barrier.

One page contains compact chooser states and legal menus in physical ring
order. The caller owns sensory ascent, grammar execution and motor decoding.
The exported step consumes through the first end marker, returns chosen
actions and publishes the new critic version atomically with the read cursor.
"""
import torch
from torch import nn
from ContinuousBrick import State, Proposal, Ring, open_ring, step
from ViterbiCredit import DecisionBatch
from LocalLearning import cost_proposals


class DecisionPage(nn.Module):
    def __init__(self, critic, rate, horizon=None, max_step=1.):
        super().__init__()
        self.critic = critic
        self.rate = rate
        self.horizon, self.max_step = horizon, max_step

    def forward(self, features, legal, costs, terminal, valid):
        critic = self.critic
        length, batch, width = features.shape
        q = critic(features.flatten(0, 1)).reshape(length, batch, -1)
        actions = torch.where(legal, q, torch.inf).argmin(-1)
        actions = torch.where(valid, actions, -1)
        tape = DecisionBatch(features, actions, costs, torch.zeros_like(actions), valid,
                        torch.full_like(actions, -1))
        targets = tape.returns(terminal, self.horizon or length, self.max_step)
        params = critic.cost_pi, critic.cost_sigma, critic.bias
        changes = tuple(torch.zeros_like(p) for p in params)
        coverage, _ = cost_proposals(critic, tape, targets, changes)
        pi, sigma, bias = tuple(p + self.rate*d for p,d in zip(params, changes))
        if critic.normalized:
            from SigmaPiOperator import column_simplex
            sigma = column_simplex(sigma[:, 0])[0][:, None]
        return actions.T, (pi, sigma, bias, critic.coverage + coverage)


class Engine(nn.Module):
    def __init__(self, critic, rate, horizon=None, max_step=1.):
        super().__init__()
        self.page = DecisionPage(critic, rate, horizon, max_step)

    def forward(self, ring, states, menus, costs, terminal):
        def transition(window, state):
            # Read physical pages in FIFO order, including a wrapped prefix.
            index = window.data.T.long()
            bad = (index < 0) | (index >= len(states))
            ids = index.clamp(0, len(states)-1).flatten()
            def read(bank):
                return bank.index_select(0, ids).reshape(*window.data.T.shape, *bank.shape[1:])
            legal = read(menus)
            valid = window.valid.T
            errors = (valid & (bad | ~legal.any(-1))).any(0).long()
            names = ('cost_pi', 'cost_sigma', 'bias', 'coverage')
            params = {'critic.'+name: x for name,x in zip(names, state.weights)}
            actions, weights = torch.func.functional_call(
                self.page, params, (read(states), legal, read(costs), terminal, valid))
            return Proposal(State((), (), weights), actions, valid.any(0), errors)
        return step(ring, transition)


def example(critic, batch, rounds):
    """A full ring for tracing. All runtime inputs, including weights, are explicit."""
    n = batch * rounds
    state = State((), (), tuple(p.detach().clone() for p in
                  (critic.cost_pi, critic.cost_sigma, critic.bias, critic.coverage)))
    data = torch.arange(n).reshape(batch, rounds)
    ring = open_ring(state, data, torch.zeros(batch, 1, rounds, dtype=torch.long))
    end = torch.zeros_like(ring.boundary)
    end[:, -1] = 2
    ring = ring._replace(data=data, boundary=end, written=ring.written+rounds)
    return (ring, torch.zeros(n, critic.inputs), torch.ones(n, len(critic.names), dtype=torch.bool),
            torch.zeros(n), torch.zeros(batch))


def lower(engine, inputs, path):
    from torch.utils._pytree import _register_namedtuple, SUPPORTED_SERIALIZED_TYPES
    for cls in (State, Ring):
        if cls not in SUPPORTED_SERIALIZED_TYPES:
            _register_namedtuple(cls, serialized_type_name="BasicModel." + cls.__name__)
    program = torch.export.export(engine, inputs, strict=False)
    write_delegate(program, path)
    return program


def integer_addresses(program):
    """Reassert integer addresses at the MLX read/write boundary.

    MLX floor division promotes integers to float, even when the ATen
    result type is long. Casting to the other legal index width survives
    redundant-cast elimination. No table larger than int32 is narrowed.
    """
    aten = torch.ops.aten
    graph = program.graph
    factories = {aten.full.default: 0, aten.new_full.default: 1,
                 aten.zeros.default: 0, aten.ones.default: 0,
                 aten.new_zeros.default: 1, aten.new_ones.default: 1}
    for node in list(graph.nodes):
        # MLX full rejects zero dimensions. An empty view of a nonempty
        # allocation preserves rank, dtype and all downstream padding.
        axis_arg = factories.get(node.target)
        if axis_arg is not None and 0 in node.args[axis_arg]:
            shape = node.args[axis_arg]
            with graph.inserting_before(node):
                size = [max(1, dim) for dim in shape]
                args = list(node.args)
                args[axis_arg] = size
                value = graph.call_function(node.target, tuple(args), node.kwargs)
                value.meta.update(node.meta)
                value.meta['val'] = node.meta['val'].new_empty(size)
                for axis, dim in enumerate(shape):
                    if dim == 0:
                        view = graph.call_function(aten.slice.Tensor, (value, axis, 0, 0))
                        view.meta.update(node.meta)
                        view.meta['val'] = value.meta['val'].narrow(axis, 0, 0)
                        value = view
            node.replace_all_uses_with(value)
            graph.erase_node(node)
            continue
        if node.target not in (aten.index.Tensor, aten.index_select.default,
                               aten.embedding.default):
            continue
        position = 1 if node.target in (aten.index.Tensor, aten.embedding.default) else 2
        def cast(index):
            value = index.meta['val']
            if value.dtype != torch.long or max(node.args[0].meta['val'].shape, default=0) >= 2**31:
                return index
            with graph.inserting_before(node):
                result = graph.call_function(aten._to_copy.default, (index,), {'dtype': torch.int32})
                result.meta.update(index.meta)
                result.meta['val'] = value.int()
            return result
        node.update_arg(position, torch.fx.map_arg(node.args[position], cast))
    program.graph_module.recompile()
    program.validate()


def _mask_operands(module):
    """Restore mask types after Edge eliminates redundant ATen casts."""
    from executorch.exir.dialects._ops import ops
    from torch.fx.passes.infra.pass_base import PassResult
    aten = ops.edge.aten
    graph = module.graph
    masks = {aten.bitwise_and.Tensor, aten.bitwise_and.Scalar,
             aten.bitwise_or.Tensor, aten.bitwise_or.Scalar,
             aten.bitwise_xor.Tensor, aten.bitwise_xor.Scalar,
             aten.bitwise_not.default}
    casts = {}
    copies = False
    for node in list(graph.nodes):
        # Functionalization can emit prims.copy_strided for a journal view.
        # MLX addresses logical coordinates. After view decomposition the
        # storage stride is private, so retain the copy and logical shape.
        if node.target == ops.edge.prims.copy_strided.default:
            if any('as_strided' in str(user.target) for user in node.users):
                raise ValueError('MLX cannot discard an observed storage stride')
            node.target = aten.clone.default
            node.args = (node.args[0],)
            node.kwargs = {'memory_format': torch.contiguous_format}
            node.meta['val'] = node.meta['val'].contiguous()
            copies = True
            continue
        if node.target not in masks:
            continue
        for i, arg in enumerate(node.args):
            if not isinstance(arg, torch.fx.Node):
                continue
            val = arg.meta['val']
            if val.dtype == torch.bool:
                continue
            if arg not in casts:
                # Contiguous width conversion survives MLX's elimination
                # of dtype-only casts. Keep both sides of the mask exact.
                with graph.inserting_before(node):
                    typed = graph.call_function(
                        aten._to_copy.default, (arg,),
                        {'dtype': val.dtype, 'memory_format': torch.contiguous_format})
                    typed.meta.update(arg.meta)
                    typed.meta['val'] = val.contiguous()
                    casts[arg] = typed
            node.update_arg(i, casts[arg])
    if casts or copies:
        module.recompile()
    return PassResult(module, bool(casts) or copies)


def audit_delegate(binary):
    """Check the serialized plan, including copy-backs inserted after Edge."""
    from executorch.exir._serialize._program import deserialize_pte_binary
    from executorch.exir.schema import DelegateCall, KernelCall

    plans = deserialize_pte_binary(binary).program.execution_plan
    if len(plans) != 1 or plans[0].name != 'forward':
        raise RuntimeError('expected one forward execution plan')
    plan = plans[0]
    calls = [instruction.instr_args for chain in plan.chains for instruction in chain.instructions]
    delegates = [plan.delegates[c.delegate_index].id for c in calls if isinstance(c, DelegateCall)]
    kernels = [plan.operators[c.op_index].name for c in calls if isinstance(c, KernelCall)]
    if delegates != ['MLXBackend'] or len(calls) != 1 or len(plan.delegates) != 1:
        raise RuntimeError(f'{len(delegates)} delegate calls, {len(kernels)} portable kernels '
                           f'{sorted(set(kernels))}, {len(calls)} instructions')
    return plan.name, delegates[0], len(kernels)


def _explicit_writes(program, *, prediction):
    """Publish writebacks as trailing outputs, never portable copy_ instructions.

    Live pages already return each modified input. Offline programs may have
    other writes. Return those in signature order after the original results.
    """
    from torch.export.graph_signature import OutputKind, OutputSpec
    from torch.utils._pytree import tree_flatten

    specs = program.graph_signature.output_specs
    output = next(n for n in program.graph.nodes if n.op == 'output')
    pairs = list(zip(output.args[0], specs, strict=True))
    writes = (OutputKind.USER_INPUT_MUTATION, OutputKind.BUFFER_MUTATION)
    results = [(n, s) for n, s in pairs if s.kind not in writes]
    if len(results) == len(pairs):
        return
    explicit = {n for n, _ in results}
    for n, spec in pairs:
        # The standalone head resets these scratch buffers to captured
        # seeds on every call. Only its prediction is part of the ABI.
        if (prediction and spec.kind == OutputKind.BUFFER_MUTATION
                and spec.target.startswith('_model.stm._live_')):
            continue
        if spec.kind in writes and n not in explicit:
            results.append((n, OutputSpec(OutputKind.USER_OUTPUT, spec.arg, None)))
    output.args = (tuple(n for n, _ in results),)
    specs[:] = [s for _, s in results]
    signature = program.module_call_graph[0].signature
    signature.out_spec = tree_flatten(output.args[0])[1]
    program.graph.eliminate_dead_code()
    program.graph_module.recompile()
    program.validate()


def write_delegate(program, path, *, prediction=False):
    """Never publish a partial lowering as an all-device engine."""
    from executorch import exir
    from executorch.backends.mlx.partitioner import MLXPartitioner, MLXOperatorSupport
    from torch.fx.passes.infra.partitioner import Partition

    class CompletePump(MLXPartitioner):
        def generate_partitions(self, edge_program):
            # We require the entire function. Avoid building transitive
            # dependency sets for ~100k nodes just to rediscover one group.
            support = MLXOperatorSupport(edge_program, self.compile_specs)
            nodes = [n for n in edge_program.graph.nodes if n.op == 'call_function']
            rejected = {str(n.target) for n in nodes if not support.is_node_supported({}, n)}
            if rejected:
                raise RuntimeError(f'MLX does not support {sorted(rejected)}')
            return [Partition(0, nodes)]

    _explicit_writes(program, prediction=prediction)
    integer_addresses(program)
    # Keep native clone/to operators on the live page. The generic Edge
    # layout pass cannot represent a permuted four-axis STM slice (1,2,0,3).
    config = exir.EdgeCompileConfig(_skip_dim_order=True)
    edge = exir.to_edge_transform_and_lower(program, transform_passes=[_mask_operands],
                                            partitioner=[CompletePump()], compile_config=config)
    calls = [str(n.target) for n in edge.exported_program().graph.nodes if n.op == 'call_function']
    delegates = sum('executorch_call_delegate' in op for op in calls)
    remaining = {op for op in calls if 'getitem' not in op and 'executorch_call_delegate' not in op}
    if delegates != 1 or remaining:
        raise RuntimeError(f'{delegates} MLX partitions, remaining ops {remaining}')
    binary = edge.to_executorch().buffer
    audit_delegate(binary)
    from pathlib import Path
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'wb') as stream:
        stream.write(binary)
