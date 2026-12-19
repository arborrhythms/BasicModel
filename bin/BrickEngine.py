"""Export boundary for staged attention rounds and their local learning barrier.

One page contains compact chooser states and legal menus in physical ring
order. The caller owns sensory ascent, grammar execution and motor decoding.
The exported step consumes through the first end marker, returns chosen
actions and publishes the new critic version atomically with the read cursor.
"""
import torch
from torch import nn
from ContinuousBrick import State, Proposal, Ring, open_ring, step
from ViterbiCredit import CostTape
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
        tape = CostTape(features, actions, costs, torch.zeros_like(actions), valid,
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
    for node in list(graph.nodes):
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


def write_delegate(program, path, *, native_layout=False):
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

    integer_addresses(program)
    # Keep native clone/to operators on the live page. The generic Edge
    # layout pass cannot represent a permuted four-axis STM slice (1,2,0,3).
    config = exir.EdgeCompileConfig(_skip_dim_order=native_layout)
    edge = exir.to_edge_transform_and_lower(program, partitioner=[CompletePump()], compile_config=config)
    calls = [str(n.target) for n in edge.exported_program().graph.nodes if n.op == 'call_function']
    delegates = sum('executorch_call_delegate' in op for op in calls)
    remaining = {op for op in calls if 'getitem' not in op and 'executorch_call_delegate' not in op}
    if delegates != 1 or remaining:
        raise RuntimeError(f'{delegates} MLX partitions, remaining ops {remaining}')
    with open(path, 'wb') as stream:
        stream.write(edge.to_executorch().buffer)
