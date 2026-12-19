"""Lower a fixed recurrent tensor transition to MLX's native ScanNode."""
import torch
from executorch.backends.mlx.builder.op_registry import REGISTRY
from executorch.backends.mlx.serialization.mlx_graph_schema import IdCopyNode, ScanNode


@torch.library.custom_op('basicmodel::scan_begin', mutates_args=())
def begin(state: list[torch.Tensor]) -> list[torch.Tensor]:
    return [x.clone() for x in state]


@begin.register_fake
def _begin_fake(state):
    return [x.clone() for x in state]


@torch.library.custom_op('basicmodel::scan_end', mutates_args=())
def end(state: list[torch.Tensor], fixed: list[torch.Tensor], ticks: torch.Tensor) -> list[torch.Tensor]:
    return [x.clone() for x in state]


@end.register_fake
def _end_fake(state, fixed, ticks):
    return [x.clone() for x in state]


def _copy(p, source, dest):
    p.emit(IdCopyNode(x=p.slot_to_tid(source), out=p.slot_to_tid(dest)))


@REGISTRY.register(torch.ops.basicmodel.scan_begin.default)
def _enter(p, node):
    values, = p.args(node)
    # Give loop-carried slots lifetimes independent of the last FX use.
    holder = torch.fx.Graph().placeholder('carry_' + node.name)
    holder.meta.update(node.meta)
    carry = p.make_or_get_slots(holder)
    for x, slot in zip(values, carry, strict=True):
        _copy(p, x, slot)
    chain = p.new_chain()
    p.basicmodel_scan = chain, chain.__enter__(), carry
    for slot, output in zip(carry, p.make_or_get_slots(node), strict=True):
        _copy(p, slot, output)


@REGISTRY.register(torch.ops.basicmodel.scan_end.default)
def _leave(p, node):
    values, _, ticks = p.args(node)
    chain, index, carry = p.basicmodel_scan
    for x, slot in zip(values, carry, strict=True):
        _copy(p, x, slot)
    chain.__exit__(None, None, None)
    del p.basicmodel_scan
    _, sliced = p.make_tmp_slot()
    p.emit(ScanNode(originals=[p.slot_to_tid(ticks)], sliced=[p.slot_to_tid(sliced)],
                    outputs=[], carry=[p.slot_to_tid(s) for s in carry],
                    body_chain_idx=index, scan_axis=1))
    for slot, output in zip(carry, p.make_or_get_slots(node), strict=True):
        _copy(p, slot, output)


class Rounds(torch.nn.Module):
    """Explicit state, local accumulators and shared immutable inputs."""
    def __init__(self, step, count, width):
        super().__init__()
        self.step, self.count, self.width = step, count, width
        self.lowering = False

    def forward(self, *args):
        state, fixed = args[:self.width], args[self.width:]
        if self.lowering:
            clock = torch.ones((1, self.count), device=state[0].device)
            # ExecuTorch's Tensor[] validator inspects the length of the
            # first return. Give scalar turns a one-element wire at both
            # boundaries, preserving their rank inside and outside the scan.
            def wires(values):
                return [x.reshape(1) if x.ndim == 0 else x for x in values]

            def restore(values):
                return tuple(x.reshape(()) if old.ndim == 0 else x
                             for old, x in zip(state, values, strict=True))

            carried = restore(begin(wires(state)))
            values = self.step(*carried, *fixed)
            return restore(end(wires(values), list(fixed), clock))
        for _ in range(self.count):
            state = self.step(*state, *fixed)
        return state
