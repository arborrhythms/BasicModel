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
    if not hasattr(p, "basicmodel_scans"):
        p.basicmodel_scans = []
    p.basicmodel_scans.append((chain, chain.__enter__(), carry))
    for slot, output in zip(carry, p.make_or_get_slots(node), strict=True):
        _copy(p, slot, output)


@REGISTRY.register(torch.ops.basicmodel.scan_end.default)
def _leave(p, node):
    values, _, ticks = p.args(node)
    chain, index, carry = p.basicmodel_scans.pop()
    for x, slot in zip(values, carry, strict=True):
        _copy(p, x, slot)
    chain.__exit__(None, None, None)
    if not p.basicmodel_scans:
        del p.basicmodel_scans
    _, sliced = p.make_tmp_slot()
    p.emit(ScanNode(originals=[p.slot_to_tid(ticks)], sliced=[p.slot_to_tid(sliced)],
                    outputs=[], carry=[p.slot_to_tid(s) for s in carry],
                    body_chain_idx=index, scan_axis=1))
    for slot, output in zip(carry, p.make_or_get_slots(node), strict=True):
        _copy(p, slot, output)


class Rounds(torch.nn.Module):
    """Explicit state, local accumulators and shared immutable inputs."""
    def __init__(self, step, count, width, *, runtime_limit=False):
        super().__init__()
        self.step, self.count, self.width = step, count, width
        self.runtime_limit = runtime_limit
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


# The selector is one host-supplied admission bit, independent of the scan.
# Each case owns its complete recurrent program and writes identical output
# banks. No device-computed predicate is read back to select a case.
@torch.library.custom_op('basicmodel::admit_begin', mutates_args=())
def admit_begin(selector: torch.Tensor, banks: list[torch.Tensor]) -> list[torch.Tensor]:
    return [x.clone() for x in banks]


@admit_begin.register_fake
def _admit_begin_fake(selector, banks):
    return [torch.empty_like(x) for x in banks]


@torch.library.custom_op('basicmodel::admit_else', mutates_args=())
def admit_else(result: list[torch.Tensor], banks: list[torch.Tensor]) -> list[torch.Tensor]:
    return [x.clone() for x in banks]


@admit_else.register_fake
def _admit_else_fake(result, banks):
    return [torch.empty_like(x) for x in banks]


@torch.library.custom_op('basicmodel::admit_end', mutates_args=())
def admit_end(selector: torch.Tensor, first: list[torch.Tensor],
              second: list[torch.Tensor]) -> list[torch.Tensor]:
    return [torch.where(selector.bool(), b, a) for a, b in zip(first, second, strict=True)]


@admit_end.register_fake
def _admit_end_fake(selector, first, second):
    return [torch.empty_like(x) for x in first]


@REGISTRY.register(torch.ops.basicmodel.admit_begin.default)
def _case_start(p, node):
    _, inputs = p.args(node)
    chain = p.new_chain()
    p.basicmodel_cases = chain, chain.__enter__()
    for src, dest in zip(inputs, p.make_or_get_slots(node), strict=True):
        _copy(p, src, dest)


@REGISTRY.register(torch.ops.basicmodel.admit_else.default)
def _case_next(p, node):
    _, inputs = p.args(node)
    previous, first = p.basicmodel_cases
    previous.__exit__(None, None, None)
    chain = p.new_chain()
    p.basicmodel_cases = chain, first, chain.__enter__()
    for src, dest in zip(inputs, p.make_or_get_slots(node), strict=True):
        _copy(p, src, dest)


@REGISTRY.register(torch.ops.basicmodel.admit_end.default)
def _case_end(p, node):
    from executorch.backends.mlx.serialization.mlx_graph_schema import IfNode, ItemIntNode
    selector, saved, result = p.args(node)
    chain, first, second = p.basicmodel_cases
    for src, dest in zip(result, saved, strict=True):
        _copy(p, src, dest)
    chain.__exit__(None, None, None)
    del p.basicmodel_cases
    _, value = p.make_tmp_value_slot()
    p.emit(ItemIntNode(x=p.slot_to_tid(selector), out=p.slot_to_vid(value)))
    p.emit(IfNode(cond=p.to_int_or_vid(value), then_chain_idx=second, else_chain_idx=first))
    for src, dest in zip(saved, p.make_or_get_slots(node), strict=True):
        _copy(p, src, dest)
