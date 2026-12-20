"""Offline structural exercise. Only the two occupied fields reach the chooser."""
from dataclasses import dataclass

import torch

from CodeMereology import CodeDomain, part

ACTIONS = ('part', 'visualize.left', 'visualize.right')


@dataclass(frozen=True)
class Branch:
    field: torch.Tensor       # [concept, order, native coordinate]
    projections: torch.Tensor # adjacent downward symbol incidence
    included: torch.Tensor    # independently authored common-basis answers
    domain: CodeDomain

    def visualize(self, field):
        """Expand one level. Bottom seats are already in the comparison basis."""
        with torch.autocast(field.device.type, enabled=False):
            lower = torch.einsum('...ki,kij->...kj', field[..., 1:, :], self.projections)
        return torch.cat((torch.maximum(field[..., :1, :], lower[..., :1, :]),
                          lower[..., 1:, :], torch.zeros_like(field[..., :1, :])), -2).clamp_max(1)


def branch(held_out, device='cpu'):
    """Disjoint vocabularies with different shared atoms and a two-level lift."""
    offset = 4 if held_out else 0
    a, b, c, d = ('zyxw' if held_out else 'abcd')
    atoms = sorted((a, b, c, d))
    # The oracle is set inclusion on extensions, independent of execution.
    sets = [set(name) for name in (*atoms, a+b, a+c, a+b+c, d, a+b+c+d)]
    included = torch.tensor([[x <= y for y in sets] for x in sets], device=device)
    fields = torch.zeros(len(sets), 3, 8, device=device)
    bottom, middle, top = fields[:, :, offset:offset+4].unbind(1)
    bottom[:4] = torch.eye(4, device=device)
    middle[4, 0] = middle[5, 1] = middle[7, 2] = top[8, 0] = 1
    middle[6, :2] = 1
    maps = fields.new_zeros(2, 8, 8)
    for i, children in enumerate(((0, 1), (0, 2), (3,))):
        for j in children:
            maps[0, offset+i, offset+(3-j if held_out else j)] = 1
    maps[1, offset, offset:offset+3] = 1
    native = fields.sum(1)
    orders = fields.sum(-1).argmax(1)
    with torch.autocast(fields.device.type, enabled=False):
        mid = fields[:, 1] + fields[:, 2] @ maps[1]
        decoded = (fields[:, 0] + mid @ maps[0]).clamp_max(1)
    ids = torch.arange(len(sets), device=device) + (len(sets) if held_out else 0)
    return Branch(fields, maps, included, CodeDomain(ids, orders, native, decoded))


def errors(predicted, truth):
    return dict(lost=int((truth & ~predicted).sum()), invented=int((~truth & predicted).sum()))


def audit(domain, visual, truth):
    """Both query directions and all ordered pairs, including empty decodes."""
    rows = torch.arange(len(domain.ids), device=domain.ids.device)
    down = domain.witnesses(rows, downward=True).T
    up = domain.witnesses(rows, downward=False)
    valid = visual.any(-1)
    shown = part(visual[:, None], visual[None]) & valid[:, None] & valid[None]
    return dict(parts=errors(down, truth), wholes=errors(up, truth),
                visualize=errors(shown, truth), empty=int((~valid).sum()))


@torch.no_grad()
def episode(chooser, lesson, *, training=False):
    """All ordered pairs. Up to two descents and one comparison, in any order."""
    from ViterbiCredit import CostTape
    field = lesson.field
    ids = torch.arange(len(field), device=field.device)
    pairs = torch.cartesian_prod(ids, ids)
    operands = field[pairs]
    truth = lesson.included.flatten()
    live = torch.ones_like(truth)
    answered = torch.zeros_like(live)
    prediction = torch.zeros_like(live)
    depth = torch.zeros_like(pairs)
    zeros = torch.zeros_like(pairs[:, 0])
    tape = CostTape.empty(field, 4, len(pairs), operands[0].numel())
    for tick in range(3):
        state = operands.flatten(1)
        costs = chooser(state)
        if costs.shape != (len(pairs), len(ACTIONS)):
            raise ValueError('expected part and a visualization port per operand')
        action = (torch.multinomial((-costs * 5).softmax(1), 1).flatten()
                  if training else costs.argmin(1))
        compare = live & (action == 0)
        expand = live[:, None] & (action[:, None] == pairs.new_tensor([1, 2]))
        tape = tape.record(zeros + tick, state, action, .04 * expand.any(1).float(),
                           zeros, live, zeros - 1)
        # A cross-basis call is invalid, even if the numbers happen to compare.
        same = (operands[:, 0].any(-1) == operands[:, 1].any(-1)).all(-1)
        answered |= compare & same
        left, right = operands.sum(2).unbind(1)
        prediction |= compare & same & part(left, right)
        operands = torch.where(expand[..., None, None], lesson.visualize(operands), operands)
        depth += expand.long()
        live &= ~compare
    orders = lesson.domain.orders[pairs]
    optimal = orders - orders.amin(1, keepdim=True)
    exact = answered & (depth == optimal).all(1)
    correct = answered & (prediction == truth)
    # Only the outcome and effort teach the critic. Depth is held out for scoring.
    targets = tape.returns((~correct).float(), 3, .04)
    if training:
        return tape, targets, None
    gap = optimal.sum(1)
    by_gap = {steps: dict(total=int((gap == steps).sum()),
                          exact=int((exact & (gap == steps)).sum()))
              for steps in range(field.size(1))}
    return tape, targets, dict(total=len(pairs), correct=int(correct.sum()),
                               invalid=int((~answered).sum()), exact_depth=int(exact.sum()),
                               depth=by_gap, **errors(prediction, truth))
