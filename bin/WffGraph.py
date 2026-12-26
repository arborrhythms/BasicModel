"""Extension instructions on the complete physical graph, in [batch,seat,pole] order."""
import torch
from Extension import MEREOLOGICAL, NARROW, JOIN, CONTENT, content_index
from FieldLogic import TRUTH_ACTION, scoped_truth
from IntensionProjection import combine


def seed(rows, truth, occupied):
    """A leaf names a physical seat. Unnamed or retired seats stay dark."""
    seats = torch.arange(len(occupied), device=rows.device)
    return ((rows[..., None] == seats) & occupied)[..., None] * truth[..., None, :]


def resolve(field, inventory):
    addresses = inventory.denotation[..., None].expand_as(field)
    return torch.zeros_like(field).scatter_reduce(1, addresses, field, 'amax')


def profiles(owner, left, right, *, upward, codes):
    """Both operands pass through the same graph orders independently."""
    from CodeProjection import lower, upper
    inputs = torch.stack((left, right), 2).transpose(0, 1)
    rows = range(len(inputs))
    # The structural ascent/descent kernels traverse each order once and
    # apply its activations to the full field. The two operands are separate
    # readings, sharing the same live edges without updating the learner.
    field = (upper(owner, rows, inputs, geometric=True, codes=codes) if upward else
             lower(owner, rows, inputs, codes=codes))
    return field.transpose(0, 1).unbind(2)


def apply(owner, inventory, table, rule, left, right, state, codes):
    """Execute a dependency-ready instruction per lane. Never compact graph seats."""
    from HostReads import free
    from Extension import Context
    result = torch.zeros_like(left)
    action = torch.zeros_like(rule)
    lower = upper = None
    for identity, arity, name, operator in table:
        selected = rule == identity
        if free(selected) and not selected.any():
            continue
        if name in TRUTH_ACTION:
            action = torch.where(selected, TRUTH_ACTION[name], action)
            continue
        if name in MEREOLOGICAL:
            if name == 'referentialIdentity':
                x, y = resolve(left, inventory), resolve(right, inventory)
            elif name in ('whole', 'underlap', 'externalIdentity'):
                if upper is None:
                    upper = profiles(owner, left, right, upward=True, codes=codes)
                x, y = upper
            else:
                if lower is None:
                    lower = profiles(owner, left, right, upward=False, codes=codes)
                x, y = lower
            if name in ('part', 'whole'):
                x = left
            if name == 'complement':
                basic = (inventory.orders == 0)[None, :, None]
                x, y = x * basic, y * basic
            boundary = inventory.boundary(x, y) if name == 'connected' else None
            value = combine(x, y, name, boundary=boundary, bearers=torch.maximum(left, right))
            if name in ('part', 'whole'):
                value = value * left.ne(0).any(-1, keepdim=True)
        elif name in NARROW | JOIN:
            value = left if arity == 1 else combine(left, right, 'intersection' if name in NARROW else 'union')
        elif name == 'interpret':
            value = resolve(left, inventory)
        elif name in ('lower', 'lower_unary'):
            present = left.ne(0).any(-1)
            mass = present.to(left) / present.sum(1, keepdim=True).clamp_min(1)
            value = torch.stack((mass, torch.zeros_like(mass)), -1)
        elif name == 'null':
            continue
        elif name in CONTENT:
            operands = (left, right)[:arity]
            value = operands[content_index(operator, operands, Context(name=name))]
        else:
            raise ValueError(f'{name} has no full-field graph instruction')
        result = torch.where(selected[:, None, None], value, result)
    # LP and tie-biased collapse can turn padding into evidence. The operand
    # support, before alignment, determines where those readouts apply.
    attention = state[:, None, 2:].expand_as(left)
    truth = scoped_truth(left, action[:, None], torch.cat((left, attention), -1))
    truth = truth * left.ne(0).any(-1, keepdim=True)
    return torch.where((action != 0)[:, None, None], truth, result) * inventory.occupied[None, :, None]
