"""Weighted least/greatest on evidence, shared by definitions and fields."""
from typing import NamedTuple
import torch


class SpeakerAlignment(NamedTuple):
    tau_pos: torch.Tensor
    tau_neg: torch.Tensor


def speaker_alignment(state, attention=None):
    """Compare this node's world evidence with a speaker's independent stance."""
    if attention is not None:
        state = node_state(state[..., :2], attention)
    return SpeakerAlignment(*align(state).unbind(-1))


def node_state(perception, attention=None):
    """OA and FA are independent nonnegative pairs, never signed form codes."""
    if perception.shape[-1] != 2:
        raise ValueError('perception requires two evidence poles')
    if attention is None:
        attention = torch.stack((torch.ones_like(perception[..., 0]),
                                 torch.zeros_like(perception[..., 0])), -1)
    if attention.shape != perception.shape:
        raise ValueError('attention and perception must have the same paired shape')
    return torch.cat((perception, attention), -1)


def align(state, *, negate=False):
    """Quadratic speaker alignment (tau_pos, tau_neg), with no normalization.

    Independent Both evidence may yield mass above one. Do not erase it by
    clipping or mixing an intensional sign into the extensional poles.
    """
    if state.shape[-1] != 4:
        raise ValueError('node state requires OA and FA: four places')
    tp, fp, ta, fa = state.unbind(-1)
    pair = torch.stack((tp * ta + fp * fa, tp * fa + fp * ta), -1)
    if torch.is_tensor(negate):
        return torch.where(negate[..., None], pair.flip(-1), pair)
    return pair.flip(-1) if negate else pair


def measure(poles, *, mode='not-both'):
    """Explicit K3/LP readouts; neither writes the source evidence."""
    if poles.shape[-1] != 2:
        raise ValueError('measurement requires two evidence poles')
    if mode == 'not-both':
        return poles - poles.amin(-1, keepdim=True)
    if mode == 'not-neither':
        return poles + 1 - poles.amax(-1, keepdim=True)
    raise ValueError('measurement mode must be not-both or not-neither')


def collapse(poles, *, beta=1.):
    """Boolean readout. Positive beta chooses T at a tie, negative chooses F.

    beta is an oriented tie preference: negation must reverse it as well as
    exchanging the poles. Zero chooses T by convention, not a third truth.
    """
    if poles.shape[-1] != 2:
        raise ValueError('collapse requires two evidence poles')
    t, f = poles.unbind(-1)
    choose = (t > f) | ((t == f) & (torch.as_tensor(beta, device=t.device) >= 0))
    return torch.stack((choose, ~choose), -1).to(poles)


def logic_lanes(state, *, mode='not-both', beta=1., negate=False):
    """One OA/FA read, three (FDE, K3/LP, Boolean) paired readouts.

    A phrase-head negation swaps every output lane, including the tie choice;
    it never edits OA or another phrase. This is collapse with oriented beta.
    """
    poles = align(state)
    lanes = torch.stack((poles, measure(poles, mode=mode), collapse(poles, beta=beta)), -2)
    if torch.is_tensor(negate):
        return torch.where(negate[..., None, None], lanes.flip(-1), lanes)
    return lanes.flip(-1) if negate else lanes


class LuminosityReading(NamedTuple):
    """Summary of resolved polarity vs. contradiction/silence on a paired field."""
    for_mass: float
    against_mass: float
    luminosity: float
    clarity: float
    contradiction: float
    neither: float


def field_luminosity(field) -> LuminosityReading:
    """Measure decisive resolved evidence against contradiction and silence.

    Expects a paired-lane tensor ``[..., 2]`` carrying ``[For, Against]``.
    """
    if field is None or not torch.is_tensor(field) or field.numel() == 0:
        return LuminosityReading(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    if field.shape[-1] != 2:
        raise ValueError('field_luminosity expects a [..., 2] paired-lane tensor')
    poles = field.detach().float()
    pos = poles[..., 0].clamp(0.0, 1.0)
    neg = poles[..., 1].clamp(0.0, 1.0)
    clarity = (pos - neg).abs()
    contradiction = torch.minimum(pos, neg)
    neither = (1.0 - torch.maximum(pos, neg)).clamp(0.0, 1.0)
    luminosity = (clarity - contradiction).clamp(-1.0, 1.0)
    return LuminosityReading(
        for_mass=float(pos.mean()),
        against_mass=float(neg.mean()),
        luminosity=float(luminosity.mean()),
        clarity=float(clarity.mean()),
        contradiction=float(contradiction.mean()),
        neither=float(neither.mean()),
    )


# Dispatch shared by the tensor journal and direct grammatical reductions.
TRUTH_ACTION = {'not': 1, 'measure': 2, 'non': 3,
                'is': 4, 'is_not': 5, 'measure_rel': 6, 'measure_lp': 7, 'collapse': 8}


def scoped_truth(poles, action, state=None, *, beta=1.):
    action = action[..., None]
    # Legacy operators act on the supplied extension; the explicit state
    # relations read OA/FA once from their retained node.
    lanes = logic_lanes(node_state(poles) if state is None else state, beta=beta)
    basis, measured, collapsed = lanes.unbind(-2)
    result = torch.where(action == TRUTH_ACTION['not'], poles.flip(-1), poles)
    result = torch.where(action == TRUTH_ACTION['measure'], measure(poles), result)
    result = torch.where(action == TRUTH_ACTION['non'], 0., result)
    result = torch.where(action == TRUTH_ACTION['is'], basis, result)
    result = torch.where(action == TRUTH_ACTION['is_not'], basis.flip(-1), result)
    result = torch.where(action == TRUTH_ACTION['measure_rel'], measured, result)
    result = torch.where(action == TRUTH_ACTION['measure_lp'], measure(basis, mode='not-neither'), result)
    return torch.where(action == TRUTH_ACTION['collapse'], collapsed, result)


def measured_difference(positive, negative):
    """Subtract evidence in the unbounded chart; equal saturated poles cancel."""
    denominator = (1 - positive) + positive * (1 - negative)
    if torch.is_tensor(denominator):
        denominator = torch.where(denominator > 0, denominator, 1.)
    elif denominator == 0:
        return 0.
    return (positive - negative) / denominator


def power(value, weight, *, conjunctive):
    """Qualify a membership without moving its exact zero and one rails."""
    value = value.clamp(0, 1)
    eps = torch.finfo(value.dtype).eps
    bounded = value.clamp_min(eps) if conjunctive else value.clamp_max(1-eps)
    charted = value + (bounded-value).detach()
    rail = value == (0 if conjunctive else 1)
    # A written exponent cannot move an exact Boolean rail. The numerical
    # log floor supplies a finite membership derivative, not fictitious
    # evidence that changing an exponent could turn zero into support.
    exponent = torch.where(rail & (weight > 0), weight.detach(), weight)
    result = ((exponent * charted.log()).exp() if conjunctive
              else -torch.expm1(exponent * torch.log1p(-charted)))
    exact = torch.where(rail & (weight > 0), 0. if conjunctive else 1., result)
    exact = torch.where(weight.detach() == 1, value, exact)
    return result + (exact-result).detach()


def reduce(poles, *, operation, dim=-2, weights=None, mask=None):
    """Reduce known operands; padding is absent, an observed zero is zero.

    The final axis is the for/against pair. A missing operand is excluded
    from both folds. Empty reductions withhold both lanes.
    """
    if poles.shape[-1] != 2:
        raise ValueError('field logic requires two evidence lanes')
    if operation == 'is':
        return poles
    if operation in ('not', 'is_not'):
        return poles.flip(-1)
    if operation == 'measure_lp':
        return measure(poles, mode='not-neither')
    if operation == 'collapse':
        return collapse(poles)
    if operation in ('measure', 'measure_rel'):
        return measure(poles)
    if operation == 'non':
        return torch.zeros_like(poles)
    if operation not in ('intersection', 'union'):
        raise ValueError('field operation must be intersection, union, not, measure or non')
    axis = dim % poles.ndim
    if axis == poles.ndim-1:
        raise ValueError('cannot reduce the evidence lane axis')
    if poles.shape[axis] == 0:
        return poles.sum(axis)
    positive, negative = poles.unbind(-1)
    if weights is None:
        weights = torch.ones_like(positive)
    else:
        weights = torch.broadcast_to(torch.as_tensor(weights, device=poles.device, dtype=poles.dtype), positive.shape)
    present = weights > 0
    if mask is not None:
        present = present & torch.broadcast_to(mask, positive.shape)
    answers = []
    for value, conjunctive in ((positive, operation == 'intersection'),
                               (negative, operation == 'union')):
        qualified = power(value, weights, conjunctive=conjunctive)
        qualified = torch.where(present, qualified, 1. if conjunctive else 0.)
        result = qualified.amin(axis) if conjunctive else qualified.amax(axis)
        answers.append(torch.where(present.any(axis), result, 0.))
    return torch.stack(answers, -1)
