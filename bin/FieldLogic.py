"""Weighted least/greatest on evidence, shared by definitions and fields."""
from typing import NamedTuple
import torch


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
TRUTH_ACTION = {'not': 1, 'measure': 2, 'non': 3}


def scoped_truth(poles, action):
    action = action[..., None]
    swapped = torch.where(action == TRUTH_ACTION['not'], poles.flip(-1), poles)
    measured = reduce(poles, operation='measure')
    return torch.where(action == TRUTH_ACTION['non'], 0.,
                       torch.where(action == TRUTH_ACTION['measure'], measured, swapped))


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
    if operation == 'not':
        return poles.flip(-1)
    if operation == 'measure':
        signed = measured_difference(*poles.unbind(-1))
        return torch.stack((signed.relu(), (-signed).relu()), -1)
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
