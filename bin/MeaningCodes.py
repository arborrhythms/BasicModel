"""Fixed sentence indexes and bipolar, open-world meaning coordinates.

The flat complement is [for_0 ... for_K-1 | against_0 ... against_K-1].
Concept definedness scales the unit direction before each independent
evidence pole is applied. Neither quantity normalizes the form block.
"""
import hashlib
import math
from functools import lru_cache

import numpy as np
import torch


from Occurrence import sentence_key


DEFINEDNESS_RECURRENCE = 4


def definedness(witnesses, recurrence=DEFINEDNESS_RECURRENCE):
    """Witnessed knowledge, separate from the evidence in any one reading."""
    if recurrence <= 0:
        raise ValueError('definedness requires a positive recurrence count')
    if torch.is_tensor(witnesses):
        torch._assert_async((witnesses >= 0).all(), 'witness count must be nonnegative')
    elif witnesses < 0:
        raise ValueError('witness count must be nonnegative')
    return witnesses / (witnesses + recurrence)


def defined_code(direction, witnesses, recurrence=DEFINEDNESS_RECURRENCE):
    """m times a unit direction; an unwitnessed or empty concept stays zero."""
    magnitude = torch.as_tensor(definedness(witnesses, recurrence),
                                dtype=direction.dtype, device=direction.device)
    return torch.nn.functional.normalize(direction, dim=-1) * magnitude[..., None]


def exchange(value):
    if value.shape[-1] % 2:
        raise ValueError('meaning requires an even number of pole coordinates')
    positive, negative = value.chunk(2, -1)
    return torch.cat((negative, positive), -1)


class _BoundedInverseRatio(torch.autograd.Function):
    """Exact positive-denominator inverse, with the chart's bounded tangent."""
    @staticmethod
    def forward(ctx, numerator, denominator):
        ctx.save_for_backward(numerator, denominator)
        return numerator / denominator

    @staticmethod
    def backward(ctx, incoming):
        from Layers import ATANH_SLOPE_CAP_AT
        numerator, denominator = ctx.saved_tensors
        reciprocal_limit = 1. - ATANH_SLOPE_CAP_AT ** 2
        # Apply the bound to each local partial *before* multiplying the
        # cotangent. Forming n / d**2 first can overflow even for incoming=0.
        numerator_scale = denominator.maximum(denominator.new_tensor(reciprocal_limit))
        denominator_scale = denominator.maximum(numerator.abs().sqrt() * reciprocal_limit ** .5)
        slope = -(numerator / denominator_scale) / denominator_scale
        return incoming / numerator_scale, incoming * slope


def recover_lanes(name, parent, left, right, form_width):
    """Recover compatible leaf magnitudes after identifying the two forms.

    Each lane is solved independently against the frozen signless codes.
    A live candidate may carry either or both poles. Recover its shared
    code support before solving; its current stance is not the stance of
    the parent being decoded.
    Min/max are not injective. Keep a candidate pair's nominal magnitudes
    when they already reproduce a lane exactly; an empty lane may retain
    its candidates' own compatible pole values. Otherwise choose
    the least min operands and greatest max operands consistent with it.
    This recovers a reading, not the lost derivation. A mean has the
    two-code nonnegative least-squares read.
    No evidence from the opposite parent lane enters a lane's inverse.
    """
    def signless(candidate):
        positive, negative = candidate[..., form_width:].chunk(2, -1)
        return torch.maximum(positive, negative)
    a, b = signless(left), signless(right)
    positive, negative = parent[..., form_width:].chunk(2, -1)

    left_nominal = left[..., form_width:].chunk(2, -1)
    right_nominal = right[..., form_width:].chunk(2, -1)

    def read(y, rule, nominal_left, nominal_right):
        def ratio(code):
            nonzero = code > 0
            values = y / torch.where(nonzero, code, 1.)
            if rule == 'min':
                return torch.where(nonzero, values, 0.).amax(-1, keepdim=True)
            result = torch.where(nonzero, values, torch.inf).amin(-1, keepdim=True)
            return torch.where(nonzero.any(-1, keepdim=True), result, 0.)
        if rule != 'mean':
            left, right = a * ratio(a), b * ratio(b)
            folded = torch.minimum(a, b) if rule == 'min' else torch.maximum(a, b)
            exact = (folded == y).all(-1, keepdim=True) & (y > 0).any(-1, keepdim=True)
            empty_exact = (y == 0).all(-1, keepdim=True) & (folded == y).all(-1, keepdim=True)
            # A zero intersection does not imply two absent operands. Retain
            # an already compatible candidate reading in this underdetermined
            # lane, without importing evidence from the opposite pole.
            left = torch.where(empty_exact, nominal_left, left)
            right = torch.where(empty_exact, nominal_right, right)
            return torch.where(exact, a, left), torch.where(exact, b, right)
        aa, ab, bb = (a*a).sum(-1, keepdim=True), (a*b).sum(-1, keepdim=True), (b*b).sum(-1, keepdim=True)
        ay, by = (a*y*2).sum(-1, keepdim=True), (b*y*2).sum(-1, keepdim=True)
        det = aa * bb - ab.square()
        independent = det > torch.finfo(y.dtype).eps * aa * bb
        denominator = torch.where(independent, det, 1.)
        solve = _BoundedInverseRatio.apply
        u = solve(ay * bb - by * ab, denominator)
        v = solve(by * aa - ay * ab, denominator)
        norm = (aa + bb).clamp_min(torch.finfo(y.dtype).tiny)
        u, v = torch.where(independent, u, solve(ay, norm)), torch.where(independent, v, solve(by, norm))
        # Boundary solution if numerical noise or an inexact root placed the
        # unconstrained solution outside the nonnegative cone.
        u0, v0 = u, v
        u = torch.where(v0 < 0, solve(ay, aa.clamp_min(torch.finfo(y.dtype).tiny)), u0).clamp_min(0)
        v = torch.where(u0 < 0, solve(by, bb.clamp_min(torch.finfo(y.dtype).tiny)), v0).clamp_min(0)
        return a * u, b * v

    if name in ('conjunction', 'intersection'):
        rules = 'min', 'max'
    elif name in ('disjunction', 'union'):
        rules = 'max', 'min'
    elif name == 'sum':
        rules = 'mean', 'mean'
    else:
        return left, right
    lp, rp = read(positive, rules[0], left_nominal[0], right_nominal[0])
    ln, rn = read(negative, rules[1], left_nominal[1], right_nominal[1])
    return (torch.cat((left[..., :form_width], lp, ln), -1),
            torch.cat((right[..., :form_width], rp, rn), -1))


def repeated_symbol(value, form_width, presence=None):
    """Idempotent form read without normalizing the evidence complement."""
    from Layers import Ops
    form = value if form_width is None else value[..., :form_width]
    form = Ops._presence(form, presence) * Ops._code_direction(form)
    return form if form_width is None else torch.cat((form, value[..., form_width:]), -1)


def compose(name, left, right=None):
    if name == 'is':
        return left
    if name in ('not', 'is_not'):
        return exchange(left)
    if name in ('measure', 'measure_rel', 'measure_lp', 'collapse'):
        from FieldLogic import reduce
        pair = reduce(torch.stack(left.chunk(2, -1), -1), operation=name)
        return torch.cat(pair.unbind(-1), -1)
    if name == 'non':
        return torch.zeros_like(left)
    if name == 'sum':
        return (left + right) * .5
    if name in ('add', 'subtract', 'multiply', 'divide'):
        from Layers import bounded_atanh
        a, b = bounded_atanh(left), bounded_atanh(right)
        if name == 'add':
            result = a + b
        elif name == 'subtract':
            result = (a - b).clamp_min(0)
        elif name == 'multiply':
            result = a * b
        else:
            # Past this ratio tanh is 1 to the float's precision, so the value
            # is given without the quotient: a quotient that overflows gives a
            # gradient that is not a number, even where it earns no credit.
            rail = -math.log(torch.finfo(a.dtype).eps)
            interior = (b != 0) & (a.abs() <= b.abs() * rail)
            numerator = torch.where(interior, a, 0.)
            denominator = torch.where(interior, b, 1.)
            # For two tiny operands the quotient can be ordinary while its
            # local denominator derivative overflows before it sees zero
            # credit. Shift both operands by the same exact power of two.
            cutoff = math.sqrt(torch.finfo(b.dtype).tiny)
            scale = torch.where(denominator.abs() < cutoff, denominator.new_tensor(1. / cutoff), 1.)
            ratio = (numerator * scale) / (denominator * scale)
            return torch.where(interior, ratio.tanh(), a.sign() * b.sign())
        return result.tanh()
    positive, negative = left.chunk(2, -1)
    other_positive, other_negative = right.chunk(2, -1)
    if name in ('conjunction', 'intersection'):
        return torch.cat((torch.minimum(positive, other_positive),
                          torch.maximum(negative, other_negative)), -1)
    if name in ('disjunction', 'union'):
        return torch.cat((torch.maximum(positive, other_positive),
                          torch.minimum(negative, other_negative)), -1)
    raise ValueError('no declared bilattice rule for ' + name)


@lru_cache(maxsize=32768)
def identity_bits(content_key, pairs, ones):
    """Private generator: no Python, NumPy or Torch global RNG is consumed."""
    if not isinstance(content_key, bytes) or not 0 < ones <= pairs:
        raise ValueError('sentence identity needs a byte key and 0 < s <= K')
    seed = int.from_bytes(hashlib.sha256(content_key).digest()[:8], 'little')
    return tuple(map(int, np.random.default_rng(seed).permutation(pairs)[:ones]))


def identity_code(content_key, pairs, ones, *, like=None):
    result = torch.zeros(pairs) if like is None else like.new_zeros(pairs)
    result[list(identity_bits(content_key, pairs, ones))] = 1
    return result


def membership(pole, code):
    """Approximate code membership; the postings remain the exact authority."""
    return ((pole > 0) | (code == 0)).all(-1)


def certificate(meanings, codes, extents):
    """Exhaust every ordered word pair (including self) and every sentence.

    For order-zero positive evidence, group words by their coverage of a
    sentence's s identity bits. There are at most 2**s groups. Counting all
    pairs of groups is exactly equivalent to materializing V*V*S roots,
    including Bloom false positives; no vocabulary or row is sampled.
    """
    values = np.asarray(meanings, dtype=np.float32)
    codes = np.asarray(codes, dtype=np.float32)
    vocabulary, width = values.shape
    pairs = width // 2
    if width != 2 * codes.shape[1] or np.any(values < 0) or np.any(values[:, pairs:]):
        raise ValueError('the static certificate requires order-zero bipolar evidence')
    if len(extents) != vocabulary:
        raise ValueError('one posting extent is required per word')
    support = values[:, :pairs] > 0
    truths = np.zeros(len(codes), dtype=np.int64)
    for word, extent in enumerate(extents):
        for row in extent:
            truths[row] += 1
            if not support[word, codes[row] > 0].all():
                raise ValueError('a posted sentence is missing from its word code')
    errors = dict(conjunction=0, disjunction=0, not_against=0, and_not_against=0)
    for row, code in enumerate(codes):
        bits = np.flatnonzero(code)
        if not len(bits) or len(bits) > 12:
            raise ValueError('certificate requires 1..12 identity bits per sentence')
        masks = np.zeros(vocabulary, dtype=np.int32)
        for position, bit in enumerate(bits):
            masks |= support[:, bit].astype(np.int32) << position
        size = 1 << len(bits)
        counts = np.bincount(masks, minlength=size).astype(np.int64)
        supersets = counts.copy()
        for bit in range(len(bits)):
            step = 1 << bit
            block = supersets.reshape(-1, 2 * step)
            block[:, :step] += block[:, step:]
        full = size - 1
        present, exact = int(counts[full]), int(truths[row])
        errors['conjunction'] += present * present - exact * exact
        predicted_union = int(counts @ supersets[full ^ np.arange(size)])
        errors['disjunction'] += predicted_union - (vocabulary**2 - (vocabulary-exact)**2)
        errors['not_against'] += (present-exact) * vocabulary
        errors['and_not_against'] += (present-exact) * vocabulary
    checks = vocabulary * vocabulary * len(codes)
    return dict(words=vocabulary, sentences=len(codes), pairs=pairs,
        ordered_pairs=True, self_pairs=True, checks_per_case=checks,
        distinct_meanings=len({row.tobytes() for row in values}),
        errors={**errors, 'not_for': 0, 'and_not_for': 0},
        false_membership_rates={key: value/checks if checks else 0. for key, value in errors.items()},
        false_negatives=0, exact=not any(errors.values()),
        method='exhaustive identity-bit coverage histogram, all word pairs and rows')
