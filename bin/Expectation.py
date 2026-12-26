"""Local activation prediction and gain: identity is never the error signal.

Predictor sources/targets are detached; only its local residual trains it.
Content, expected activation, and excess/omission are separate consumers.
"""
from dataclasses import dataclass
from typing import NamedTuple
import math

import torch
from RoundTensors import index_range
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class OrderPrime:
    """Expected positions retain their orders until a candidate reads them."""
    keys: torch.Tensor
    weights: torch.Tensor
    orders: torch.Tensor

    def stream(self, index):
        return type(self)(self.keys[index:index+1], self.weights[index:index+1],
                          self.orders[index:index+1])

    def mean(self, order):
        weights = self.weights * ((self.orders == order) & (self.orders >= 0))
        return (weights[..., None] * self.keys).sum(1) / weights.sum(-1).clamp_min(1.)[:, None]

    @classmethod
    def from_predictions(cls, predictions, like, width):
        predictions = tuple(predictions)
        size = max((len(p.symbol_keys) for p in predictions
                    if p is not None and p.symbol_keys is not None), default=0)
        keys = like.new_zeros(len(predictions), size, width)
        weights = like.new_zeros(len(predictions), size)
        orders = torch.full((len(predictions), size), -1, device=like.device, dtype=torch.long)
        for b, prediction in enumerate(predictions):
            if prediction is None or prediction.symbol_keys is None:
                continue
            if prediction.symbol_orders is None:
                raise ValueError('expectation priming requires the bank orders')
            count = len(prediction.symbol_keys)
            keys[b, :count] = F.normalize(prediction.symbol_keys.detach()[..., :width].to(like), dim=-1)
            weights[b, :count] = prediction.expected_activation.detach().to(like).sum(-1)
            orders[b, :count] = prediction.symbol_orders.to(orders)
        return cls(keys, weights, orders)

    def bias(self, candidates, orders):
        if not self.keys.shape[1]:
            # No symbol is expected, and the compiler has no product over none.
            return candidates.new_zeros(candidates.shape[:-1])
        same = (orders[..., None] == self.orders[:, None]) & (orders[..., None] >= 0)
        weights = self.weights[:, None].to(candidates) * same
        # Both numerator and normalization belong to the candidate's order.
        prime = torch.einsum('bak,bkd->bad', weights, self.keys.to(candidates))
        prime = prime / weights.abs().sum(-1).clamp_min(1.)[..., None]
        return (F.normalize(candidates.detach(), dim=-1) * prime).sum(-1).detach()


def unit(value, name):
    if torch.compiler.is_compiling():
        return value
    value = float(value)
    if not math.isfinite(value) or not 0. <= value <= 1.:
        raise ValueError(f'{name} must be finite and in [0, 1]')
    return value


def positive(value, name):
    if torch.compiler.is_compiling():
        return value
    value = float(value)
    if not math.isfinite(value) or value <= 0.:
        raise ValueError(f'{name} must be finite and positive')
    return value


@dataclass(frozen=True)
class GainField:
    observed: torch.Tensor
    expected: torch.Tensor
    content: torch.Tensor
    gain: torch.Tensor
    excess: torch.Tensor
    omission: torch.Tensor

    @property
    def surprise(self):
        return (self.excess + self.omission).square().mean(-1)


def _check_unit_arg(value, observed, *, detach=False):
    if isinstance(value, (int, float)):
        v = float(value)
        if not (math.isfinite(v) and 0.0 <= v <= 1.0):
            raise RuntimeError('attention, confidence and exemptions must be in [0, 1]')
        return v
    t = (value if (torch.is_tensor(value) and value.device == observed.device and value.dtype == observed.dtype)
         else torch.as_tensor(value, device=observed.device, dtype=observed.dtype))
    if detach:
        t = t.detach()
    torch._assert_async((torch.isfinite(t) & (t >= 0) & (t <= 1)).all(),
                        'attention, confidence and exemptions must be in [0, 1]')
    return t


def gain_field(observed, expected, *, strength=1., attention=1., confidence=1.,
               exempt=0., withheld=0., epsilon=1e-6, saturation='clip'):
    """Last dimension is evidence lanes; one scalar gain per identity.

    The evidence poles and residual signs are independent axes. ``exempt=1``
    spares an open object or withheld property; it never erases its content.
    Deep callers must supply the region's domain for residual reporting too.
    """
    strength = unit(strength, 'expectation gain')
    epsilon = positive(epsilon, 'expectation epsilon')
    if saturation not in ('clip', 'smooth'):
        raise ValueError('expectation saturation must be clip or smooth')
    expected = expected.to(observed)
    attention = _check_unit_arg(attention, observed)
    exempt = _check_unit_arg(exempt, observed, detach=True)
    confidence = _check_unit_arg(confidence, observed, detach=True)
    withheld = _check_unit_arg(withheld, observed, detach=True)
    # Deep expectations have no domain outside the admitted region. A withheld
    # dimension has no prior, including no expected prime or omission.
    keep_w = (1. - withheld[..., None]) if torch.is_tensor(withheld) else (1.0 - withheld)
    if torch.is_tensor(attention):
        att_pos = (attention > 0)[..., None]
        expected = expected * keep_w * att_pos
        residual = (observed - expected) * att_pos
    elif attention <= 0.0:
        expected = torch.zeros_like(expected)
        residual = torch.zeros_like(observed)
    else:
        if torch.is_tensor(keep_w) or keep_w != 1.0:
            expected = expected * keep_w
        residual = observed - expected
    excess, omission = residual.relu(), (-residual).relu()
    magnitude = (excess + omission).sum(-1)
    denominator = expected.abs().sum(-1) + epsilon
    s = ((magnitude / denominator).clamp(max=1.) if saturation == 'clip'
         else magnitude / (denominator + magnitude))
    # Cut the denominator too. Detaching only r leaves a predictor exploit.
    s = s.detach()
    gain = 1. - strength * (1. - exempt) * confidence * (1. - s)
    gain = gain * attention
    content = gain.detach()[..., None] * observed
    # These are content evidence coordinates, not signed identity-key codes.
    torch._assert_async((torch.isfinite(content) & (content >= 0)).all(),
                        'expectation content coordinates must be finite and nonnegative')
    return GainField(observed, expected, content, gain, excess, omission)


def retention_surprise(residual, expected):
    """Bounded MSE over the soft union of observed and expected support.

    Confident omissions count. Truly empty bank padding has zero weight.
    Both evidence lanes contribute under one weight for each symbol.
    """
    residual, expected = residual.detach(), expected.detach()
    actual = (residual + expected).clamp_min(0.)
    support = torch.maximum(actual, expected).amax(-1)
    error = (residual.square().mean(-1) * support).sum() / support.sum().clamp_min(1e-6)
    return error / (1. + error)


class PerceptMoments(nn.Module):
    """Field-wide moments; read before update, commit external evidence once.

    Axes before ``width`` are observations, not independent predictor owners.
    No current target is used to form its own gain. Padding is excluded.
    """
    def __init__(self, width, *, rate=.05, epsilon=1e-6, saturation='clip'):
        super().__init__()
        self.rate = positive(rate, 'percept expectation rate')
        if self.rate > 1.:
            raise ValueError('percept expectation rate must be at most one')
        self.epsilon = positive(epsilon, 'expectation epsilon')
        if saturation not in ('clip', 'smooth'):
            raise ValueError('expectation saturation must be clip or smooth')
        self.saturation = saturation
        self.register_buffer('mean', torch.zeros(int(width)))
        self.register_buffer('variance', torch.ones(int(width)))
        self.register_buffer('count', torch.zeros((), dtype=torch.long))

    def migrate_expectation_checkpoint(self, state_dict, prefix=''):
        added = False
        for name in ('mean', 'variance', 'count'):
            if prefix+name not in state_dict:
                state_dict[prefix+name] = getattr(self, name).detach().clone()
                added = True
        return added

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict,
                              missing_keys, unexpected_keys, error_msgs):
        self.migrate_expectation_checkpoint(state_dict, prefix)
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict,
                                     missing_keys, unexpected_keys, error_msgs)

    def residual(self, observed, *, prior=None):
        if observed.shape[-1] != self.mean.numel():
            raise ValueError('percept statistic width differs from its field')
        mean, variance, count = ((self.mean, self.variance, self.count) if prior is None else prior)
        raw = (observed.detach() - mean.to(observed)).abs()
        scale = variance.to(observed).clamp_min(0.).sqrt() + self.epsilon
        z = ((raw / scale).clamp(max=1.) if self.saturation == 'clip'
             else raw / (scale + raw))
        # A cold coordinate has no basis for attenuation.
        return torch.where(count.to(observed.device) > 0, z, torch.ones_like(z))

    def region_gain(self, observed, valid, *, strength, prior=None, groups=None, regions=None):
        z = self.residual(observed, prior=prior)
        if groups is None:
            mask = valid.to(z)[..., None]
            mass = mask.sum((-2, -1)) * z.shape[-1]
            total = (z * mask).sum((-2, -1))
        else:
            if regions is None or groups.shape != valid.shape:
                raise ValueError('percept regions require aligned bracket membership')
            selected = valid & (groups >= 0) & (groups < regions)
            where = groups.clamp(0, regions-1)
            total = z.new_zeros(len(z), regions).scatter_add(1, where, z.mean(-1)*selected)
            mass = z.new_zeros(len(z), regions).scatter_add(1, where, selected.to(z))
        pooled = torch.where(mass > 0, total/mass.clamp_min(1.), 1.)
        strength = unit(strength, 'percept expectation gain')
        return (1. - strength) + strength * pooled

    @torch.no_grad()
    def observe(self, observed, valid):
        mean, variance, count = percept_moment_state(self.mean, self.variance,
            self.count, observed, valid, self.rate)
        self.mean.copy_(mean)
        self.variance.copy_(variance)
        self.count.copy_(count)


class OpeningAssociation(nn.Module):
    """Local residual over physical seats, including unnamed, zero-key rows.

    A content centroid loses the identities of unplaced concepts. Encode
    the observed *lanes* before pooling with multiscale Fourier features.
    A fixed-width cosine basis gives each destination a direction independent
    of its position in the compact bank. No examples are retained.
    """
    def __init__(self, features=64, width=512):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(features, 2, width))

    def _load_from_state_dict(self, state_dict, prefix, *args):
        state_dict.setdefault(prefix + 'weight', torch.zeros_like(self.weight))
        super()._load_from_state_dict(state_dict, prefix, *args)

    def forward(self, source, seats, logits, credit=None, previous=None, enabled=None):
        from math import pi
        features, _, width = self.weight.shape
        with torch.autocast(source.device.type, enabled=False):
            rows = seats.float()[:, None]
            # DCT rows are orthogonal in the first block. Shift the phase
            # in subsequent blocks so distant seats do not repeat.
            phase = (rows.remainder(width) + .5 + (rows // width * .61803399).frac()) / width
            freq = torch.arange(width, device=rows.device)
            basis = (phase * pi * freq).cos() * (2. / width) ** .5
            basis = torch.where(freq == 0, width ** -.5, basis)
            basis = basis * (rows >= 0)
            i = torch.arange(features // 2, device=rows.device)
            directions = (rows * 2 + 1) * (i + 1) * 2.39996323
            projection = torch.stack((directions.sin(), directions.cos()), 1).flatten(0, 1)
            projection = projection * (rows >= 0).repeat_interleave(2, dim=0)
            angles = source.detach().float().flatten(1) @ projection
            if previous is not None:
                angles = angles + previous.detach().float().flatten(1) @ projection.flip(1)
            angles = angles * torch.exp2((i % 12).float())
            cue = torch.cat((angles.cos(), angles.sin()), 1) / (features // 2) ** .5
            if enabled is not None:
                cue = cue * enabled
            delta = (cue @ self.weight.float().flatten(1)).reshape(len(cue), 2, width)
            result = logits.float() + basis @ delta.transpose(1, 2)
            if credit is not None:
                target, submit, *mask = credit
                # Normalized delta in log-odds, with finite endpoints.
                error = torch.logit(target.detach().float(), eps=1.e-6) - result.detach()
                if mask and mask[0] is not None:
                    error = error * mask[0][:, None, None]
                # Near-identical cues have nearly parallel updates. Whiten
                # the local delta in feature space with a damped inverse.
                # Matrix products only, including on Metal.
                gram = cue.T @ cue
                eye = torch.eye(features, device=cue.device)
                gram = gram + 1.e-4 * eye
                inverse = eye / max(1, len(cue))
                for _ in range(10):
                    inverse = inverse @ (2 * eye - gram @ inverse)
                change = (inverse @ cue.T) @ (error.transpose(1, 2) @ basis).flatten(1)
                submit(self.weight, change.reshape_as(self.weight))
            return result.to(logits)


class ActivationPredictor(nn.Module):
    """Shared weights over native symbols of every order, in bounded chunks.

    There is no slot-structured output and no bank-sized parameter matrix.
    A key's two sigmoid outputs are independent activations, not a simplex.
    Context is the observed symbolic field and STM; inputs are always cut.
    """
    #: A Sigma/Pi readout is a difference within one. Unscaled, as a logit,
    #: it could not say more than .73 or less than .27. What the readout
    #: reads (activations and cosines, within one too) has the same scale:
    #: the memberships of 0 and 1 are otherwise .5 and .73.
    SIGMA_PI_LOGIT_SCALE = 4.0
    #: The readout's two outputs share one unit of evidence.
    READOUT_SCALE = 2 * SIGMA_PI_LOGIT_SCALE

    def __init__(self, width, hidden=64, use_sigma_pi=None):
        super().__init__()
        self.width = int(width)
        hidden = int(hidden)
        if hidden < 1:
            raise ValueError('activation predictor hidden width must be positive')
        if use_sigma_pi is None:
            from util import TheXMLConfig
            use_sigma_pi = bool(TheXMLConfig.get('architecture.sigmaPiPredictors', default=True))
        self.use_sigma_pi = bool(use_sigma_pi)
        # Mean + recent STM (2D) and two field lanes (2D), each a whole
        # intension. No time is given beside them: what time they hold is
        # in them, and the present is on proprioception's record.
        if self.use_sigma_pi:
            from SigmaPi4 import SigmaPi4Stack
            from LookNetwork import sigma_pi_stack
            # The query reaches ``local`` only through its similarity to each
            # key: a query that starts at exactly zero gives ``local``'s
            # products zero inputs, so no error ever comes back to it. Live.
            self.context = sigma_pi_stack(4 * self.width, 2 * self.width, hidden, live=True)
            self.local = SigmaPi4Stack(
                4, 2, hidden=max(16, hidden // 4), pairs=1,
                mode='householder', n_reflections=4, reduce_output=True)
            # A balanced pair has exactly zero net polarity for every W.
            # Learn the two base rates even when context is entirely absent.
            self.base_rate = nn.Parameter(torch.zeros(2))
        else:
            self.context = nn.Sequential(nn.Linear(4 * self.width, hidden), nn.Tanh(),
                                         nn.Linear(hidden, 2 * self.width))
            self.local = nn.Linear(4, 2)

    @property
    def dtype(self):
        return (self.local.stages[0].pi.raw.dtype if self.use_sigma_pi
                else self.local.weight.dtype)

    @staticmethod
    def _to_lanes(tensor):
        """Read a real vector ``[..., D]`` as smooth unsigned ``[0, 1]`` pairs
        ``[..., 2, D]`` (:func:`SigmaPi4.smooth_lanes`), as every other
        Sigma/Pi reader does. Clipped lanes give the zero (absent) features
        of a sparse context zero memberships, so the query's products pass
        no error back and the query collapses to zero."""
        from SigmaPi4 import smooth_lanes
        return smooth_lanes(tensor)

    def _run_context(self, ctx_in):
        if not self.use_sigma_pi:
            return self.context(ctx_in)
        w = self.context.stages[0].pi.raw
        return self.context(self._to_lanes(ctx_in).to(device=w.device, dtype=w.dtype)).to(ctx_in)

    def _directions(self, query):
        """``(query, length)``, a Sigma/Pi query as a direction. The columns
        of a normalized Sigma share one unit of evidence among every
        coordinate, so the length of its output says how many there are, and
        an inner product with it would be near zero for every key. A query
        of zero stays zero."""
        if not self.use_sigma_pi:
            return query, None
        length = query.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        return query / length, length.detach()

    def _run_local(self, loc_in):
        if not self.use_sigma_pi:
            return self.local(loc_in)
        w = self.local.stages[0].pi.raw
        lanes = self._to_lanes(self.SIGMA_PI_LOGIT_SCALE * loc_in)
        read = self.local(lanes.to(device=w.device, dtype=w.dtype)).to(loc_in)
        return read * self.READOUT_SCALE + self.base_rate.to(loc_in)

    @torch.no_grad()
    def local_inverse_step(self, ctx_in, target_query, *, lr=0.01):
        """One zero-autograd local Sigma/Pi inverse-remainder step on ``context``."""
        if not self.use_sigma_pi:
            raise RuntimeError('local_inverse_step requires use_sigma_pi=True')
        from InverseLearning import InverseSigmaPiConfig, InverseSigmaPiStackTrainer
        trainer = self.__dict__.get('_inverse_trainer')
        if trainer is None or trainer.cfg.lr != float(lr):
            trainer = InverseSigmaPiStackTrainer(self.context, InverseSigmaPiConfig(lr=float(lr)))
            self.__dict__['_inverse_trainer'] = trainer
        w = self.context.stages[0].pi.raw
        return trainer.step(
            self._to_lanes(ctx_in).to(device=w.device, dtype=w.dtype),
            target_query.to(device=w.device, dtype=w.dtype),
        )

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict,
                              missing_keys, unexpected_keys, error_msgs):
        state_dict.pop(prefix + 'participant_update', None)
        state_dict.pop(prefix + 'participant_offset', None)
        # A checkpoint from before 2026-12-11 has four more inputs, the age
        # of the recent context: they are dropped.
        first = prefix + 'context.0.weight'
        held = state_dict.get(first)
        if held is not None and held.shape[-1] == 4 * self.width + 4:
            state_dict[first] = held[..., :4 * self.width]
        if self.use_sigma_pi:
            # The dense layers of an earlier checkpoint are not read by the
            # stacks, which start as built.
            from LookNetwork import drop_retired_keys
            drop_retired_keys(self, state_dict, prefix, own=('opening_association',))
            state_dict.setdefault(prefix + 'base_rate', torch.zeros_like(self.base_rate))
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict,
                                      missing_keys, unexpected_keys, error_msgs)

    def forward(self, keys, context, activation=None, key_orders=None, *, credit=None):
        """``keys`` are the bank as it is held, made once a sentence, and
        each is read as the whole intension it is, normalized."""
        keys, context = keys.detach(), context.detach()
        if (keys.shape[-1] != self.width or context.shape[0] != keys.shape[0]
                or context.shape[-1] != 2 * self.width or context.ndim not in (2, 3)):
            raise ValueError('activation predictor requires native keys and field/STM context')
        # The norm of each key (as F.normalize takes it); no copy of the
        # bank is made or kept.
        # The symbol bank is expanded over streams. Reduce and cast it
        # before broadcasting, including the keys saved for backward.
        bank = keys[:1] if keys.stride(0) == 0 else keys
        norm = bank.square().sum(-1).sqrt().clamp_min(1e-12)
        activation = (keys.new_zeros(*keys.shape[:2], 2) if activation is None else activation.detach())
        if activation.shape != (*keys.shape[:2], 2):
            raise ValueError('symbol activation must retain both evidence lanes')
        # One shared network, applied to each order's own geometry. Evidence
        # lanes stay independent; another order's positions never enter this
        # order's field centroid, STM context or geometric query.
        if context.ndim == 2:
            context = context[:, None]
        count = context.shape[1]
        if key_orders is None:
            if count != 1:
                raise ValueError('multi-order prediction requires the bank orders')
            key_orders = torch.zeros(keys.shape[1], device=keys.device, dtype=torch.long)
        key_orders = key_orders.to(device=keys.device, dtype=torch.long)
        same = index_range(count, device=keys.device)[:, None] == key_orders[None]
        same_f = same.to(keys)
        # Each order's share of each key's lanes, then one product with the
        # keys: a three-operand einsum may hold [B, orders, keys, lanes, D]
        # at once (4.2 GB for the production bank).
        mix = (activation / norm[..., None])[:, None] * same_f[None, :, :, None]
        field = torch.einsum('bonl,bnd->bold', mix, bank)
        mass = torch.einsum('bnl,on->bol', activation.to(same_f), same_f)
        # Weak observations still locate a centroid. Clipping the sum
        # to one instead makes low-activity contexts almost identical.
        field = field / torch.where(mass > 0, mass, 1.)[..., None]
        features = torch.cat((context, field.flatten(-2)), -1)
        query = self._run_context(features)
        query, length = self._directions(query.reshape(keys.shape[0], count, 2, self.width))
        if keys.shape[1] <= 1024:
            if keys.shape[1] == 0:
                return keys.new_zeros(keys.shape[0], 0, 2) + query.sum() * 0.
            every = torch.einsum('bnd,bcld->bncl', bank.to(query), query)
            every = every / norm[:, :, None, None]
            similarity = every[:, index_range(keys.shape[1], device=key_orders.device), key_orders.clamp(0, count - 1)]
            similarity = similarity * ((key_orders >= 0) & (key_orders < count))[None, :, None]
            inputs = torch.cat((activation, similarity), -1)
            logits = self._run_local(inputs)
            if credit is not None and self.use_sigma_pi:
                self._credit(credit, features, inputs, logits, bank, key_orders, length)
            return logits
        scores = []
        for start in range(0, keys.shape[1], 1024):
            key = bank[:, start:start + 1024]
            orders = key_orders[start:start + 1024]
            # Each key against every order's query, then its own order's:
            # the backward keeps the bank as it is held, not a copy for each
            # key's query or each arrival.
            every = torch.einsum('bnd,bcld->bncl', key.to(query), query)
            every = every / norm[:, start:start + 1024, None, None]
            similarity = every[:, index_range(len(orders), device=orders.device), orders.clamp(0, count-1)]
            similarity = similarity * ((orders >= 0) & (orders < count))[None, :, None]
            inputs = torch.cat((activation[:, start:start + 1024], similarity), -1)
            scores.append(self._run_local(inputs))
            if credit is not None and self.use_sigma_pi:
                target, *rest = credit
                self._credit((target[:, start:start+1024], *rest), features, inputs, scores[-1], key, orders, length)
        return torch.cat(scores, 1) if scores else keys.new_zeros(keys.shape[0], 0, 2) + query.sum() * 0.

    @torch.no_grad()
    def _credit(self, credit, features, inputs, logits, bank, orders, length):
        # The local rule of the Sigma/Pi reader. The linear reader has no
        # base rate and no stages to hold a target, so it is not called here.
        from LocalLearning import real_target
        target, submit, *mask = credit
        valid = (orders >= 0) & (orders < features.size(1))
        error = torch.where(valid[None, :, None] & bank.ne(0).any(-1, keepdim=True),
                            target.to(logits) - logits.sigmoid(), 0.)
        if mask:
            error = error * mask[0][:, None, None]
        submit(self.base_rate, error.flatten(0, -2).mean(0))
        change = real_target(self.local, self.SIGMA_PI_LOGIT_SCALE * inputs, error / self.READOUT_SCALE,
                             submit)[..., 2:]
        directions = F.normalize(bank.float(), dim=-1)
        query = features.new_zeros(*features.shape[:-1], 2, self.width)
        query.index_add_(1, orders.clamp(0, features.size(1)-1),
                         (directions[:, :, None] * change[..., None]).to(query))
        # The change asked of a direction, in the length the stack gave it.
        real_target(self.context, features, (query * length.to(query)).flatten(-2), submit)

    @staticmethod
    def context_by_order(values, occupied, orders, count):
        """Contiguous per-order contexts; membership evidence is not a point."""
        values = values.detach()
        flat = values.flatten(1, -2)
        if flat.shape[1] == 0:
            return values.new_zeros(values.shape[0], count, 2 * values.shape[-1])
        occ = occupied.detach().reshape(values.shape[0], -1)
        ord_flat = orders.detach().reshape(values.shape[0], -1)
        order_ids = index_range(count, device=values.device)[None, :, None]
        w = (occ[:, None, :] & (ord_flat[:, None, :] == order_ids)).to(values)
        mean = torch.einsum('bnd,bon->bod', flat, w) / w.sum(-1, keepdim=True).clamp_min(1.)
        positions = index_range(flat.shape[1], device=values.device)[None, None, :] + 1
        last = torch.where(w > 0, positions, 0).amax(-1)
        recent = flat.gather(1, (last - 1).clamp_min(0)[..., None].expand(-1, -1, flat.shape[-1]))
        recent = torch.where(last[..., None] > 0, recent, 0.)
        return torch.cat((mean, recent), -1)

    @staticmethod
    def context_from(values, occupied=None):
        """Pool actual activations; chronological current state stays separate."""
        values = values.detach()
        if occupied is None:
            occupied = values.abs().sum(-1) > 0
        mask = occupied.detach().to(values)[..., None]
        flat, weight = values.flatten(1, -2), mask.flatten(1, -2)
        if flat.shape[1] == 0:
            return values.new_zeros(values.shape[0], 2 * values.shape[-1])
        mean = (flat * weight).sum(1) / weight.sum(1).clamp_min(1.)
        # Last occupied source is factual STM, not a recursive forecast.
        positions = index_range(flat.shape[1], device=values.device)[None]
        last = torch.where(weight[..., 0] > 0, positions + 1, 0).amax(-1)
        recent = flat.gather(1, (last - 1).clamp_min(0)[:, None, None].expand(-1, 1, flat.shape[-1]))[:, 0]
        recent = torch.where(last[:, None] > 0, recent, 0.)
        return torch.cat((mean, recent), -1)


class ExpectationBase(nn.Module):
    """Shared base for space-local activation-expectation MLPs.

    Perceptual, conceptual, and symbolic expectation each wrap their own
    ``ActivationPredictor`` instance (separate weights per space).
    """

    _predictor_attr = 'predictor'

    def _init_expectation_predictor(self, width, hidden=64, *, isolate_rng=True):
        self.expectation_width = int(width)
        self.expectation_hidden = int(hidden)
        if isolate_rng:
            with torch.random.fork_rng(devices=[]):
                predictor = ActivationPredictor(self.expectation_width, self.expectation_hidden)
        else:
            predictor = ActivationPredictor(self.expectation_width, self.expectation_hidden)
        setattr(self, self._predictor_attr, predictor)
        return predictor

    @property
    def expectation_predictor(self):
        return getattr(self, self._predictor_attr)

    def score_activations(self, keys, context, activation=None, key_orders=None):
        return self.expectation_predictor(
            keys, context, activation=activation, key_orders=key_orders)

    def predict_activations(self, keys, context, activation=None, key_orders=None):
        return self.score_activations(
            keys, context, activation=activation, key_orders=key_orders).sigmoid()


class ConceptExpectation(ExpectationBase):
    """Neural expectation over active concept inventory rows, separate per order."""

    def __init__(self, width, *, hidden=64, orders=5):
        super().__init__()
        self.width = int(width)
        self.orders = max(1, int(orders))
        self._init_expectation_predictor(self.width, hidden=hidden, isolate_rng=True)
        self.opening_association = OpeningAssociation()

    @staticmethod
    def _context_from_activations(keys, activation, key_orders, count):
        keys = keys.detach()
        activation = activation.detach().to(device=keys.device, dtype=keys.dtype)
        B, M, D = keys.shape
        strength = activation.amax(-1)
        def total(weights):
            mass = weights.sum(-1, keepdim=True)
            return torch.where(mass > 0, mass, 1.)
        if key_orders is None:
            mean = torch.einsum('bm,bmd->bd', strength, keys) / total(strength)
            if M > 0:
                top_val, top_idx = strength.max(dim=1)
                recent = torch.where(
                    top_val[:, None] > 0,
                    keys.gather(1, top_idx[:, None, None].expand(-1, 1, D))[:, 0],
                    0.,
                )
            else:
                recent = keys.new_zeros(B, D)
            return torch.cat((mean, recent), -1)
        ko = key_orders.to(device=keys.device, dtype=torch.long).clamp(0, count - 1)
        same = (index_range(count, device=keys.device)[:, None] == ko[None]).to(keys)
        w = strength[:, None, :] * same[None, :, :]
        mean = torch.einsum('bom,bmd->bod', w, keys) / total(w)
        if M > 0:
            top_val, top_idx = w.max(dim=-1)
            recent = torch.where(
                top_val[..., None] > 0,
                keys.gather(1, top_idx[..., None].expand(-1, -1, D)),
                0.,
            )
        else:
            recent = keys.new_zeros(B, count, D)
        return torch.cat((mean, recent), -1)

    def score_concepts(self, keys, activation, *, key_orders=None, context=None, credit=None):
        B, M, _ = activation.shape
        pred_dtype = self.predictor.dtype
        if keys.ndim == 2:
            keys_b = keys.detach()[None].expand(B, -1, -1).to(dtype=pred_dtype)
        elif keys.ndim == 3:
            keys_b = keys.detach().to(dtype=pred_dtype)
        else:
            raise ValueError('concept expectation requires [M, D] or [B, M, D] keys')
        if keys_b.shape[:2] != (B, M) or keys_b.shape[-1] != self.width:
            raise ValueError('concept expectation keys must match activation shape and concept width')
        if M == 0:
            return activation.new_zeros(B, 0, 2, dtype=pred_dtype) + sum(
                p.sum() * 0. for p in self.predictor.parameters())
        act = activation.detach().to(device=keys_b.device, dtype=pred_dtype)
        count = self.orders if key_orders is not None else 1
        ko = None if key_orders is None else key_orders.to(device=keys_b.device, dtype=torch.long).clamp(0, count - 1)
        if context is None:
            context = self._context_from_activations(keys_b, act, ko, count)
        else:
            context = context.detach().to(device=keys_b.device, dtype=pred_dtype)
        if credit is not None:
            return self.predictor(keys_b, context, act, ko, credit=credit)
        return self.score_activations(keys_b, context, activation=act, key_orders=ko)

    @staticmethod
    def _valid_key_mask(keys, batch):
        has_key = keys.detach().abs().amax(-1) > 0
        return has_key[None].expand(batch, -1) if has_key.ndim == 1 else has_key

    def forecast_concepts(self, keys, activation, *, key_orders=None, context=None, seats=None):
        scores = self.score_concepts(keys, activation, key_orders=key_orders, context=context)
        if seats is not None:
            scores = self.opening_association(activation, seats, scores)
        probs = scores.sigmoid()
        if activation.shape[1] == 0:
            return probs
        has_outside = activation.abs().amax((-1, -2)) > 0
        has_key = self._valid_key_mask(keys, probs.shape[0]).to(device=probs.device)
        return torch.where(has_outside[:, None, None] & has_key[..., None], probs, 0.)

    def loss_concepts(self, keys, activation, target, *, key_orders=None, context=None, omitted=False, seats=None, active=None):
        from LocalLearning import local
        session = local(self.predictor)
        credit = (target, session.expectation) if session is not None else None
        logits = self.score_concepts(keys, activation, key_orders=key_orders, context=context, credit=credit)
        if seats is not None:
            gated = None if credit is None else (*credit, active)
            logits = self.opening_association(activation, seats, logits, gated)
        if logits.shape[1] == 0:
            return activation.new_zeros(activation.shape[0], dtype=logits.dtype) + logits.sum() * 0.
        bce = F.binary_cross_entropy_with_logits(
            logits, target.detach().to(logits).clamp(0., 1.), reduction='none')
        has_key = self._valid_key_mask(keys, logits.shape[0]).to(device=bce.device)
        key_mask = torch.where(has_key.any(-1, keepdim=True), has_key, True).to(dtype=bce.dtype)[..., None]
        cost = (bce * key_mask).sum((-1, -2)) / (key_mask.sum((-1, -2)) * bce.shape[-1]).clamp_min(1.)
        if omitted:
            # A withheld occurrence occupies very few seats. Averaging
            # over the inventory alone dilutes its signal every time the
            # vocabulary grows. Compare it with the strongest competing
            # absent name while retaining independent BCE on both lanes.
            wanted = (target[..., 0] > 0) & has_key
            absent = has_key & ~wanted & ~activation.ne(0).any(-1)
            scores = logits[..., 0].float()
            valid = wanted.any(-1) & absent.any(-1)
            positive = scores.masked_fill(~wanted, torch.inf).amin(-1)
            other = scores.masked_fill(~absent, -torch.inf).amax(-1)
            cost = cost + torch.where(valid, F.softplus(other - positive), 0.)
        return cost


def symbol_activations(keys, values, occupied, lanes=None, *, identities=None, bank_ids=None, key_valid=None,
                       key_orders=None, value_orders=None, with_known=False, sparse=False):
    """Identify raw observations before applying gain; return two native lanes.

    Native handles identify activated rows. Without a handle, only exact
    native keys (distance <= 1e-5) are observations of the bank.
    Unknown composed values never become targets for their nearest key.
    """
    keys, values = keys.detach(), values.detach()
    B, N, _ = keys.shape
    if not N:
        empty = values.new_zeros(B, 0, 2)
        return (empty, occupied[:, :0]) if with_known else empty
    if (sparse and values.device.type == 'mps' and (B == 1 or keys.stride(0) == 0)
            and identities is not None and bank_ids is not None and bank_ids.ndim == 1
            and key_valid is None and key_orders is not None and key_orders.ndim == 1
            and value_orders is not None and B * values.shape[1] * N <= _MATCH_CDIST_MAX_ELEMS):
        from MetalNumerics import occupied_match
        distances = occupied_match(keys[0], values, occupied, identities, bank_ids, key_orders, value_orders)
        best, indices = distances.min(-1)
        matched = torch.isfinite(best)
    else:
        indices, matched = match_symbols(keys, values, identities=identities, bank_ids=bank_ids,
            key_valid=key_valid, key_orders=key_orders, value_orders=value_orders)
    if lanes is None:
        lanes = torch.stack((occupied.to(values), torch.zeros_like(occupied).to(values)), -1)
    source = torch.where((occupied & matched)[..., None], lanes.detach().to(values), 0.)
    activation = values.new_zeros(B, N, 2).scatter_reduce(
        1, indices[..., None].expand(-1, -1, 2), source, reduce='amax', include_self=True)
    if with_known:
        # Membership does not depend on gain. A known value can have
        # zero evidence on both poles, or only against evidence.
        known = values.new_zeros(B, N).scatter_reduce(
            1, indices, (occupied & matched).to(values), reduce='amax') > 0
        return activation, known
    return activation


# The nearest keys by the product form at which the direct distance is taken.
MATCH_CANDIDATES = 8
# Bound single-call torch.cdist / boolean match intermediates to ~64 MiB fp32.
_MATCH_CDIST_MAX_ELEMS = 16 * 1024 * 1024
_MATCH_DIRECT_MAX_ELEMS = 1024 * 1024


def match_symbols(keys, values, *, identities=None, bank_ids=None, key_valid=None,
                  key_orders=None, value_orders=None):
    """Native handles identify activated codes; unhandled values require exact keys.

    A missing named handle is unknown, never its nearest neighbour. Direct
    distances avoid cancellation in the 1e-5 fallback for composed values.
    They are taken only at the few nearest keys by the product form: the
    direct form over the whole bank holds every value, key and coordinate at
    once on Metal ([B, N, K, D]: 62.5 GiB for the production generate walk).
    A key within 1e-5 is among the nearest by either form, so the match and
    its index are the direct form's.
    """
    values, keys = values.detach(), keys.detach()
    B_v, V_n, _ = values.shape
    K = keys.shape[1]
    top_k = min(MATCH_CANDIDATES, K)
    orders = None
    all_same = None
    if key_orders is not None:
        orders = key_orders[None] if key_orders.ndim == 1 else key_orders
        if value_orders is None:
            all_same = (orders == orders[:, :1]).all(-1)

    def distances_to(bank):
        # cdist makes expanded inputs contiguous. A shared inventory can
        # serve all stream queries in one matrix without replicating keys.
        if bank.stride(0) == 0 and B_v > 1:
            return torch.cdist(values.flatten(0, 1), bank[0],
                               compute_mode='use_mm_for_euclid_dist').reshape(B_v, V_n, bank.shape[1])
        return torch.cdist(values, bank, compute_mode='use_mm_for_euclid_dist')

    if B_v * V_n * K <= _MATCH_CDIST_MAX_ELEMS or K <= 256:
        distances = distances_to(keys)
        if key_valid is not None:
            distances = distances.masked_fill(~key_valid[:, None, :], torch.inf)
        if orders is not None:
            same = (all_same[:, None, None].expand_as(distances) if value_orders is None else
                    (value_orders[..., None] == orders[:, None]) & (value_orders[..., None] >= 0))
            distances = distances.masked_fill(~same, torch.inf)
        near_dist, near = distances.topk(top_k, -1, largest=False)
    else:
        chunk_k = max(256, _MATCH_CDIST_MAX_ELEMS // max(1, B_v * V_n))
        cand_vals, cand_idxs = [], []
        for start in range(0, K, chunk_k):
            stop = min(K, start + chunk_k)
            d = distances_to(keys[:, start:stop])
            if key_valid is not None:
                d = d.masked_fill(~key_valid[:, None, start:stop], torch.inf)
            if orders is not None:
                same = (all_same[:, None, None].expand_as(d) if value_orders is None else
                        (value_orders[..., None] == orders[:, None, start:stop]) & (value_orders[..., None] >= 0))
                d = d.masked_fill(~same, torch.inf)
            val_c, idx_c = d.topk(min(top_k, stop - start), -1, largest=False)
            cand_vals.append(val_c)
            cand_idxs.append(idx_c + start)
        all_vals = torch.cat(cand_vals, -1)
        all_idxs = torch.cat(cand_idxs, -1)
        sel_dist, sel = all_vals.topk(top_k, -1, largest=False)
        near = all_idxs.gather(-1, sel)
        near_dist = sel_dist

    D = keys.shape[-1]
    # Copy whole keys by address: a gather would index every coordinate.
    # Flattening an expanded bank copies every key once per stream.
    if keys.stride(0) == 0:
        keys = keys[:1]
    rows = near if keys.shape[0] == 1 else near + torch.arange(len(near), device=near.device)[:, None, None] * K
    # Only the small distance table survives each tile. index_select
    # owns the temporary so subtraction and squaring can reuse its storage.
    bank = keys.flatten(0, 1)
    step = max(1, _MATCH_DIRECT_MAX_ELEMS // max(1, B_v * V_n * D))
    parts = []
    for tile in rows.split(step, dim=-1):
        delta = bank.index_select(0, tile.flatten()).reshape(*tile.shape, D)
        parts.append(delta.sub_(values[..., None, :]).square_().sum(-1))
        del delta
    direct = torch.cat(parts, -1).sqrt()
    direct = torch.where(torch.isinf(near_dist), torch.inf, direct)
    distance, position = direct.min(-1)
    index = near.gather(-1, position[..., None])[..., 0]
    matched = distance <= 1e-5
    if identities is not None:
        if bank_ids is None:
            raise ValueError('native handles require the bank address domain')
        ids = bank_ids[None] if bank_ids.ndim == 1 else bank_ids
        named = identities != -1
        if B_v * V_n * K <= _MATCH_CDIST_MAX_ELEMS or K <= 256:
            equal = (identities[..., None] == ids[:, None, :]) & (ids[:, None, :] != -1)
            named_index = equal.int().argmax(-1)
            named_matched = equal.any(-1)
        else:
            chunk_k = max(256, _MATCH_CDIST_MAX_ELEMS // max(1, B_v * V_n))
            named_index = torch.zeros_like(index)
            named_matched = torch.zeros(identities.shape, device=identities.device, dtype=torch.bool)
            for start in range(0, K, chunk_k):
                stop = min(K, start + chunk_k)
                ids_c = ids[:, None, start:stop]
                eq_c = (identities[..., None] == ids_c) & (ids_c != -1)
                has_c = eq_c.any(-1)
                take_c = has_c & ~named_matched
                named_index = torch.where(take_c, eq_c.int().argmax(-1) + start, named_index)
                named_matched = named_matched | has_c
        index = torch.where(named, named_index, index)
        matched = torch.where(named, named_matched, matched)
    return index, matched


@dataclass(frozen=True)
class SymbolRead:
    keys: torch.Tensor
    expected: torch.Tensor
    strength: float
    epsilon: float
    saturation: str
    identities: object = None
    observed: object = None
    observed_mask: object = None
    orders: object = None

    # Candidate eligibility is independent of both evidence lanes.
    eligibility: object = None

    def gains(self, values, occupied=None, lanes=None, *, identities=None, orders=None):
        """A content view of exact raw identities, never a write to their carrier."""
        if self.eligibility is False:
            return values.new_zeros(values.shape[:-1])
        if self.strength == 0. and self.eligibility is None:
            return values.new_ones(values.shape[:-1])
        index, matched = match_symbols(self.keys, values, identities=identities, bank_ids=self.identities,
            key_orders=self.orders, value_orders=orders)
        expected = self.expected.detach().gather(1, index[..., None].expand(-1,-1,2))
        if occupied is None:
            occupied = torch.ones_like(matched)
        actual = (torch.stack((occupied.to(values), torch.zeros_like(occupied).to(values)), -1)
                  if lanes is None else lanes.detach().to(values))
        if lanes is None and self.observed is not None:
            known = self.observed_mask.gather(1, index)
            factual = self.observed.gather(1, index[..., None].expand(-1, -1, 2))
            actual = torch.where(known[..., None], factual, actual)
        field = gain_field(actual, expected, strength=self.strength,
            epsilon=self.epsilon, saturation=self.saturation)
        gain = torch.where(matched & occupied, field.gain, 1.)
        if self.eligibility is not None:
            gain = gain * torch.where(matched & occupied, self.eligibility.gather(1, index), 0.)
        return gain


@dataclass(frozen=True)
class PerceptArrival:
    observed: torch.Tensor
    expected: torch.Tensor
    residual: torch.Tensor
    content: torch.Tensor
    attention: torch.Tensor
    excess: torch.Tensor
    omission: torch.Tensor
    arithmetic: torch.Tensor


class _PerceptIdentity(torch.autograd.Function):
    """The certified full-signal chart; cancellation is measured separately."""
    @staticmethod
    def forward(ctx, observed, expected):
        return observed.clone()

    @staticmethod
    def backward(ctx, gradient):
        return gradient, None


def recombine_percept(observed, expected, attention=1.):
    expected = expected.detach().clone().to(observed)
    residual = observed - expected
    arithmetic = expected + residual
    # Extreme cancellation can lose low bits. The chart's forward value and
    # Jacobian are exactly the observed signal, including at zero residual.
    content = _PerceptIdentity.apply(observed, expected)
    attention = torch.as_tensor(attention, device=observed.device, dtype=observed.dtype)
    content = attention.detach() * content
    return PerceptArrival(observed, expected, residual, content, attention,
                          residual.relu(), (-residual).relu(), arithmetic)


def percept_correction(recovered, expected):
    """Condition the native inverse's leaf chart on the frozen arrival prior.

    Native maps still invert complete grammatical understandings. Translating
    their form coordinates gives a signed correction without sending a signed
    residual through a cube-only native operator. This loss-side chart alone
    does not claim a reduction in the native inverse's parameter capacity.
    """
    return recovered - expected.detach().to(recovered)


def percept_reconstruction(recovered, observed, expected):
    """Residual and full-signal errors with the identical detached teacher."""
    recovered = recovered.to(torch.promote_types(recovered.dtype, observed.dtype))
    expected = expected.detach().to(recovered)
    target = (observed.detach().to(recovered) - expected).detach()
    correction = percept_correction(recovered, expected)
    reconstructed = expected + correction
    return correction, target, reconstructed, (correction-target).square()


def percept_moment_state(mean, variance, count, observed, active, rate):
    """Fixed-shape, detached moment carry used by eager and compiled arrivals."""
    values = observed.detach().reshape(-1, observed.shape[-1]).to(mean)
    mask = active.detach().reshape(-1).to(values)[:, None]
    amount = mask.sum()
    average = (values * mask).sum(0) / amount.clamp_min(1.)
    spread = ((values - average).square() * mask).sum(0) / amount.clamp_min(1.)
    delta = average - mean
    weight = torch.where(count > 0, mean.new_tensor(rate), mean.new_ones(()))
    weight = torch.where(amount > 0, weight, 0.)
    return (mean + weight * delta,
            (1. - weight) * variance + weight * spread + weight * (1. - weight) * delta.square(),
            count + amount.to(count))


def percept_arrival_state(mean, recent, count, last, observed, expected, active):
    """Arrival k publishes the detached context read by forecast k + 1."""
    observed, expected, active = observed.detach(), expected.detach(), active.detach()
    updated = count + active.long()
    return (torch.where(active[:, None], mean + (observed - mean) / updated.clamp_min(1)[:, None], mean),
            torch.where(active[:, None], observed, recent), updated,
            torch.where(active[:, None], expected, last))


def percept_arrival_brick(mean, recent, count, last, moment_mean, moment_variance,
                          moment_count, observed, expected, active, native, rate, training):
    """Pure arrival carry: local loss is live, every state update is detached."""
    state = percept_arrival_state(mean, recent, count, last, observed, expected, active)
    moments = percept_moment_state(moment_mean, moment_variance, moment_count,
        native, active & training, rate)
    local = torch.where(active, .5 * (expected-observed.detach()).square().mean(-1), 0.)
    return (*state, *moments, local)


class PerceptHistory(NamedTuple):
    mean: torch.Tensor
    recent: torch.Tensor
    count: torch.Tensor
    expected: torch.Tensor
    known: torch.Tensor

    def fork(self):
        return PerceptHistory(*(value.detach().clone() for value in self))


class PerceptExpectation(ExpectationBase):
    """Causal native-form expectation with arrival state and sentence training.

    Context updates at each arrival. Predictor parameters join the
    sentence optimizer and receive the accumulated local arrival error once.
    """
    def __init__(self, width, *, streams, capacity, moment_width=None, rate=.05,
                 epsilon=1e-6, saturation='clip'):
        super().__init__()
        self.width = int(width)
        self._init_expectation_predictor(self.width, isolate_rng=True)
        self.moments = PerceptMoments(moment_width or width, rate=rate,
                                     epsilon=epsilon, saturation=saturation)
        self.register_buffer('context_mean', torch.zeros(streams, self.width))
        self.register_buffer('context_recent', torch.zeros(streams, self.width))
        self.register_buffer('context_count', torch.zeros(streams, dtype=torch.long))
        self.register_buffer('last_expected', torch.zeros(streams, self.width))
        self.register_buffer('known', torch.zeros(capacity, dtype=torch.bool))
        self.register_buffer('updates', torch.zeros((), dtype=torch.long))

    @torch.no_grad()
    def resize_streams(self, batch):
        """Reallocate per-stream expectation buffers on their current device for ``batch``."""
        batch = int(batch)
        if batch < 1:
            raise ValueError(f'streams must be positive (got {batch})')
        if int(self.context_count.shape[0]) == batch:
            return
        dev, dt = self.context_mean.device, self.context_mean.dtype
        self.register_buffer('context_mean', torch.zeros(batch, self.width, device=dev, dtype=dt))
        self.register_buffer('context_recent', torch.zeros(batch, self.width, device=dev, dtype=dt))
        self.register_buffer('context_count', torch.zeros(batch, device=dev, dtype=torch.long))
        self.register_buffer('last_expected', torch.zeros(batch, self.width, device=dev, dtype=dt))

    def history(self, batch):
        return PerceptHistory(self.context_mean[:batch], self.context_recent[:batch],
            self.context_count[:batch], self.last_expected[:batch], self.known)

    def forecast(self, bank, batch, *, completed=None, history=None):
        if batch > len(self.context_count):
            raise ValueError('percept expectation exceeds constructed streams')
        history = self.history(batch) if history is None else history
        context = torch.cat((history.mean, history.recent), -1).detach()
        if completed is not None:
            context = context + completed.detach().to(context)
        total = context.new_zeros(batch, self.width)
        mass = context.new_zeros(batch, 1)
        admitted = []
        for rows, keys in bank():
            rows, keys = rows.detach(), keys.detach()
            if keys.shape != (batch, len(rows), self.width):
                raise ValueError('percept forecast bank has a different native width')
            from Meaning import require_sentence_tensor
            require_sentence_tensor(((rows >= 0) & (rows < len(self.known))).all(),
                                    'percept forecast key exceeds constructed inventory')
            probability = self.predictor(keys, context).sigmoid()[..., 0]
            probability = probability * history.known[rows].to(probability)[None]
            total = total + torch.einsum('bn,bnd->bd', probability, keys)
            mass = mass + probability.sum(-1, keepdim=True)
            admitted.append(rows)
        admitted = torch.cat(admitted) if admitted else self.updates.new_empty(0, dtype=torch.long)
        if not admitted.numel():
            # Keep the empty-domain local objective differentiable and zero.
            total = total + sum(p.sum()*0 for p in self.predictor.parameters())
        return total/mass.clamp_min(1.), admitted

    @staticmethod
    def read_arrival(history, forecast, observed, active):
        """Score the forecast and return the causal inputs for the next arrival."""
        expected, admitted = forecast
        value = recombine_percept(observed, expected.detach())
        local = torch.where(active, .5 * (expected - observed.detach()).square().mean(-1), 0.)
        with torch.no_grad():
            context = percept_arrival_state(*history[:4], observed, expected, active)
            known = history.known.index_fill(0, admitted, True)
        return value, local, PerceptHistory(*context, known)

    def preview(self, history, forecast, observed, active):
        value, local, updated = self.read_arrival(history, forecast, observed, active)
        with torch.no_grad():
            for dest, update in zip(history, updated, strict=True):
                dest.copy_(update)
        return value, local

    def arrive(self, forecast, observed, active, *, native=None, training=False, sentence=False):
        expected, admitted = forecast
        if observed.shape != expected.shape or active.shape != observed.shape[:1]:
            raise ValueError('percept arrival requires a batched native form and domain')
        if sentence:
            # The neural predictor reads per-stream causal context. Legacy
            # field-wide moments remain loadable for standalone callers.
            value, local = self.preview(self.history(len(active)), forecast, observed, active)
            self.updates.add_(active.any().to(self.updates))
            self.last_arrival = dict(local_loss=local)
            return value
        frozen = expected.detach().clone()
        value = recombine_percept(observed, frozen)
        before = self.updates.clone()
        B = len(active)
        current = (self.context_mean[:B], self.context_recent[:B],
                   self.context_count[:B], self.last_expected[:B],
                   self.moments.mean, self.moments.variance, self.moments.count)
        native = observed if native is None else native
        if native.shape != (B, self.moments.mean.numel()):
            raise ValueError('percept arrival moment width differs from its native field')
        if '_arrival_brick' not in self.__dict__:
            from SentenceCompose import compile_word_brick
            from CompileGuard import percept_arrival_phase
            self._arrival_brick = compile_word_brick(percept_arrival_brick,
                                                    initial_phase=percept_arrival_phase)
        updated = self._arrival_brick(*current, observed, expected, active,
                                      native, self.moments.rate, training)
        local = updated[-1]
        with torch.no_grad():
            for destination, source in zip(current, updated[:-1]):
                destination.copy_(source)
            self.updates.add_(active.any().to(self.updates))
            self.known.index_fill_(0, torch.as_tensor(admitted, device=self.known.device, dtype=torch.long), True)
        difference = (value.arithmetic.detach()-observed.detach()).abs()
        self.last_arrival = dict(expected=frozen, observed=observed.detach().clone(),
            residual=value.residual.detach(), local_loss=local, active=active.detach().clone(),
            updates_before=before, updates_after=self.updates.clone(),
            unequal=((value.arithmetic.detach()!=observed.detach()) & active[:,None]).sum(),
            max_difference=torch.where(active[:,None],difference,0.).max())
        return value

    def attention_residual(self, native):
        width = min(self.width, native.shape[-1])
        expected = self.last_expected[:len(native), None, :width].to(native)
        return F.pad(native[..., :width].detach()-expected, (0,native.shape[-1]-width))

    @torch.no_grad()
    def clear_context(self):
        for name in ('context_mean','context_recent','context_count','last_expected'):
            getattr(self,name).zero_()

    def continuation(self):
        # All tensor loop state is in state_dict; optimizer state belongs to
        # the model's ordinary optimizer manifest, never to an arrival.
        return dict(version=2, adaptation='arrival_state')

    def restore_continuation(self, state):
        if state != self.continuation():
            raise ValueError('percept expectation requires arrival-state continuation; private optimizers retired')

    def migrate_expectation_checkpoint(self, state_dict, prefix=''):
        changed = False
        for name in ('mean','variance','count'):
            old = prefix+name
            if old in state_dict:
                state_dict[prefix+'moments.'+name] = state_dict.pop(old)
                changed = True
        for name, value in self.state_dict().items():
            if prefix+name not in state_dict:
                state_dict[prefix+name] = value.detach().clone()
                changed = True
        return changed

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict,
                              missing_keys, unexpected_keys, error_msgs):
        self.migrate_expectation_checkpoint(state_dict,prefix)
        super()._load_from_state_dict(state_dict,prefix,local_metadata,strict,
                                     missing_keys,unexpected_keys,error_msgs)
