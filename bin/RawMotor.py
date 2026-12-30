"""Bounded order-zero reverse synapses and raw OutputSpace rasterization."""
from typing import NamedTuple

import torch
from torch import nn

from architecture import WHERE_WIRES

WORD = 32
WIDTHS = (WORD, WHERE_WIRES, 1, WHERE_WIRES)
WIDTH = sum(WIDTHS)
BYTE_SCALE = 255.0


def decode_bytes(text_raw):
    return (text_raw * BYTE_SCALE).round().clamp(0, 255).long()


def text_active(text_raw):
    return text_raw.gt(0.5 / BYTE_SCALE)


class Action(NamedTuple):
    text_raw: torch.Tensor
    text_where: torch.Tensor
    intensity_raw: torch.Tensor
    intensity_where: torch.Tensor


def unpack(raw):
    # These are physical output channels, never coordinates of an idea.
    return Action(*raw.split(WIDTHS, dim=-1))


class Reverse(nn.Module):
    """One whole-code projection and a locally plastic output layer per Sigma.

    Native forms initialize connections only at admission. No vocabulary-sized
    axis, matching, or named concept is involved in the reverse pass.
    """
    def __init__(self, dim):
        super().__init__()
        self.register_buffer('initial', torch.zeros(dim, WIDTH), persistent=False)
        self.projection = nn.Parameter(torch.zeros(dim, WIDTH))
        self.calibration = nn.Parameter(torch.eye(WIDTH))
        self.context = nn.Parameter(torch.zeros(2, WIDTH))
        self.bias = nn.Parameter(torch.zeros(WIDTH))
        self._admission = None

    @torch.no_grad()
    def initialize(self, owner, points):
        basic = owner.basic_percepts
        key = (basic.revision, len(points), len(owner._concept_allocator.brought))
        if key == self._admission:
            return
        from FieldReverse import codebook
        rows, table = codebook(basic)
        self.initial.zero_()
        atoms = [i for i in range(len(points)) if basic.is_value(i)]
        if rows or atoms:
            # Solve the small native transcription problem once, in double
            # precision on the host (MPS has no fp64 least-squares kernel).
            x = points.detach()[list(rows) + atoms].cpu().double()
            y = table[:, :WORD].clamp_min(0).cpu().double() / BYTE_SCALE
            targets = x.new_zeros(len(x), WORD + 1)
            targets[:len(rows), :y.size(1)] = y
            if atoms:
                parts = [basic.occurrences[i][0][0] for i in atoms]
                targets[len(rows):, WORD] = basic.felt_of(parts).cpu().double()
            weights = torch.linalg.lstsq(x, targets, driver='gelsd').solution
            channels = unpack(self.initial)
            channels.text_raw.copy_(weights[:, :WORD])
            channels.intensity_raw.copy_(weights[:, WORD:])
        self._admission = key

    def forward(self, codes, bottom):
        # Shared dual-rail evidence and the ordered terminal intensions are
        # independent inputs of the bottom inverse. No order-occupancy test.
        evidence = bottom.squeeze(2).mean(0)
        with torch.autocast(codes.device.type, enabled=False):
            weights = self.initial.float() + self.projection.float()
            latent = codes.float() @ weights + (evidence.float() @ self.context.float())[:, None]
            return latent @ self.calibration.float().T + self.bias.float()

    @torch.no_grad()
    def teach(self, session, canvas, answers, active, registry, *, codes=None, evidence=None):
        """Local normalized delta rule from desired outputs on strokes and focus."""
        raw, power, _, count = canvas
        action = unpack(raw)
        text = [isinstance(a, str) for a in answers]
        encoded = [a.encode() if t else b'' for t, a in zip(text, answers)]
        width = max(WORD, max(map(len, encoded), default=0))
        targets = [list(a.ljust(width, b'\0')) for a in encoded]
        scalar = [isinstance(a, (float, int)) for a in answers]
        values = [a if s else 0. for s, a in zip(scalar, answers)]
        text_mask = count.new_tensor(text, dtype=torch.bool)
        scalar_mask = count.new_tensor(scalar, dtype=torch.bool)
        fired = (power[..., 0] > 0) & active[:, None]
        words = fired & text_mask[:, None]
        numbers = fired & scalar_mask[:, None]
        error = torch.zeros_like(raw)
        delta = unpack(error)
        # Content credit follows the stamp's own byte interval. Only the
        # final word may extend into an as-yet unwritten suffix.
        lo = registry._ranges['text'][0]
        lengths = text_active(action.text_raw).sum(-1)
        start = lengths.cumsum(1) - lengths
        byte = torch.arange(WORD, device=raw.device)
        at = start[..., None] + byte
        last = torch.arange(raw.size(1), device=raw.device) == count[:, None] - 1
        used = (byte < lengths[..., None]) | last[..., None]
        target = raw.new_tensor(targets)[:, None].expand(-1, raw.size(1), -1) / BYTE_SCALE
        target = torch.where((at < width) & used, target.gather(2, at.clamp_max(width-1)), 0.)
        delta.text_raw.copy_((target - action.text_raw) * words[..., None])
        delta.text_where.copy_((registry.band(start + lo) - action.text_where) * words[..., None])
        delta.intensity_raw.copy_((raw.new_tensor(values)[:, None, None] - action.intensity_raw)
                                  * numbers[..., None])
        scene = registry._ranges.get('scene')
        if scene is not None:
            origin = registry.band(torch.full_like(start, scene[0]))
            delta.intensity_where.copy_((origin - action.intensity_where) * numbers[..., None])
        # Smooth-L1 credit in physical action units. A mistaken temporal
        # selection can differ by hundreds of byte levels. Its error must
        # not retune every other spelling in proportion to that distance.
        error = error.float().clamp(-1., 1.) / (words | numbers).float().sum().clamp_min(1.)
        signal = raw.float() / raw.float().square().sum(-1, keepdim=True).clamp_min(1.)
        bias_err = error.sum((0, 1))
        unfired = active & ~fired.any(1) & (text_mask | scalar_mask)
        if codes is not None or evidence is not None:
            lane_err = error.sum(1)
            if bool(unfired.any()):
                unfired_err = raw.new_zeros(len(raw), WIDTH, dtype=torch.float32)
                ud = unpack(unfired_err)
                u_text = unfired & text_mask
                u_num = unfired & scalar_mask
                t0 = raw.new_tensor(targets, dtype=torch.float32)[:, :WORD] / BYTE_SCALE
                ud.text_raw.copy_((t0 - action.text_raw[:, 0].float()) * u_text[:, None])
                origin_text = registry.band(torch.full((len(raw),), lo, dtype=torch.long, device=raw.device)).float()
                ud.text_where.copy_((origin_text - action.text_where[:, 0].float()) * u_text[:, None])
                ud.intensity_raw.copy_((raw.new_tensor(values, dtype=torch.float32)[:, None]
                                        - action.intensity_raw[:, 0].float()) * u_num[:, None])
                if scene is not None:
                    origin_scene = registry.band(torch.full((len(raw),), scene[0], dtype=torch.long, device=raw.device)).float()
                    ud.intensity_where.copy_((origin_scene - action.intensity_where[:, 0].float()) * u_num[:, None])
                denom = ((words | numbers).any(1) | unfired).float().sum().clamp_min(1.)
                unfired_err = unfired_err.clamp(-1., 1.) / denom
                lane_err = lane_err + unfired_err
                bias_err = bias_err + unfired_err.sum(0)
            if codes is not None:
                norm_codes = codes.float() / codes.float().square().sum(-1, keepdim=True).clamp_min(1.)
                session.answer(self.projection, norm_codes.T @ lane_err)
            if evidence is not None:
                norm_ev = evidence.float() / evidence.float().square().sum(-1, keepdim=True).clamp_min(1.)
                session.answer(self.context, norm_ev.T @ lane_err)
        session.answer(self.bias, bias_err)
        session.answer(self.calibration, error.flatten(0, 1).float().T @ signal.flatten(0, 1))


def text_canvas(registry, field):
    """Rasterize ordered raw bytes at their text addresses, strongest stamp wins."""
    action = field.actions
    power = field.motor_activity.transpose(0, 1).squeeze(1)
    lo, hi = registry._ranges['text']
    start = registry.decode(action.text_where) - lo
    raw = decode_bytes(action.text_raw)
    batch = len(raw)
    at = start[..., None] + torch.arange(WORD, device=raw.device)
    valid = (raw != 0) & (start[..., None] >= 0) & (at < hi-lo)
    strength = (power[..., None] * valid).reshape(batch, -1)
    from HostReads import free
    span = hi - lo
    if free(strength):
        span = max(1, int(torch.where(strength > 0, at.flatten(1)+1, 0).amax()))
    index = at.flatten(1).clamp(0, span-1)*256 + raw.flatten(1)
    amounts = strength.new_zeros(batch, span*256).scatter_reduce(1, index, strength, 'amax')
    amounts = amounts.view(batch, span, 256)
    return amounts.argmax(-1)[:, None], amounts


def intensity_canvas(registry, field, shape):
    action = field.actions
    power = field.motor_activity.transpose(0, 1).squeeze(1)
    out = power.new_zeros(len(power), *shape).flatten(1)
    if not out.size(1):
        return out.reshape(len(power), *shape)
    at = registry.decode(action.intensity_where)
    if out.size(1) == 1:
        at = torch.zeros_like(at)
    else:
        at = at - registry._ranges.get('scene', (0,))[0]
    weights = power * (at >= 0) * (at < out.size(1))
    indices = at.clamp(0, out.size(1)-1)
    total = out.scatter_add(1, indices, weights)
    sums = out.scatter_add(1, indices, weights * action.intensity_raw.squeeze(-1))
    return (sums / total.clamp_min(1.e-12)).reshape(len(out), *shape)
