"""Synchronous sensory records. Only a read combines the two sources."""
from typing import NamedTuple

import torch
from torch.nn import functional as F


def permeability(value):
    """Validate once at model construction. Zero is reserved for filter ablations."""
    value = float(value)
    if not 0 < value <= 1:
        raise ValueError("sensoryPermeability must be in (0, 1]")
    return value


def combine_top_down(bottom_up, top_down, b=1.0, alpha=0.0, mode="rational"):
    """Blend bounded evidence independently at each pole. b and alpha are static."""
    if not (0 <= b < float("inf") and 0 <= alpha < float("inf")):
        raise ValueError("blend weights must be finite and nonnegative")
    i, o = bottom_up, top_down.to(bottom_up)
    if mode == "rational":
        # Factor the waking gain first so an open pole is exactly neutral.
        if alpha == 0:
            return i * ((b + o) / (b + 1))
        return ((b + o) * i + alpha * o) / (b + 1 + alpha)
    if alpha > 1:
        raise ValueError("comparison modes require alpha in [0, 1]")
    world = 1 - alpha
    if mode == "multiplicative":
        gain = world + alpha * o - world * o.flip(-1) * (1 - o)
        return i * gain.clamp(0, 1)
    if mode == "quadratic":
        return world**2 * i + 2 * alpha * world * o * i + alpha**2 * o
    if mode == "linear":
        return world * i + alpha * o
    raise ValueError(f"unknown attention blend {mode!r}")


def blend_errors(bottom_up, top_down, **options):
    """Experience, signed mental error, signed world error (in that order)."""
    z = combine_top_down(bottom_up, top_down, **options)
    return z, z - top_down, z - bottom_up


def encounter(observed, expected, beta):
    """Preserve the modality and raw comparison. Only activation is mixed."""
    return Readout(observed, expected, observed - expected,
                   observed * ((1 - beta) + beta * expected))


class Readout(NamedTuple):
    observed: torch.Tensor
    imagined: torch.Tensor
    surprise: torch.Tensor
    experience: torch.Tensor


def _write(mean, count, value, covered):
    total = count + covered.to(count.dtype)
    next_mean = (mean * count[..., None] + value.float()) / total.clamp_min(1)[..., None]
    return torch.where(covered[..., None], next_mean, mean), total


class SensoryField(NamedTuple):
    """Source means [batch, address..., For/Against] and coverage counts."""
    obs_mean: torch.Tensor
    obs_count: torch.Tensor
    img_mean: torch.Tensor
    img_count: torch.Tensor

    @classmethod
    def empty(cls, shape, device=None):
        mean = torch.zeros((*shape, 2), dtype=torch.float32, device=device)
        count = torch.zeros(shape, dtype=torch.int32, device=device)
        return cls(mean, count, torch.zeros_like(mean), torch.zeros_like(count))

    def blink(self, lanes):
        def clear(t):
            mask = lanes.reshape(-1, *([1] * (t.ndim - 1)))
            return torch.where(mask, 0, t)
        return SensoryField(*(clear(t) for t in self))

    def read(self, pi=0.1, *, beta=None):
        """Signed surprise per pole before blending. Missing sources make no comparison."""
        n = self.obs_count[..., None].float()
        examined = n > 0
        pictured = self.img_count[..., None] > 0
        surprise = torch.where(examined & pictured, self.obs_mean - self.img_mean, 0.)
        if beta is not None:
            # Diagnostic only. The cognitive field consumes raw observations.
            mixed = encounter(self.obs_mean, self.img_mean, beta).experience
            return Readout(self.obs_mean, self.img_mean, surprise,
                           torch.where(examined & pictured, mixed, self.obs_mean))
        image = pi * self.img_mean
        mixed = (n * self.obs_mean + image) / (n.clamp_min(1) + pi)
        experience = torch.where(pictured, torch.where(examined, mixed, image), self.obs_mean)
        return Readout(self.obs_mean, self.img_mean, surprise, experience)


def integrate(prior, look, observed, imagine, imagined, blink):
    """Blink first. Coverage counts an examined zero and excludes padding."""
    field = prior.blink(blink)
    return SensoryField(*_write(field.obs_mean, field.obs_count, look, observed),
                        *_write(field.img_mean, field.img_count, imagine, imagined))


class Surface(NamedTuple):
    """One sentence bank. Each page has a fixed physical basic-percept axis.

    Coincident copies of (where, when) share the first matching page.
    Page zero is reserved for imagination without a located reading.
    The page map is immutable for the lifetime of the bank.
    """
    field: SensoryField
    pages: torch.Tensor
    focus: torch.Tensor

    @classmethod
    def open(cls, where, when, capacity, percepts):
        batch, width = where.shape[:2]
        if width > capacity:
            raise ValueError("sensory readings exceed occurrenceCapacity")
        device = where.device
        coordinates = F.pad(torch.cat((where, when), -1), (0, 0, 0, capacity - width), value=-1)
        same = (coordinates[:, :, None] == coordinates[:, None]).all(-1)
        slots = torch.arange(1, capacity + 1, device=device)
        first = torch.where(same, slots, capacity + 1).amin(-1)
        valid = (coordinates[..., 0] >= 0) & (coordinates[..., 1] > coordinates[..., 0])
        pages = torch.where(valid, first, 0)
        field = SensoryField.empty((batch, capacity + 1, percepts), device)
        return cls(field, pages, torch.zeros(batch, dtype=torch.long, device=device))

    def blink(self, lanes):
        return Surface(self.field.blink(lanes), self.pages, torch.where(lanes, 0, self.focus))

    def commit_image(self, projected):
        """An independent look owns the observation records and the new focus."""
        image = projected.field
        return self._replace(field=self.field._replace(img_mean=image.img_mean, img_count=image.img_count))

    def observe(self, row_ids, values, examined, selected, *, expected=None):
        """Write native [percept, batch, reading, pole] values before ranking.

        Duplicate addresses contribute one lane-wise maximum per look.
        The selected reading locates subsequent imagination. A sole examined
        page also supplies an unambiguous location at the opening.
        """
        field = self.field
        batch, pages, width = field.obs_count.shape
        addresses = self.pages[:, :values.shape[2]]
        valid = examined & (addresses > 0)
        rows = row_ids.to(device=values.device, dtype=torch.long)
        covered = valid[..., None] & (rows >= 0) & (rows < width)
        size = pages * width
        index = torch.where(covered, addresses[..., None] * width + rows, size).flatten(1)
        source = values.permute(1, 2, 0, 3).flatten(1, 2).float()
        painted = source.new_zeros(batch, size + 1, 2).scatter_reduce(
            1, index[..., None].expand_as(source), source, 'amax', include_self=False)
        mask = torch.zeros_like(painted[..., 0], dtype=torch.int32).scatter(1, index, 1)
        mean, count = _write(field.obs_mean, field.obs_count,
                             painted[:, :size].reshape_as(field.obs_mean),
                             mask[:, :size].reshape_as(field.obs_count).bool())
        available = torch.where(valid, addresses, 0)
        padded = F.pad(available, (1, 0))
        chosen = padded.gather(1, (selected + 1).clamp(0, available.shape[1])[:, None])[:, 0]
        last = padded.amax(1)
        unique = ((available == 0) | (available == last[:, None])).all(1)
        focus = torch.where(chosen > 0, chosen, torch.where(unique, last, 0))
        image, seen = field.img_mean, field.img_count
        if expected is not None:
            predicted = expected[:, :, None, :].expand_as(values).permute(1, 2, 0, 3).flatten(1, 2)
            aimed = source.new_zeros(batch, size + 1, 2).scatter_reduce(
                1, index[..., None].expand_as(source), predicted.to(source), 'amax', include_self=False)
            image, seen = _write(image, seen, aimed[:, :size].reshape_as(image),
                                 mask[:, :size].reshape_as(seen).bool())
        return Surface(SensoryField(mean, count, image, seen),
                       self.pages, torch.where(last > 0, focus, self.focus))

    def imagine(self, values, lanes, *, rows=None, valid=None):
        """Paint dense physical rows [percept, batch, pole] only at the held address."""
        field = self.field
        batch, _, width = field.img_count.shape
        if rows is not None:
            if valid is None:
                valid = (rows >= 0) & (rows < width)
            # Only touched physical cells receive a count and a new mean.
            addresses = self.focus[:, None] * width + rows.clamp(0, width - 1)[None]
            offsets = torch.arange(batch, device=rows.device)[:, None] * field.img_count.size(1) * width
            slots = (offsets + addresses).flatten()
            mean, count = field.img_mean.view(-1, 2), field.img_count.flatten()
            use = (lanes[:, None] & valid[None]).flatten()
            next_mean, _ = _write(mean[slots], count[slots], values.transpose(0, 1).reshape(-1, 2), use)
            delta = next_mean - mean[slots]
            mean = mean.index_add(0, slots, delta.to(mean))
            count = count.index_add(0, slots, use.to(count))
            return self._replace(field=field._replace(img_mean=mean.view_as(field.img_mean),
                                                       img_count=count.view_as(field.img_count)))
        n = values.shape[0]
        if n > width:
            raise ValueError("imagined rows exceed basicPerceptCapacity")
        index = self.focus[:, None, None].expand(batch, 1, width)
        poles = index[..., None].expand(batch, 1, width, 2)
        mean, count = _write(field.img_mean.gather(1, poles), field.img_count.gather(1, index),
                             F.pad(values.transpose(0, 1), (0, 0, 0, width - n))[:, None],
                             lanes[:, None, None] & (torch.arange(width, device=values.device) < n))
        return Surface(SensoryField(field.obs_mean, field.obs_count,
                                    field.img_mean.scatter(1, poles, mean),
                                    field.img_count.scatter(1, index, count)), self.pages, self.focus)
