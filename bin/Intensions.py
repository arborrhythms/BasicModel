"""STM intensions, distinct from extensional truth and graph coordinates.

The trailing axis of a packed intension is POS, NEG. Use Intension at
Python interfaces so a two-coordinate graph vector cannot be mistaken for
rails. Dense views use ``packed()``. The parse scan carries source and gain per pole.
"""
from typing import NamedTuple
import torch


class Intension(NamedTuple):
    pos: torch.Tensor
    neg: torch.Tensor

    def packed(self):
        return torch.stack((self.pos, self.neg), -1)

    def swapped(self):
        return Intension(self.neg, self.pos)

    @classmethod
    def from_packed(cls, value):
        return cls(value[..., 0], value[..., 1])


def positive(value):
    """Promote a single code only at intake; never infer rails from shape."""
    return value if isinstance(value, Intension) else Intension(value, torch.zeros_like(value))


def collapse_edge(value):
    """Single-vector graph boundary: cancel opposing mass, retaining POS."""
    if isinstance(value, Intension):
        return torch.clamp_min(value.pos - value.neg, 0.)
    return value
