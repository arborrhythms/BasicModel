"""Experimental aligned sensory writes. No sentence-loop state or dispatch."""
from typing import NamedTuple

import torch


class SensoryField(NamedTuple):
    mean: torch.Tensor   # [batch, address, for/against], fp32
    count: torch.Tensor  # [batch, address], integer


def integrate(prior: SensoryField, look, observed, imagine, imagined, blink):
    """Blink selected lanes, then commit at most one write per source and address.

    The caller aligns both fields to the same stable percept addresses.
    Boolean masks denote coverage, including explicitly observed zeros.
    """
    count = torch.where(blink[:, None], 0, prior.count)
    mean = torch.where(blink[:, None, None], 0., prior.mean)
    writes = observed.to(count.dtype) + imagined.to(count.dtype)
    total = count + writes
    incoming = (torch.where(observed[..., None], look.to(mean), 0.) +
                torch.where(imagined[..., None], imagine.to(mean), 0.))
    updated = (mean * count[..., None] + incoming) / total.clamp_min(1)[..., None]
    return SensoryField(torch.where((writes > 0)[..., None], updated, mean), total)
