"""Order-zero candidate activations over unnamed sensory rows.

The two observations are carried in dense Sigma coordinates, never as
form IDs, output bytes or a newly allocated sparse concept. The inverse
uses the same receptive fields as the read.
"""
import torch
from torch.nn import functional as F


def read(owner, present=None):
    sigma = owner.order_zero
    count = len(owner.basic_percepts.index)
    current, previous = owner._delay_state('percept')
    values = torch.stack((current[:count], previous[:count]), 2)
    columns = torch.arange(count, device=values.device)
    # Each column has its own initial scale. Represent one unit of
    # evidence by a unit vector, regardless of its percept address.
    weights = sigma.candidate_weight[:, :count]
    scale = weights.norm(dim=0).clamp_min(1e-8)
    if present is not None:
        rows = present.row_tensor
        if rows is None:
            rows = columns.new_tensor([key[1] for key in present.keys])
        now = current.new_zeros(count, *current.shape[1:])
        if present.values.shape[2]:
            now = now.index_copy(0, rows.long(), present.values.amax(2).to(now))
        values = torch.stack((now, current[:count]), 2)
    return sigma.candidate_rows(values / scale[:, None, None, None], columns).permute(1, 2, 0, 3)


def reverse(sigma, drive, count, *, support=None):
    """Tied projection into the native basis, preserving the magnitude of a stroke."""
    weights = F.normalize(sigma.candidate_weight[:, :count], dim=0)
    strength = drive[..., 0] - drive[..., 1]
    # Solve in the same basis used at the opening. A transpose alone
    # counts interference between receptive fields as percept activity.
    from SigmaPi4 import cgls_solve_free
    return cgls_solve_free(lambda x: F.linear(x, weights),
                           lambda y: F.linear(y, weights.T), strength,
                           steps=min(16, weights.shape[0]), x_mask=support).movedim(-1, 0)


def readings(sigma, perception):
    """Dense candidates per reading [candidate, stream, occurrence, lane]."""
    values = perception.values
    rows = perception.row_tensor
    if rows is None:
        rows = torch.tensor([key[1] for key in perception.keys], device=values.device, dtype=torch.long)
    columns = rows.long()
    scale = sigma.candidate_weight.index_select(1, columns.clamp_min(0)).norm(dim=0).clamp_min(1e-8)
    return sigma.candidate_rows(values / scale[:, None, None, None], columns)
