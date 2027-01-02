"""Model time in the percept band, never a separate durable time column.

A percept is given its time at its creation and the time is composed into
the concept with the rest of it. A store writes no time over a row, and no
reader takes the time out of a composed idea to make an age of it: the
present is on proprioception's record."""
import torch
from functools import wraps

# Four coordinates form the existing two-rung ladder: over 136 years at
# one sentence/thought per second, without increasing storage width.
HORIZON = (1 << 32) - 1


from Spaces import WhenEncoding

_ENCODER = None


def encoder():
    """The one encoder of model time: every code of a time is made by it."""
    global _ENCODER
    if _ENCODER is None:
        _ENCODER = WhenEncoding(n_when=4).set_capacity(HORIZON)
    return _ENCODER


def produced(method):
    """The output trials share the tick of the one sentence they produce."""
    @wraps(method)
    def sentence(model, *args, **kwargs):
        if not model.answer_synthesis or '_produced_when' in model.__dict__:
            return method(model, *args, **kwargs)
        model._produced_when = model._advance_when_time()
        try:
            return method(model, *args, **kwargs)
        finally:
            del model._produced_when
    return sentence


def subintervals(onset, rank, count):
    """Exact word order within a tick, even at the ladder's last tick.

    Metal has no float64 storage. Its small coordinate table stays on the
    host; content, evidence and their gradients stay on their native device.
    """
    device = 'cpu' if onset.device.type == 'mps' else onset.device
    onset = onset.to(device=device).to(dtype=torch.float64)
    rank = rank.to(device=device).to(dtype=torch.float64)
    count = count.to(device=device).to(dtype=torch.float64)
    return torch.stack((onset + rank / count, onset + (rank + 1) / count), -1)


def present_tick(store):
    """The model's present as an integer, for what is not learned (the
    order of mentions); zero for a store with no model."""
    source = getattr(store, '_model_present', None)
    return 0 if source is None else int(source())


def name_row(store):
    """The next row name of ``store``: the count of the names it has issued,
    with this one. Names begin at one; zero names nothing."""
    name = (store._names_issued_value() if hasattr(store, '_names_issued_value') else int(store.names_issued)) + 1
    if getattr(store, '_resident_counter', False):
        # The device issues the name. Advance the existing address index's
        # mirror in lockstep without synchronizing every individual write.
        store.names_issued.add_(1)
    else:
        store.names_issued.fill_(name)
    if hasattr(store, '_record_names_issued'):
        store._record_names_issued(name)
    return name
