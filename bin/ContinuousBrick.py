"""Functional, bounded replay for tensor brick transitions.

The owner supplies a pure transition(window, state). It must mask inactive
lanes in shared reductions. All mutable state is explicit. No Python
publication callbacks or durable writes are allowed in the transition.
"""
from typing import NamedTuple
import torch


class Window(NamedTuple):
    data: torch.Tensor
    sequence: torch.Tensor
    valid: torch.Tensor
    reset: torch.Tensor
    document_end: torch.Tensor


class State(NamedTuple):
    memory: tuple
    addresses: tuple
    weights: tuple


class Proposal(NamedTuple):
    state: State
    strokes: torch.Tensor
    emit: torch.Tensor
    errors: torch.Tensor


class Ring(NamedTuple):
    data: torch.Tensor
    boundary: torch.Tensor
    read: torch.Tensor
    written: torch.Tensor
    reset: torch.Tensor
    output: torch.Tensor
    sent: torch.Tensor
    received: torch.Tensor
    fault: torch.Tensor
    stopped: torch.Tensor
    commits: torch.Tensor
    state: State


def open_ring(state, data, output):
    """Empty input [B,C] and output [B,Q,...]. One slot holds a stroke block."""
    b, width = data.shape
    if not b or not width or output.shape[0] != b or not output.shape[1]:
        raise ValueError('positive capacities and aligned lanes required')
    z = data.new_zeros(b, dtype=torch.long)
    return Ring(torch.zeros_like(data), torch.zeros_like(data, dtype=torch.int8),
                z.clone(), z.clone(), z == 0, torch.zeros_like(output), z.clone(),
                z.clone(), z.clone(), z.new_zeros((), dtype=torch.bool), z.new_zeros(()), state)


def offer(r, data, end, lengths, sequence):
    """Accept each lane atomically. end codes 0 partial, 1 unit, 2 document."""
    capacity = r.data.size(1)
    n = data.size(1)
    if not 0 < n <= capacity or end.shape != data.shape:
        raise ValueError('invalid input page')
    offset = torch.arange(n, device=data.device)
    valid = offset < lengths[:, None]
    ok = ((sequence == r.written) & (lengths >= 0) & (lengths <= n)
          & (r.written - r.read + lengths <= capacity)
          & (~valid | ((end >= 0) & (end <= 2))).all(1)
          & ~r.stopped & ~r.fault.any())
    index = (r.written[:, None] + offset) % capacity
    def put(buf, values):
        page = torch.where(valid & ok[:, None], values.to(buf), buf.gather(1, index))
        return buf.scatter(1, index, page)
    return r._replace(data=put(r.data, data), boundary=put(r.boundary, end),
                      written=r.written + lengths * ok), ok


def receive(r, ready):
    """Drain at most one output per ready lane. Mask stale slots."""
    take = ready & (r.received < r.sent)
    lane = torch.arange(len(take), device=take.device)
    value = r.output[lane, r.received % r.output.size(1)]
    return (r._replace(received=r.received + take.long()),
            _lanes(take, value, torch.zeros_like(value)), take)


def _lanes(mask, new, old):
    return torch.where(mask.view(-1, *([1] * (old.ndim - 1))), new, old)


def step(r, transition):
    width = r.data.size(1)
    pos = torch.arange(width, device=r.data.device)
    seq = r.read[:, None] + pos
    ix = seq % width
    flags = r.boundary.gather(1, ix)
    ends = (flags != 0) & (seq < r.written[:, None])
    length = ends.long().argmax(1) + 1
    room = r.sent - r.received < r.output.size(1)
    active = ends.any(1) & room & ~r.stopped & ~r.fault.any()
    valid = active[:, None] & (pos < length[:, None])
    final = ((flags == 2) & valid).any(1)
    window = Window(torch.where(valid, r.data.gather(1, ix), 0),
                    torch.where(valid, seq, -1), valid, r.reset & active, final)
    proposal = transition(window, r.state)
    errors = torch.where(active, proposal.errors.long(), 0)
    for tensor in (*proposal.state.memory, *proposal.state.addresses):
        if tensor.is_floating_point():
            errors = torch.where(active & ~tensor.isfinite().reshape(len(active), -1).all(1),
                                 errors | (1 << 61), errors)
    for tensor in proposal.state.weights:
        if tensor.is_floating_point():
            errors = torch.where(active & ~tensor.isfinite().all(), errors | (1 << 61), errors)
    if proposal.strokes.is_floating_point():
        bad = ~proposal.strokes.isfinite().reshape(len(active), -1).all(1)
        errors = torch.where(active & proposal.emit & bad, errors | (1 << 61), errors)
    # All dependent lanes share one weight version. A failed proposal
    # publishes neither the new version nor any part of its input cursor.
    accept = active & ~errors.any()
    commit = accept.any()
    def publish(old, new):
        return tuple(_lanes(accept, b, a) for a, b in zip(old, new, strict=True))
    state = State(publish(r.state.memory, proposal.state.memory),
                  publish(r.state.addresses, proposal.state.addresses),
                  tuple(torch.where(commit, b, a)
                        for a, b in zip(r.state.weights, proposal.state.weights, strict=True)))
    emit = accept & proposal.emit
    slot = torch.arange(r.output.size(1), device=pos.device)
    write = emit[:, None] & (r.sent[:, None] % r.output.size(1) == slot)
    output = torch.where(write.view(*write.shape, *([1] * (r.output.ndim - 2))),
                         proposal.strokes[:, None], r.output)
    return Ring(r.data, r.boundary, r.read + length * accept, r.written,
                torch.where(accept, final, r.reset), output, r.sent + emit.long(),
                r.received, r.fault | errors, r.stopped, r.commits + commit.long(), state)


def replay(r, transition, count):
    """One static fullgraph submission. No lane status escapes the loop."""
    for _ in range(count):
        r = step(r, transition)
    return r


def acknowledge(r, observed):
    return r._replace(fault=torch.where((observed == r.fault).all(), 0, r.fault))


def stop(r):
    return r._replace(stopped=torch.ones_like(r.stopped))


def checkpoint(r):
    """Portable snapshot at a stopped boundary, including unread data and diagnostics."""
    if not bool(r.stopped):
        raise ValueError('stop before checkpoint')
    return tuple(x.clone() for x in r[:-1]), tuple(tuple(x.clone() for x in group) for group in r.state)


def restart(snapshot):
    fields, groups = snapshot
    r = Ring(*fields, State(*groups))
    return r._replace(stopped=torch.zeros_like(r.stopped))


def exchange(r, transition, data, end, lengths, sequence, ready):
    """One duplex tick. Drain first to free an output slot, then commit.

    Both directions advance independently. Refilling after commit lets a
    producer reuse bytes consumed this tick without a host pointer read.
    A page refused for lack of room stays the producer's responsibility.
    """
    r, strokes, delivered = receive(r, ready)
    r = step(r, transition)
    r, accepted = offer(r, data, end, lengths, sequence)
    return r, strokes, delivered, accepted
