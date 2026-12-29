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


def lane_read(table, indices):
    """Flat indices preserve lane ownership and lower as a single MLX take."""
    lanes = torch.arange(table.size(0), device=table.device)
    flat = lanes[:, None] * table.size(1) + indices
    return table.flatten().index_select(0, flat.flatten()).reshape_as(indices)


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
        page = torch.where(valid & ok[:, None], values.to(buf), lane_read(buf, index))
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
    flags = lane_read(r.boundary, ix)
    ends = (flags != 0) & (seq < r.written[:, None])
    length = ends.long().argmax(1) + 1
    room = r.sent - r.received < r.output.size(1)
    active = ends.any(1) & room & ~r.stopped & ~r.fault.any()
    valid = active[:, None] & (pos < length[:, None])
    final = ((flags == 2) & valid).any(1)
    window = Window(torch.where(valid, lane_read(r.data, ix), 0),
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


def run(step, initial, budget):
    """Sequential fallback. The step owns its compiled regions and journals."""
    import os
    if os.getenv('BASICMODEL_REQUIRE_NATIVE_ROUND') == '1':
        raise RuntimeError('sequential round fallback reached during native parity gate')
    state = initial
    interval = int(os.getenv('BASICMODEL_MPS_SUBMIT_EVERY', '0')) if state[0].device.type == 'mps' else 0
    for tick in range(budget):
        if interval and tick and tick % interval == 0:
            torch.mps.event.Event().record()
        state = step(state)
    return state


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


class PackedReplay:
    """Carry unread bytes across successive packed training manifests.

    The dataset may offer the last few sentences again after ragged drain.
    Validate the overlap and append just the new suffix. The packet already
    publishes one count per stream. Use that callback as the only authority
    to advance the ring and the host dataset together.
    """

    def __init__(self):
        self.committed = None
        self.pending = None

    def stage(self, page, brick):
        if self.pending is not None:
            raise RuntimeError('packed input still pending')
        data = page[:, 0]
        batch, capacity = data.shape
        r = self.committed
        if r is None:
            r = open_ring(State((), (), ()), data, data.new_zeros(batch, 2, dtype=torch.long))
        # A separator belongs to the preceding sentence on consumption.
        # No trailing separator is present at the end of a delivery.
        offsets, endings = [], []
        for texts, flags in zip(brick.lane_texts, brick.lane_hard_eos, strict=True):
            ends = [0]
            for i, text in enumerate(texts):
                sep = len(brick.separator) if i+1 < len(texts) else 0
                ends.append(ends[-1] + len(str(text)) + sep)
            if ends[-1] > capacity:
                raise ValueError('packed delivery exceeds input ring')
            offsets.append(ends + [ends[-1]] * (brick.target-len(texts)))
            endings.append([1+int(flag) for flag in flags] + [0]*(brick.target-len(flags)))
        meta = torch.tensor([row+flags for row, flags in zip(offsets, endings, strict=True)],
                            dtype=torch.long, device=data.device)
        ends = meta[:, :brick.target+1]
        codes = meta[:, brick.target+1:]
        size = ends[:, -1]
        pos = torch.arange(capacity, device=data.device)
        retained = r.written - r.read
        # Distinct sentinel for padding. Padded slots must never overwrite
        # the final real boundary of a short lane.
        # Tag the last byte of the sentence itself. An unread trailing
        # sentence may acquire a separator in the next delivery.
        separators = (ends[:, 1:] < size[:, None]).long() * len(brick.separator)
        last_byte = ends[:, 1:] - separators - 1
        tags = data.new_zeros(batch, capacity+1).scatter(
            1, torch.where(codes > 0, last_byte, capacity), codes.to(data))[:, :-1]
        at = (pos + retained[:, None]).clamp_max(capacity-1)
        staged, accepted = offer(r, lane_read(data, at), lane_read(tags, at), size-retained, r.written)
        ix = (r.read[:, None] + pos) % capacity
        live = pos < size[:, None]
        view = torch.where(live, lane_read(staged.data, ix), 0)
        retained_tags = lane_read(staged.boundary, ix)
        consistent = (accepted & (view == data).all(1)
                      & (~live | (retained_tags == tags)).all(1))
        self.pending = staged, ends, codes, consistent
        result = view[:, None]
        result._sentence_source = getattr(page, '_sentence_source', None)
        return result

    def propose(self, counts, packet, publish):
        r, ends, codes, valid = self.pending
        n = counts.long()
        limit = (codes != 0).sum(1)
        legal = valid & (n >= 0) & (n <= limit)
        packet.require(legal, 'packed input overlap or completion mismatch', streams=True)
        packet.require((n > 0).any(), 'packed brick made no progress')
        index = n.clamp(0, codes.size(1))[:, None]
        consumed = lane_read(ends, index).flatten()
        last = lane_read(codes, (index-1).clamp_min(0)).flatten()
        # Completion receipts form the return side of the duplex exchange.
        # The ordinary motor canvas remains owned by SentenceAttends.
        slot = (r.sent % r.output.size(1))[:, None]
        output = r.output.scatter(1, slot, n[:, None])
        next_ring = r._replace(read=r.read + consumed, reset=torch.where(n > 0, last == 2, r.reset),
                               output=output, sent=r.sent + (n > 0).long(), commits=r.commits + 1)
        drained, receipt, _ = receive(next_ring, n > 0)
        def accepted(values):
            publish(values)
            self.committed = drained
            self.pending = None
        packet.report_counts(receipt, accepted)

    def abort(self):
        self.pending = None


def offer_sentences(r, page, lengths, boundary, sequence):
    """Each slot is one whole sentence. Never truncate or overwrite a lane."""
    batch, depth, width = page.shape
    capacity = r.data.size(1)
    if depth > capacity or width != r.data.size(2):
        raise ValueError('sentence delivery exceeds ring capacity')
    live = lengths > 0
    n = live.long().sum(1)
    pos = torch.arange(depth, device=page.device)
    ok = ((sequence == r.written) & (r.written - r.read + n <= capacity)
          & (live == (pos < n[:, None])).all(1)
          & ((lengths >= 0) & (lengths <= width)).all(1)
          & (torch.where(live, (boundary == 1) | (boundary == 2), boundary == 0)).all(1)
          & ~r.stopped & ~r.fault.any())
    ix = (sequence[:, None] + pos) % capacity
    def put(old, values):
        cols = ix if old.ndim == 2 else ix[..., None].expand_as(values)
        updated = old.scatter(1, cols, values)
        # Unused tail slots can overlap unread data after wraparound.
        offset = (torch.arange(capacity, device=page.device) - sequence[:, None]) % capacity
        write = ok[:, None] & (offset < n[:, None])
        return torch.where(write if old.ndim == 2 else write[..., None], updated, old)
    return r._replace(data=put(r.data, page), boundary=put(r.boundary, boundary),
                      written=r.written + n * ok), ok


class Arrivals(NamedTuple):
    rows: torch.Tensor
    capacity: int
    retained: list
    metadata: list


def resize_history(state, ticks):
    """Resize only the clock axes of a packed scan, never its tick count.

    The operator and stream histories also hold the terminal boundary.
    Prefixes are restored before credit, replay publication or CSV export.
    """
    from torch.utils._pytree import tree_map

    def resize(x, size, dim=0):
        if x.size(dim) >= size:
            return x.narrow(dim, 0, size).contiguous()
        shape = list(x.shape)
        shape[dim] = size - x.size(dim)
        return torch.cat((x, x.new_zeros(shape)), dim)

    def boundary(x):
        return resize(x, ticks + 1)

    (rounds, pump), inputs, reading, grammar, receipts, *rest, stream = state
    rounds = rounds._replace(history=tree_map(boundary, rounds.history),
                             stages=tree_map(boundary, rounds.stages) if rounds.stages is not None else None)
    history = inputs.history
    occ = history.occurrences
    occ = occ._replace(actions=resize(occ.actions, ticks, 1),
                       alternatives=resize(occ.alternatives, ticks, 1),
                       probabilities=resize(occ.probabilities, ticks, 1))
    history = history._replace(occurrences=occ, decisions=tree_map(lambda x: resize(x, ticks), history.decisions))
    stream = (*stream[:4], boundary(stream[4]), boundary(stream[5]), stream[6])
    return ((rounds, pump), inputs._replace(history=history), reading, grammar,
            tree_map(lambda x: resize(x, ticks), receipts), *rest, stream)


def start(present: torch.Tensor, count: torch.Tensor, budget: int,
          current: torch.Tensor, percepts: int, feedback_width: int):
    """Allocate only. Even the very first opening belongs to round()."""
    live = present & (count > 0)
    pos = torch.zeros_like(count)
    history = torch.zeros((budget + 1, count.size(0)), dtype=torch.bool, device=count.device)
    history[0].copy_(live)
    segments = torch.zeros_like(history, dtype=torch.long)
    streams = (pos, pos.clone(), ~live, torch.zeros((), dtype=torch.bool, device=count.device),
               history, segments, pos.clone())
    b = count.size(0)
    pump = (current.new_zeros((percepts, b, 2)), torch.zeros_like(current.transpose(0, 1)),
            current.new_zeros((b, feedback_width)), torch.full_like(count, -1),
            torch.zeros_like(current), count.new_zeros((b, 2)), current.new_zeros((percepts, b, 2)))
    return streams, pump


def end(stopped: torch.Tensor, completed: torch.Tensor, count: torch.Tensor,
        history: torch.Tensor, segments: torch.Tensor, cutoff: torch.Tensor,
        read: torch.Tensor, boundary: torch.Tensor, reset: torch.Tensor,
        sent: torch.Tensor, received: torch.Tensor):
    # An unfinished FIFO may be returned only after the last open sentence
    # finishes in the drain. An absent lane consumes nothing.
    used = history[:-1].long().sum(0)
    valid = stopped & (completed >= count.clamp_max(1)) & (completed <= count)
    valid = valid & ((completed == count) | (used >= cutoff))
    # Every segment has one opening and one close, including one-tick
    # episodes. The first column is the first real command.
    openings = history[0].long() + ((segments[1:-1] != segments[:-2]) & history[1:-1]).long().sum(0)
    valid = valid & (openings == completed) & (sent == received)
    following = read + completed
    last = lane_read(boundary, ((following-1) % boundary.size(1))[:, None])[:, 0]
    next_reset = torch.where(completed > 0, last == 2, reset)
    sequence = sent + (completed > 0).long()
    return valid, used, following, next_reset, sequence


class SentenceReplay:
    """A transactional ring of independent encoded sentences per lane."""
    def __init__(self):
        self.committed = self.pending = None

    def stage(self, page, brick):
        if self.pending is not None:
            raise RuntimeError('sentence delivery pending')
        self.dynamic = isinstance(page, Arrivals) and bool(brick.batch_rounds or brick.rounds_per_commit)
        self.drain_on_first = isinstance(page, Arrivals) and any(brick.stops_brick)
        if isinstance(page, Arrivals):
            return self._refill(page, brick)
        self.admitted = None
        b, q, width = page.shape
        lengths = [[max(1, len(x)) for x in row] + [0]*(q-len(row)) for row in brick.lane_texts]
        flags = [[1+int(x) for x in row] + [0]*(q-len(row)) for row in brick.lane_hard_eos]
        meta = torch.tensor([x+y for x,y in zip(lengths, flags, strict=True)],
                            device=page.device, dtype=torch.long)
        r = self.committed
        if r is None:
            r = open_ring(State((), (), ()), page[:, :, 0], page.new_zeros(b, 1, dtype=torch.long))
            r = r._replace(data=torch.zeros_like(page))
        r, ok = offer_sentences(r, page, meta[:, :q], meta[:, q:].to(r.boundary), r.written)
        self.pending = r, ok
        # Keep one independent address range per slot. The extra NUL
        # separates even two full slots at the property and form cuts.
        pitch = max(map(max, lengths)) + 1
        slots = (r.read[:, None] + torch.arange(q, device=page.device)) % q
        source = r.data[torch.arange(b, device=page.device)[:, None], slots, :pitch]
        source = torch.where(meta[:, :q, None] > 0, source, 0)
        return torch.nn.functional.pad(source, (0, max(0, pitch-width)))

    def _refill(self, page, brick):
        b, q = len(page.retained), page.capacity
        rows = page.rows
        width = rows.size(1)
        r = self.committed
        if r is None:
            r = open_ring(State((), (), ()), rows.new_zeros(b, q), rows.new_zeros(b, 1, dtype=torch.long))
            r = r._replace(data=rows.new_zeros(b, q, width))
        if r.data.shape != (b, q, width):
            raise ValueError('sentence queue shape changed during replay')
        # Scatter a flat worker delivery directly into vacant physical
        # slots. Padding destinations never write a queued sentence.
        meta = torch.tensor([[remaining, count, *[v for pair in lane for v in pair],
                              *([0, 0] * (q-len(lane)))] for remaining, count, lane in
                             zip(page.retained, brick.counts, page.metadata, strict=True)],
                            device=rows.device, dtype=torch.long)
        kept, admitted = meta[:, 0], meta[:, 1]
        lengths, flags = meta[:, 2:].view(b, q, 2).unbind(-1)
        live = lengths > 0
        at = live.flatten().long().cumsum(0).reshape(b, q)
        padded = torch.cat((rows.new_zeros(1, width), rows), 0)
        fresh = padded.index_select(0, (at * live).flatten()).view(b, q, width)
        ok = (r.written - r.read == kept) & (live.sum() == rows.size(0))
        r, offered = offer_sentences(r, fresh, lengths, flags.to(r.boundary), r.written)
        ok = ok & offered & (admitted >= 0) & (admitted <= r.written-r.read)
        self.admitted = admitted
        self.pending = r, ok
        depth = max(brick.counts)
        positions = torch.arange(depth, device=rows.device)
        slots = (r.read[:, None] + positions) % q
        pitch = 1 + max(len(text) for lane in brick.lane_texts for text in lane)
        source = r.data[torch.arange(b, device=rows.device)[:, None], slots, :pitch]
        source = torch.where((positions < admitted[:, None])[..., None], source, 0)
        return torch.nn.functional.pad(source, (0, max(0, pitch-width)))

    def bind(self, plan):
        """Use the live queue as the authority for lane availability and EOS."""
        r, ok = self.pending
        slots = (r.read[:, None] + torch.arange(plan.max_packed, device=r.data.device)) % r.data.size(1)
        occupied = r.written - r.read if self.admitted is None else self.admitted
        pages = plan.to(r.data.device)
        self.pending = r, ok & (occupied == pages.count)
        return pages._replace(count=occupied, document_end=lane_read(r.boundary, slots) == 2)

    def end(self, stopped, completed, active, segments, cutoff, packet, publish, kernel=None):
        r, ok = self.pending
        valid, used, read, reset, sequence = (kernel or end)(
            stopped, completed, self.admitted, active, segments,
            cutoff if torch.is_tensor(cutoff) else completed.new_full((), cutoff),
            r.read, r.boundary, r.reset, r.sent, r.received)
        packet.require(ok & valid, 'incomplete compiled drain', streams=True)
        packet.require((completed > 0).any(), 'empty sentence ring')
        next_ring = r._replace(read=read, reset=reset, output=completed[:, None],
                               # Keep independent counters, as at ring creation. Sharing
                               # a tensor specializes Dynamo to an alias on brick two.
                               sent=sequence, received=sequence.clone(), commits=r.commits+1)
        def commit(counts):
            publish(counts)
            self.committed = next_ring
            self.pending = None
        packet.report_counts(completed, commit)
        return used

    def propose(self, counts, packet, publish):
        r, ok = self.pending
        n = counts.long()
        expected = r.written-r.read if self.admitted is None else self.admitted
        if self.dynamic:
            ok = ok & (n >= expected.clamp_max(1)) & (n <= expected)
        elif self.drain_on_first:
            # Each live lane finishes at least its current sentence. Only
            # a nonempty lane exhausting its offer may initiate the drain.
            drained = ((n == expected) & (expected > 0)).any()
            ok = ok & drained & (n >= expected.clamp_max(1)) & (n <= expected)
        else:
            ok = ok & (n == expected)
        packet.require(ok, 'incomplete sentence ring drain', streams=True)
        packet.require((n > 0).any(), 'empty sentence ring')
        last = lane_read(r.boundary, ((r.read+n-1) % r.data.size(1))[:, None])[:, 0]
        next_ring = r._replace(read=r.read+n, reset=torch.where(n > 0, last == 2, r.reset),
                               output=n[:, None], sent=r.sent+(n > 0).long(), commits=r.commits+1)
        drained, receipt, _ = receive(next_ring, n > 0)
        if getattr(packet, 'capture', None) is not None:
            packet.capture.previous_ring = r.read, r.written, r.reset, r.commits
            packet.capture.next_ring = drained.read, drained.written, drained.reset, drained.commits
        def commit(values):
            publish(values)
            self.committed = drained
            self.pending = None
        packet.report_counts(receipt, commit)

    def abort(self):
        self.pending = None
