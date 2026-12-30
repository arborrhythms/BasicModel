"""Summit intent, symbolic addresses, and the order-zero motor boundary."""
from typing import NamedTuple

import torch

from Memory import ParseFrontier as C


class Intent(NamedTuple):
    focus: torch.Tensor
    order: torch.Tensor
    query: torch.Tensor
    displacement: torch.Tensor
    where: torch.Tensor
    pressure: torch.Tensor
    gain: torch.Tensor
    syntax: torch.Tensor
    frontier: object = None


class Sequence(NamedTuple):
    intent: Intent
    codes: torch.Tensor
    valid: torch.Tensor
    orders: torch.Tensor


class Strokes(NamedTuple):
    values: torch.Tensor
    valid: torch.Tensor
    where: torch.Tensor
    gain: torch.Tensor
    pressure: torch.Tensor
    query: torch.Tensor
    displacement: torch.Tensor


def linked_operands(state, tree):
    """Nested clauses that still have a temporal home wait for another activation."""
    root = state.syntax_at()
    children = C.gather(tree[C.CHILDREN], root.clamp_min(0)).masked_fill((root < 0)[:, None], -1)
    branches = C.gather(tree[C.CHILDREN], children.clamp_min(0))
    links = state.linked(children)
    return children, torch.where(branches[..., 0] >= 0, links, -1)


def issue(reader, inputs, tree, canvas, encoded, acting, live, writing, stroke, frontier):
    """Arbitrate drives at Summit. No motor canvas write or output decoding."""
    from Articulation import Temporal
    from Proprioception import last_stroke
    from LocalLearning import local
    s = reader._walk_state
    motor = s.motor_network
    summit = s.attention_network.motor if getattr(s.attention_network, 'cortex', None) is not None else None
    query, displacement = stroke if stroke is not None else (
        summit.stroke(encoded) if summit is not None else motor._query(encoded))
    state = inputs.state
    from architecture import WHERE_WIRES
    registry = reader.model.where_registry
    ideas, orders = state.unpack_point(state.points_at())
    syntax = state.syntax_at()
    end = reader.model.symbolSpace.ltm_store.when_start
    cursor = motor._cursor(displacement, s.motor_text_grid, canvas[3], canvas[0].size(1))
    addresses = (ideas[..., end-WHERE_WIRES:end] if end is not None and end >= WHERE_WIRES
                 else cursor.new_zeros(*orders.shape, WHERE_WIRES))
    # An unlocated internal operand can be addressed by the actuator cursor.
    # Preserve provenance if a leaf has a place only in the parser.
    if tree is not None:
        location = C.gather(tree[C.WHERE], syntax.clamp_min(0))
        primary = torch.where(((syntax >= 0) & ~addresses[:, 0].any(-1))[:, None],
                              location, addresses[:, 0])
        addresses = (primary[:, None] if ideas.size(1) == 1 else
                     torch.cat((primary[:, None], addresses[:, 1:]), 1))
    addressed = registry.is_motor(addresses)
    if ideas.size(1) == 1:
        code, order = ideas[:, 0], orders[:, 0]
        destination, explicit = addresses[:, 0], addressed[:, 0]
    else:
        head = addressed.long().argmax(1)
        explicit = addressed.any(1)
        destination = C.gather(addresses, head)
        code, order = C.gather(ideas, head), C.gather(orders, head)
        syntax = torch.where(head == 0, syntax, -1)
    permitted_head = explicit | ~addresses[:, 0].any(-1)
    ready = code.ne(0).any(-1)
    where = cursor
    articulation = reader._articulation(inputs, live)
    gain = torch.ones_like(acting)
    direction = None
    session = local(motor)
    witness = session is not None and session.only is None
    if isinstance(articulation, Temporal):
        current = articulation.current_drive()
        if summit is not None:
            last = (inputs.history.occurrences.turn - 1).clamp_min(0).reshape(1)
            acquired = inputs.history.decisions['pushed'].index_select(0, last)[0]
            cursor = torch.where(((current & acquired) | (canvas[3] == 0))[:, None], cursor, last_stroke(canvas))
        where = cursor
        now = current & ready
        words = articulation.lexical
        if words is not None:
            match = words.focused(tree, code, None if tree[C.INTENSION].ndim == 4 else frontier)
            if articulation.wanted is not None:
                declined = articulation.declined()
                now = now & ~((match & declined).any(-1) & ~(match & ~declined).any(-1))
            selected = C.gather(words.values, match.long().argmax(1))
            lexical = match.any(1) & now
            code = torch.where(lexical[:, None], selected.to(code), code)
            order = torch.where(lexical, 0., order)
        prior = articulation.live[:, 1] & ~current
        permitted = torch.stack((now, prior), 1)
        drive = articulation.scores.masked_fill(~permitted, -torch.inf).amax(1)
        strength = drive.tanh().relu()
        if articulation.strengths is not None:
            strength = strength * torch.where(prior, articulation.strengths[:, 1], articulation.strengths[:, 0])
        gain = torch.where(articulation.live.any(1), strength, gain)
        code = torch.where(prior[:, None], articulation.values[:, 1].to(code), code)
        syntax = torch.where(prior, -1, syntax)
        order = torch.where(prior, 0., order)
        ready = ready | (prior & (drive > 0))
    else:
        if summit is not None and summit.exploring:
            # Exploration has its own motor query. Never copy the content
            # of an input-addressed head onto the effector.
            # Query magnitudes inhabit the positive percept cube. Signed
            # offsets still control the direction of the spatial stroke.
            code = torch.where(explicit[:, None], code, query.abs().to(code))
            syntax = torch.where(explicit, syntax, -1)
            order = torch.where(explicit, order, 0.)
            ready = code.ne(0).any(-1)
            where, direction = motor.spatial_stroke(registry, torch.where(explicit[:, None], destination, cursor),
                                                    displacement, motor.training and witness)
        elif articulation is not None:
            drive, choice = articulation.scores.masked_fill(~articulation.live, -torch.inf).max(1)
            lexical = drive > 0
            selected = C.gather(articulation.values, choice)
            code = torch.where(lexical[:, None], selected.to(code), code)
            gain = torch.where(lexical, drive.tanh(), gain)
            order = torch.where(lexical, 0., order)
            same = articulation.sensory.any(-1) & (canvas[3] > 0)
            cursor = torch.where(same[:, None], last_stroke(canvas), cursor)
            where = torch.where(lexical[:, None], cursor, where)
            ready = ready | lexical

    if direction is None:
        where = torch.where(explicit[:, None], destination, where)
        ready = ready & permitted_head
    ready = ready & registry.is_motor(where)
    alignment = torch.nn.functional.cosine_similarity(query.float(), code.float(), dim=1)
    select = torch.sigmoid(motor.select_bias + alignment)
    if summit is not None and not summit.exploring:
        pressure = acting * writing * ready
    else:
        pressure = acting * writing * select * ready
    if witness and summit is not None and not torch.compiler.is_compiling():
        trace = getattr(motor._local_session, 'conditioning', None)
        if trace is not None:
            trace.advance(encoded, ready & (gain > 0), pressure, select, direction, displacement)
    return Intent(code, order, query, displacement, where, pressure, gain, syntax, frontier)


def unroll(tick, inverse):
    """Route a single clause to ordered physical requests on the shared descent."""
    motor = tick.motor
    reader = tick.reader
    tree = tick.previous_stm
    codes = motor.focus[:, None]
    valid = codes.ne(0).any(-1)
    orders = motor.order[:, None]
    if tree is not None and reader.model.attention.control.composition_enabled:
        children, links = linked_operands(tick.before.state, tree)
        operands = children.clamp_min(0)
        witnesses = (C.gather(tree[C.BUFFER], operands) if motor.frontier is None
                     else motor.frontier.read(tree, operands)[0])
        node = motor.syntax.clamp_min(0)
        rule = C.gather(tree[C.RULE], node)
        row = C.gather(tree[C.ROWS], node)
        bank = reader._walk_state.codebook_w
        operator = bank[row.clamp(0, len(bank)-1)].masked_fill((row < 0)[:, None], 0.)
        composer = getattr(reader.model.shared_encoding, 'wff_composer', None)
        codes, valid = inverse.reverse(motor.focus, rule, witnesses, children,
                                       links, motor.syntax >= 0, operator,
                                       None if composer is None else composer.weight)
        # The children of a resident clause are terminal requests.
        # A nested resident node remains a link until Summit activates it.
        composed = (motor.syntax >= 0) & (children[:, 0] >= 0)
        orders = torch.where(composed[:, None], 0., orders).expand_as(valid)
    return tick._replace(motor=Sequence(motor, codes, valid & (motor.pressure > 0)[:, None], orders))


def route(tick):
    """Seat ordered requests in the same physical field as the world prediction."""
    sequence = tick.motor
    s = tick.reader._walk_state
    bank = s.motor_basis
    with torch.autocast(bank.device.type, enabled=False):
        scores = 2 * (sequence.codes.float() @ bank.float().T) - s.motor_norms
    req_order = (sequence.orders + 0.5).long()[..., None]
    same_order = req_order == s.motor_orders
    occupied = s.motor_norms > 0
    has_same = (same_order & occupied).any(-1, keepdim=True)
    order_match = torch.where(has_same, same_order, s.motor_orders <= req_order)
    # An exact whole-code witness determines its own order even when
    # the attention head supplied a higher, estimated order.
    exact = scores >= sequence.codes.float().square().sum(-1, keepdim=True) - 1.e-4
    allowed = (order_match | exact) & occupied
    rows = scores.masked_fill(~allowed, -torch.inf).argmax(-1)
    valid = sequence.valid & allowed.gather(2, rows[..., None]).squeeze(-1)
    strength = torch.nn.functional.cosine_similarity(sequence.codes.float(), bank[rows].float(), dim=-1)
    drive = torch.where(valid, strength.relu(), 0.)
    requests = torch.stack((drive, torch.zeros_like(drive)), -1).unsqueeze(2)
    source = torch.zeros_like(tick.source.transpose(0, 1))
    routed = source.scatter_reduce(1, rows[..., None, None].expand_as(requests), requests.to(source), 'amax')
    return routed.transpose(0, 1), rows, valid


def descend(tick, down, rows, valid):
    """Resolve motor points strictly from the returned order-zero activation field."""
    intent = tick.motor.intent
    s = tick.reader._walk_state
    n = min(s.owner.order_zero.nOutput, len(s.motor_basis))
    bottom = down[:n].squeeze(2).transpose(0, 1)
    # A terminal addresses its own seat. A higher order asks its lower
    # constituents to respond through the graph's Sigma/Pi inverse.
    seats = torch.arange(n, device=rows.device)
    support = (rows[..., None] == seats) | (rows >= n)[..., None]
    evidence = bottom[..., 0].clamp(0., 1.)
    power, response = torch.where(support, evidence[:, None], 0.).max(2)
    valid = valid & (power > 0)
    values = s.motor_basis[response].masked_fill(~valid[..., None], 0.)
    power = power * intent.gain[:, None]
    where = intent.where[:, None]
    if valid.size(1) > 1:
        canvas = tick.buffer.painted
        following = s.motor_network._cursor(intent.displacement, s.motor_text_grid,
                                             canvas[3] + valid[:, 0].long(), canvas[0].size(1))
        where = torch.stack((intent.where, following), 1)
        valid = valid & tick.reader.model.where_registry.is_motor(where)
    return Strokes(values, valid, where, power, intent.pressure, intent.query, intent.displacement)


def basis(owner, bank, forms=None):
    """Stage the tied read-only concept geometry once per brick."""
    if forms is not None:
        # Before a form has a name its native point is already order zero.
        # Give these points a temporary coordinate in the *unused* part
        # of the physical bottom field. Never shadow a keyed graph row or
        # publish a concept, and use the same basis on the return trip.
        store = owner._concept_allocator.layer(0)
        occupied = set(store._tensor_row_keys)
        free = (row for row in range(owner.order_zero.nOutput) if row not in occupied)
        unnamed = (row for row in range(len(forms)) if row not in owner._concept_allocator.brought)
        pairs = list(zip(free, unnamed))
        if pairs:
            seats, native = torch.tensor(pairs, device=bank.device).T
            bank = bank.index_copy(0, seats, forms[native].to(bank))
    norms = bank.float().square().sum(-1)
    ends = torch.tensor(owner._order_caps(), device=bank.device).cumsum(0)
    orders = (torch.arange(len(bank), device=bank.device)[:, None] >= ends).sum(1)
    return bank, norms, orders
