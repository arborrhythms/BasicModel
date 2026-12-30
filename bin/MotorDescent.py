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
    witnesses: torch.Tensor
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
    code, order = state.unpack_point(state.points_at()[:, 0])
    syntax = state.syntax_at()
    ready = code.ne(0).any(-1)
    from RawMotor import text_active, unpack
    end = text_active(unpack(canvas[0]).text_raw).sum((1, 2))
    cursor = motor._cursor(displacement, s.motor_text_grid, canvas[3], canvas[0].size(1), at=end)
    where = cursor
    if tree is not None:
        location = C.gather(tree[C.WHERE], syntax.clamp_min(0))
        where = torch.where((syntax >= 0)[:, None] & location.any(1, keepdim=True), location, cursor)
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
        elif tree is not None:
            # An unnamed sensory occurrence has a location in the parser
            # before it has a lexical binding. Use the current temporal
            # command for that leaf just as for the delayed source.
            leaf = C.gather(tree[C.CHILDREN], syntax.clamp_min(0))[:, 0] < 0
            present = now & (syntax >= 0) & leaf & location.any(-1)
            code = torch.where(present[:, None], articulation.values[:, 0].to(code), code)
            order = torch.where(present, 0., order)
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
            where, direction = motor.spatial_stroke(motor._local_session.model.where_registry,
                                                    where, displacement, motor.training and witness)
        if articulation is not None:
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
            if direction is not None:
                direction = direction.masked_fill(lexical[:, None], 0.)
    alignment = torch.nn.functional.cosine_similarity(query.float(), code.float(), dim=1)
    select = torch.sigmoid(motor.select_bias + alignment)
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


def descend(tick, raw):
    """Place the two independent Sigma outputs at the commanded cursors."""
    from RawMotor import text_active, unpack
    sequence = tick.motor
    intent = sequence.intent
    s = tick.reader._walk_state
    action = unpack(raw)
    # A sub-byte residual has no text payload. In particular a location
    # alone must never reserve a column or dilute a subsequent word.
    text_live = text_active(action.text_raw).any(-1)
    valid = sequence.valid & (text_live | action.intensity_raw.squeeze(-1).ne(0))
    where = intent.where[:, None]
    if valid.size(1) > 1:
        canvas = tick.buffer.painted
        end = text_active(unpack(canvas[0]).text_raw).sum((1, 2))
        end = end + text_active(action.text_raw[:, 0]).sum(1) * valid[:, 0]
        following = s.motor_network._cursor(intent.displacement, s.motor_text_grid,
                                             canvas[3], canvas[0].size(1), at=end)
        where = torch.stack((intent.where, following), 1)
    text_where = where + action.text_where
    intensity_where = where + action.intensity_where
    values = torch.cat((action.text_raw, text_where, action.intensity_raw, intensity_where), -1)
    position = torch.where(text_live[..., None], text_where, intensity_where)
    return Strokes(sequence.codes, values, valid, position, intent.gain[:, None].expand_as(valid),
                   intent.pressure, intent.query, intent.displacement)
