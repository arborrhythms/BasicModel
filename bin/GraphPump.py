"""One Attention decision between a sensory ascent and a shared descent."""
from dataclasses import replace
from typing import NamedTuple

import torch


class Pump(NamedTuple):
    # Physical rows, streams, evidence lanes. These describe the *next* encounter.
    expected: torch.Tensor
    focus: torch.Tensor
    feedback: torch.Tensor
    completed: tuple | None = None
    node: torch.Tensor | None = None
    seed: torch.Tensor | None = None
    region: torch.Tensor | None = None
    compilation: object = None
    # What the last pump found of each physical row, both lanes.
    sensed: torch.Tensor | None = None
    request: torch.Tensor | None = None

    def mental_error(self, experience, live):
        """Experience already includes the returned gate. Zero requests owe nothing."""
        gap = (self.request - experience.detach()).relu()
        return (gap * live[None, :, None]).amax((1, 2)).clamp_max(1.)

    def reset(self, mask, opening):
        return Pump(self.expected if opening is None else torch.where(mask[None, :, None], opening.expected, self.expected),
                    self.focus if opening is None else torch.where(mask[None, :, None], opening.focus, self.focus),
                    torch.where(mask[:, None], 0., self.feedback),
                    self.completed,
                    None if self.node is None else torch.where(mask, -1, self.node),
                    None if self.seed is None else torch.where(mask[:, None, None], 0., self.seed),
                    None if self.region is None else torch.where(mask[:, None], 0, self.region),
                    None if self.compilation is None else self.compilation.reset(mask),
                    None if self.sensed is None else torch.where(mask[None, :, None], 0., self.sensed),
                    None if self.request is None else torch.where(mask[:, None, None], 0., self.request))


def opening_signals(model, walk, inputs, live):
    current = inputs.current
    # A fresh sentence has no prior. Replayed segments may supply a
    # prediction from the previous tick, restricted to their live readings.
    rows = walk.bank.row_ids
    carrier = getattr(model, '_sentence_order_zero_reverse', None)
    if getattr(getattr(walk, 'attention_network', None), 'cortex', None) is not None:
        return current.new_ones(len(rows), len(current), 2), torch.ones_like(current.transpose(0, 1))
    prior = getattr(carrier, '_pump_bottom', None)
    if prior is None:
        expected = current.new_ones(len(rows), len(current), 2)
    else:
        signed = prior.index_select(0, rows)
        if live is not None and live.size(-1) == signed.size(-1):
            signed = torch.where(live[None], signed, 0.)
        expected = torch.stack((signed.relu().amax(2), (-signed).relu().amax(2)), -1).clamp_max(1.)
    focus = current.transpose(0, 1).detach().contiguous()
    if prior is None:
        fill = 1. if getattr(model, 'opening_everything', True) else 0.
        focus = torch.full_like(focus, fill)
        if not fill:
            expected = torch.zeros_like(expected)
    return expected.to(current), focus


def opening(model, walk, inputs, live):
    from architecture import WHERE_WIRES
    current = inputs.current
    expected, focus = opening_signals(model, walk, inputs, live)
    if getattr(walk.bank, "image_plan", None) is not None:
        expected = expected * walk.bank.image_plan.valid[:, None, None]
    return Pump(expected, focus,
                current.new_zeros(len(current), WHERE_WIRES + 2),
                node=current.new_full((len(current),), -1, dtype=torch.long), seed=torch.zeros_like(current),
                region=current.new_zeros((len(current), 2), dtype=torch.long),
                sensed=torch.zeros_like(expected))


def gate(percepts, expected, beta, *, two_way=False):
    """Keep the raw bank for targets. Apply modality once before Order 0."""
    from SensoryField import encounter
    from SensoryCortex import conjunction
    request = expected[:, :, None].to(percepts.values)
    values = (conjunction(percepts.values, request, beta) if two_way else
              encounter(percepts.values, request, beta).experience)
    if hasattr(percepts, 'focused'):
        return percepts.focused(values, request)
    return replace(percepts, values=values)


class Peak(NamedTuple):
    row: torch.Tensor
    identity: torch.Tensor
    place: torch.Tensor
    evidence: torch.Tensor
    occurrence: torch.Tensor | None = None
    where: torch.Tensor | None = None
    span: torch.Tensor | None = None


#: How many concept rows one focus idea may name.
FOCUS_BUDGET = 16


def discrepancies(observed, expected, beta, live):
    """Global magnitudes at this encounter. The opening has no prior speaker."""
    from SensoryField import top_down_errors, world_weight
    errors = top_down_errors(observed, expected, b=world_weight(beta))
    values = torch.stack([
        e.abs().amax((0, 2)) if e.numel() else live.new_zeros((live.shape[0],), dtype=e.dtype)
        for e in errors
    ], -1)
    return torch.where(live[:, None], values, 0.).detach()


def truth_discrepancies(observed, expected, live):
    """Global ``[luminosity_error, reconstruction_error]`` magnitudes at this encounter."""
    from SensoryField import truth_lane_errors
    errors = truth_lane_errors(observed, expected)
    values = torch.stack([
        e.amax((0, 2)) if e.numel() else live.new_zeros((live.shape[0],), dtype=e.dtype)
        for e in (errors.luminosity_error, errors.reconstruction_error)
    ], -1)
    return torch.where(live[:, None], values, 0.).detach()


def focus_idea(emphasis, geometry, budget=FOCUS_BUDGET):
    """Attention's focus idea ``[B, rows, 2]``: of what it asks of each
    admitted concept row on each lane (``emphasis``), the ``budget``
    strongest rows of the orders above zero (of every order, where the
    geometry holds no higher one), at the strength actually issued. The rest are not
    mentioned. Its cost does not grow with the inventory past the read."""
    score = emphasis.sum(-1)
    live = geometry.live.to(score.device)[None]
    widths = tuple(geometry.order_widths)
    if len(widths) > 1 and sum(widths[1:]):
        live = live & (torch.arange(score.size(1), device=score.device) >= widths[0])[None]
    score = torch.where(live, score, 0.)
    if budget == 0:
        return torch.zeros_like(emphasis)
    if budget < score.size(1):
        # topk's tie indices differ between ATen and MLX. Use only the
        # cutoff value and give remaining seats to the earliest equal rows.
        cutoff = score.topk(budget, 1).values[:, -1:]
        above, tied = score > cutoff, score == cutoff
        left = budget - above.sum(1, keepdim=True, dtype=torch.int32)
        named = above | (tied & (cutoff > 0) & (tied.cumsum(1, dtype=torch.int32) <= left))
    else:
        named = score > 0
    return torch.where(named[..., None], emphasis, 0.)


def idea_code(focus, basis):
    """The focus idea as one opaque vector ``[B, 2 * rank * orders]``, each
    value 0 to 1 and all silent where the idea names nothing: the centroid
    of the named rows in the directions Attention reads the field by
    (``AttentionNetwork.field_read``), a half where a direction is not
    engaged. Where and when it looks is inside that content."""
    named = (focus > 0).any(-1).sum(1, keepdim=True)
    widths = [len(w) for w in basis]
    # Keep the same chart as AttentionNetwork.field_read. Explicit float()
    # alone still lets AMP cast the matrix product during page recording.
    with torch.autocast(focus.device.type, enabled=False):
        centroid = torch.cat([(x.float().transpose(1, 2) @ w.float()).flatten(1)
                              for x, w in zip(focus.split(widths, 1), basis, strict=True)], 1)
    code = (.5 + .5 * centroid / named.clamp_min(1)).clamp(0., 1.)
    return torch.where(named > 0, code, 0.).detach()


def attend(current, focus, selected, b, alpha=0., mode='rational'):
    """Where a stream's focus names anything, the field as the focus leaves
    it (:func:`SensoryField.combine_top_down`, ``b`` the world's weight):
    each named lane whole, the rest at ``b / (b + 1)``. With no attachment
    a focus lights nothing the field does not hold. A silent focus leaves
    the field."""
    from SensoryField import combine_top_down
    focus = focus.clamp(0., 1.)
    spoke = selected & (focus > 0).any(3).any(2).any(0)
    return torch.where(spoke[None, :, None, None], combine_top_down(current, focus, b, alpha, mode), current)


def output(canvas, junctions, capacity, reading=None, mask=None):
    """Only the motor cortex commits a Summit command."""
    from MotorCortex import write
    return write(canvas, junctions, reading, mask=mask)


class Ascent(NamedTuple):
    """One cached encounter. Never opens a new sentence or advances STM."""
    owner: object
    bank: object
    activity: torch.Tensor
    previous: object
    caps: object
    proprio: object
    expectation: torch.Tensor
    beta: float
    attachment: object
    percepts: object = None
    composition: object = None

    location: torch.Tensor | None = None
    wires: torch.Tensor | None = None
    held: tuple = ()
    region: torch.Tensor | None = None
    sensed: torch.Tensor | None = None
    prediction: torch.Tensor | None = None
    motor: object = None
    pending_basic: torch.Tensor | None = None


def cognize(model, tick):
    """PS -> CS -> SS. Leave the apex open for Attention's edit and read."""
    perception = model.perceptualSpace(tick)
    if tick.pending_basic is not None:
        from CompactSTM import ascend_basic
        perception = perception._replace(percepts=ascend_basic(
            tick.owner, tick.bank, tick.pending_basic, perception.percepts))
    if tick.motor is not None:
        from MotorCortex import perceive
        perception = perception._replace(motor=perceive(*tick.motor))
    concepts = tick.owner(perception)
    return model.symbolSpace(concepts)


class HeldOrder(NamedTuple):
    """A single logical reading of an occupied Sigma window, local to one pump."""
    lanes: torch.Tensor
    sums: torch.Tensor
    operands: torch.Tensor | None
    current: torch.Tensor
    gain: torch.Tensor | None = None


class Descent(NamedTuple):
    reader: object
    inputs: object
    before: object
    previous_stm: object
    buffer: object
    active: torch.Tensor
    tree: torch.Tensor
    enabled: object
    observed: object
    source: object = None
    seed: object = None
    down: object = None
    learning: object = None
    held: tuple = ()
    highlighted: object = None
    sensed: torch.Tensor | None = None
    # The focus idea of this pump as proprioception keeps it.
    idea: torch.Tensor | None = None
    located: tuple | None = None
    query: object = None
    temporal: torch.Tensor | None = None
    motor: object = None
    operands: object = None


def highlight(tick, emphasis, geometry, issuing, *, heads=None, mtm_tree=None):
    """Before the one descent, let the focus idea meet the field as it
    stands, and keep the idea for proprioception."""
    field = tick.inputs.current.transpose(0, 1)
    if not torch.compiler.is_compiling():
        torch._dynamo.mark_dynamic(field, 0)
    reader = tick.reader
    net = getattr(reader._walk_state, 'attention_network', None)
    from SensoryField import world_weight
    world = world_weight(float(getattr(getattr(reader, 'model', None), 'expectation_beta', .1)))
    focus = focus_idea(emphasis, geometry) if heads is None else emphasis
    kernel = None if torch.compiler.is_compiling() else getattr(net, '_compiled_highlight', None)
    if heads is not None and tick.motor is not None:
        # Head readings descend separately. Keep the prediction independent
        # until the receiving perceptual boundary has resolved their places.
        result = field.unsqueeze(2), torch.zeros_like(issuing)
    elif heads is not None:
        # A request may name a location even if no object has been read
        # there yet. It enters the inverse only, never the observed field.
        result = summon(field, focus, geometry, issuing, tree=mtm_tree)
    else:
        result = (kernel or focus_field)(field, focus, geometry, issuing, world)
    if heads is not None:
        return tick._replace(highlighted=result, idea=torch.where(issuing[:, None], heads, 0.))
    basis = getattr(reader, '_downward_basis', None)
    idea = None if basis is None else idea_code(torch.where(issuing[:, None, None], focus, 0.), basis)
    return tick._replace(highlighted=result, idea=idea)


def summon(field, focus, geometry, issuing, *, tree=None):
    # Preserve each order-weighted head until the descent boundary. A
    # positive command cannot cancel another head's negative evidence.
    if focus.ndim == 4:
        focus = focus.amax(1)
    request = (geometry.expand_rows(focus.transpose(0, 1).to(field), len(field))
               if tree is None else tree.descend(focus.to(field), geometry, len(field)))
    named = issuing & (request > 0).any((0, 2))
    source = torch.where(named[None, :, None], request, field)
    return source.unsqueeze(2), named


def focus_field(field, focus, geometry, issuing, world):
    current = geometry.take(field).unsqueeze(2)
    met = attend(current, focus.to(field).transpose(0, 1).unsqueeze(2), issuing, world)
    delta = torch.where(geometry.live[:, None, None], (met-current).squeeze(2), 0.)
    source = field.index_add(0, geometry.rows, delta).unsqueeze(2)
    return source, delta.ne(0).any((0, 2))


def apply(tick: Descent, request, compilation, pool=None, scorer=None, *, write_if=None):
    """Compile between ascent and descent. No grammar handle crosses this boundary."""
    import WffCompiler
    from IntensionProcess import apply as activate
    reader = tick.reader
    model = reader.model
    codes = reader._walk_state.codebook_w
    composer = getattr(getattr(model, 'shared_encoding', None), 'wff_composer', None)
    identity = reader._walk_state.owner.mtm.superposition if scorer is not None else None
    effects = WffCompiler.evaluate(request, compilation, codes, model.wff_assignments, pool, scorer,
                                   composer, write_if, identity)
    if effects.witness is not None:
        from LocalLearning import local
        step = local(composer)
        if step is not None:
            step.composition(composer, *effects.witness)
    before = tick.inputs.current
    publish = effects.publish
    from HostReads import free
    if compilation is not None and compilation.query is not None:
        # A close publishes the exact idea. Only an explicit project may
        # turn it into a field of neighboring graph rows.
        return tick._replace(active=tick.active | publish), effects
    if free(publish) and not publish.any():
        return tick, effects
    basis = getattr(reader._walk_state, 'wff_basis', codes)
    increment = WffCompiler.projection(model, before, basis, effects.idea, publish)
    field = activate(model._concept_owner(), before.transpose(0, 1).unsqueeze(2),
                     increment.transpose(0, 1).unsqueeze(2), combine='max')
    current = torch.where(publish[:, None, None], field.squeeze(2).transpose(0, 1), before)
    inputs = tick.inputs.with_cognitive(tick.inputs.cognitive_state().with_symbols(current))
    return tick._replace(inputs=inputs, active=tick.active | publish), effects


def imagine(model, tick):
    """SS -> CS -> PS uses the post-apply field and the original ascent receipts."""
    world = getattr(model, 'world_model_inversion', True)
    if world or tick.motor is not None or tick.operands is not None:
        intent = model.symbolSpace.reverse(tick)
        concepts = model._concept_owner().reverse(intent)
    if world:
        result = model.perceptualSpace.reverse(concepts)
    else:
        expected = tick.inputs.current.new_ones(len(tick.reader._walk_state.bank.row_ids),
                                                len(tick.active), 2)
        result = advance(tick, tick.inputs, tick.buffer, expected,
                         torch.ones_like(tick.inputs.current.transpose(0, 1)), None)
    if tick.operands is not None:
        from CompactSTM import finish_pair
        inputs = result[0]
        pending = finish_pair(tick.reader, concepts.operands, tick.operands[1])
        pending = torch.where(tick.active[:, None], pending, inputs.state.pending_basic)
        inputs = inputs._replace(state=inputs.state._replace(pending_basic=pending))
        result = (inputs, *result[1:])
    if tick.motor is None:
        return result
    return (*result, concepts.motor)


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


def linked_operands(state, tree):
    """Nested clauses that still have a temporal home wait for another activation."""
    from Memory import ParseFrontier as C
    root = state.syntax_at()
    children = C.gather(tree[C.CHILDREN], root.clamp_min(0)).masked_fill((root < 0)[:, None], -1)
    branches = C.gather(tree[C.CHILDREN], children.clamp_min(0))
    links = state.linked(children)
    links = torch.where(branches[..., 0] >= 0, links, -1)
    if state.forest is not None:
        frozen = state.forest.arguments(root)[2]
        links = torch.where((root < -1)[:, None], frozen, links)
    return children, links


def unroll(tick, inverse):
    """Route a single clause to ordered physical requests on the shared descent."""
    from Memory import ParseFrontier as C
    motor = tick.motor
    reader = tick.reader
    tree = tick.previous_stm
    codes = motor.focus[:, :1]
    valid = codes.ne(0).any(-1)
    orders = motor.order[:, :1]
    if tree is not None and reader.model.attention.control.composition_enabled:
        children, links = linked_operands(tick.inputs.state, tree)
        operands = children.clamp_min(0)
        witnesses = (C.gather(tree[C.BUFFER], operands) if motor.frontier is None
                     else motor.frontier.read(tree, operands)[0])
        node = motor.syntax.clamp_min(0)
        rule = C.gather(tree[C.RULE], node)
        row = C.gather(tree[C.ROWS], node)
        bank = reader._walk_state.codebook_w
        operator = bank[row.clamp(0, len(bank)-1)].masked_fill((row < 0)[:, None], 0.)
        composer = getattr(reader.model.shared_encoding, 'wff_composer', None)
        codes, valid = inverse.reverse(motor.focus[:, 0], rule, witnesses, children,
                                       links, motor.syntax >= 0, operator,
                                       None if composer is None else composer.weight)
        # The children of a resident clause are terminal requests.
        # A nested resident node remains a link until Summit activates it.
        composed = (motor.syntax >= 0) & (children[:, 0] >= 0)
        orders = torch.where(composed[:, None], 0., orders).expand_as(valid)
        if tick.inputs.state.forest is not None:
            points, terminals, _ = tick.inputs.state.forest.arguments(motor.syntax)
            frozen = (motor.syntax < -1)[:, None]
            codes = torch.where(frozen[..., None], points[..., :-1], codes)
            orders = torch.where(frozen, points[..., -1], orders)
            valid = torch.where(frozen, terminals, valid)
    if motor.focus.size(1) > 1:
        codes = torch.cat((codes, motor.focus[:, 1:]), 1)
        orders = torch.cat((orders, motor.order[:, 1:]), 1)
        valid = torch.cat((valid, motor.focus[:, 1:].ne(0).any(-1)), 1)
    return tick._replace(motor=Sequence(motor, codes, valid, orders))


def issue(reader, inputs, tree, canvas, encoded, acting, live, writing, selected, frontier):
    """Carry complete requests. Only the receiving cortex can classify a place."""
    from Memory import ParseFrontier as C
    s = reader._walk_state
    motor = s.motor_network
    state = inputs.state
    syntax = state.syntax_at()
    if getattr(s.attention_network, 'cortex', None) is not None:
        ideas, orders = state.unpack_point(state.points_at()) if selected is None else selected
        pressure = acting.float() * writing * (canvas[3] < canvas[0].size(1))
        return Intent(ideas, orders, None, None, None, pressure, torch.ones_like(pressure), syntax, frontier)

    # The legacy actuator supplies a cursor only for unlocated terminals.
    from Articulation import Temporal
    query, displacement = motor._query(encoded)
    code, order = state.unpack_point(state.points_at()[:, 0])
    # Advance over the actual stamped canvas, including spatial slots.
    # Document stride and the text-only grid end are not canvas addresses.
    cursor = motor._cursor(displacement, canvas[2][0], canvas[3], canvas[0].size(1),
                           at=canvas[3])
    where = cursor
    ready = code.ne(0).any(-1)
    articulation = reader._articulation(inputs, live)
    gain = torch.ones_like(acting)
    if isinstance(articulation, Temporal):
        current = articulation.current_drive()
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
    elif articulation is not None:
        drive, choice = articulation.scores.masked_fill(~articulation.live, -torch.inf).max(1)
        lexical = drive > 0
        selected = C.gather(articulation.values, choice)
        code = torch.where(lexical[:, None], selected.to(code), code)
        gain = torch.where(lexical, drive.tanh(), gain)
        order = torch.where(lexical, 0., order)
        same = articulation.sensory.any(-1) & (canvas[3] > 0)
        cursor = torch.where(same[:, None], C.gather(canvas[2], (canvas[3]-1).clamp_min(0)), cursor)
        where = torch.where(lexical[:, None], cursor, where)
        ready = ready | lexical
    alignment = torch.nn.functional.cosine_similarity(query.float(), code.float(), dim=1)
    select = torch.sigmoid(motor.select_bias + alignment)
    pressure = acting * writing * select * ready
    return Intent(code[:, None], order[:, None], query, displacement, where, pressure, gain, syntax, frontier)


def motor_intent(reader, inputs, tree, buffer, encoded, acting, live, active, *, selected=None, frontier=None):
    if buffer.painted is None or not reader._walk_state.has_act:
        return None
    return issue(reader, inputs, tree, buffer.painted, encoded, acting, live, active, selected, frontier)


def act(reader, buffer, encoded, strokes, reading=None):
    """Execute only the order-zero response, after the model has returned from reverse."""
    from architecture import WHERE_WIRES
    from LocalLearning import local
    s = reader._walk_state
    if strokes is None:
        return buffer, s.live.new_zeros(len(s.live), WHERE_WIRES + 2, dtype=torch.float32), None
    motor = s.motor_network
    session = local(motor)
    witness = session is not None and session.only is None
    if witness and not torch.compiler.is_compiling():
        trace = getattr(session, 'conditioning', None)
        if trace is not None and strokes.head is not None:
            trace.observe(s.attention_network.downward, encoded, strokes.point, strokes.head,
                          strokes.pressure, strokes.valid.any(1))
    summit = getattr(s.attention_network, 'cortex', None)
    canvas = buffer.painted
    capacity = canvas[0].size(1)
    query, displacement = strokes.query, strokes.displacement
    slot_spatial = getattr(s, 'motor_slot_spatial', None)

    def paint(canvas, index):
        stroke = motor.junctions(strokes, index)
        # A full canvas can still reinforce an existing location.
        if index:
            coincident = (canvas[2] == stroke.where[:, None]).all(-1).any(-1)
            stroke = stroke._replace(pressure=stroke.pressure * ((canvas[3] < capacity) | coincident))
        mask = None
        if summit is not None and slot_spatial is not None and strokes.spatial is not None:
            from MotorCortex import modality_mask
            mask = modality_mask(slot_spatial, strokes.spatial[:, index])
        canvas, feedback = output(canvas, stroke, capacity, reading, mask=mask)
        trace = None
        if witness and summit is None:
            from LocalLearning import stroke_residual
            session.record_stroke(motor, encoded, stroke.value, feedback, query, displacement)
            trace = stroke_residual(motor, stroke.value, feedback, query, displacement).square().mean(1)
        return canvas, feedback, trace

    canvas, feedback, trace = paint(canvas, 0)
    if strokes.valid.size(1) > 1:
        canvas, last, additional = paint(canvas, 1)
        # Keep the last accepted junction for local credit. The local
        # statistic includes both strokes under the same Summit decision.
        feedback = torch.where(last[:, -2:-1] > 0, last, feedback)
        if trace is not None:
            trace = trace + additional
    return buffer._replace(painted=canvas), feedback, trace


def concentrate(tick, before, syntax, node, pushing, leaf, refreshing, tau, recalled, retrieved, active,
                *, completed_sentence=None, frontier=None):
    """Commit one simultaneous Summit write, independent of the parser's storage.

    The leading head takes the internal command when one is issued. All
    remaining heads keep their outward requests. A cache hit replaces the
    whole pair, including the occurrence field, before the single descent.
    """
    from Memory import ParseFrontier as C
    from OrderContract import rule_id
    reader, inputs = tick.reader, tick.inputs
    s = reader._walk_state
    net = s.attention_network
    state = inputs.state
    points = before.points_at()
    if net.cortex is not None and tick.idea is not None:
        heads = tick.idea.reshape_as(points)
        external, level = before.unpack_point(heads)
        external = before.point(external * 2. - 1., level * max(1, net.downward.orders - 1))
        points = torch.where(tick.active[:, None, None], external, points)
    # Consume the winning witness directly. No second lookup via a syntax slot.
    order = (leaf.peak.row[:, None] >= syntax[C.BLOCK_ENDS]).sum(-1)
    # An outward request is not the subject of a pending clause. While the
    # parser holds one, preserve its internal focus until another acquisition,
    # contraction, activation or retrieval explicitly replaces it.
    held = syntax[C.DEPTH] > 0
    primary = torch.where(held[:, None], before.points_at()[:, 0], points[:, 0])
    primary = torch.where(pushing[:, None], before.point(leaf.codes, order), primary)
    built = node >= 0
    extension = state.symbols
    if reader.model.attention.control.composition_enabled:
        at = node.clamp_min(0)
        row = C.gather(syntax[C.ROWS], at)
        codes = s.codebook_w
        op = codes[row.clamp(0, len(codes)-1)].masked_fill((row < 0)[:, None], 0.)
        rule = C.gather(syntax[C.RULE], at)
        negate = (rule == rule_id('not')) | (rule == rule_id('is_not'))
        children = C.gather(syntax[C.CHILDREN], at)
        pair = children[:, 1] >= 0
        composer = getattr(getattr(reader.model, 'shared_encoding', None), 'wff_composer', None)
        operands = None
        if before.forest is not None:
            args = children.clamp_min(0)
            values = C.gather(syntax[C.BUFFER], args) if frontier is None else frontier.read(syntax, args)[0]
            rows = C.gather(syntax[C.ROWS], args)
            orders = (rows[..., None] >= syntax[C.BLOCK_ENDS][:, None]).sum(-1)
            operands = before.point(values, orders).masked_fill((children < 0)[..., None], 0.)
        result = before.contract(op, pair, negate, None if composer is None else composer.weight,
                                 children=children, operands=operands)
        primary = torch.where(built[:, None], result, primary)
    else:
        built = torch.zeros_like(active)
    forest = before.forest
    if forest is not None:
        from CompactSTM import polarize
        if completed_sentence is not None:
            matched, _ = completed_sentence
            saved, saved_poles, _ = forest.read(forest.previous().long().argmax(1))
            matched = matched & forest.previous().any(1)
            retrieved = torch.where(matched[:, None], saved, retrieved)
        selected_point, selected_truth, _ = forest.read(tau)
        primary = torch.where(refreshing[:, None], selected_point, primary)
    primary = torch.where(recalled[:, None], retrieved, primary)
    points = torch.cat((primary[:, None], points[:, 1:]), 1)
    if net.cortex is not None and (forest is not None or s.recall_bank is not None or getattr(s, 'automatic_recall', False)
                                   or reader.model.attention.control.composition_enabled):
        projecting = primary
        if forest is not None and reader.model.attention.control.composition_enabled:
            # Invert the addressed occurrence, even when a different thought
            # most recently occupied the live graph.
            target = forest.linked(children)[:, 0]
            retained, truth, _ = forest.read(target)
            witness = torch.where((target >= 0)[:, None], retained, operands[:, 0])
            fallback = C.gather(syntax[C.TRUTH], args[:, 0])
            opposition = torch.where((target >= 0)[:, None], truth, fallback).flip(-1)
            projecting = torch.where((built & negate)[:, None], witness, primary)
        idea, level = before.unpack_point(projecting[:, None])
        projected = net.downward.project_heads(idea.float(), level.clamp(0, net.downward.orders-1),
                                                reader._downward_basis).squeeze(1)
        material = net.encoding._geometry.expand_rows(projected.transpose(0, 1),
                                                     state.effective_base).transpose(0, 1)
        if forest is not None:
            if completed_sentence is not None:
                material = torch.where(matched[:, None, None], polarize(material, saved_poles), material)
            material = torch.where(refreshing[:, None, None], polarize(material, selected_truth), material)
        extension = state.with_symbols(torch.where((built | recalled | refreshing)[:, None, None],
                                        material.to(inputs.current), inputs.current)).symbols
        if reader.model.attention.control.composition_enabled:
            inverse = before.extension_at().flip(-1) if forest is None else state.with_symbols(polarize(material, opposition)).symbols
            extension = torch.where((built & negate)[:, None, None], inverse.to(extension), extension)
    if completed_sentence is not None and forest is None:
        matched, field = completed_sentence
        # A voluntary hit on the immediately preceding sentence can recover
        # its closing state. Never reinstate old parser or temporary seats.
        extension = torch.where(matched[:, None, None], state.with_symbols(field).symbols, extension)
    if forest is None and 'activate' in tick.enabled:
        cached, kept = before.at_delay(tau)
        points = torch.where(refreshing[:, None, None], kept, points)
        extension = torch.where(refreshing[:, None, None], cached, extension)
    # Resolve all requests before shifting. The cache holds the exact input
    # to descent, while an outward request never fabricates an observation.
    internal = pushing | refreshing | recalled | built
    if 'intersection' in tick.enabled or 'union' in tick.enabled:
        names = reader.model.attention.control.TREE_OPERATORS
        internal = internal | (tick.tree == names.index('intersection')) | (tick.tree == names.index('union'))
    command = tick._replace(inputs=inputs._replace(state=state._replace(symbols=extension)),
                            temporal=internal)
    command = _request(command)
    cached = command.seed.squeeze(2).transpose(0, 1)
    material = command.inputs.state.with_symbols(cached).symbols
    address = torch.where(held, before.syntax_at(), -1)
    address = torch.where(pushing, C.at(syntax), address)
    address = torch.where(built, node, address)
    address = torch.where(recalled, -1, address)
    if 'activate' in tick.enabled:
        address = torch.where(refreshing, before.syntax_at(tau), address)
    if forest is None:
        following = state.advance(material, points, active, syntax=address)._replace(symbols=extension)
    else:
        # Acquire the first live sensory occurrence of an atomic observation,
        # independently of the simultaneous outward/motor request.
        composition = reader.model.attention.control.composition_enabled
        present = (forest.slots[..., 0] > 0) & (forest.slots[..., 1] == forest.clock[:, :1])
        acquire = active & ~present.any(1) & (leaf.peak.row >= 0) & leaf.codes.ne(0).any(1)
        if composition:
            acquire = active & (pushing | built)
        source = C.at(syntax)
        source = torch.where(built, node, source)
        evidence = C.gather(syntax[C.TRUTH], source.clamp_min(0)).float()
        # Atomic turns use the same sensory poles as ParseFrontier.deposit.
        evidence = torch.where((source >= 0)[:, None], evidence, leaf.peak.evidence.float())
        occurrence = torch.where(built[:, None], primary, before.point(leaf.codes, order))
        witnesses = None
        if composition:
            from TreeRead import compact_prefix
            witnesses = compact_prefix(syntax, source, occurrence, forest, frontier)
            acquire = acquire & (source >= 0)
        else:
            source = torch.full_like(source, -1)
        forest = forest.write(occurrence, evidence, acquire, source, witnesses=witnesses,
                              decay=reader.model.stm_control != 'no-decay')
        forest = forest.tick(active, points, address)
        following = state._replace(forest=forest, symbols=extension)
    if command.motor is not None and net.cortex is not None:
        request = command.motor
        ideas, levels = state.unpack_point(points)
        # Acquisition already descends on the just-cached extension.
        # A simultaneous outward head still addresses the preceding leaf.
        # Explicit recalls, activations and contractions replace that head.
        redirect = internal & ~pushing
        canvas = tick.buffer.painted
        available = active & (canvas[3] < canvas[0].size(1))
        request = request._replace(
            focus=torch.where(redirect[:, None, None], ideas, request.focus),
            order=torch.where(redirect[:, None], levels, request.order),
            syntax=torch.where(redirect, address, -1),
            pressure=torch.where(redirect, available.to(request.pressure), request.pressure))
        command = command._replace(motor=request, previous_stm=syntax)
    if forest is not None:
        return command._replace(inputs=inputs._replace(state=following))
    return command._replace(inputs=inputs._replace(state=following), seed=None, source=None)


def intent(tick):
    """Only the newest cached extension crosses the descent boundary."""
    if tick.temporal is None:
        return _request(tick)
    state = tick.inputs.state
    if state.forest is not None:
        return tick
    source = state.base(state.extension_at()).transpose(0, 1).unsqueeze(2)
    return tick._replace(source=torch.where(tick.active[None, :, None, None], source, 0.), seed=source)


def _request(tick):
    """Resolve highlights and explicit commands on one field before descent."""
    from Memory import ParseFrontier
    reader, inputs, before, previous_stm, _, active, tree, enabled = tick[:8]
    s = reader._walk_state
    owner = s.owner
    names = reader.model.attention.control.TREE_OPERATORS
    # Ordinary activation directs the next encounter via this descent.
    source = inputs.current.transpose(0, 1).unsqueeze(2)
    highlight = tick.highlighted
    if highlight is not None:
        source, changed = highlight
    summit = highlight is not None and getattr(getattr(s, 'attention_network', None), 'cortex', None) is not None
    if summit:
        command = torch.where(changed[None, :, None, None], source, 0.)
    if ('visualize' in enabled or 'extend' in enabled) and previous_stm is not None:
        if tick.temporal is not None:
            state = before.state
            root = state.base(state.extension_at()).transpose(0, 1).unsqueeze(2)
            live = state.unpack_point(state.points_at()[:, 0])[0].ne(0).any(-1)
        else:
            from IntensionProcess import present_stm_root
            root = present_stm_root(owner, previous_stm, before.current,
                                    quantize_unidentified=s.quantize_unidentified)
            live = ParseFrontier.root(previous_stm) >= 0
        use_root = tree == names.index('visualize')
        if 'extend' in enabled:
            if highlight is not None:
                extend = tree == names.index('extend')
                source = torch.where(extend[None, :, None, None],
                                     inputs.current.transpose(0, 1).unsqueeze(2), source)
                changed = changed & ~extend
            empty = source.abs().amax((0, 2, 3)) == 0
            use_root = use_root | (empty & (tree == names.index('extend')))
        rooted = use_root & live
        if summit:
            root = torch.maximum(root, command)
        source = torch.where(rooted[None, :, None, None], root, source)
        if highlight is not None and not summit:
            changed = changed & ~rooted
    if tick.query is not None:
        query = tick.query
        requested = query.source.transpose(0, 1).unsqueeze(2).to(source)
        if summit and 'imagine' in enabled:
            imagining = tree == names.index('imagine')
            requested = torch.where(imagining[None, :, None, None],
                                    torch.maximum(requested, command), requested)
        source = torch.where(query.active[None, :, None, None], requested, source)
    if tick.temporal is not None:
        cached = inputs.current.transpose(0, 1).unsqueeze(2)
        source = torch.where(tick.temporal[None, :, None, None], cached, source)
    if highlight is not None:
        tick = tick._replace(highlighted=(source, changed))
    return tick._replace(source=torch.where(active[None, :, None, None], source, 0.), seed=source)


def bottom_rows(bank, articulation, capacity):
    """Fixed-width union of observed and articulable addresses, with holes.

    Preserve the observation order for credit and give each output a single
    physical address even if several lexical entries name the same percept.
    """
    if articulation is None:
        return bank, None, None
    extra = articulation.percepts
    lexical = getattr(articulation, 'lexical', None)
    raw = torch.cat((bank, extra.reshape(-1)))
    if lexical is not None:
        raw = torch.cat((raw, lexical.percepts.reshape(-1)))
    valid = (raw >= 0) & (raw < capacity)
    addresses = raw.masked_fill(~valid, capacity)
    positions = torch.arange(len(raw), device=raw.device)
    first = positions.new_full((capacity + 1,), len(raw)).scatter_reduce(
        0, addresses, positions, 'amin')
    slot = first[addresses]
    unique = valid & (positions == slot)
    def project(values, start):
        destinations = slot.narrow(0, start, values.numel()).view_as(values)
        return destinations.masked_fill((values < 0) | (values >= capacity), -1)
    projected = articulation._replace(percepts=project(extra, len(bank)))
    if lexical is not None:
        projected = projected._replace(lexical=lexical._replace(
            percepts=project(lexical.percepts, len(bank) + extra.numel())))
    return addresses.masked_fill(~unique, 0), unique, projected


def altered_rows(tick):
    """Physical concept rows changed by attention, excluding substituted tree roots."""
    if tick.highlighted is None:
        return None
    source, changed = tick.highlighted
    return changed[None] & (source.squeeze(2) != tick.inputs.current.transpose(0, 1)).any(-1)


class WorldReceipts:
    """Mask both Sigma and log-Pi residuals before local accumulation."""
    def __init__(self, sink, valid, altered=None):
        self.altered = altered
        self.sink = sink
        self.valid = valid

    def append(self, receipt):
        space, order, (rows, error, ids, inputs, cols, logs, saved, pools) = receipt
        # Only the world reading owns prediction credit. The motor reading
        # already settles through the accepted junctions.
        if error.size(2) > 1:
            error, logs = error.narrow(2, 0, 1), logs.narrow(2, 0, 1)
            inputs = (tuple(x.narrow(2, 0, 1) for x in inputs) if isinstance(inputs, tuple)
                      else inputs.narrow(2, 0, 1))
            saved = ((saved[0], saved[1].narrow(2, 0, 1)) if isinstance(saved, tuple)
                     else saved.narrow(2, 0, 1))
            pools = tuple(None if field is None else
                          tuple(x.narrow(1, 0, 1) for x in field) if isinstance(field, tuple)
                          else field.narrow(1, 0, 1) for field in pools)
        keep = self.valid[None, :, None, None]
        sigma_keep = keep
        if self.altered is not None:
            start = space._concept_allocator.layer(0).order_start(order)
            changed = self.altered.index_select(0, (start + rows).clamp_min(0))
            sigma_keep = keep & ~changed[..., None, None]
        self.sink.append((space, order, (rows, torch.where(sigma_keep, error, 0.), ids, inputs,
                                         cols, torch.where(keep, logs, 0.), saved, pools)))


def _located(owner, readings, locations):
    from SentenceField import field_concepts
    import Salience
    planes = field_concepts(owner, readings)[:owner.order_zero.nOutput]
    all_rows = torch.arange(len(owner.basic_percepts.index), device=planes.device)
    receipt = getattr(locations, 'order_zero_read', None)
    if receipt is not None:
        # Priming adds association mass after the softmax. Inverting it
        # with the sensory gain attributes that mass to weak input edges.
        values, seats = receipt
        if seats.ndim == 1:
            seats = seats[:, None].expand(-1, values.size(1))
        index = torch.where((seats >= 0) & (seats < len(planes)), seats, len(planes))
        planes = values.new_zeros(len(planes) + 1, *values.shape[1:]).scatter_add(
            0, index[..., None, None].expand_as(values), values)[:-1]
    elif locations.concept_gains:
        from SigmaPiOperator import restore_concepts
        planes = restore_concepts(planes, locations.concept_gains[0])
    # Solve only the columns in this opening's inventory. Free candidate
    # columns admitted elsewhere can fit the same residual with unrelated
    # characters. Selection uses addresses alone, never observed strengths.
    inputs = locations.row_tensor
    if inputs is None:
        inputs = all_rows.new_tensor([key[1] for key in locations.keys])
    projected = Salience.rows_asked(
        owner.order_zero, inputs, planes, charted=True,
        known=Salience.past(owner, planes[..., 0], present_only=True))
    index = torch.where((inputs >= 0) & (inputs < len(all_rows)), inputs, len(all_rows))
    restored = projected.new_zeros(len(all_rows) + 1, *projected.shape[1:])
    return planes, restored.index_add(0, index, projected)[:-1], locations, all_rows


def locate(reader):
    """Before the loop of pumps: the prediction at the sentence's located
    readings. A pooled, clipped attention gate cannot reconstruct an
    occurrence, so each located reading is decoded in the order-zero chart
    in which the way up observed it. It depends on nothing a pump changes,
    and is made here so that no pump writes to the reader: the loop of
    pumps stays one captured ``while_loop``."""
    readings = getattr(reader, 'readings', None)
    if readings is None:
        return
    owner = reader._walk_state.owner
    located = _located(owner, *readings)
    from SensoryCortex import ReconstructionCortex
    reader.reconstruction_cortex = ReconstructionCortex(readings[1].restore_presence(located[1]))
    reader.readings = None
    return located


def manifest(tick):
    """PS returns the sensory prediction at the observed addresses."""
    import Salience
    from SentenceAttends import strongest
    (reader, inputs, before, _, buffer, active, tree, enabled, observed,
     source, seed, down, learning, _, highlight, sensed, _, located, query, _, _, _) = tick
    s = reader._walk_state
    owner = s.owner
    names = reader.model.attention.control.TREE_OPERATORS
    rows = s.bank.row_ids
    delayed = sensed if isinstance(sensed, tuple) else (rows, sensed)
    known = Salience.past(owner, down[..., 0], held=None if sensed is None else delayed)
    bottom = Salience.rows_asked_lanes(owner.order_zero, rows, down, charted=True,
                                       known=known).squeeze(2)
    if getattr(s.bank, "image_plan", None) is not None:
        bottom = bottom * s.bank.image_plan.valid[:, None, None]
    expected = bottom
    latch = None
    if getattr(owner, 'proprioceptive_rows', 0):
        # What the descent asks of proprioception's own rows, the division
        # of the way up undone first: a crowded order zero does not thin
        # what a concept holds there.
        from Proprioception import LATCH_ROWS, latch_inputs, latch_seats
        if owner.proprioceptive_input(latch_seats().start) + LATCH_ROWS <= owner.order_zero.nInput:
            asked = Salience.rows_asked_lanes(owner.order_zero, latch_inputs(owner, down.device),
                                              undivided(owner, down), charted=True, known=known).squeeze(2)
            latch = torch.where(active[:, None, None], asked.detach().transpose(0, 1), 0.)
    if learning is not None:
        # Match the upward encounter with its own downward target at the
        # same physical rows. No second inverse or speculative witness.
        raw = observed.values.detach().amax(2, keepdim=True)
        raw = torch.where(active[None, :, None, None], raw, 0.)
        decoded = (expected[..., 0] - expected[..., 1]).detach().unsqueeze(2)
        receipt = down[:owner.order_zero.nOutput].detach()
        active_receipt = active if query is None else active & ~query.active
        if query is not None:
            raw = torch.where(active_receipt[None, :, None, None], raw, 0.)
            receipt = torch.where(active_receipt[None, :, None, None], receipt, 0.)
            decoded = torch.where(active_receipt[None, :, None], decoded, 0.)
        if highlight is not None:
            # Preserve the actual located observations, even when another
            # concept on this stream was edited by Attention.
            altered = altered_rows(tick)[:len(receipt)]
            receipt = torch.where(altered[..., None, None], 0., receipt)
        ids = s.bank.row_ids
        if hasattr(learning, 'coordinates'):
            learning.coordinates(owner.basic_percepts, s.bank, observed,
                                 raw[..., 0, 0] - decoded[..., 0], active_receipt)
        learning.append((owner, 0, (ids, raw, ids, decoded, receipt)))
        if located is not None:
            # The pooled request and the located readings are distinct
            # observations in the same projection. Keep both residuals,
            # once: the first descent that learns takes them.
            planes, projected, locations, all_rows = located
            keep = active_receipt[None, :, None, None]
            points = locations.row_tensor
            if points is None:
                points = torch.tensor([row for _, row in locations.keys], device=down.device)
            learning.append((owner, 0, (
                points, torch.where(keep, locations.values.detach(), 0.), all_rows,
                torch.where(keep[..., 0], projected.detach(), 0.),
                torch.where(keep, planes.detach(), 0.))))
    if 'imagine' in enabled and buffer.surface is not None:
        live = tree == names.index('imagine')
        if query is not None:
            live = live & ~query.active
        image = buffer.surface.imagine(bottom.detach(), live, rows=rows)
        buffer = buffer._replace(surface=buffer.surface.commit_image(image))
    if 'visualize' in enabled or ('imagine' in enabled and buffer.surface is None):
        take = tree == names.index('visualize')
        if buffer.surface is None:
            take = take | (tree == names.index('imagine'))
        if query is not None:
            take = take & ~query.active
        take = take & (buffer.unit < 0)
        ids, power = strongest(rows, bottom, buffer.percepts.size(1))
        buffer = buffer._replace(percepts=torch.where(take[:, None], ids, buffer.percepts),
                                 activity=torch.where(take[:, None], power, buffer.activity))
    field = down.squeeze(2)
    for name in ('parts', 'extend', 'intend'):
        if name in enabled:
            value = field
            if name == 'extend':
                from IntensionProcess import merge_extension
                up = before.current.transpose(0, 1).unsqueeze(2)
                value = merge_extension(owner, seed, up, down).squeeze(2)
            elif name == 'intend':
                from IntensionProcess import peak
                value = peak(seed, before.current.transpose(0, 1).unsqueeze(2), down).squeeze(2)
            issuing = tree == names.index(name)
            if query is not None:
                issuing = issuing & ~query.active
            changed = torch.where(issuing[:, None, None],
                                  value.transpose(0, 1), inputs.current)
            inputs = inputs.with_cognitive(inputs.cognitive_state().with_symbols(changed))
    return advance(tick, inputs, buffer, expected, field, latch)


def advance(tick, inputs, buffer, expected, field, latch):
    before, active = tick.before, tick.active
    s = tick.reader._walk_state
    owner = s.owner
    # Move the unit delay exactly once, after every operator of the round.
    # The field as it stands becomes the field one pump back, and what is
    # carried into the next pump is its faded copy. Nothing else forgets.
    st = inputs.state
    up = before.state.symbols.detach()
    decay = float(getattr(owner, '_priming_decay', .9))
    live = active[:, None, None]
    held = inputs.current.detach()
    def base_rows(values, rest):
        return torch.cat((values, rest[:, st.effective_base:]), 1)
    if st.observed is not None:
        st = st._replace(observed=torch.where(live, up, st.observed),
                         previous=torch.where(live, st.observed, st.previous))
    st = st._replace(symbols=base_rows(torch.where(live, decay * held, inputs.current), st.symbols))
    primed = base_rows(torch.where(live, held.to(before.memory), before.memory), st.primed)
    inputs = inputs._replace(state=st._replace(primed=primed))
    if s.attention_network.viterbi_credit:
        expected = expected.detach()
    return inputs, buffer, expected, field.detach().contiguous(), latch


def undivided(owner, down):
    """``down`` ``[V, B, readings, 2]`` with the concepts of order zero as
    they stood before the way up divided them (``restore_concepts``, by the
    gain that ascent kept). The same field where nothing was divided."""
    gains = getattr(owner.__dict__.get('_percept_field'), 'concept_gains', ())
    if not gains:
        return down
    from SigmaPiOperator import DivisiveState, restore_concepts
    scale = gains[0].scale() if isinstance(gains[0], DivisiveState) else gains[0]
    if scale.ndim != down.ndim or scale.size(1) != down.size(1):
        return down
    if scale.size(2) != down.size(2):
        # One request stands for every reading: undo the least division.
        scale = scale.amax(2, keepdim=True)
    n = min(len(down), owner.order_zero.nOutput)
    return torch.cat((restore_concepts(down[:n], scale.to(down)), down[n:]))


def pump_time(model, step):
    """The code of the present ``[B, WHEN_WIRES]``: the clock counts pumps,
    so a stream ``step`` ``[B]`` pumps into this pass stands that far past
    its start. The source keeps the time at which it was sensed."""
    from RowTime import encoder
    clock = model.conceptualSpace.stm.model_state
    return encoder().encode(clock.when_time.to(step.device) + step).to(clock.when_code)


def register(reader, rounds, state, inputs, buffer, outgoing, active, live, sent_turn, *, idea=None, latch=None, pending=None, errors=None):
    """Publish prior command and cognitive time together,
    with the focus idea of this pump (``idea``) and proprioception's own
    rows as the descent leaves them (``latch``, what it asked of them)."""
    from Proprioception import carried, last_round, latch_seats, seated, ucs_seats
    if not getattr(state.chooser, 'use_proprioception', False):
        return rounds
    model = reader.model
    step = rounds.turn.expand_as(active) if sent_turn is None else sent_turn
    now = pump_time(model, step)
    canvas = buffer.painted
    critic = getattr(reader._walk_state.attention_network, 'sigma_pi_critic', False)
    if pending is None:
        pending = (buffer.unit >= 0) if critic else torch.zeros_like(active)
    record = last_round(rounds, words_left=(live & ~state.accepted).any(-1),
        unit_pending=pending, now=now)
    blink = reader._blink_column
    if blink is not None:
        record = torch.cat((record[:, :blink], record[:, blink+1:], record[:, blink:blink+1]), 1)
    if critic and getattr(reader._walk_state.attention_network, 'cortex', None) is None:
        from Proprioception import control_phase
        phase = control_phase(live, state.accepted, (live & ~state.accepted).any(-1),
                              buffer.unit >= 0, canvas)
        record = torch.cat((record, phase[:, :1].to(record)), 1)
    if record.shape[-1] > ucs_seats().start:
        raise ValueError(f'the round\'s record needs {record.shape[-1]} rows of proprioception; '
                         f'{ucs_seats().start} stand before the UCS seats')
    new = seated(record)[..., 0].to(rounds.seats)
    kept = rounds.seats[:, latch_seats()]
    decay = float(getattr(reader._walk_state.owner, '_priming_decay', .9))
    own = carried(kept, latch, decay)
    new = torch.cat((new[:, :latch_seats().start], own), 1)
    # A stream that sits a pump out keeps what it holds. A new sentence
    # starts with nothing held.
    idle = torch.cat((torch.zeros_like(new[:, :latch_seats().start]), kept), 1)
    if errors is not None:
        new = torch.cat((new, errors.detach().to(new)), -1)
        idle = torch.nn.functional.pad(idle, (0, new.size(1) - idle.size(1)))
    seats = torch.where(active[:, None], new, idle)
    return rounds._replace(seats=torch.where((step > 0)[:, None], seats, 0.))


def blank_segments(canvas, segments):
    return tuple(x.new_zeros((len(x), segments, *x.shape[1:])) for x in canvas)


def seal(archive, canvas, segment, finished):
    """Seal only a completed segment, before rollover clears its cursor."""
    mask = (torch.arange(archive[0].size(1), device=segment.device) == segment[:, None]) & finished[:, None]
    return tuple(torch.where(mask.reshape(*mask.shape, *([1] * (new.ndim - 1))), new[:, None], old)
                 for old, new in zip(archive, canvas, strict=True))


def collect(archive):
    """Pack completed strokes in segment order without coalescing equal addresses."""
    counts = archive[3]
    # A stamped location can be occupied even when every earlier slot is empty.
    live = (archive[1].squeeze(-1) > 0).flatten(1)
    index = torch.where(live, live.long().cumsum(1) - 1, live.size(1))
    def pack(values, fill):
        source = values.flatten(1, 2)
        wide = source.new_full((len(source), source.size(1) + 1, source.size(2)), fill)
        return wide.scatter(1, index[..., None].expand_as(source), source)[:, :-1]
    return pack(archive[0], 0.), pack(archive[1], 0.), pack(archive[2], 0.), counts.sum(1)


class Leaf(NamedTuple):
    """One round's unowned witness. No slot, reference or cursor is reserved."""
    peak: Peak
    codes: torch.Tensor
    where: torch.Tensor
    when: torch.Tensor
    percepts: torch.Tensor
    activity: torch.Tensor
    stamp: torch.Tensor | None


def located_value(codes, where, when, when_start, width):
    """The value exposed to Attention is exactly the one sent to STM."""
    from architecture import WHERE_WIRES
    import torch.nn.functional as F

    where = where[..., :WHERE_WIRES]
    if when_start is None and codes.size(-1) == width:
        return codes
    value = F.pad(codes, (0, width - codes.size(-1)))
    if when_start is not None:
        value[:, when_start:when_start + 4] = when.to(value)
        if when_start >= WHERE_WIRES:
            value[:, when_start - WHERE_WIRES:when_start] = where.to(value)
    return value


def deposit(tree, peak, rows, codes, where, when, when_start, percepts, activity, stamp):
    """Initialize a single slot. A pump supplies an already located value."""
    from Memory import ParseFrontier
    from architecture import WHERE_WIRES
    where = where[..., :WHERE_WIRES]
    width = codes.size(-1) if tree[ParseFrontier.INTENSION].ndim == 3 else tree[ParseFrontier.BUFFER].size(-1)
    value = located_value(codes, where, when, when_start, width)
    return ParseFrontier.deposit(
        tree, value, rows & (peak.row >= 0), row=peak.row,
        activation=peak.evidence.sum(-1), perception=peak.evidence,
        where=where, when=when, attention=stamp, region=peak.span,
        percepts=percepts, percept_activity=activity,
        replace_oldest=len(tree) <= ParseFrontier.TYPES)


def last_place(tree):
    """The span ``[B, 2]`` of the newest root of the tree, ``-1`` in a row
    whose tree is empty: the place last attended, as the graph holds it. A
    reduction's root spans its operands, so its end is the last one read."""
    from Memory import ParseFrontier
    newest = ParseFrontier.at(tree)
    span = ParseFrontier.gather(tree[ParseFrontier.REGION], newest.clamp_min(0))
    held = (newest >= 0) & (span[:, 1] > span[:, 0])
    return torch.where(held[:, None], span, -1)


def responses(rows, sensory, layout):
    """Read the bank using the dynamic response axis of this opening."""
    from SentenceAttends import strongest
    return strongest(rows, sensory, layout.size(-1))


def propose(reader, ascent, peak, tree, coordinates, now=None):
    """Read the winning occurrence once, before Attention chooses a command."""
    from SentenceAttends import reading_scope
    s = reader._walk_state
    place = (peak.place if peak.occurrence is None else peak.occurrence).clamp_min(0)
    values = ascent[5].values if peak.occurrence is None else ascent[5].events
    sensory = values[:, s.stream, place]
    from Memory import ParseFrontier
    layout = tree[ParseFrontier.PERCEPTS]
    read = (s.regions or {}).get('enqueue_read', responses) if not torch.compiler.is_compiling() else responses
    if read is not responses:
        torch._dynamo.maybe_mark_dynamic(sensory, 0)
        torch._dynamo.maybe_mark_dynamic(layout, 2)
    ids, activity = read(s.bank.row_ids, sensory, layout)
    stamp = None
    if ascent[7] is not None:
        stamps, _ = ascent[7]
        if peak.occurrence is None:
            scoped = reading_scope(s.bank, values.size(2))[s.stream, place]
            stamp = torch.nn.functional.pad(torch.where(scoped[..., None], stamps, 0.), (0, 0, 1, 0)).amax(1)
        else:
            stamp = stamps[s.stream, place].clamp_min(0)
    # Test the whole point before adding occurrence coordinates. A valid
    # location on its own must not hide an empty codebook lookup.
    codes, where, when, when_start, width = (coordinates(peak, tree) if now is None
                                            else coordinates(peak, tree, now))
    bank_codes = getattr(s.bank, 'codes', None)
    if bank_codes is not None and bank_codes.size(0) > 0 and bank_codes.size(-1) <= codes.size(-1):
        missing = ~codes.ne(0).any(-1, keepdim=True)
        strength = sensory[..., 0] if sensory.ndim == 3 else sensory
        best_val, best_idx = strength.max(0)
        best_idx = best_idx.clamp(0, bank_codes.size(0) - 1)
        fill = missing & (best_val > 0)[:, None]
        native = bank_codes.index_select(0, best_idx).to(codes)
        native = torch.nn.functional.pad(native, (0, codes.size(-1) - native.size(-1)))
        codes = torch.where(fill, native, codes)
    codes = located_value(codes, where, when, when_start, width)
    return Leaf(peak, codes, where, when, ids, activity, stamp)


def enqueue(reader, leaf, peak, pushing, grammar, publish):
    """Only an accepted write transfers ownership to STM."""
    return publish(leaf, pushing & (peak.row >= 0), grammar)
