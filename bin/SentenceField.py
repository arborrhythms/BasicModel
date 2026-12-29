"""The live parallel field shared by sentence trials and the common decoder."""
import torch
from torch.nn import functional as F
from Understanding import ConceptualField, InputReconstruction


def inventory(owner, field):
    ids = field.concept_ids
    if ids is getattr(owner, "_cs_field_concept_ids", None):
        return torch.where(ids >= 0, owner._cs_field_rows, -1)
    return owner._concept_allocator.layer(0).concept_rows(ids)


def publish(model, field):
    owner, carrier = model._concept_owner(), model.conceptualSpace.subspace
    addresses = inventory(owner, field)
    carrier._concept_activations = field.evidence
    carrier._concept_ids = field.concept_ids
    carrier._concept_inventory_rows = addresses
    carrier._concept_where, carrier._concept_when = field.where, field.when
    carrier._concept_code_owner = next(i for i, space in enumerate(model.conceptualSpaces) if space is owner)
    carrier._concept_codes = owner._field_codes(None, addresses).detach()


def descended(model, field):
    """Give the common decoder only the order-zero face of knowing."""
    owner = model._concept_owner()
    addresses = inventory(owner, field)
    evidence = owner.cs_reverse_presence(field.evidence, inventory_rows=addresses)
    zero = (addresses >= 0) & (addresses < owner._order_caps()[0])
    zero = zero[:, None, None, None] if zero.ndim == 1 else zero[..., None, None]
    return ConceptualField(field.concept_ids, evidence * zero, field.where, field.when, None, field.wires)


def knowing(model):
    carrier = model.conceptualSpace.subspace
    return ConceptualField(carrier._concept_ids, carrier._concept_activations,
        carrier._concept_where, carrier._concept_when, None)


def field_concepts(owner, field):
    """Each concept's two lanes at its inventory row ``[V, B, readings,
    2]``: the field's values after priming where it holds them
    (:attr:`ConceptualField.primed`), else its seats' values, two seats of
    one row summed."""
    if field.primed is not None:
        return field.primed
    return seated_concepts(owner, field)


def seated_concepts(owner, field):
    """Scatter the evidence at the supplied seats into inventory row order."""
    value = field.evidence
    rows_at = inventory(owner, field)
    if rows_at.ndim == 1:
        rows_at = rows_at[:, None]
    # A spare row absorbs padding without reading its indices back.
    V = int(owner.nVectors)
    address = torch.where((rows_at >= 0) & (rows_at < V), rows_at, V)
    address = address[..., None, None].expand_as(value)
    return value.new_zeros(V + 1, *value.shape[1:]).scatter_add(0, address, value)[:-1]


def primed(owner, field, *, prepared_prime=None):
    """The field after the open pass's one priming round
    (:func:`ConceptSpread.prime`): every concept's values after it
    (:attr:`ConceptualField.primed`), and at each seat its row's."""
    from ConceptSpread import prime
    after = prime(owner, field_concepts(owner, field), prepared=prepared_prime)
    # Padding is not a reading. A recurrent prediction has no location
    # there even when that concept was active on the previous tick.
    occupied = (field.where[..., 1] > field.where[..., 0])[None, ..., None]
    if field.when is not None:
        occupied = occupied & (field.when[..., 0] >= 0)[None, ..., None]
    after = after * occupied
    rows_at = inventory(owner, field)
    if rows_at.ndim == 1:
        rows_at = rows_at[:, None].expand(-1, field.evidence.shape[1])
    V = int(owner.nVectors)
    seated = (rows_at >= 0) & (rows_at < V)
    streams = torch.arange(rows_at.shape[1], device=rows_at.device)[None]
    at = after[rows_at.clamp(0, V - 1), streams]                              # [S, B, readings, 2]
    evidence = torch.where(seated[..., None, None], at, field.evidence * occupied)
    return field.focused(evidence, primed=after)


def observe_field(model, sid, a0):
    owner = model._concept_owner()
    field = ConceptualField(owner._cs_field_concept_ids,
        F.pad(a0, (0, 0, 0, 0, 0, 0, 0, sum(owner._field_caps()) - len(a0))),
        owner._cs_field_where, owner._cs_field_when, None)
    if model.inputSpace._imaged:
        # The image's readings are in the field already, read with the
        # sentence's. Keep its objects for the words said with them.
        from ImagePercepts import present
        present(model, sid)
    from IntuitionField import open_field as intuit
    return intuit(model, field)


def open_field(model, sid, a0, prepared_prime=None, observation=None):
    owner = model._concept_owner()
    field = observe_field(model, sid, a0) if observation is None else observation
    # After the read up, one priming round: the values after it are the
    # concepts' values, what the looks read and the reconstruction undoes.
    field = primed(owner, field, prepared_prime=prepared_prime)
    wires = getattr(owner, '_cs_field_wires', None)
    if wires is not None:
        # A reading the bank has no occurrence for has none.
        field = field.with_changes(wires=F.pad(wires, (0, 0, 0, field.where.shape[1] - wires.shape[1])))
    model._sentence_open_fields[int(sid)] = field
    publish(model, field)
    return field


def end_points(record, active=None):
    """The actual occupied end slots shared by reconstruction and memory."""
    position = torch.arange(record.end_slots.shape[1], device=record.root.device)[None]
    occupied = position < record.end_depth[:, None]
    if active is not None:
        occupied = occupied & active[:, None]
    single = (record.end_depth == 1)[:, None] & (position == 0)
    points = torch.where(single[..., None], record.root[:, None], record.end_slots)
    return torch.where(occupied[..., None], points, 0.), occupied


def sentence_generated(model, record, *, slots=None, occupied=None, places=None, delimiters=None,
                       **walk_options):
    """Unfold this sentence's idea through the shared generate walk: its
    untransformed end slots, or ``slots`` ``[B, K, D]`` (newest first) with
    ``occupied`` ``[B, K]`` where given. ``places``: by row, the extent of
    each leaf the walk puts out, in order, where its occurrence gives it
    (``None`` for a row with none). ``delimiters``: by row, the runs held
    before the first leaf put out and after each (``None`` for a row with
    none)."""
    from Generative import walk_bank
    from Output import PreparedGeneration
    if slots is None:
        slots, occupied = end_points(record)
    bank = walk_bank(model, record.end_slots, record.primed)
    prepared = PreparedGeneration((), slots, bank, None, torch.is_grad_enabled())
    return model.generate(slots, structure=record, occupied=occupied, infix_rows=None,
                          walk_options=walk_options, prepared=prepared,
                          when=record.open_field.when[:, :1], places=places, delimiters=delimiters)


def walk_action(language, kind, operation):
    """The walk's action for a recorded step, by its rule's name; ``None``
    where the walk has no such rule (a bind, a rule the walk lacks)."""
    if kind == 1:
        name = language._compose_binary_rules[operation].method_name
        names = [rule.method_name for rule in language._generate_binary_rules]
        return names.index(name) if name in names else None
    name = language._compose_unary_rules[operation].method_name
    names = [rule.method_name for rule in language._generate_unary_rules]
    return len(language._generate_binary_ops) + names.index(name) if name in names else None


def taken_steps(model, record, programs):
    """What the walk is made to take to put the sentence back.

    Where the trial retains a typed head (sigma-pi §19.146), follow it to
    the located leaves. Each word is read by the concept its row refers to and at
    the place its row holds (:func:`said_words`). The walk is given them as
    its slots, each said by a STOP with that concept's code as the leaf, and
    takes no other step. A head naming one occurrence supplies one slot.

    Elsewhere the recorded composition is the walk's actions (§19.135, 1):
    each root of the reading's forest that a rule composed is a slot of the
    walk's stack (newest first, as the end slots are); the walk pops its top
    and takes the inverse of the parent's recorded rule (its action by the
    rule's name, :func:`walk_action`), its right child above its left, and
    STOP at a leaf. A ``bind`` passes its parent to its one child with no
    action. A recorded rule the walk has no rule of the same name for is
    taken as STOP at that parent, and counted.

    Returns the slots ``[B, K, D]``, ``occupied`` ``[B, K]``, the actions
    ``[B, T]`` (``-1`` past a row's last), a count of what was met, the
    operands given (``values`` ``[B, T, 2, D]``, ``given`` ``[B, T]``),
    by row, each said word's ``(start, reference)`` in the order the walk
    puts them out (``None`` for a row that follows no edge) and, by row, the
    delimiter runs the reading holds: before the first word put out, then
    after each, in the same order (``None`` for a row that holds none)."""
    from DerivationReconstruction import recorded_index
    language = model.attention.control
    stop = len(language._generate_binary_ops) + len(language._generate_unary_ops)
    B, K, D = record.end_slots.shape
    T = int(model._walk_budget())
    met = dict(rows=0, roots_composed=0, roots_alone=0, steps=0, binds=0, lacking=0, over_budget=0,
               unfinished=0, lacking_rules={}, rows_followed=0, words_followed=0, words_unnamed=0)
    said = [said_words(model, programs[b] if b < len(programs) else None, b, met) for b in range(B)]
    K = max([K] + [len(words[0]) for words in said if words])
    slots = record.end_slots.new_zeros(B, K, D)
    occupied = torch.zeros(B, K, dtype=torch.bool, device=slots.device)
    actions = torch.full((B, T), -1, dtype=torch.long, device=slots.device)
    operands = record.end_slots.new_zeros(B, T, 2, D)
    followed = torch.zeros(B, T, dtype=torch.bool, device=slots.device)
    places = [None] * B
    delimiters = [None] * B
    for b in range(B):
        program = programs[b] if b < len(programs) else None
        depth = int(record.end_depth[b])
        if program is None or depth <= 0:
            met['unfinished'] += depth < 0
            continue
        if said[b] is not None:
            words, before, after = said[b]
            if not words:
                continue
            met['rows'] += 1
            n = min(len(words), T)
            met['over_budget'] += len(words) > T
            # The walk's top is the newest slot; it pops the last word first
            # and puts its words out in the reverse of its pops.
            for t in range(n):
                code = words[n - 1 - t][2][:D].to(slots)
                slots[b, t, :len(code)] = code
                occupied[b, t] = True
                actions[b, t] = stop
                followed[b, t] = True
                operands[b, t, :, :len(code)] = code
            places[b] = [(start, ('sym', concept)) for concept, start, _, _ in words[:n]]
            runs = [run for _, _, _, run in words[:n]]
            delimiters[b] = [before, *runs[:-1], runs[-1] + after]
            continue
        reading = recorded_index(language, program)
        roots = reading.roots
        if depth != len(roots):
            raise ValueError('the recorded derivation must have the actual forest depth')
        values = (record.root[b:b + 1] if depth == 1 else record.end_slots[b, :depth])
        # Slot j holds forest[depth - 1 - j]; keep the composed roots in order.
        kept = [j for j in range(depth) if reading.steps[roots[depth - 1 - j]][0] != 0]
        met['roots_composed'] += len(kept)
        met['roots_alone'] += depth - len(kept)
        if not kept:
            continue
        met['rows'] += 1
        for k, j in enumerate(kept):
            slots[b, k] = values[j]
            occupied[b, k] = True
        # The walk's stack, bottom to top: the oldest kept root at the bottom.
        # A held run lies on it between the two constituents it was read
        # between; the words come out in the reverse of the pops, so the run
        # comes out after the left one's last word.
        between = getattr(reading, 'between', {})
        tops = [roots[depth - 1 - j] for j in reversed(kept)]
        joins = getattr(reading, 'between_roots', ())
        joins = joins if tops == list(roots) and len(joins) == len(tops) - 1 else ((),) * len(tops)
        stack = []
        for at, top in enumerate(tops):
            if at:
                stack.append(('run', joins[at - 1]))
            stack.append(top)
        taken, popped = [], []
        while stack:
            node = stack.pop()
            if isinstance(node, tuple):
                popped.append(node[1])
                continue
            kind, operation, _ = reading.steps[node]
            if kind == 0:
                taken.append(stop)
                popped.append(None)
                continue
            rules = language._compose_binary_rules if kind == 1 else language._compose_unary_rules
            name = rules[operation].method_name
            if kind == 1 and name == 'bind':
                met['binds'] += 1
                stack.append(reading.operands[node][0])
                continue
            action = walk_action(language, kind, operation)
            if action is None:
                met['lacking'] += 1
                met['lacking_rules'][name] = met['lacking_rules'].get(name, 0) + 1
                taken.append(stop)
                popped.append(None)
                continue
            met['steps'] += 1
            taken.append(action)
            children, held = reading.operands[node], between.get(node, ())
            for at, child in enumerate(children):
                if at:
                    stack.append(('run', held[at - 1] if len(held) == len(children) - 1 else ()))
                stack.append(child)
        if len(taken) > T:
            met['over_budget'] += 1
            taken = taken[:T]
        actions[b, :len(taken)] = torch.tensor(taken, device=actions.device)
        # In the order put out: the runs before the first word and after each.
        runs = [getattr(reading, 'before', ())]
        for item in reversed(popped):
            if item is None:
                runs.append(())
            else:
                runs[-1] = runs[-1] + item
        runs[-1] = runs[-1] + getattr(reading, 'after', ())
        delimiters[b] = runs if any(runs) else None
    return slots, occupied, actions, met, (operands, followed), places, delimiters


def said_words(model, program, stream, met):
    """The words the trial's STM puts back for a reading, by following its
    head there (sigma-pi §19.146): the word rows under it in order, each as ``(concept, start, code)``: the
    concept its row refers to; the start of the place its row holds, read
    back from the row's ``.where`` band by the model's where wires (``None``
    where the row claims no place); and the
    concept's code, looked up as the answer looks up a perceived word
    (:func:`Output.perceived_meanings`); and the delimiter run held after it.
    A row that names no concept is not said, and counted. With the runs the
    sentence holds before its first word and after its last; ``None`` where
    the STM holds no head for the reading."""
    tree = getattr(program, 'tree', None)
    if tree is None:
        return None
    store = tree.ideas
    try:
        head = tree.trace.head
    except ValueError:
        return None
    if head is None:
        return None
    from Memory import OCCURRENCE
    from FieldReverse import drawn
    from architecture import POINT_WIRES, WHERE_WIRES
    met['rows_followed'] += 1
    met['roots_alone' if head[0] == OCCURRENCE else 'roots_composed'] += 1
    owner = model._concept_owner()
    registry = model.where_registry
    lo, hi = registry.slices['text']
    wires = registry.grid[lo:hi]
    start = store.when_start
    words = []
    # The delimiters the pairs hold ride after the word they follow.
    before, runs, after = store.parts.runs_after(head)
    from ReadingMemory import read_occurrences
    for (row, concept, address), run in zip(read_occurrences(owner, store, head), runs, strict=True):
        if address is None:
            # The word is not said; what was read after it still is.
            if words:
                words[-1] = (*words[-1][:3], words[-1][3] + run)
            else:
                before = before + run
            met['words_unnamed'] += 1
            continue
        band = store.slots[row, start - WHERE_WIRES:start - WHERE_WIRES + POINT_WIRES].detach().to(wires)
        # A row with no .where claim has no place: it is said in turn.
        place = (int(drawn(-(wires - band).square().sum(-1))) if bool(band.ne(0).any())
                 else None)
        rows = torch.tensor([address], device=store.slots.device)
        with torch.no_grad():
            code = owner.similarity_codebook.lookup_rows(rows, stream=stream)
            code = owner.interpret.lexical_atoms(rows, code, stream=stream)[0]
        words.append((concept, place, code, run))
        met['words_followed'] += 1
    return words, before, after


def put_back(model, field, *, record=None, programs=()):
    """Inspect the inverse of a recorded grammatical derivation. Return ``(generation, reverse, met)``; the generation and ``met`` are
    ``None`` in a model that reads."""
    from OutputOccurrences import realize
    from dataclasses import replace
    language = model.attention.control
    reads = not (getattr(language, '_compose_binary_rules', ()) or getattr(language, '_compose_unary_rules', ()))
    if record is None or reads:
        return None, model.reverse(model.conceptualSpace.subspace.carrier_like(), field=field), None
    slots, occupied, actions, met, given, places, delimiters = taken_steps(model, record, programs)
    # The reading's constituents are kept of the way up: not candidates here.
    idea = replace(record, constituents=None, constituent_valid=None, constituent_families=None)
    generation = sentence_generated(model, idea, slots=slots, occupied=occupied, places=places,
                                    delimiters=delimiters, kept_actions=actions, kept_taken=True,
                                    kept_operands=given)
    return generation, realize(model, generation), met


def reconstruction(model, field):
    """Invert opening evidence through the common perceptual inverse, each
    delimiter read said again at its own place (:func:`delimiters_read`)."""
    said = delimiters_read(model, field)
    if said is not None:
        field = field.with_changes(said=said)
    session = getattr(model, '_inverse_session', None)
    carrier = model.conceptualSpace.subspace.carrier_like()
    if getattr(model, '_opening_prediction', None) is not None:
        # The pump already traversed the graph and posted learning receipts.
        # Only paint the predicted percepts and decode the input modality.
        rendered = model._reverse_field(carrier, field)
        return model.inputSpace.reverse(model._reverse_perceptual(rendered))
    if session is None or not model.training or not (
            torch.is_grad_enabled() or (getattr(model, "no_backprop", False) and session.active and not torch.compiler.is_compiling())):
        return model.reverse(carrier, field=field)
    session.recording = True
    try:
        return model.reverse(carrier, field=field)
    finally:
        session.recording = False


def staged_bytes(model):
    """The bytes read ``[B, L]``: as staged, else from the radix stem's
    tokens; none where neither is held."""
    raw = getattr(model, '_staged_concepts_in', None)
    if torch.is_tensor(raw):
        return raw[:, 0]
    tokens = (getattr(model.perceptualSpace, '_forward_input', None) or {}).get('tokens')
    if not tokens:
        return None
    rows = [b"".join(t.encode('utf-8') if isinstance(t, str) else bytes(t) for t in row if t is not None)
            for row in tokens]
    width = max(map(len, rows), default=0)
    return torch.tensor([list(row) + [0] * (width - len(row)) for row in rows], dtype=torch.long)


def delimiters_read(model, field, *, extent=None):
    """Each delimiter read within the extent of ``field``'s readings (or
    ``extent`` ``[B, 2]``, where given), a
    percept with no concept row, as :attr:`ConceptualField.said` holds it:
    its percept row and its start ``[B, L, 2]``, ``-1`` at a byte that is
    none. A delimiter is a byte the cut turned on (``delimiter_values``),
    a unit of its own; a byte hidden by omission was not read. None where
    the field says its own or nothing was staged."""
    raw = staged_bytes(model)
    whole = getattr(model, 'wholeSpace', None)
    if (getattr(field, 'said', None) is not None or not hasattr(field, 'said') or raw is None
            or not hasattr(whole, 'delimiter_values') or raw.shape[0] != field.where.shape[0]):
        return None
    from FieldReverse import byte_rows
    raw = raw.long().clamp(0, 255).to(field.where.device)
    rows = byte_rows(model.perceptualSpace.percept_store).to(raw.device)[raw]
    places = torch.arange(raw.shape[1], device=raw.device)[None]
    held = field.where[..., 1] > field.where[..., 0]
    if extent is None:
        start = torch.where(held, field.where[..., 0], raw.shape[1]).amin(1, keepdim=True)
        end = torch.where(held, field.where[..., 1], 0).amax(1, keepdim=True)
    else:
        start, end = extent.to(raw.device).split(1, -1)
    read = whole.delimiter_values(raw.device)[raw] & (rows >= 0) & (places >= start) & (places < end)
    return torch.stack((torch.where(read, rows, -1), torch.where(read, places.expand_as(raw), -1)), -1)


def looked_extent(model):
    """``[B, 2]``: the extent of the units the sentence's looks took, a
    look that read only a delimiter among them; ``None`` where the model
    holds no looks."""
    reading = getattr(model, '_attention_words', None)
    spans = getattr(model, '_attention_spans', None)
    if reading is None or not torch.is_tensor(spans) or reading.actions.shape[0] != spans.shape[0]:
        return None
    actions = reading.actions.to(spans.device)
    taken = actions >= 0
    at = spans.gather(1, actions.clamp(0, spans.shape[1] - 1)[..., None].expand(-1, -1, 2))
    taken = taken & (at[..., 1] > at[..., 0])
    start = torch.where(taken, at[..., 0], torch.iinfo(torch.long).max).amin(1)
    end = torch.where(taken, at[..., 1], 0).amax(1)
    return torch.stack((start, end), -1)


def read_runs(model, field):
    """The delimiter runs read within the extent the looks took (or, with
    none, of ``field``'s readings), by row, as the generate walk is given
    them (:meth:`Models.generate`): the run before the first word read
    there, then the run after each (percept rows, in order); ``None`` for a
    row where none was read."""
    if field is None:
        return None
    extent = looked_extent(model)
    if extent is not None and extent.shape[0] != field.where.shape[0]:
        extent = None
    said = delimiters_read(model, field, extent=extent)
    if said is None:
        return None
    rows, places = said[..., 0].tolist(), said[..., 1].tolist()
    where = field.where.reshape(field.where.shape[0], -1, 2)
    held = where[..., 1] > where[..., 0]
    if extent is not None:
        extent = extent.to(where.device)
        held = held & (where[..., 0] >= extent[:, :1]) & (where[..., 1] <= extent[:, 1:])
    held = held.tolist()
    starts = where[..., 0].tolist()
    runs = []
    for b in range(len(rows)):
        at = {p for p in places[b] if p >= 0}
        if not at:
            runs.append(None)
            continue
        # The words read: the readings whose start is no delimiter.
        words = sorted({s for s, h in zip(starts[b], held[b]) if h and s not in at})
        row = [[] for _ in range(len(words) + 1)]
        for percept, place in zip(rows[b], places[b]):
            if place >= 0:
                row[sum(1 for s in words if s < place)].append(percept)
        runs.append(row)
    return runs if any(row is not None for row in runs) else None


def kept_field(field):
    """The path's field as its sentence keeps it: its readings, places and
    wires alone, each identity at one row (a repeated identity's last), the
    rows in the order of their identities."""
    return select_fields((field,), torch.zeros(field.where.shape[0], dtype=torch.long, device=field.where.device))


def select_fields(fields, winners):
    """Align the fields' identities once, then gather each stream from the
    field that holds it (``winners`` ``[B]``, an index into ``fields``)."""
    from SentenceCompose import select_streams
    if not torch.is_tensor(winners):
        winners = torch.as_tensor(winners, device=fields[0].evidence.device, dtype=torch.long)
    from HostReads import free
    compiling = not free(winners)
    # This host schema choice preserves the compact public field shape.
    # All numerical retention below is independent of the number of streams.
    checked = range(len(fields)) if compiling else winners.tolist()
    # The selected field is of the kind of those it is selected from.
    kind = type(fields[0]) if all(type(field) is type(fields[0]) for field in fields) else ConceptualField
    width = max(fields[index].evidence.shape[2] for index in checked)
    from Understanding import MotorCortex
    retained = {}
    if kind is MotorCortex:
        if all(field.motor_values is not None for field in fields):
            retained['motor_values'] = select_streams(
                [F.pad(f.motor_values[:, :width], (0, 0, 0, max(0, width - f.motor_values.size(1))))
                 for f in fields], winners)
        rows = max(field.motor_activity.shape[0] for field in fields)
        activities = [F.pad(field.motor_activity.transpose(0, 1)[:, :, :width],
                            (0, width - min(width, field.motor_activity.shape[2]),
                             0, rows - field.motor_activity.shape[0])) for field in fields]
        retained['motor_activity'] = select_streams(activities, winners).transpose(0, 1)
    placed = all(fields[index].wires is not None for index in checked)
    wire_width = next(field.wires.shape[-1] for field in fields if field.wires is not None) if placed else 0
    batch, count = len(winners), max(len(field.concept_ids) for field in fields)
    sentinel = torch.iinfo(torch.long).min
    if compiling and (
            (fields[0].concept_ids.ndim == 1 and all(
                f.concept_ids is fields[0].concept_ids or (f.concept_ids.shape[0] == 0 and fields[0].concept_ids.shape[0] == 0)
                for f in fields))
            or all(f.concept_ids.shape[0] == 0 for f in fields)):
        values, where, when, wires = [], [], [], []
        for field in fields:
            value = field.evidence.permute(1, 0, 2, 3)[:, :, :width]
            values.append(F.pad(value, (0, 0, 0, width - value.shape[2])))
            for source, target in ((field.where, where), (field.when, when)):
                target.append(F.pad(source[:, :width], (0, 0, 0, max(0, width - source.shape[1]))))
            if placed:
                source = field.wires
                wires.append(field.where.new_zeros(batch, width, wire_width) if source is None else
                    F.pad(source[:, :width], (0, 0, 0, max(0, width - source.shape[1]))))
        evidence = select_streams(values, winners).transpose(0, 1)
        out_ids = fields[0].concept_ids if fields[0].concept_ids.ndim == 1 else fields[0].concept_ids.new_empty(0)
        return kind(out_ids, evidence, select_streams(where, winners),
                               select_streams(when, winners), None,
                               select_streams(wires, winners) if placed else None, **retained)
    names, values, where, when, wires = [], [], [], [], []
    for field in fields:
        ids = field.concept_ids
        ids = ids[None].expand(batch, -1) if ids.ndim == 1 else ids.T
        names.append(F.pad(ids, (0, count - ids.shape[1]), value=sentinel))
        value = field.evidence.permute(1, 0, 2, 3)[:, :, :width]
        values.append(F.pad(value, (0, 0, 0, width - value.shape[2], 0, count - value.shape[1])))
        for source, target in ((field.where, where), (field.when, when)):
            target.append(F.pad(source[:, :width], (0, 0, 0, max(0, width - source.shape[1]))))
        if placed:
            source = field.wires
            wires.append(field.where.new_zeros(batch, width, wire_width) if source is None else
                F.pad(source[:, :width], (0, 0, 0, max(0, width - source.shape[1]))))
    selected_names = select_streams(names, winners)
    ids = selected_names[selected_names != sentinel].unique(sorted=True)
    positions = torch.searchsorted(ids, selected_names.contiguous())
    positions = torch.where(selected_names == sentinel, len(ids), positions)
    # Repeated identities keep the last seat, with one extra sink for padding.
    seats = positions.new_full((batch, len(ids) + 1), count)
    seats = seats.scatter_reduce(1, positions,
        torch.arange(count, device=positions.device)[None].expand(batch, -1), 'amax', include_self=False)[:, :-1]
    selected = select_streams(values, winners)
    selected = torch.cat((selected, selected.new_zeros(batch, 1, width, 2)), 1)
    evidence = selected.gather(1, seats[..., None, None].expand(-1, -1, width, 2)).transpose(0, 1)
    return kind(ids, evidence, select_streams(where, winners), select_streams(when, winners), None,
                select_streams(wires, winners) if placed else None, **retained)


def native_target(model, field):
    """Observed per-byte native events are targets, never decoder inputs."""
    ps = model.perceptualSpace
    from Omission import target as omission_target
    targets = omission_target(model)
    if targets is not None and 'native_values' in targets:
        values, valid = targets['native_values'], targets['native_valid']
        positions = torch.arange(values.shape[1], device=values.device).expand(len(values), -1)
        owned = ((positions[:, :, None] >= field.where[:, None, :, 0]) &
                 (positions[:, :, None] < field.where[:, None, :, 1])).any(-1)
        return ps._radix_code_events(values.clone(), positions).detach() * (valid & owned)[..., None]
    native = ps._forward_input if targets is None else targets['native']
    ids, spans = native['native_indices'], native['native_part_spans']
    if 'byte_width' in native:
        # The element stem already staged one physical byte row per position.
        # The original target owns these indices even after attention moves.
        width = max(1, native['byte_width'])
        byte_ids = ids[:, :width]
    else:
        # A promoted native part can span several bytes on the parallel path.
        # The target still has the same per-byte layout as the common decoder.
        width = max(1, int(spans[..., 1].max()) if spans.shape[1] else 0)
        byte_ids = ids.new_full((len(ids), width), -1)
        for batch, (parts, extents) in enumerate(zip(ids.tolist(), spans.tolist())):
            for part, (begin, end) in zip(parts, extents):
                if part < 0 or end <= begin:
                    continue
                raw = ps.percept_store.bytes_for(part)
                if len(raw) != end - begin:
                    raise ValueError('observed native part disagrees with its byte bracket')
                rows = [ps.percept_store.get_id(bytes([byte])) for byte in raw]
                if any(row is None for row in rows):
                    raise ValueError('observed native part has an unadmitted byte')
                byte_ids[batch, begin:end] = ids.new_tensor(rows)
    positions = torch.arange(width, device=ids.device).expand(len(ids), -1)
    event = ps._radix_part_events(byte_ids.clamp_min(0), positions).detach()
    owned = ((positions[:, :, None] >= field.where[:, None, :, 0]) &
             (positions[:, :, None] < field.where[:, None, :, 1]) &
             (field.where[:, None, :, 1] > field.where[:, None, :, 0])).any(-1)
    return event * ((byte_ids >= 0) & owned)[..., None]


def word_percepts(reverse, field, width):
    """A reporting/forecast view of decoded native rows at field brackets."""
    event = reverse._reconstruction_percepts
    positions = torch.arange(event.shape[1], device=event.device)
    # Bound the temporary [stream, word, byte, wire] mask application on
    # long pages. Each maximum still covers the complete original byte axis.
    chunk = max(1, (1 << 22) // max(1, event.numel()))
    values = []
    for bounds in field.where.split(chunk, dim=1):
        begin, end = bounds.unbind(-1)
        mask = (positions >= begin[..., None]) & (positions < end[..., None])
        values.append(torch.where(mask[..., None], event[:, None], 0.).amax(2))
    result = torch.cat(values, 1)
    return F.pad(result, (0, width - result.shape[-1])) if result.shape[-1] < width else result[..., :width]


def _charge_scope(field, raw, targets, hidden):
    positions = torch.arange(raw.shape[1], device=raw.device)
    scope = ((positions[None, None] >= field.where[..., :1]) &
             (positions[None, None] < field.where[..., 1:])).any(1)
    # A fully omitted word has no attention bracket. Its byte positions
    # still belong to the target when scoring the entire opening.
    if hidden is False and targets is not None and 'bytes' in targets:
        omitted = targets['bytes'][:, :raw.shape[1]]
        scope = scope | F.pad(omitted, (0, raw.shape[1] - omitted.shape[1]))
    return scope


def charge(model, errors, name, carrier, field, active, *, silent=None, hidden=True, text_width=None,
           prepared_forms=None, prepared_targets=None, measure=None):
    """A reconstruction's error (:meth:`Layers.Error.pyramid`, the spatial
    pyramid match) on the content of the bytes put back against that of the
    input's bytes in its readings, the hidden ones left out where
    ``hidden`` (a bool, or ``[B]`` by row: a reconstruction that never saw
    them). The content is read from the bytes on both sides alike
    (:func:`FieldReverse.content`, §19.135, 4): at a place, the ``.what``
    of the byte there and of each form of the percept store present in the
    bytes there; the forms are those present in the input's bytes
    (:func:`FieldReverse.forms_in`). Returns the input's bytes' ``.what``
    at each place of its readings, hidden bytes included."""
    # Dynamic Dynamo lifts a configurable Python float to a double when
    # storing the term metadata. Keep that bookkeeping outside the region.
    measure = charge_measure if measure is None else measure
    wanted, match, total = measure(model, carrier, field, silent=silent, hidden=hidden,
        text_width=text_width, prepared_forms=prepared_forms, prepared_targets=prepared_targets)
    errors.error(name + '.pyramid', total - match, total, mask=active,
                 weight=model.loss.reconstruction_scale, category='reconstruction')
    return wanted


def charge_measure(model, carrier, field, *, silent=None, hidden=True, text_width=None,
                   prepared_forms=None, prepared_targets=None):
    """Tensor-only portion of the order-zero reconstruction charge."""
    from Layers import Error
    from Omission import target as omission_target
    targets = omission_target(model) if prepared_targets is None else prepared_targets
    raw = (model._staged_concepts_in if targets is None else targets['raw'])[:, 0].long()
    full_width = raw.shape[1]
    if prepared_targets is not None:
        # The coverage tensor already has the selected text width. Reading
        # it here avoids guarding a different Python integer per sentence.
        text_width = prepared_forms[1][3].shape[1]
    if text_width is not None:
        raw = raw[:, :text_width]
    scope = _charge_scope(field, raw, targets, hidden)
    amounts = getattr(carrier, '_reconstruction_amounts', carrier._radix_activity.amounts)
    asked = scope
    hidden = torch.as_tensor(hidden, device=raw.device).expand(len(raw))
    bytes_hidden = None if targets is None else targets.get('bytes')
    if bytes_hidden is not None:
        bytes_hidden = bytes_hidden & hidden[:, None]
        out = F.pad(bytes_hidden, (0, max(0, scope.shape[1] - bytes_hidden.shape[1])))[:, :scope.shape[1]]
        asked = scope & ~out
        seen = F.pad(bytes_hidden, (0, max(0, amounts.shape[1] - bytes_hidden.shape[1])))[:, :amounts.shape[1]]
        amounts = amounts.masked_fill(seen[..., None], 0)
    if silent is not None:
        # Silence puts back NULL at every place.
        amounts = torch.where(silent.to(amounts.device)[:, None, None], 0., amounts)
    put, target, wanted = contents(model.perceptualSpace.percept_store, amounts, raw, scope, asked,
                                   prepared_forms=prepared_forms)
    # Keep the spatial pyramid's original levels and the target's public shape.
    if raw.shape[1] < full_width:
        padding = (0, 0, 0, full_width - raw.shape[1])
        target = F.pad(target, padding)
        wanted = F.pad(wanted, padding)
    match, total = Error.pyramid_match(put, target)
    return wanted, match, total


@torch.no_grad()
def prepare_charge_forms(model, field, *, hidden=True, text_width=None):
    """Stage observed form indices and overlaps on device before compiled ``charge``."""
    from FieldReverse import byte_rows, sentence_forms
    from Omission import target as omission_target
    radix = model.perceptualSpace.percept_store
    targets = omission_target(model)
    raw = (model._staged_concepts_in if targets is None else targets['raw'])[:, 0].long()
    if text_width is not None:
        raw = raw[:, :text_width]
    dev = raw.device
    scope = _charge_scope(field, raw, targets, hidden)
    asked = scope
    hidden_t = torch.as_tensor(hidden, device=dev).expand(len(raw))
    bytes_hidden = None if targets is None else targets.get('bytes')
    if bytes_hidden is not None:
        bytes_hidden = bytes_hidden & hidden_t[:, None]
        out = F.pad(bytes_hidden, (0, max(0, scope.shape[1] - bytes_hidden.shape[1])))[:, :scope.shape[1]]
        asked = scope & ~out
    rows_of, spellings, found, cover = sentence_forms(radix, raw.clamp(0, 255), asked, with_cover=True)
    # sentence_forms already returns the bounded inventory in hit order.
    # Empty seats must contribute neither coverage nor a spelling.
    spellings = torch.where(found[:, None], spellings, -1)
    cover = torch.where(found[None, None, :], cover, 0)
    # Bucket even an empty inventory: an absent form (no bytes, no code,
    # no cover) adds nothing, and the sentence before the first observed
    # form compiles the same graph as the one after it.
    Fn = int(len(rows_of))
    actual_L = max(1, spellings.shape[1])
    L_bucket = max(8, 1 << (actual_L - 1).bit_length())
    if spellings.shape[1] >= L_bucket:
        spellings = spellings[:, :L_bucket]
    else:
        spellings = F.pad(spellings, (0, L_bucket - spellings.shape[1]), value=-1)
    F_bucket = max(64, 1 << max(0, Fn - 1).bit_length())
    if F_bucket > Fn:
        pad_n = F_bucket - Fn
        rows_of = F.pad(rows_of, (0, pad_n), value=0)
        spellings = F.pad(spellings, (0, 0, 0, pad_n), value=-1)
        found = F.pad(found, (0, pad_n), value=False)
        cover = F.pad(cover, (0, pad_n), value=0)
    return byte_rows(radix).to(dev), (rows_of, spellings, found, cover), True


def contents(radix, amounts, raw, scope, asked, *, prepared_forms=None, independent=False):
    """The two sides of a charge (:func:`charge`, :func:`answer_charge`):
    the content (:func:`FieldReverse.content`) of the graded bytes put back
    ``amounts`` ``[B, P, 256]``, and that of the bytes ``raw`` ``[B, P]``
    wanted at the places ``asked``, each place's byte and each form of the
    percept store present in the wanted bytes there
    (:func:`FieldReverse.sentence_forms`). Returns ``(put, target,
    wanted)``: ``target`` is detached; ``wanted`` is the ``.what`` of the
    wanted byte at each place of ``scope``."""
    from FieldReverse import byte_rows, content, sentence_forms
    if prepared_forms is None:
        rows = byte_rows(radix).to(raw.device)
        forms = None
        precomputed = None
    elif len(prepared_forms) == 3 and prepared_forms[2] is True:
        rows, precomputed, _ = prepared_forms
        rows = rows.to(raw.device)
        forms = None
    else:
        rows, forms = prepared_forms
        rows = rows.to(raw.device)
        precomputed = None
    codes = (radix._basis.lookup_rows(rows.clamp_min(0)) * (rows >= 0)[:, None]).to(amounts)    # [256, what]
    wanted = codes[raw.clamp(0, 255)] * scope[..., None].to(codes)
    if precomputed is not None:
        rows_of, spellings, found, cover = precomputed
    else:
        rows_of, spellings, found, cover = sentence_forms(radix, raw.clamp(0, 255), asked, with_cover=True, forms=forms)
    form_codes = torch.where(found[:, None], radix._basis.lookup_rows(rows_of).to(amounts), 0.)
    with torch.no_grad():
        target = wanted * asked[..., None]
        if rows_of.numel():
            target = target + cover.to(form_codes) @ form_codes
    if independent and rows_of.numel():
        # The inventory is a union across lanes. A predicted spelling counts
        # only in lanes whose own target admitted that spelling.
        form_codes = form_codes[None] * cover.any(1)[..., None].to(form_codes)
    return content(amounts, codes, spellings, form_codes), target, wanted


def answer_charges(store, amounts, texts, widths, prepared_forms, missing_ids):
    """Share the content lookup, then reduce at the original physical widths."""
    from PyramidMatch import match
    width = amounts.shape[1]
    raw = torch.zeros(len(texts), width, dtype=torch.long, device='cpu')
    scope = torch.zeros_like(raw, dtype=torch.bool)
    for i, text in enumerate(texts):
        start = getattr(text, 'place', 0)
        data = text.encode('utf8')
        if data:
            raw[i, start:start+len(data)] = torch.frombuffer(bytearray(data), dtype=torch.uint8)
            scope[i, start:start+len(data)] = True
    raw = raw.to(amounts.device, non_blocking=True)
    scope = scope.to(amounts.device, non_blocking=True)
    put, target, _ = contents(store, amounts, raw, scope, scope,
                              prepared_forms=prepared_forms, independent=True)
    if missing_ids.numel():
        put = torch.cat((put, amounts.index_select(-1, missing_ids)), -1)
        extra = (raw[..., None] == missing_ids) & scope[..., None]
        target = torch.cat((target, extra.to(amounts)), -1)
    # Width affects both the summation order and silence's denominator.
    # The rows are sorted by width so these are views, not device gathers.
    from itertools import groupby
    costs = []
    first = 0
    for size, group in groupby(widths):
        last = first + sum(1 for _ in group)
        emitted = put[first:last, :size]
        shared, wanted = match(emitted, target[first:last, :size], (1,))
        total = emitted.clamp_min(0).flatten(1).sum(-1)
        excess = (wanted - shared) + (total - shared)
        baseline = torch.where(scope[first:last].any(1), wanted, float(size))
        # Error.error falls back to one entry at zero baseline.
        costs.append(excess / torch.where(baseline > 0, baseline, 1.))
        first = last
    return torch.cat(costs)


def text_costs(model, construction, values, painted, prepared_forms, byte_ids, noise_mass):
    """Draw unpainted noise in the original row order before packing pages."""
    amounts = construction.byte_amounts
    groups = {}
    costs = [None] * len(values)
    for i, value in enumerate(values):
        if value is None:
            continue
        length = len(value.encode('utf8'))
        if painted is not None and not painted[i]:
            raw = torch.rand((1, max(1, length), 256), device=amounts.device,
                             dtype=torch.get_default_dtype())
            page = raw / raw.sum(-1, keepdim=True).clamp_min(1e-6) * noise_mass
            # A noise page has its own width. Padding it to another row's
            # width changes CPU reduction order, even for a silent target.
            if amounts.device.type == 'cpu':
                costs[i] = answer_charge(model, page, value, place=getattr(value, 'place', 0),
                                         prepared_forms=prepared_forms).squeeze(0)
                continue
        else:
            page = amounts[i:i+1]
        width = max(page.size(1), getattr(value, 'place', 0) + length, 1)
        groups.setdefault(page.dtype, []).append((width, i, value, page))
    missing = (byte_ids < 0).nonzero().flatten().to(amounts.device, non_blocking=True)
    for entries in groups.values():
        entries.sort()
        width = entries[-1][0]
        # Bound the packed page even for unusually long answers.
        step = max(1, (1 << 22) // (width * 256))
        for offset in range(0, len(entries), step):
            widths, ids, texts, pages = zip(*entries[offset:offset+step])
            width = widths[-1]
            batch = torch.cat([F.pad(p, (0, 0, 0, width-p.size(1))) if width != p.size(1)
                               else p for p in pages])
            result = answer_charges(model.perceptualSpace.percept_store, batch, texts, widths,
                                    prepared_forms, missing)
            for i, charge in zip(ids, result.unbind(), strict=True):
                costs[i] = charge
    zero = torch.zeros((), device=amounts.device)
    return torch.stack([zero if x is None else x for x in costs])


def answer_charge(model, amounts, text, place=0, *, prepared_forms=None, missing_bytes=None):
    """The error of a text answer put back as graded bytes ``amounts`` ``[1,
    P, 256]``, charged as the input's reconstruction is (:func:`charge`):
    the content put back against the content of ``text``'s bytes standing
    at byte ``place``, by the symmetric spatial pyramid match (missing
    wanted content plus spurious emitted content, over the wanted content's
    total when non-empty, or over ``width`` when silence is wanted so
    emitted bytes still receive a differentiable charge). Includes unseen
    byte channels so uninitialized motor noise and unadmitted bytes (such
    as spaces) are always scored. Returns ``[1]``."""
    from FieldReverse import byte_rows
    from Layers import Error
    store = model.perceptualSpace.percept_store
    wanted = torch.tensor(list(text.encode('utf8')), dtype=torch.long, device=amounts.device)
    width = max(amounts.shape[1], place + len(wanted), 1)
    raw = amounts.new_zeros(1, width, dtype=torch.long)
    raw[0, place:place + len(wanted)] = wanted
    positions = torch.arange(width, device=amounts.device)[None]
    scope = (positions >= place) & (positions < place + len(wanted))
    padded = F.pad(amounts, (0, 0, 0, width - amounts.shape[1]))
    put, target, _ = contents(store, padded, raw, scope, scope, prepared_forms=prepared_forms)
    if missing_bytes is None:
        br = byte_rows(store)
        has_missing = bool((br < 0).any())
        missing = (br < 0).to(amounts.device) if has_missing else None
    else:
        missing, has_missing = missing_bytes
    if has_missing:
        put = torch.cat((put, padded[..., missing]), -1)
        wanted_amounts = (raw.clamp(0, 255)[..., None] == torch.arange(256, device=raw.device)).to(padded) * scope[..., None]
        target = torch.cat((target, wanted_amounts[..., missing]), -1)
    errors = Error()
    K, wanted_total = errors.pyramid_match(put, target, (1,))
    put_total = put.clamp_min(0).flatten(1).sum(-1)
    excess = (wanted_total - K) + (put_total - K)
    baseline = wanted_total if len(wanted) else put_total.new_full(put_total.shape, float(width))
    return errors.error('answer', excess, baseline).reshape(1)


def _span_max(percepts, positions, bounds):
    begin, end = bounds.unbind(-1)
    mask = (positions >= begin[..., None]) & (positions < end[..., None])
    return torch.where(mask[..., None], percepts[:, None], 0.).amax(2)


def _reconstruct_core(recon_percepts, field_where, cost, raw, decoded,
                      word_values, word_valid, prior, bytes_hidden, sid_tensor, depths_width):
    """Compute reconstruction error tensors without mutating Python registries."""
    B, W, D = word_values.shape
    positions = torch.arange(recon_percepts.shape[1], device=recon_percepts.device)
    where_words = field_where[:, :W]
    if torch.compiler.is_compiling() or recon_percepts.numel() * where_words.shape[1] <= (1 << 22):
        ideas = _span_max(recon_percepts, positions, where_words)
    else:
        # amax saves the entire masked tile for tie gradients. Replay each
        # tile from its bounds so the tape never holds the full word x
        # percept x code product across a multi-sentence brick.
        from torch.utils.checkpoint import checkpoint
        from HostReads import checkpoint_context
        chunk = max(1, (1 << 22) // max(1, recon_percepts.numel()))
        def reduce_span(bounds):
            if torch.is_grad_enabled() and recon_percepts.requires_grad:
                return checkpoint(_span_max, recon_percepts, positions, bounds,
                                  use_reentrant=False, preserve_rng_state=False,
                                  context_fn=checkpoint_context)
            return _span_max(recon_percepts, positions, bounds)
        ideas = torch.cat([reduce_span(bounds) for bounds in where_words.split(chunk, dim=1)], 1)
    ideas = F.pad(ideas, (0, D - ideas.shape[-1])) if ideas.shape[-1] < D else ideas[..., :D]
    length = min(raw.shape[-1], decoded.shape[-1])
    dec_pos = torch.arange(length, device=raw.device)
    scope = ((dec_pos[None, None] >= field_where[..., :1]) &
             (dec_pos[None, None] < field_where[..., 1:])).any(1)
    byte_error = ((raw[:, :length] != decoded[:, :length]) & scope).sum(-1) / scope.sum(-1).clamp_min(1)
    missing = (decoded[:, :length].eq(0) & scope).sum(-1)
    residual = None
    residual_debug = None
    if prior is not None:
        from Expectation import percept_reconstruction
        correction, target_residual, rebuilt, squared = percept_reconstruction(
            ideas[..., :prior.shape[-1]], word_values[..., :prior.shape[-1]], prior)
        residual_debug = (
            correction.detach(), target_residual.detach(),
            rebuilt.detach(), prior.detach(),
            word_values[..., :prior.shape[-1]].detach(), squared.detach(),
            (rebuilt - word_values[..., :prior.shape[-1]].detach()).square().detach(),
        )
        valid = word_valid
        if bytes_hidden is not None:
            hid_pos = torch.arange(bytes_hidden.shape[1], device=bytes_hidden.device)
            omitted = ((hid_pos[None, None] >= field_where[..., :1]) &
                       (hid_pos[None, None] < field_where[..., 1:]) & bytes_hidden[:, None]).any(-1)
            valid = valid & ~omitted[:, :W]
        residual = (squared * valid[..., None]).sum((1, 2)) / (valid.sum(-1) * prior.shape[-1]).clamp_min(1)
    truncated = missing > 0
    sentence_costs = cost.new_zeros(B, depths_width).scatter(
        1, sid_tensor.reshape(1, 1).expand(B, 1), cost[:, None])
    return ideas, ideas.new_zeros(B), cost, truncated, sentence_costs, byte_error, missing, residual, residual_debug


def reconstruct(model, record, errors, active, second, *, sentence=None, _core_fn=None):
    """Score the shared opening inverse at this sentence's observed locations."""
    field = record.open_field
    model._sentence_order_zero_field = field
    def rows(prefix):
        return sum(term['weight'] * term.get('multiplier', 1.) * errors._value(term)
                   for name, term in errors._terms.items() if name.startswith(prefix + '.'))
    cost = rows('reconstruction_order_zero')
    from Omission import target as omission_target
    targets = omission_target(model)
    raw = (model._staged_concepts_in if targets is None else targets['raw'])[:, 0]
    decoded = second.materialize()[:, 0]
    prior = record.percept_expected
    bytes_hidden = None if targets is None else targets.get('bytes')
    sid_tensor = (record.sentence.to(device=record.word_values.device, dtype=torch.long)
                  if torch.is_tensor(record.sentence)
                  else torch.tensor(int(record.sentence), device=record.word_values.device, dtype=torch.long))
    fn = _core_fn if _core_fn is not None else _reconstruct_core
    if _core_fn is not None:
        if bytes_hidden is None:
            bytes_hidden = torch.zeros_like(raw, dtype=torch.bool)
        for _t in (second._reconstruction_percepts, field.where, raw, decoded,
                   record.word_values, record.word_valid, prior, bytes_hidden):
            if torch.is_tensor(_t) and _t.ndim >= 2 and _t.shape[1] >= 2:
                torch._dynamo.maybe_mark_dynamic(_t, 1)
    ideas, zeros_b, cost, truncated, sentence_costs, byte_error, missing, residual, residual_debug = fn(
        second._reconstruction_percepts, field.where, cost, raw, decoded,
        record.word_values, record.word_valid, prior, bytes_hidden, sid_tensor, record.depths.shape[1])
    scope_sum = ((torch.arange(min(raw.shape[-1], decoded.shape[-1]), device=raw.device)[None, None] >= field.where[..., :1])
                 & (torch.arange(min(raw.shape[-1], decoded.shape[-1]), device=raw.device)[None, None] < field.where[..., 1:])).any(1).sum(-1)
    model._last_decoder_byte_identity = byte_error.detach()
    errors.error('reconstruction.free_bytes', byte_error.detach(), 1., mask=active,
        weight=model.loss.reconstruction_scale, category='reconstruction', trained=False)
    errors.error('reconstruction.coverage', missing.to(cost).detach(), scope_sum, mask=active,
        weight=model.loss.reconstruction_scale, category='reconstruction', trained=False)
    if prior is not None:
        corr, targ, rebuilt, exp, obs, rloss, floss = residual_debug
        model._last_percept_reconstruction = (dict(
            correction=corr, target=targ, rebuilt=rebuilt, expected=exp,
            observed=obs, residual_loss=rloss, full_loss=floss),)
        errors.error('reconstruction.free_percept', residual, 1., mask=active,
            weight=model.loss.reconstruction_scale, category='reconstruction')
    sid = int(sentence) if sentence is not None else int(record.sentence)
    result = (ideas, zeros_b, cost, truncated, sentence_costs)
    model._input_reconstructions[sid] = InputReconstruction(ideas, second.materialize(), result[1],
        cost, truncated, sentence_costs, second._reconstruction_percepts)
    return result


def completed(model):
    values = tuple(model._input_reconstructions.values())
    if not values:
        raise RuntimeError('input reconstruction requires a completed parallel field')
    width = max(value.event.shape[-1] for value in values)
    event = torch.stack([F.pad(value.event, (0, width - value.event.shape[-1])) for value in values]).amax(0)
    percepts = torch.stack([F.pad(value.percepts, (0, 0, 0, width - value.percepts.shape[1])) for value in values]).sum(0)
    return InputReconstruction(torch.stack([v.ideas for v in values]).sum(0), event,
        torch.stack([v.idea_cost for v in values]).sum(0), torch.stack([v.byte_cost for v in values]).sum(0),
        torch.stack([v.truncated for v in values]).any(0), torch.stack([v.sentence_costs for v in values]).sum(0), percepts)


_RECONSTRUCTION_FIELDS = ('ideas', 'event', 'idea_cost', 'byte_cost', 'truncated', 'sentence_costs', 'percepts')


def kept_reconstruction(reading):
    """The path's reconstruction as its sentence keeps it: its own copy of
    each tensor, with its gradient, which a later staging does not overwrite."""
    values = {name: getattr(reading, name) for name in _RECONSTRUCTION_FIELDS}
    return InputReconstruction(**{name: None if value is None else value.clone()
                                 for name, value in values.items()})
