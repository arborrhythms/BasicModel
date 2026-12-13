"""The generate walk's emitted terminals become an independently located field."""
from dataclasses import dataclass, replace
import torch
from Understanding import ConceptualField


@dataclass(frozen=True)
class Generated:
    words: torch.Tensor
    counts: torch.Tensor
    truncated: torch.Tensor
    bank: object
    trace: tuple
    field: ConceptualField
    references: tuple = ()
    realization_field: ConceptualField | None = None
    extension: tuple = ()
    reconstruction_field: ConceptualField | None = None
    native_field: ConceptualField | None = None

    def texts(self, surface):
        decoded = surface[:, 0].detach().long().cpu().tolist()
        return tuple(bytes(row).rstrip(b'\0').decode('utf8', 'replace') for row in decoded)


def said_at(model, field):
    """A generated field at the places the walk says its words: the grid's
    row at each word's start in the output buffer, where its leaves carry
    no ``.where`` wires of their own (a reconstruction's leaves do)."""
    from dataclasses import replace
    if field.wires is not None:
        return field
    starts = torch.where(field.where[..., 1] > field.where[..., 0], field.where[..., 0], -1)
    return replace(field, wires=model.where_registry.encode('text', starts))


def realize(model, generation, *, answer=False):
    """Read spelling and the generated meaning through the common inverse."""
    with model.languageSpace.generation_scope(), model._synthesis_guard():
        field = getattr(generation, 'native_field', None) or generation.realization_field or generation.field
        result = model.reverse(model.conceptualSpace.subspace.carrier_like(), field=said_at(model, field))
        reconstruction = generation.reconstruction_field
        if reconstruction is not None:
            if answer:
                # A spoken answer can carry form alone. Its amplitude comes
                # from the selected spelling. Input reconstruction always
                # measures the original projected meaning, including a claim
                # that was erased or a constituent held only fractionally.
                width = generation.bank.meaning_start or generation.bank.percept_width or generation.words.shape[-1]
                has_meaning = generation.words[..., width:].ne(0).any(-1)
                reconstruction = replace(reconstruction, evidence=torch.where(
                    has_meaning[None, ..., None], reconstruction.evidence, field.evidence))
            scored = model.reverse(model.conceptualSpace.subspace.carrier_like(),
                                   field=said_at(model, reconstruction))
            result._reconstruction_percepts = scored._reconstruction_percepts
            result._reconstruction_amounts = scored._radix_activity.amounts
        return result


def object_identity(owner, reference):
    """Follow an owned reference to its object; coordinates never name it."""
    seen = set()
    store = owner._closed_clause_store()
    while reference is not None and reference not in seen:
        seen.add(reference)
        if reference[0] == 'sym':
            return reference[1]
        if reference[0] == 'bp':
            return None  # A reading is not its class; the field supplies that.
        token = owner.mtm.token_of(reference)
        entry = owner.mtm.entries.get(token)
        if entry is not None and entry.symbol is not None and not entry.pending:
            return entry.symbol
        location = store.location(reference)
        if location is None:
            return None
        meaning = store.meaning_of(location)
        roles = meaning.role_mask_flags()
        if sum(roles) != 1:
            return None
        reference = meaning.role_refs[roles.index(True)]
    return None


def symbol_references(owner, references, like):
    """``(symbols, words)``: for each object, the address of its symbol, and
    for each symbol the address of the other concept it holds, the object's
    witnessed word. A symbol is its object's pass-through: a second address
    of the same reference. Direct references keep zero in both, and an
    object without a unique word has ``-1`` for its symbol: it has no
    symbol to take and is not said as it stands."""
    symbols, words = [0] * len(references), [0] * len(references)
    addresses = {ref: i for i, ref in enumerate(references)}

    def address(reference):
        references.append(reference)
        symbols.append(0)
        words.append(0)
        return len(references) - 1
    for index, ref in enumerate(tuple(references)[1:], 1):
        obj = object_identity(owner, ref)
        if obj is None or obj in owner.definitions.word_ids or owner.interpret.no_object(obj):
            continue
        word = owner.word_concept_of_object(obj)
        if word is None:
            symbols[index] = -1
            continue
        spelling = ('sym', word)
        if spelling not in addresses:
            addresses[spelling] = address(spelling)
        symbols[index] = address(ref)
        words[symbols[index]] = addresses[spelling]
    return like.new_tensor(symbols), like.new_tensor(words)


def _terminal_rows(selected, active, scalar, emitted, places, naming_rows):
    """Cross into the Python lexical inventory once for the whole walk."""
    empty = selected.new_zeros(())
    starts, placed = places if places is not None else (empty, empty)
    naming = empty if naming_rows is None else naming_rows.reshape(-1, 1)
    columns = (selected, active, scalar, emitted, starts, placed, naming)
    return torch.stack([value.to(selected).expand_as(selected) for value in columns], -1).tolist()


def _form_strength(words, bank, chosen, ordinary):
    """Read selected form amplitudes together, retaining the two gradient paths."""
    width = bank.meaning_start or bank.codes.shape[-1]
    form = bank.codes[..., :width].gather(1, chosen[..., None].expand(-1, -1, width))
    # An unused candidate (padding, scalar or reference) must not introduce
    # a nonfinite derivative through a zero denominator in the other branch.
    form = form.masked_fill(~ordinary[..., None], 0.)
    leaf = words[..., :width].masked_fill(~ordinary[..., None], 0.)
    energy = form.square().sum(-1).clamp_min(torch.finfo(form.dtype).tiny)
    amplitude = (leaf * form).sum(-1) / energy
    return torch.where(ordinary, amplitude.to(words), 1.)


def generated(model, words, counts, truncated, bank, trace, *, when=None, references=(), depths=None,
              places=None, delimiters=None, naming_rows=None):
    """The walk's leaves ``words`` ``[B, W, D]`` as a field of terminals.
    ``places`` (``starts`` ``[B, W]``, ``placed`` ``[B, W]``), where
    given, are each placed leaf's own start (a reconstruction's, from the
    row of the word read), its extent the length of the form it is said
    by; the other words are said in turn at a cursor. ``delimiters``
    ``[B, W + 1, R]``, where given, are the runs held before the first
    terminal and after each (percept rows, ``-1`` past the last): each unit
    is said, in order, after the terminal it follows, by its own spelling."""
    from SentenceUnderstanding import readback_scores
    owner = model._concept_owner()
    B, W, D = words.shape
    neutral = torch.ones_like(bank.weights)
    valid = bank.terminal_valid
    scores = torch.stack([readback_scores(words[:, w], bank.codes, neutral,
        percept_width=bank.percept_width, meaning_start=bank.meaning_start) for w in range(W)], 1)
    scores = scores.masked_fill(~valid[:, None], -torch.inf)
    best = valid[:, None] & scores.eq(scores.amax(-1, keepdim=True))
    # Priming adds graded evidence among the best; what is still equal is a draw.
    from FieldReverse import drawn
    chosen = drawn(bank.weights[:, None].expand_as(scores).masked_fill(~best, -torch.inf))
    selected = bank.rows.gather(1, chosen)
    emitted = torch.arange(W, device=words.device)[None] < counts[:, None]
    active = emitted & valid.any(-1)[:, None]
    from FieldProjection import extend
    orders = [[0] * W for _ in range(B)]
    for b, terminals in enumerate(references):
        for w, reference in enumerate(terminals[:W]):
            if reference is not None:
                orders[b][w] = max(0, owner._concept_source_order(reference))
    orders = selected.new_tensor(orders)
    emitted_points = words * emitted[..., None]
    extension_field, field = extend(owner, emitted_points, order=orders, with_wholes=True)
    scalar = torch.zeros_like(active)
    if hasattr(owner, 'basic_percepts'):
        from ScalarPercepts import bare
        scalar = bare(owner, words)
    # Only full percept membership names a bare reading. Partial support
    # outside every collection supplies no word; ties keep inventory order.
    terminals = _terminal_rows(selected, active, scalar, emitted, places, naming_rows)
    said = [[None] * W for _ in range(B)]
    # Lexical identity, start, end, active, ordinary form, anchored.
    layout = [[[-1, 0, 0, 0, 0, 0] for _ in range(W)] for _ in range(B)]
    held = None if delimiters is None else delimiters.tolist()
    spelled = None if held is None else model.perceptualSpace.percept_store.inverse_table
    spoken = (None if held is None else
              [[[(-1, -1)] * delimiters.shape[-1] for _ in range(W + 1)] for _ in range(B)])
    def say(b, gap, cursor):
        # A delimiter is a percept with no concept row, said at the cursor.
        for k, row in enumerate(held[b][gap] if held is not None else ()):
            if row < 0:
                break
            spoken[b][gap][k] = [row, cursor]
            cursor += len(spelled[row])
        return cursor
    named_percepts = [[] for _ in range(B)]
    scalar_field = None
    for b, terminals_b in enumerate(terminals):
        cursor = say(b, 0, 0)
        for w, (chosen_row, available, bare_value, present, start, placed, naming) in enumerate(terminals_b):
            if not present:
                break
            reference = references[b][w] if references else None
            ordinary = reference is None and not bare_value
            if ordinary:
                if not available:
                    continue
                row = chosen_row
                identity = owner.concept_id_at_row(row)
            else:
                if reference is None:
                    if scalar_field is None:
                        # The inventory checks full positive membership on
                        # the host. Transfer those bits once per scalar batch.
                        from types import SimpleNamespace
                        scalar_field = SimpleNamespace(
                            concept_ids=field.concept_ids.cpu(),
                            evidence=(field.evidence[..., :1].detach() >= 1.).cpu())
                    eligible = owner.interpret.recognized_objects(scalar_field, batch=b, position=w)
                    identity = eligible[0] if eligible else None
                else:
                    identity = object_identity(owner, reference)
                row = None if identity is None else owner._concept_row_of(identity)
            raw = None if row is None else owner.word_surface_for_row(row)
            if raw is None:
                continue
            word = (identity if identity in owner.definitions.word_ids or owner.interpret.no_object(identity)
                    else owner.interpret.reverse(identity))
            if not ordinary:
                reference = reference if reference is not None else ('sym', identity)
                said[b][w] = reference
            if not placed:
                start = cursor
            end = start + len(raw)
            anchored = False
            if reference is not None and (reference == ('sym', word) or naming):
                # The grammar emitted an identified name. Supply the percepts
                # of that spelling to the same native writer that says a delimiter.
                radix = model.perceptualSpace.percept_store
                form = radix.get_id(raw)
                if form is not None:
                    named_percepts[b].append((form, start))
                    anchored = True
                else:
                    units = [radix.get_id(bytes([v])) for v in raw]
                    if all(unit is not None for unit in units):
                        named_percepts[b].extend((unit, start + i) for i, unit in enumerate(units))
                        anchored = True
            layout[b][w] = [word, start, end, 1, ordinary, anchored]
            # Place a held delimiter after the actual word. Advance the
            # sequential cursor by the widths only, even for a placed word.
            cursor += len(raw) + (say(b, w + 1, end) - end)
    recorded = selected.new_tensor(layout)
    lexical, where = recorded[..., 0], recorded[..., 1:3].contiguous()
    active, ordinary, anchored = recorded[..., 3:].bool().unbind(-1)
    strength = _form_strength(words, bank, chosen, ordinary)
    spoken = None if spoken is None else torch.tensor(spoken, device=words.device).flatten(1, 2)
    wires = None
    if when is None:
        tick = model.present()
        when = selected.new_tensor((tick, tick + 1))[None, None]
    when = when.to(device=words.device).expand(B, W, 2)
    # Spelling supplies the coordinates. The emitted points and their
    # conceptual activations are the ones already read during recognition.
    field = replace(field, where=where, when=when)
    # A terminal has selected one spelling. Re-stimulating its word code and
    # expanding its types would add sibling words to that spelling. Read the
    # selected lexical identity's own percepts through the common inverse;
    # the stimulated semantic field above still measures what was said.
    presence = field.concept_ids[:, None, None].eq(lexical[None]) & active[None]
    realization = ConceptualField(field.concept_ids,
        torch.stack((presence * strength[None], torch.zeros_like(presence).to(words)), -1),
        where, when, None)
    lexical_field = realization
    # Order-zero evidence is a charted Sigma reading. A unit lexical
    # strength describes the presence of the word's percept, not a unit
    # reading after the Sigma. With small learned weights the latter
    # would invert to an arbitrarily large presence and saturate spelling.
    if hasattr(owner, 'basic_percepts'):
        ids = field.concept_ids if scalar_field is None else scalar_field.concept_ids
        coordinates = {int(cid): index for index, cid in enumerate(ids.tolist())}
        sources = []
        for cid in sorted({slot[0] for row in layout for slot in row}):
            percept = owner.basic_percepts.words.get(cid)
            if percept is not None and cid in coordinates:
                row = owner.concept_of_basic_percept(percept)
                if row is not None:
                    sources.append((cid, percept, row))
        if sources:
            names, inputs, rows = zip(*sources)
            lanes = lexical[None].eq(lexical.new_tensor(names)[:, None, None]) * strength[None]
            paired = torch.stack((lanes, torch.zeros_like(lanes)), -1)
            read = owner.order_zero_field(paired, inputs, rows)
            seats = lexical.new_tensor([coordinates[cid] for cid in names])
            realization = replace(realization,
                evidence=realization.evidence.index_copy(0, seats, read.to(realization.evidence)))
    from Extension import generated as extend_generated, stored_field
    # A spelling identifies a word; it cannot replace the generated point's
    # live meaning in the percept reconstruction cost. Both reads use the
    # same native inverse, with no further answer derivation or grammar walk.
    extension_field = replace(extension_field, where=where, when=when)
    reconstruction = stored_field(owner, extension_field)
    width = bank.meaning_start or bank.percept_width or D
    has_spelling = words[..., :width].detach().ne(0).any(-1) | scalar
    if references:
        has_spelling = has_spelling | torch.tensor(
            [[ref is not None for ref in row] for row in references], device=words.device)
    # A point without a form or an object reference is said through the
    # ordinary inverse of its extension, including its declared members.
    ids = torch.cat((realization.concept_ids, reconstruction.concept_ids)).unique(sorted=True)
    def align(value):
        evidence = value.evidence.new_zeros(len(ids), *value.evidence.shape[1:])
        evidence[torch.searchsorted(ids, value.concept_ids)] = value.evidence
        return evidence
    semantic = align(reconstruction)
    def emitted(value):
        return torch.where(has_spelling[None, ..., None], align(value), semantic)
    evidence = emitted(lexical_field)
    native = None if realization is lexical_field else emitted(realization)
    surface_spoken = spoken
    if any(named_percepts):
        count = max(map(len, named_percepts))
        named = selected.new_tensor([row + [(-1, -1)] * (count - len(row)) for row in named_percepts])
        surface_spoken = named if spoken is None else torch.cat((spoken, named), 1)
        evidence = evidence.masked_fill(anchored[None, ..., None], 0.)
        if native is not None:
            native = native.masked_fill(anchored[None, ..., None], 0.)
    realization = ConceptualField(ids, evidence, where, when, None, wires, surface_spoken)
    reconstruction = replace(reconstruction, concept_ids=ids, evidence=semantic, said=spoken)
    if wires is not None:
        reconstruction = replace(reconstruction, wires=wires)
    if depths is None:
        raise ValueError('an emitted field requires the native generate walk root count')
    emitted_references = tuple(tuple(said[b][w] if said[b][w] is not None else
        references[b][w] if references else None for w in range(W)) for b in range(B))
    extension, field = extend_generated(model,trace[0],counts,depths,field,emitted_references,
                                    lexical_field=lexical_field)
    return Generated(words, counts, truncated, bank, trace, field, tuple(map(tuple, said)),
                     realization, extension, reconstruction,
                     None if native is None else replace(realization, evidence=native))
