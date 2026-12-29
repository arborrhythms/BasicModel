"""Serial ideas addressed by their thought-step .when in constructed STM.

Sentence and thought ideas share the model clock and RowTime ladder. A new
deposit advances it once; reads and updates keep the original address.
"""
from dataclasses import replace
import torch
from architecture import WHERE_WIRES


from Memory import ParseFrontier as chunks
from ThoughtReferences import bindings, evidence_pair, evidence_pair_raw, open_slots, with_slots


def _next_when(stm, row):
    model = stm._time_owner()
    if model is None:
        raise RuntimeError('thought time requires its live model clock')
    model._advance_when_time()
    fn = getattr(model, 'present_code_host', None)
    return fn() if fn is not None else tuple(model.present_code().tolist())


def attach(memory, stm):
    if stm is None:
        raise ValueError('thinking requires the constructed STM owner')
    memory._thought_stm = stm


def _index_with_slot(stm, when, row):
    state = stm.state
    index = chunks.locate(state, when, band=chunks.WHEN)
    stamps = state[chunks.WHEN][row]
    live = (state[chunks.READ][row] > 0) & (stamps == stamps.new_tensor(when)).all(-1)
    from Meaning import require_sentence_tensor
    require_sentence_tensor(live.sum() <= 1, 'multiple thought chunks occupy the same .when address')
    require_sentence_tensor(live.any(), 'thought chunk is absent at its .when address')
    # The semantic view already owns its physical seat. Verify that the
    # device address still names that seat before using the view. A time
    # reused by a different tree node cannot inherit a thought's metadata.
    for slot, item in enumerate(stm._thought_contents[row]):
        if item is not None and item[0] == tuple(when):
            require_sentence_tensor(live[slot], 'thought chunk has no retained semantic reference')
            return index, slot
    raise ValueError('thought chunk has no retained semantic reference')


def resident_views(stm, row):
    """Keep seat validity on device until the consumer chooses its operands."""
    live_items = [(index, item) for index, item in enumerate(stm._thought_contents[row]) if item is not None]
    if not live_items:
        return (), None
    state = stm.state
    stamps = state[chunks.WHEN][row]
    indices = state[chunks.READ].new_tensor([i for i, _ in live_items], dtype=torch.long)
    expected = stamps.new_tensor([item[0] for _, item in live_items])
    matched = ((state[chunks.READ][row].index_select(0, indices) > 0)
               & (stamps.index_select(0, indices) == expected).all(-1))
    return live_items, matched


def _premise(stm, row, item):
    slot, (when, view) = item
    meaning = view.read()
    return when, with_slots(meaning, open_slots(meaning),
                            pair=stm.state[chunks.TRUTH][row, slot])


def held(stm, row):
    """Serial readers need only live semantic views, never evicted ones."""
    items, matched = resident_views(stm, row)
    if not items:
        return ()
    return tuple(_premise(stm, row, item)
                 for item, live in zip(items, matched.tolist(), strict=True) if live)


def focused_points(stm, row):
    """Point proposals can use a masked seat even after its time was reused.

    Retrieval frames and implication rules also supply typed witnesses and
    exclusions. Those still need their variable-length semantic view.
    """
    items, matched = resident_views(stm, row)
    if not items:
        return (), None
    for _, (_, view) in items:
        if view.generation != view.store.generation:
            return None
    premises = tuple(_premise(stm, row, item) for item in items)
    for _, value in premises:
        data = bindings(value)
        if (value.sentence_kind != 'idea' or any(value.role_refs)
                or data.get('_rule_row') or data.get('_intuition_terms')
                or data.get('_evidence_kind') == 'retrieval'):
            return None
    return premises, matched


def recalled(stm, row, *, premises=None):
    """Recalled records are read from their live slot, never the trace copy."""
    result = []
    for when, meaning in (held(stm, row) if premises is None else premises):
        data = bindings(meaning)
        occurrence = data.get('_rule_row')
        if data.get('_evidence_kind') != 'retrieval' or occurrence is None:
            continue
        kind = data.get('_rule_kind')
        readings = ('equality',) if kind == 'equal' else ('conditional',) if kind == 'implies' else ('part',)
        result.append(dict(occurrence=occurrence, meaning=meaning,
            evidence=evidence_pair(meaning), trust=evidence_pair(meaning)[0]-evidence_pair(meaning)[1],
            time=meaning.roles.new_tensor(when),
            refs=tuple(meaning.role_refs[slot] for slot in (0, 2)
                       if meaning.role_refs[slot] is not None),
            readings=readings, temporal_witnesses=tuple(ref for ref in
                data.get('_thought_witnesses', ()) if ref != occurrence)))
    return tuple(result)


def read(stm, when, row):
    index, slot_idx = _index_with_slot(stm, when, row)
    item = stm._thought_contents[row][slot_idx]
    if item is None or item[0] != tuple(when):
        raise ValueError('thought chunk has no retained semantic reference')
    state = stm.state
    gate = torch.arange(len(index), device=index.device) == row
    pair = state[chunks.TRUTH][row, slot_idx]
    next_state = chunks.read(state, index, gate)
    stm.set_state(next_state)
    meaning = item[1].read()
    return with_slots(meaning, open_slots(meaning), pair=pair)


def put(stm, meaning, when=None, row=0, *, existing=False, point=False):
    state = stm.state
    if meaning.roles.shape[-1] != state[0].shape[-1]:
        raise ValueError('thought content differs from the constructed STM width')
    gate = torch.arange(state[0].shape[0], device=state[0].device) == row
    pair = (0., 0.) if open_slots(meaning) else evidence_pair_raw(meaning)
    # Working content is the occupied ideas' union. Relations remain references.
    value = meaning.roles.masked_fill(~meaning.role_mask[:, None], -torch.inf).amax(0).detach().to(state[0])
    truth_val = (torch.stack([
        x.detach().to(device=state[0].device, dtype=state[chunks.TRUTH].dtype)
        if torch.is_tensor(x) else state[chunks.TRUTH].new_tensor(float(x))
        for x in pair
    ]) if any(torch.is_tensor(x) for x in pair) else state[0].new_tensor(pair, dtype=state[chunks.TRUTH].dtype))
    if existing:
        index, slot_idx = _index_with_slot(stm, when, row)
        result = list(state)
        for field, member in ((chunks.BUFFER, value), (chunks.TRUTH, truth_val)):
            result[field] = chunks.write(state[field], index,
                member.expand(state[0].shape[0], *member.shape), gate)
        state = chunks.read(tuple(result), index, gate)
    else:
        if when is not None:
            raise ValueError('a new thought idea takes its .when from model time')
        _, available = chunks.allocate_chunk(state, gate)
        has_room = chunks.room(state)[row]
        items, matched = resident_views(stm, row)
        allocation = torch.stack((available[row].long(), has_room.long()))
        if items:
            allocation = torch.cat((allocation, matched.long()))
        avail_i, has_room_i, *retained = allocation.tolist()
        if avail_i < 0:
            # With every node of the tree held the new node is dropped: the
            # idea is not placed and keeps no address in STM.
            return meaning
        if not has_room_i:
            raise OverflowError('thought focus cannot exceed the constructed STM capacity')
        when = _next_when(stm, row)
        from Meaning import require_sentence_tensor
        require_sentence_tensor(chunks.locate(state, when, band=chunks.WHEN)[row] < 0,
                                'thought .when address is already occupied; use existing=True to update')
        state, _ = chunks.deposit(state, value.expand(state[0].shape[0], -1), gate,
            where=(-1.,) * WHERE_WIRES, when=when, perception=truth_val)
        slot_idx = int(avail_i)
        # The composition preceding this allocation may have replaced or
        # evicted an earlier semantic tree. Retire its view at publication,
        # before another menu tries to traverse the old pair addresses.
        if items and not all(retained):
            rows = list(stm._thought_contents)
            views = list(rows[row])
            for (slot, _), live in zip(items, retained, strict=True):
                if not live:
                    views[slot] = None
            rows[row] = tuple(views)
            stm._thought_contents = tuple(rows)
    meaning = retain(stm, meaning, when, row, slot_idx, pair=pair, point=point)
    stm.set_state(state)
    return meaning


def retain(stm, meaning, when, row, index, *, pair, point=False):
    """Keep the semantic view at a deposited slot's existing time and address."""
    data = bindings(meaning)
    data['_chunk_when'] = tuple(when)
    meaning = with_slots(meaning.annotated(bindings=data), open_slots(meaning), pair=pair)
    rows = list(stm._thought_contents)
    contents = list(rows[row])
    from ThoughtStrata import write
    working = stm._thought_stores[row].ideas_of(index, device=meaning.roles.device)
    contents[index] = (tuple(when), write(working, meaning, key=when, point=point))
    rows[row] = tuple(contents)
    stm._thought_contents = tuple(rows)
    return meaning


def begin(memory, meaning, row, *, point=False):
    stm = getattr(memory, '_thought_stm', None)
    if stm is None:
        return None
    # The incoming request has selected these resident operands. Read them
    # before allocating its focus, which can replace the least-recently read.
    for reference in dict.fromkeys(meaning.role_refs):
        if reference is not None and reference[0] == 'chunk':
            read(stm, reference[1], row)
    return bindings(put(stm, meaning, row=row, point=point)).get('_chunk_when')


def _write_serial(context, value, *, point=False):
    """Write the selected content into the episode's focus node; where the
    focus was dropped (the tree held every node) the write is dropped."""
    stm, when, row = context.stm, context.focus_when, context.row
    if stm is None:
        raise ValueError('serial write requires an open addressed focus chunk')
    if when is None:
        return value
    if bindings(value).get('_producing_operation') == 'infer' and not open_slots(value):
        # A role with no reference is named by its content alone: two
        # unnamed ideas are one proposition only where their content agrees.
        anonymous = any(filled and ref is None
                        for filled, ref in zip(value.role_mask_flags(), value.role_refs))
        alternatives = []
        matching = []
        for other_when, other in held(stm, row):
            if (other.role_refs == value.role_refs and torch.equal(other.role_mask, value.role_mask)
                    and bindings(other).get('_evidence_kind') != 'intuition'
                    and (not anonymous or torch.equal(other.roles, value.roles))):
                alternatives.append((other_when, evidence_pair(other)))
                pair = tuple(max(a, b) for a, b in zip(evidence_pair(other), evidence_pair(value)))
                value = with_slots(value, (), pair=pair)
                if other_when != when:
                    matching.append(other_when)
        value = replace(value, bindings=dict(bindings(value), _alternative_pairs=tuple(alternatives)))
        for other_when in matching:
            put(stm, value, other_when, row, existing=True)
    return put(stm, value, when, row, existing=True, point=point)


def stage(memory, result, row):
    """Recall retains a premise beside the focus; inference updates the focus."""
    from types import SimpleNamespace
    from Queries import _freeze_boundary_value, THOUGHT_EXECUTORS
    from AccessibleMind import Subsystem
    descriptor = THOUGHT_EXECUTORS[result.semantic_id]
    if descriptor.write_target is not Subsystem.SERIAL:
        return result
    value = result.evidence.get('meaning')
    if value is None:
        return result
    if (result.semantic_id == 'infer' and result.evidence.get('intuition_derivation') == ()
            and not result.evidence.get('derivation')):
        return result  # No rule fired: the focus keeps its idea.
    state = memory.thought_state(b=row)
    context = SimpleNamespace(stm=memory._thought_stm, focus_when=state.focus_when, row=row)
    evidence = dict(result.evidence)
    data = bindings(value)
    data['_evidence_kind'] = result.evidence_kind
    # Existence on a concept returns the unary description. A direct
    # LTM read instead returns the referenced clause with its own layout.
    ref = result.request.role_refs[0]
    point = (result.semantic_id == 'exist' and result.evidence_kind == 'existence'
             and (ref is None or ref[0] != 'ltm') and value.sentence_kind == 'idea')
    value = _write_serial(context, replace(value, bindings=data), point=point)
    evidence['meaning'] = value
    evidence['support_true'], evidence['support_false'] = evidence_pair_raw(value)
    if result.semantic_id == 'infer' and ('derivation' in evidence or 'intuition_derivation' in evidence):
        evidence['alternatives'] = bindings(value).get('_alternative_pairs', ())
    return replace(result, evidence=_freeze_boundary_value(evidence))
