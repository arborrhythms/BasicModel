"""Open references travel with ordinary meanings, never a planner stack."""
from dataclasses import replace
import torch


def bindings(meaning):
    value = meaning.bindings
    if all(isinstance(item, tuple) and len(item) == 2 and isinstance(item[0], str)
           for item in value):
        return dict(value)
    return {'_original_bindings': value} if value else {}


def evidence_pair_raw(meaning):
    ev_t = getattr(meaning, '_evidence_pair_t', None)
    if ev_t is not None:
        return (ev_t[0], ev_t[1])
    return tuple(bindings(meaning).get('_evidence_pair', (0., 0.)))


def evidence_pair(meaning):
    ev_t = getattr(meaning, '_evidence_pair_t', None)
    if ev_t is not None:
        cached = meaning.__dict__.get('_evidence_pair_host')
        if cached is not None:
            return cached
        vals = tuple(float(x) for x in ev_t.detach().tolist())
        object.__setattr__(meaning, '_evidence_pair_host', vals)
        return vals
    return tuple(bindings(meaning).get('_evidence_pair', (0., 0.)))


def _declared_slots(data, named, declared=None):
    result = []
    forward_roles = {role for role, _ in data.get('_forward_references', ())}
    raw_declared = data.get('_open_references', ()) if declared is None else declared
    for kind, role in raw_declared:
        # Old checkpoints may retain the retired evidence annotation. It
        # denotes ignorance, never a free variable or something bind fills.
        if kind == 'evidence':
            continue
        if kind not in ('referent', 'relation'):
            raise ValueError('unknown open-reference kind')
        if role not in (0, 1, 2):
            raise ValueError('an open role must name a canonical row slot')
        elif (not named[role] or role in forward_roles or
              (data.get('_chain_view') and (kind, role) not in data.get('_bound_roles', ()))):
            # A structural address to an anonymous constituent is still the
            # raw pending site. Its refined working read clears the forward
            # marker; an address alone does not assert a successful bind.
            result.append((kind, role))
    return result


def resident_roles(meanings):
    """Return occupied and open [nodes, 3] masks without inspecting device values.

    A chain has explicit binding sites. For a declared relation a missing
    name is a hole. An untyped frame needs at least two occupied roles
    before it can imply a hole. An occupied placeholder can still be open.
    """
    occupied = torch.stack([m.role_mask for m in meanings])
    rows = []
    for m in meanings:
        named = tuple(ref is not None for ref in m.role_refs)
        data = bindings(m)
        declared = _declared_slots(data, named)
        implicit = not data.get('_chain_view')
        rows.append((*named, *(any(role == i for _, role in declared) for i in range(3)),
                     implicit and m.sentence_kind == 'relation',
                     implicit and m.sentence_kind is None))
    schema = occupied.new_tensor(rows)
    named, explicit = schema[:, :3], schema[:, 3:6]
    relation = schema[:, 6:7]
    inferred = schema[:, 7:8] & (occupied.sum(-1, keepdim=True) > 1)
    missing = ~occupied | (named.any(-1, keepdim=True) & ~named)
    return occupied, explicit | (relation & ~named) | (inferred & missing)


def open_slots(meaning, *, declared=None, selected=None):
    """An omitted relational operand is open even without an annotation.

    A fused idea has one role. A relational row has three roles, including
    the ones still to be filled; its occupancy is part of the contract.
    An annotation cannot preserve an already filled reference.
    """
    from Meaning import ConceptualMeaning

    is_meaning = isinstance(meaning, ConceptualMeaning)
    if declared is None and selected is None and is_meaning:
        cached = meaning.__dict__.get('_open_slots_default')
        if cached is not None:
            return cached

    if selected is None:
        named = tuple(ref is not None for ref in meaning.role_refs)
        any_named = any(meaning.role_refs)
    else:
        # A not-yet-written clause carries its chosen native references.
        # Only their presence on occupied operands enters this read.
        slots = tuple(ref not in (-1, 0) for ref in selected)
        occupied = meaning.role_mask.tolist() if any(slots) else slots
        named = tuple(present and live for present, live in zip(slots, occupied, strict=True))
        any_named = any(named)
    data = bindings(meaning)
    result = _declared_slots(data, named, declared)
    if not data.get('_chain_view') and not all(named):
        # A named role is occupied by construction. For a declared relation
        # the unnamed sites are exactly its holes, independent of their value.
        holes = ()
        if meaning.sentence_kind == 'relation' or (meaning.sentence_kind is None and sum(named) >= 2):
            holes = (role for role in range(3) if not named[role])
        elif meaning.sentence_kind is None:
            mask = meaning.role_mask.tolist()
            if sum(mask) > 1:
                holes = (role for role in range(3) if not mask[role] or (any_named and not named[role]))
        for role in holes:
            result.append(('relation' if role == 1 else 'referent', role))
    out = tuple(dict.fromkeys(result))
    if declared is None and selected is None and is_meaning:
        object.__setattr__(meaning, '_open_slots_default', out)
    return out


def unresolved_operands_match(pattern, candidate):
    """An unresolved fixed operand is usable only by its exact reference."""
    unresolved = bindings(candidate).get('_unresolved_operands', ())
    if not unresolved:
        return True
    from Meaning import ConceptualMeaning
    mask_flags = (pattern.role_mask_flags() if isinstance(pattern, ConceptualMeaning)
                  else tuple(bool(x) for x in pattern.role_mask.tolist()))
    free = {role for kind, role in open_slots(pattern) if kind != 'evidence'}
    return all(role in free or not mask_flags[role]
               or pattern.role_refs[role] == reference
               for role, reference in unresolved)


def has_open_slots(meaning):
    """The structural fact; the chooser separately decides whether to think."""
    return bool(open_slots(meaning))


def conclude_exhausted(meaning):
    """A source-supported forward name becomes a provisional individual.

    This constructs only a trial-local constituent. The kept episode writes
    that individual through the ordinary LTM writer; a rejected trial has
    no durable allocation. A region without source evidence remains open.
    """
    # A closed answer already owns its checked proof. The source question's
    # ignorance is relevant only while we are trying to fill a reference.
    if not open_slots(meaning):
        return meaning
    src_t = getattr(meaning, '_source_evidence_t', None)
    if src_t is not None:
        src = tuple(float(x) for x in src_t.detach().tolist())
    else:
        src = tuple(bindings(meaning).get('_source_evidence', evidence_pair(meaning)))
    if src == (0., 0.):
        return with_slots(meaning, open_slots(meaning), pair=(0., 0.), source_evidence=(0., 0.))
    from Meaning import ConceptualMeaning
    refs, children = list(meaning.role_refs), list(meaning.constituents)
    mask = meaning.role_mask.clone()
    data = bindings(meaning)
    records = data.get('_formation_records', ())
    filled = []
    for kind, role in open_slots(meaning):
        if kind != 'referent':
            continue
        provenance = tuple(record for record in records if dict(record).get('role') == role)
        child = with_slots(ConceptualMeaning.from_description(meaning.roles[role]), (),
                           pair=evidence_pair_raw(meaning))
        child_data = bindings(child)
        child_data.update(_producing_operation='mint', _formation_records=provenance,
                          _formation_reason='search_exhausted')
        refs[role] = ('constituent', len(children))
        mask[role] = True
        children.append(replace(child, bindings=child_data))
        filled.append((kind, role))
    if filled:
        # Trial scoring precedes the kept write. The provisional individual
        # already fills this variable here, irrespective of its evidence.
        data['_bound_roles'] = tuple(dict.fromkeys((*data.get('_bound_roles', ()), *filled)))
    data['_forward_references'] = tuple(item for item in data.get('_forward_references', ())
                                         if refs[item[0]] is None)
    return with_slots(replace(meaning, role_refs=tuple(refs), role_mask=mask, bindings=data,
                             constituents=tuple(children)), open_slots(meaning))


def _two_floats(pair):
    if torch.is_tensor(pair):
        vals = pair.detach().tolist()
        return (float(vals[0]), float(vals[1])) if isinstance(vals, list) and len(vals) == 2 else tuple(float(x) for x in vals)
    if isinstance(pair, (tuple, list)) and len(pair) == 2:
        a, b = pair
        ta, tb = torch.is_tensor(a), torch.is_tensor(b)
        if ta and tb:
            if a.device == b.device and a.device.type != 'cpu':
                vals = torch.stack((a.detach().float(), b.detach().float())).tolist()
                return (float(vals[0]), float(vals[1]))
            return (float(a.detach().item() if a.device.type != 'cpu' else a),
                    float(b.detach().item() if b.device.type != 'cpu' else b))
        if ta:
            return (float(a.detach().item() if a.device.type != 'cpu' else a), float(b))
        if tb:
            return (float(a), float(b.detach().item() if b.device.type != 'cpu' else b))
        return (float(a), float(b))
    return tuple(float(x) for x in pair)


def _pack_evidence_tensor(pair, msg):
    from HostReads import free
    from Meaning import _owned_metadata, require_sentence_tensor
    if _owned_metadata.get() is None:
        return None
    if torch.is_tensor(pair):
        if pair.ndim != 1 or pair.shape[0] != 2:
            raise ValueError(msg)
        if free(pair):
            return None
        t = pair.detach().to(dtype=torch.float32)
    elif isinstance(pair, (tuple, list)):
        if len(pair) != 2:
            raise ValueError(msg)
        a, b = pair
        ta, tb = torch.is_tensor(a), torch.is_tensor(b)
        dev = a.device if ta and not free(a) else (b.device if tb and not free(b) else None)
        if dev is None:
            return None
        t = torch.stack((
            a.detach().to(device=dev, dtype=torch.float32) if ta else torch.tensor(float(a), device=dev, dtype=torch.float32),
            b.detach().to(device=dev, dtype=torch.float32) if tb else torch.tensor(float(b), device=dev, dtype=torch.float32),
        ))
    else:
        return None
    require_sentence_tensor(torch.isfinite(t).all() & (t >= 0.).all() & (t <= 1.).all(), msg)
    return t


def slot_bindings(meaning, slots, *, pair=None, source_evidence=None):
    data = bindings(meaning)
    data['_open_references'] = tuple(dict.fromkeys(slot for slot in slots if slot[0] != 'evidence'))
    if pair is not None:
        values = _two_floats(pair)
        if len(values) != 2 or any(not 0 <= x <= 1 for x in values):
            raise ValueError('thought evidence requires two independent poles in [0,1]')
        data['_evidence_pair'] = values
    if source_evidence is not None:
        values = _two_floats(source_evidence)
        if len(values) != 2 or any(not 0 <= x <= 1 for x in values):
            raise ValueError('source evidence requires two independent poles in [0,1]')
        data['_source_evidence'] = values
    return data


def with_slots(meaning, slots, *, pair=None, source_evidence=None):
    pair_t = ...
    src_t = ...
    clean_pair = pair
    clean_src = source_evidence
    drop_ev = drop_src = False
    if pair is not None:
        packed = _pack_evidence_tensor(pair, 'thought evidence requires two independent poles in [0,1]')
        if packed is not None:
            pair_t = packed
            clean_pair = None
            drop_ev = True
        else:
            pair_t = None
    if source_evidence is not None:
        packed_s = _pack_evidence_tensor(source_evidence, 'source evidence requires two independent poles in [0,1]')
        if packed_s is not None:
            src_t = packed_s
            clean_src = None
            drop_src = True
        else:
            src_t = None
    data = slot_bindings(meaning, slots, pair=clean_pair, source_evidence=clean_src)
    if drop_ev:
        data.pop('_evidence_pair', None)
    if drop_src:
        data.pop('_source_evidence', None)
    return meaning.annotated(bindings=data, _evidence_pair_t=pair_t, _source_evidence_t=src_t)


def validate_local_references(meaning):
    """Check each meaning's local table before a filling can escape.

    Children own their own tables. Sharing a child is valid; a cycle, malformed
    address or out-of-range local address is a construction error.
    """
    seen, active = set(), set()

    def visit(value):
        if id(value) in active or len(active) > 64:
            raise ValueError('thought constituent cycle or depth limit at fill')
        if id(value) in seen:
            return
        active.add(id(value))

        def check(item):
            if isinstance(item, tuple):
                if item and item[0] == 'constituent':
                    if (len(item) != 2 or type(item[1]) is not int
                            or not 0 <= item[1] < len(value.constituents)):
                        raise ValueError('dangling or malformed local constituent reference at fill')
                else:
                    for part in item:
                        check(part)

        for item in value.metadata().values():
            check(item)
        for child in value.constituents:
            visit(child)
        active.remove(id(value))
        seen.add(id(value))

    visit(meaning)


def fill(meaning, result, *, witnesses=(), operation=None, slots=None):
    """Bind from a checked result, retaining both poles and its provenance."""
    validate_local_references(meaning)
    evidence = result.evidence if hasattr(result, 'evidence') else result
    pair = (float(evidence.get('support_true', 0.)),
            float(evidence.get('support_false', 0.)))
    supplied = evidence.get('meaning')
    if supplied is None:
        frames = evidence.get('frames', ())
        supplied = frames[0].get('meaning') if len(frames) == 1 else None
    if supplied is not None:
        validate_local_references(supplied)
        if not unresolved_operands_match(meaning, supplied):
            return meaning
    frames = evidence.get('frames', ())
    roles, mask = meaning.roles.clone(), meaning.role_mask.clone()
    references = list(meaning.role_refs)
    children = list(meaning.constituents)
    rebased = None

    def import_reference(reference):
        nonlocal rebased
        if rebased is None:
            existing = {id(child): index for index, child in enumerate(children)}
            rebased = {}
            for index, child in enumerate(supplied.constituents):
                if id(child) not in existing:
                    existing[id(child)] = len(children)
                    children.append(child)
                rebased[index] = existing[id(child)]
        if isinstance(reference, tuple):
            if reference and reference[0] == 'constituent':
                return ('constituent', rebased[reference[1]])
            return tuple(import_reference(item) for item in reference)
        return reference

    for kind, role in open_slots(meaning):
        if slots is not None and (kind, role) not in slots:
            continue
        if supplied is not None and role in dict(bindings(supplied).get('_unresolved_operands', ())):
            continue
        operand = evidence.get('answer_operand')
        if operand is not None:
            # Extend returned this operand, not the whole witnessing row.
            # A plural set is an ordinary local idea constituent; it must
            # not borrow that row's occurrence as its own identity.
            if operand.role_refs[0] is not None:
                references[role] = import_reference(operand.role_refs[0])
            else:
                references[role] = ('constituent',len(children))
                children.append(operand)
            roles[role], mask[role] = operand.roles[0], True
        elif supplied is not None and supplied.role_refs[role] is not None:
            references[role] = import_reference(supplied.role_refs[role])
            roles[role], mask[role] = supplied.roles[role], supplied.role_mask[role]
        elif (supplied is not None and len(frames) == 1
              and bool(supplied.role_mask[role])):
            # A fused one-slot row names itself. It need not pretend its
            # occurrence address is a conceptual-space allocation.
            if int(supplied.role_mask.sum()) == 1:
                references[role] = import_reference(frames[0]['occurrence'])
            roles[role], mask[role] = supplied.roles[role], supplied.role_mask[role]
        elif (evidence.get('reference') is not None
              and torch.is_tensor(evidence.get('binding_value', evidence.get('value')))):
            references[role] = evidence['reference']
            value = evidence.get('binding_value', evidence.get('value')).to(roles)
            width = min(value.shape[-1], roles.shape[-1])
            # An unminted LTM0 candidate can answer only at its retained
            # width. The rest remains the current working request, never a
            # reconstruction of lost occurrence structure.
            roles[role, :width], mask[role] = value[:width], True
    data = bindings(meaning)
    filled_roles = tuple((kind, role) for kind, role in open_slots(meaning)
                         if kind != 'evidence' and references[role] is not None)
    if filled_roles:
        data['_bound_roles'] = tuple(dict.fromkeys((*data.get('_bound_roles', ()), *filled_roles)))
        if '_forward_references' in data:
            data['_forward_references'] = tuple(item for item in data['_forward_references']
                                                 if references[item[0]] is None)
    data['_thought_witnesses'] = tuple(dict.fromkeys((*data.get('_thought_witnesses', ()),
                                                   *witnesses)))
    if operation is not None:
        data['_producing_operation'] = operation
    if evidence.get('evidence_kind') is not None:
        data['_evidence_kind'] = evidence['evidence_kind']
    updated = replace(meaning, roles=roles, role_mask=mask,
                      role_refs=tuple(references), constituents=tuple(children), bindings=data)
    if '_pending' in data:
        data['_pending'] = bool(open_slots(updated))
        updated = replace(updated, bindings=data)
    validate_local_references(updated)
    old = evidence_pair_raw(meaning)
    if any(torch.is_tensor(x) for x in (*old, *pair)):
        dev = next((x.device for x in (*old, *pair) if torch.is_tensor(x)), meaning.roles.device)
        t_old = torch.stack([
            x.detach().to(device=dev, dtype=torch.float32) if torch.is_tensor(x)
            else torch.tensor(float(x), device=dev, dtype=torch.float32)
            for x in old
        ])
        t_new = torch.stack([
            x.detach().to(device=dev, dtype=torch.float32) if torch.is_tensor(x)
            else torch.tensor(float(x), device=dev, dtype=torch.float32)
            for x in pair
        ])
        merged_pair = torch.maximum(t_old, t_new)
    else:
        merged_pair = (max(old[0], pair[0]), max(old[1], pair[1]))
    return with_slots(updated, open_slots(meaning), pair=merged_pair)


def from_closing(meaning, *, evidence=(0., 0.), unresolved=False):
    """The binder's missing reference, not punctuation, defines questionhood."""
    slots = list(open_slots(meaning))
    if unresolved:
        slots.extend(('relation' if role == 1 else 'referent', role)
                     for role in range(3) if bool(meaning.role_mask[role])
                     and meaning.role_refs[role] is None)
    data = slot_bindings(meaning, slots, pair=evidence)
    data['_source_evidence'] = tuple(evidence)
    return replace(meaning, bindings=data)


def closing_question(meaning, clause, parsed=None, program=None, *, store=None, written_rows=None,
                     retained=None):
    """Preserve a binder's nulls, including a lexical idea with no referent.

    Numerical ideas are already their own conceptual contents. A filled
    reference remains closed independently of the surface form.
    """
    # The numerical journal has not installed its canonical role references.
    # Its selected native/child refs, rather than those temporary nulls,
    # determine whether the operation actually left an operand unfilled.
    index = None if written_rows is None else written_rows.get(id(clause))
    if index is None and retained is not None and not open_slots(clause.meaning, selected=clause.refs):
        # Training writes no clause row, but the kept tree has its head. A
        # closed sentence is that retained idea, not the parser's working
        # roles. The head does not record an open reference: an open clause
        # still asks from its own slots.
        index = retained[0]
    if isinstance(index, tuple) and index[:1] == ('sym',) and not store.parts.contains(index[1]):
        return None  # a referenced concept is not a second sentence entry
    written_meaning = ('meaning', id(clause))
    # The live close keeps the parser's working roles. They are a relation's
    # or an open binder's; a closed idea asks from the row that holds it.
    closed_idea = (clause.relation is None and type(index) is int
                   and not open_slots(clause.meaning, selected=clause.refs))
    if written_rows is not None and written_meaning in written_rows and not closed_idea:
        committed = written_rows[written_meaning]
    elif retained is not None and index == retained[0]:
        committed = retained[1]
    else:
        committed = None if store is None or index is None else store.raw_meaning_of(index)
    if committed is not None:
        # At this boundary the chosen open formation still owns its binder.
        # The row now closing cannot use its own complement to suppress that
        # episode. Other retained witnesses still resolve it normally.
        committed = store.read_reference_bindings(index, committed, exclude=(index,))
    clause_open = (open_slots(committed) if committed is not None
                   else open_slots(clause.meaning, selected=clause.refs))
    if not clause_open:
        # A headed outer phrase does not close a reference left in one of
        # its completed constituents. Ask on that existing inner row.
        for child in clause.children:
            nested = closing_question(child.meaning, child, store=store, written_rows=written_rows)
            if nested is not None and has_open_slots(nested):
                # An enclosing assertion contains the unresolved operand; it
                # is not independent evidence for that operand's referent.
                # Keep both current handles when a relation also has an
                # occurrence beside its Part edge.
                data = bindings(nested)
                excluded = list(data.get('_query_exclude', ()))
                if committed is not None:
                    excluded.append(store.occurrence_of(index))
                occurrence = (None if written_rows is None else
                    written_rows.get(('occurrence', id(clause))))
                if occurrence is not None:
                    excluded.append(occurrence)
                # The inner operand does not carry independent source
                # authority. Its enclosing close supplies that authority,
                # just as for a direct root hole.
                data.update(_query_exclude=tuple(dict.fromkeys(excluded)),
                            _source_evidence=tuple(clause.evidence))
                nested = with_slots(replace(nested, bindings=data),
                    open_slots(nested), pair=clause.evidence)
                # Inheriting the source's authority can close an unsupported
                # region without filling any role. Only a remaining question
                # belongs in the completed field; inspect other children too.
                if has_open_slots(nested):
                    return nested
    source = parsed if parsed is not None else meaning
    if committed is not None:
        # The committed row supplies the canonical references.
        source = committed
    if (committed is None and parsed is not None and parsed is not meaning
            and (parsed.role_refs != meaning.role_refs or parsed.constituents != meaning.constituents)
            and torch.equal(parsed.roles, meaning.roles) and torch.equal(parsed.role_mask, meaning.role_mask)):
        source = replace(source, role_refs=meaning.role_refs, constituents=meaning.constituents)
    slots = list(dict.fromkeys((*open_slots(source), *clause_open)))
    if clause_open:
        refs = list(source.role_refs)
        for kind, role in clause_open:
            if kind != 'evidence':
                refs[role] = None
        data = bindings(source)
        data['_forward_references'] = bindings(clause.meaning).get('_forward_references', ())
        data['_reference_sites'] = bindings(clause.meaning).get('_reference_sites', ())
        source = replace(source, role_refs=tuple(refs), bindings=data)
    forms = () if program is None else (program.lexical_forms or ())
    lexical = any(isinstance(word, (str, bytes)) and word for word in forms)
    if lexical and committed is None and clause.relation is None and clause.refs[0] in (-1, 0):
        source = replace(source, role_refs=(None, *source.role_refs[1:]))
        slots.append(('referent', 0))
    pair = evidence_pair(committed) if committed is not None else clause.evidence
    # Resolve the declared slots against the actual operands before making
    # the owned question. Evidence and provenance edit only its bindings.
    data = slot_bindings(source, open_slots(source, declared=slots), pair=pair)
    data['_source_evidence'] = tuple(pair)
    event = None
    if committed is not None:
        data['_query_occurrence'] = store.occurrence_of(index)
        data['_source_evidence'] = tuple(clause.evidence)
        from TimelineRead import request
        event = request(clause, written_rows, store)
        if event is not None:
            data['_query_event'] = event
    result = source.annotated(extension=meaning.extension, bindings=data)
    if event is not None and clause.identity.get('case_value') is not None:
        from TimelineRead import phase_request
        result = phase_request(result, clause.identity['case_value'])
    return result
