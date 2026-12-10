"""Thinking at committed closings; source text never selects an executor."""
from dataclasses import replace
import torch

from Meaning import ConceptualMeaning
from ThoughtReferences import bindings, evidence_pair, fill, has_open_slots, open_slots, slot_bindings, with_slots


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
    if isinstance(index, tuple) and index[:1] == ('sym',) and not store.parts.contains(index[1]):
        return None  # a referenced concept is not a second sentence entry
    written_meaning = ('meaning', id(clause))
    if written_rows is not None and written_meaning in written_rows:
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


def absence(model, row, observed, image=None, *, pending=None):
    """Conceive the strongest missing symbol from omission, never from content."""
    from ThoughtStream import write
    if image is None or image.omission is None:
        return None
    if pending is None:
        raise ValueError('absence requires the closing image\'s pending expectation')
    prior = pending.prediction
    if (image.omission.shape[0] != len(prior.symbol_keys)
            or not torch.equal(image.identities, prior.symbol_ids)):
        raise ValueError('absence image and pending expectation have different symbol banks')
    # The evidence against a symbol and the omission of positive evidence are
    # different axes. Only the latter licenses this conceived absence.
    omission = image.omission[:, 0]
    index = omission.argmax()
    confidence = omission[index]
    if not bool(confidence > getattr(model, 'expectation_omission_threshold', .5)):
        return None
    roles = torch.cat((prior.symbol_keys[index:index+1], prior.roles.new_zeros(2, prior.roles.shape[-1])), 0)
    meaning = ConceptualMeaning(roles.detach(), (True, False, False),
                                polarity=False, sentence_kind='idea')
    meaning = with_slots(meaning, (), pair=(0., float(confidence)))
    data = bindings(meaning)
    data['_producing_operation'] = 'not'
    data['_thought_witnesses'] = tuple(pending.source_occurrences)
    data['_omitted_symbol'] = int(prior.symbol_ids[index])
    value = replace(meaning, bindings=data)
    path = getattr(model, '_path_thinking', None)
    if path is not None:
        path.absences.setdefault(row, []).append(value)
        return None
    return write(model, value, row=row)


def close(model, fields, *, sentence, ready, images=None, pending=None, readings=()):
    """Offer one root episode at every close, then retain its presented binding."""
    results = []
    for row in ready:
        field = fields[row]
        from Output import no_thought_rules
        if no_thought_rules(model):
            fields[row] = replace(field, thought_completed=True)
            continue
        if not has_open_slots(field.query if field.query is not None else field.meaning):
            absence(model, row, field.meaning, None if images is None else images.get(row),
                    pending=None if pending is None else pending[row])
        previous = getattr(model, '_thought_image', None)
        model._thought_image = None if images is None else images.get(row)
        try:
            options = {}
            if readings and 'act' in model.grammatical_thoughts.executable_operation_ids:
                program = readings[row]
                if program is not None:
                    tree = program.tree
                    from ReadingMemory import read_occurrences
                    options['operands'] = tuple(tree.ideas.raw_meaning_of(slot)
                        for slot, _, address in read_occurrences(model._concept_owner(), tree.ideas, tree.trace.head)
                        if address is not None)
            result = model.run_selected_thought(field.query if field.query is not None else field.meaning, row=row,
                work_budget=getattr(model, 'attention_budget', 32), **options)
        finally:
            if previous is None:
                del model._thought_image
            else:
                model._thought_image = previous
        results.append((row, result))
        fields[row] = replace(field, thought_completed=True)
        from ThoughtAnswer import accepted
        if result.records and accepted(result.meaning):
            # The answer is the binding; retain the original source field's
            # address separately from the newly concluded inference.
            if int(result.meaning.role_mask.sum()) in (1, 3):
                fields[row] = replace(fields[row], meaning=result.meaning, query=None,
                                      evidence=evidence_pair(result.meaning))
        model._end_finished_selected_thought_episodes()
    model._sentence_fields[sentence] = tuple(fields)
    model._last_closing_thoughts = tuple(results)
    return tuple(results)
