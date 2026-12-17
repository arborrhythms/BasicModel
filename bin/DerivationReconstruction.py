"""Invert the actual compose forest using its occurrence co-operands.

The free decoder owns a different problem: choosing a tree and its children.
This reader follows the already committed tree; no word bank or target is
used to choose a child. A retained co-operand is an occurrence witness. Certified native maps keep
that source live; unsupported maps retain their detached witness contract.
"""

from ReadingIndex import ReadingIndex
import torch


def certified_map(op):
    """Maps with the complete native-width inverse/pullback certificate.

    This is the committed-forest certificate, never free-search eligibility.
    A runtime leaf comparison still rejects roundoff or unsupported paths.
    """
    from Language import SurfaceLayer, SurfaceUnaryLayer, SumLayer
    op = getattr(op, 'gl', op)
    return (isinstance(op, (SurfaceLayer, SurfaceUnaryLayer, SumLayer))
            and getattr(op, 'meaning_layout', None) is not None)


def inverse_step(language, kind, operation, parent, frame, *, coordinates=None, case_bank=None,
                 counts=(1, 1), whole=None, live_witness=False, action_context=None):
    """Invert one step and return each child's value and defined coordinates.

    Omit coordinates to measure this operation's own inverse domain at its
    actual output. Reconstruction instead carries the domain inherited from
    the parent. A later undefined inverse must not make an earlier operation
    responsible for loss it did not cause.
    """
    witness_frame = frame if live_witness else frame.detach()
    coordinates = (torch.isfinite(parent) if coordinates is None else
                   coordinates & torch.isfinite(parent))
    # Missing coordinates carry no value into a later inverse. Their mask
    # remains false; a defined invalid coordinate still rejects in its map.
    parent = torch.where(coordinates, parent, 0.)
    op_index = torch.tensor([operation], device=parent.device)
    live = torch.ones(1, dtype=torch.bool, device=parent.device)
    if kind == 2:
        wrapped = language._tree_layer(1).unary_ops[operation]
        op = getattr(wrapped, 'gl', wrapped)
        if getattr(op, 'retains_operand', False):
            # A withholding operation explicitly retains its operand in the
            # committed journal. This is an occurrence witness, not a free
            # inverse of exclusion or a prediction of a missing operand.
            witness = witness_frame[:1]
            return ((witness, torch.isfinite(witness)),)
        if (whole is not None and getattr(op, 'meaning_layout', None) is not None
                and not getattr(op, 'preserves_form', False)):
            width = op.meaning_layout[0]
            from FormCentroids import pad_whole
            from MeaningKernels import uncenter
            form = uncenter(parent[..., :width], pad_whole(whole, width))
            parent = torch.cat((form, parent[..., width:]), -1)
        child, bad = language.reverse_unary_step(parent, op_index, live, return_status=True)
        if (getattr(op, 'inverse_kind', None) == 'unary' and not hasattr(op, 'marker_base')
                and not getattr(op, 'preserves_form', False)):
            coordinates = op.reverse(coordinates.to(parent)).bool()
        return ((child, coordinates & ~bad[:, None]),)
    wrapped = language._tree_layer(2).ops[operation]
    op = getattr(wrapped, 'gl', wrapped)
    if getattr(op, 'field_operand', None) == 2:
        # The second field position is an identity, not a presented word.
        # Binding retains the mention as an occurrence witness in the journal.
        witness = witness_frame[:1]
        return ((witness, torch.isfinite(witness)),)
    if (getattr(op, 'meaning_layout', None) is not None
                and callable(getattr(op, 'compose_case_meaning', None))):
        from MeaningKernels import split_centroid
        width = op.meaning_layout[0]
        witness = witness_frame[0:1]
        if whole is not None:
            from FormCentroids import pad_whole
            whole = pad_whole(whole, width)
        form = split_centroid(parent[..., :width], witness[..., :width], counts,
                              known_right=False, whole=whole)
        missing = torch.cat((form, torch.zeros_like(parent[..., width:])), -1)
        domain = torch.cat((coordinates[..., :width], torch.zeros_like(coordinates[..., width:])), -1)
        return ((witness, coordinates), (missing, domain))
    if getattr(op, 'meaning_layout', None) is not None and (
            getattr(op, 'meaning_kernel', None) is not None or
            getattr(op, 'meaning_action', None) is not None or
            getattr(op, 'meaning_basis', None) is not None or op.meaning_rule == 'sum'):
        right_known = getattr(op, 'meaning_action', None) is not None or op.meaning_head_role == 0
        if (getattr(op, 'meaning_action', None) is not None
                and op.rule_name != 'modifier' and action_context is None):
            raise ValueError('an action inverse requires its recorded forward context')
        witness = witness_frame[1 if right_known else 0][None]
        left, right = op.reverse_blocks(parent, witness, counts=counts,
                                        reference_right=right_known, whole=whole,
                                        action_context=action_context)
        valid = ((left >= -1e-6) & (left <= 1+1e-6) & (right >= -1e-6) & (right <= 1+1e-6)).all(-1)
        domain = coordinates & valid[:, None]
        return ((left, domain), (right, domain))
    inverse = getattr(op, 'inverse_kind', None)
    side = 'left' if inverse in ('right', 'surface') else 'right'
    witness = witness_frame[0 if side == 'left' else 1][None]
    if inverse == 'search':
        # No derivation inverse: a free search or occurrence target must not
        # invent an expectation. Free-byte reconstruction is a separate path.
        child = torch.zeros_like(parent)
        defined = torch.zeros_like(coordinates)
        return ((child, defined), (child, defined))
    left, right, bad = language.reverse_binary_step(parent, op_index, live,
        reference=witness, reference_side=side, return_status=True, case_bank=case_bank)
    if inverse == 'product':
        remainder_defined = coordinates & (witness.abs() > 1e-8)
        left_defined, right_defined = ((remainder_defined, coordinates)
            if side == 'right' else (coordinates, remainder_defined))
    else:
        if inverse == 'fold':
            inner = getattr(op, '_sigma', None)
            if inner is None:
                inner = getattr(op, '_pi', None)
            if bool(getattr(inner, 'nonlinear', False)):
                coordinates = coordinates & parent.abs().lt(1) & witness.abs().lt(1)
        # Dense maps mix coordinates; upstream undefinedness propagates.
        if inverse not in ('residual', 'left', 'right'):
            coordinates = coordinates.all(-1, keepdim=True).expand_as(coordinates)
        left_defined = right_defined = coordinates & ~bad[:, None]
    return ((left, left_defined), (right, right_defined))


def _transport_reread(value, operand, published, domain, layout):
    """Carry a child's inverse discrepancy from an STM read to its producer."""
    if layout is None or value.shape[-1] != layout[1]:
        return value + (published - operand)
    from Layers import cube_chart, cube_translate
    from MeaningKernels import exact_initial
    width = layout[0]
    form = value[..., :width] + (published[..., :width] - operand[..., :width])
    # An undefined coordinate has no inverse discrepancy to transport.
    defined = domain[..., width:]
    recovered, read, previous = (torch.where(defined, x[..., width:], 0.)
                                 for x in (value, operand, published))
    evidence = cube_translate(previous, cube_chart(recovered) - cube_chart(read))
    # The exact identity of an ordinary numerical edge includes both rails.
    evidence = exact_initial(recovered, evidence, previous == read)
    return torch.cat((form, evidence), -1)


def recorded_index(language, program):
    """Use the chooser's operand references, including its unfinished roots."""
    tree = getattr(program, 'tree', None)
    if tree is not None:
        return tree.trace.index
    index = getattr(program, 'action_index', None)
    if index is not None:
        return index
    # Isolated and older journals can refer to positions in the full input
    # without carrying the original leaf slab.
    return ReadingIndex(program.actions, None, language)


def recorded_forest(language, program):
    return list(recorded_index(language, program).forest)


def reconstruct(language, record, programs, positions, stm=None):
    B, W, D = record.word_values.shape
    recovered = torch.zeros_like(record.word_values)
    defined = torch.zeros_like(recovered, dtype=torch.bool)
    certified = torch.zeros_like(defined)
    stack = None
    for b, program in enumerate(programs):
        if program is None:
            continue
        source = positions(b)
        reading = recorded_index(language, program)
        roots = reading.roots
        depth = int(record.end_depth[b])
        if depth == -1:
            # An unfinished reading trains from the actual surviving roots.
            # Its publication tag is not a count, and the three sentence
            # slots need not hold its whole forest.
            if stm is None:
                raise ValueError('an unfinished derivation requires its live STM')
            if stack is None:
                from Memory import STMChunks
                stack = STMChunks.stack_view(stm)
            depth = int(stack[1][b])
            values = stack[0][b, :depth]
        else:
            values = record.end_slots[b, :depth]
        if depth != len(roots):
            raise ValueError('the recorded derivation must have the actual forest depth')
        swapped = set()
        for step_kind, _, step_word in reading.steps:
            if step_kind == 3:
                swapped.symmetric_difference_update((step_word,))
        swapped_frames, swapped_counts = {}, {}
        if swapped and getattr(program, 'operation_values', None) is not None:
            binary_ops = language._tree_layer(2).ops
            for idx in sorted(swapped):
                step_kind, step_op, _ = reading.steps[idx]
                if step_kind != 1 or not 0 <= step_op < len(binary_ops):
                    continue
                raw = program.operation_values[idx]
                adapter = binary_ops[step_op]
                impl = getattr(adapter, 'gl', adapter)
                content = getattr(impl, 'content_operand', None)
                new_left, new_right = raw[1:2][None], raw[0:1][None]
                if callable(content):
                    new_left, new_right = content(new_left), content(new_right)
                # The swapped sides keep their own words: the fold's counts
                # are exchanged with them.
                counts = getattr(program, 'operand_counts', None)
                if counts is not None and callable(getattr(impl, 'compose_blocks', None)):
                    swapped_counts[idx] = counts[idx].flip(0)
                    out = impl.compose_blocks(impl.compose, new_left, new_right,
                                              counts=tuple(swapped_counts[idx].unbind()))[0, 0]
                else:
                    out = adapter(new_left, new_right)[0, 0]
                swapped_frames[idx] = torch.stack((raw[1], raw[0], out.to(raw)), 0)
        # The compose forest is oldest first; STM's occupied slots are newest first.
        pending = [(node, values[depth-1-i:depth-i],
                    torch.ones_like(values[depth-1-i:depth-i], dtype=torch.bool), True)
                   for i, node in enumerate(roots)]
        while pending:
            node, parent, coordinates, exact_path = pending.pop()
            coordinates = coordinates & torch.isfinite(parent)
            kind, operation, word = reading.steps[node]
            if kind == 0:
                position = source[word]
                recovered[b, position] = parent[0]
                defined[b, position] = coordinates[0]
                # A learned map can approach a numerical rail: no exact
                # audit exemption survives a failed leaf recovery.
                source_value = record.word_values[b,position].detach()
                certified[b,position] = coordinates[0] & exact_path & torch.isclose(
                    parent[0].detach(),source_value,rtol=1e-5,atol=1e-6)
                continue
            index = node
            rules = language._compose_binary_rules if kind == 1 else language._compose_unary_rules
            if getattr(rules[operation], 'relation_kind', None):
                # ClauseScope publishes a relative result as a journal-local
                # address in STM. Dereference that name to the operation's
                # live result before applying its numerical inverse. The
                # address code itself is not a concept value to invert.
                parent = (swapped_frames[index][2:3] if index in swapped_frames
                          else program.operation_values[index, 2:3])
            bank = getattr(getattr(record, 'primed', None), 'case_bank', None)
            from FormCentroids import inverse_context
            layer = language._tree_layer(2 if kind == 1 else 1)
            op = (layer.ops if kind == 1 else layer.unary_ops)[operation]
            native_exact = certified_map(op)
            frame = swapped_frames.get(index, program.operation_values[index])
            transaction = getattr(program, 'identity_actions', None) is not None
            face = getattr(op, 'gl', op)
            band = (getattr(face, 'percept_band', None)
                    if transaction and getattr(face, 'meaning_layout', None) is not None else None)
            if band is not None and parent.shape[-1] == band[2]:
                # Publication stamps the chunk after composition. Its location
                # is not a numerical output of the form or meaning operator.
                start, end, _ = band
                parent = torch.cat((parent[..., :start], frame[2:3, start:end], parent[..., end:]), -1)
            else:
                band = None
            from ChunkJournal import action_context
            children = inverse_step(language, kind, operation, parent,
                frame, coordinates=coordinates,
                case_bank=None if bank is None else bank.for_stream(b), live_witness=native_exact,
                action_context=action_context(program, index, face),
                **dict(inverse_context(program, index), **(
                    {'counts': tuple(swapped_counts[index].unbind())} if index in swapped_counts else {})))
            for role, (child, (value, domain)) in enumerate(zip(reading.operands[index], children, strict=True)):
                operand = frame[role:role+1]
                if band is not None:
                    value = torch.cat((value[..., :start], operand[..., start:end], value[..., end:]), -1)
                child_kind, _, child_word = reading.steps[child]
                selected_leaf = (child_kind == 0 and getattr(program, 'operation_resolved', None) is not None
                                 and bool(program.operation_resolved[index, role]))
                if transaction and (child_kind != 0 or selected_leaf):
                    # The consumer may read an off-stack identity or a typed
                    # reference in place of the prior publication. Transport
                    # the inverse discrepancy back to that producer's chart.
                    # A numerical edge between the two has exactly zero shift.
                    # A selected reference can replace a word leaf as well
                    # as an intermediate. Its producer is the recorded word,
                    # never the scored reconstruction target.
                    published = (program.leaves[child_word:child_word+1] if selected_leaf else
                                 swapped_frames[child][2:3] if child in swapped_frames else
                                 program.operation_values[child, 2:3])
                    value = _transport_reread(value, operand, published, domain,
                                              getattr(face, 'meaning_layout', None))
                pending.append((child, value, domain, exact_path and native_exact))
    language._last_derivation_certified = certified
    unavailable = record.word_valid & ~defined.all(-1)
    return recovered, unavailable, defined
