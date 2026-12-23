"""STM head provenance and the MTM bind projection for sentence close.

The standalone journal API remains for older reading tools. The live Pump
stores one source per MTM reservation and never replays a transaction.
"""
from collections import namedtuple
import torch
from torch import nn

from FieldLogic import TRUTH_ACTION
from ClauseScope import ClauseScope
from Memory import STMChunks as chunks

_CoreChoice = namedtuple('_CoreChoice', (
    'applied', 'valid', 'kind', 'local_op', 'position', 'order',
    'candidate', 'head_role', 'stack_arity', 'identity', 'chunk', 'truth_action',
))

# The first two scope columns remain ClauseScope's flags/reference. The rest
# describe grammatical heads, not a second store of their numerical values.
IDENTITY, VERB, OBJECT, RESOLVED, WORD, SOURCE, LEAVES, TIMELINE, MODAL, EVENT, UNLOWERED, ORIGIN = range(2, 14)
SCOPE_WIDTH = chunks.SCOPE_WIDTH
# refs[2], transaction[6], timeline[4], two operands' provenance[12],
# and one publication-kind code. The last code recovers opening/equality/part values
# from the numerical journal even after their working chunk is evicted.
REFERENCE_WITNESS = 2 + 6 + 4 + 2*(SCOPE_WIDTH-2) + 1
PRE_REFRESH = REFERENCE_WITNESS + 4
OPERAND_REFRESH = PRE_REFRESH + 6
IDEA_WRITES = OPERAND_REFRESH + 6
BIND_READ = IDEA_WRITES + 18
PENDING_CUE = BIND_READ + 3
CUE_PENDING, CUE_APPLIED = 1, 2
RECORD_WIDTH = PENDING_CUE + 1


def action_rows(table, columns, operations, *, fill=0):
    """Gather the journal for each action, preserving empty shifts and transposes."""
    if table.shape[1] == 0:
        from Meaning import require_sentence_tensor
        require_sentence_tensor(~operations.any(), 'reading operation has no journal rows', IndexError)
        # Keep the gradient connection to even an empty numerical journal.
        table = torch.cat((table, table.new_full((table.shape[0], 1, *table.shape[2:]), fill)), 1)
    tail = table.shape[2:]
    mask = operations.reshape(*columns.shape, *([1] * len(tail)))
    seats = torch.where(operations, columns, 0).reshape(mask.shape)
    values = table.gather(1, seats.expand(*columns.shape, *tail))
    return values.masked_fill(~mask, fill)


def publication_value(kind, operands, result, prior):
    """The numerical rule shared by the read and its comprehension."""
    kind = (kind.to(result.device) if torch.is_tensor(kind)
            else result.new_full((), kind, dtype=torch.long))
    while kind.ndim < result.ndim:
        kind = kind.unsqueeze(-1)
    value = torch.where(kind == 1, prior, result)
    value = torch.where(kind == 3, torch.maximum(result, operands[..., 0, :]), value)
    value = torch.where(kind == 4, operands[..., 1, :], value)
    return torch.where(kind == 5, torch.maximum(operands[..., 0, :], operands[..., 1, :]), value)


def open_bindings(reserved):
    return reserved.new_full((*reserved.shape, SCOPE_WIDTH), -1, dtype=torch.long)


def bind_source(sources, fresh, column, identity, scope):
    """Attach the occurrence to its reservation, even if the leaf is later evicted."""
    source = torch.cat((column.reshape(-1, 1).expand(len(identity), 1), identity[:, None], scope[:, 2:]), 1)
    return torch.where(fresh[..., None], source[:, None], sources)


def close_bindings(lang, buffer):
    """One immutable reading view from MTM. No deferred reads, writes or refreshes."""
    values, sources, orders = lang[19:22]
    b, turns = lang[1].shape
    d = buffer.size(-1)
    # Older reading consumers address operations by choice column.
    width = turns if sources.size(1) else 1
    records = lang[1].new_full((b, width, REFERENCE_WITNESS), -1)
    records[..., 2:12] = 0
    points = buffer.new_zeros(b, width, d)
    if sources.size(1):
        column, identity, meta = sources[..., 0], sources[..., 1], sources[..., 2:]
        dest = torch.where(column >= 0, column, turns)
        empty = torch.full_like(identity, -1)
        zero = torch.zeros_like(identity)
        event = torch.stack((identity, empty, empty, empty, empty, zero,
                             orders, meta[..., TIMELINE-2], zero, zero), -1)
        refs = meta[..., WORD-2:WORD-1].expand(-1, -1, 2)
        row = torch.cat((refs, event, meta, meta, torch.full_like(identity[..., None], 3)), -1)
        def project(bank, entries):
            return torch.cat((bank, bank[:, :1]), 1).scatter(
                1, dest[..., None].expand_as(entries), entries.to(bank))[:, :turns]
        records = project(records, row)
        points = project(points, values)
    frame = torch.cat((points, points, points, torch.zeros_like(points), points.new_zeros(b, width, 3)), -1)
    relations = lang[1].new_zeros(b, 1, 2, dtype=torch.bool)
    return (*lang[:19], frame.expand(-1, turns, -1), records.expand(-1, turns, -1),
            relations.expand(-1, turns, -1), *lang[22:])


def bind_available(tree, records, reserved):
    """A repeated head or exhausted pool cannot start another transaction."""
    top = chunks.at(tree)
    identity = chunks.gather(tree[chunks.IDENTITY], top.clamp_min(0))
    if records.size(-1) == SCOPE_WIDTH:
        prior = records[..., 1] == identity[:, None]
    else:  # standalone legacy journal API
        prior = (records[..., 2] == identity[:, None]) & (records[..., REFERENCE_WITNESS-1] == 3)
    return (top >= 0) & (identity > 0) & ~prior.any(1) & ~reserved.all(1)


def record_graph_bind(records, values, column, scope, identity, order, content, accepted):
    """Journal a pump bind after its slot reservation, without applying the tree twice.

    The shifted identity belongs to the original occurrence. Its negative
    SOURCE must survive even when the new node replaces that leaf. The
    pool slot is private and must never be used as a discourse address.
    """
    meta = scope[:, 0, 2:]
    empty = torch.full_like(identity, -1)
    zero = torch.zeros_like(identity)
    # As in _apply_core, a unary bind reads its head twice. No asserted
    # subject, object or verb. Keep the operand's actual timeline.
    # An own mention is a result, never its own antecedent.
    event = torch.stack((identity, empty, empty, empty, empty, zero,
                         order, scope[:, 0, TIMELINE], zero, zero), 1)
    refs = scope[:, 0, WORD:WORD+1].expand(-1, 2)
    row = chunks.gather(records, column)
    transaction = torch.cat((refs, event, meta, meta, torch.full_like(identity[:, None], 3),
                             row[:, REFERENCE_WITNESS:]), 1)
    frame = torch.cat((content, content, content, torch.zeros_like(content),
                       content.new_zeros(len(content), 3)), 1)
    return (chunks.write(records, column, transaction, accepted),
            chunks.write(values, column, frame.to(values), accepted))


def record_refresh(records, column, witness, active):
    """The round/closing read also occurs on a STOP, before any operation."""
    old = chunks.gather(records, column[:, None])[:, 0]
    value = torch.cat((old[:, :PRE_REFRESH], witness.reshape(len(old), 6),
                       old[:, PRE_REFRESH+6:]), -1)
    return chunks.write(records, column, value, active)


def value_record(operands, choice):
    """Operands/result plus the selected forward's object/group witness."""
    context = choice.action_context
    value = choice.candidate
    if context is None:
        action = value.new_zeros(value.shape[0], value.shape[-1] + 3)
    else:
        action = torch.cat((context['object_value'],
            context['object_present'][:, None].to(value),
            context['group'][:, None].to(value),
            torch.ones_like(value[:, :1])), -1)
    return torch.cat((operands[:, 0], operands[:, 1], value, action), -1)


def action_context(program, index, operator=None):
    """Read one recorded witness; a missing record is explicitly absent."""
    if operator is not None and getattr(operator, 'meaning_action', None) is None:
        return None
    records = getattr(program, 'action_records', None)
    if records is None or not bool(records[index, -1]):
        return None
    record = records[index:index+1]
    return dict(object_value=record[..., :-3], object_present=record[..., -3].bool(),
                group=record[..., -2].long())


def empty_scope(like):
    from ClauseScope import ClauseScope
    return torch.cat((ClauseScope.empty(like), torch.zeros(
        *like.shape[:2], SCOPE_WIDTH-2, dtype=torch.long, device=like.device)), -1)


def read_identity(state, identities, timelines):
    """The node of the tree holding an identity: a named one first, one that
    names the identity before another; a bound mention's value is usable too."""
    match = ((identities[..., None] == state[chunks.IDENTITY][:, None])
             & (timelines[..., None] == state[chunks.TIMELINE][:, None])
             & chunks.held(state)[:, None] & (identities[..., None] >= 0))
    named = match & chunks.named(state)[:, None]
    match = torch.where(named.any(-1)[..., None], named, match)
    field = match & ((state[chunks.REFS][:,None,:,0,0] == chunks.SYMBOL)
                   | (state[chunks.REFS][:,None,:,0,0] == chunks.IDENTITY_REF))
    match = torch.where(field.any(-1)[...,None],field,match)
    indices = match.long().argmax(-1)
    return chunks.gather(state[0], indices), match.any(-1), indices


def fresh_identity(state, records, free_ids, *, trial_base=None, trial_limit=None,
                   cursor=None, free_count=None):
    """Reserve a free pool id in this fork's chunks/journal, never in MTM.

    When ``cursor`` is given alongside packed non-negative ``free_ids`` (from
    :meth:`MediumTermMemory.pack_free_transient_ids`), resolution is an O(1)
    gather over the cursor with arithmetic fallback into ``[trial_base,
    trial_limit)``, eliminating the per-call sort/searchsorted scan of
    ``records``.
    """
    ids = state[chunks.IDENTITY]
    B = ids.shape[0]
    free_2d = free_ids if free_ids.ndim == 2 else free_ids.unsqueeze(0).expand(B, -1)
    C = free_2d.shape[1]
    if cursor is not None:
        cur = cursor.reshape(B).to(device=free_2d.device, dtype=torch.long)
        if C == 0:
            candidate = torch.full((B,), -1, dtype=free_2d.dtype, device=free_2d.device)
            has_pool = torch.zeros(B, dtype=torch.bool, device=free_2d.device)
            n_free = torch.zeros(B, dtype=torch.long, device=free_2d.device)
        else:
            if ids.shape[1] > 0:
                in_stm = (free_2d[:, :, None] == ids[:, None, :]).any(-1)
            else:
                in_stm = torch.zeros_like(free_2d, dtype=torch.bool)
            avail = (free_2d >= 0) & ~in_stm
            rank = avail.long().cumsum(-1) - 1
            match = avail & (rank == cur[:, None])
            has_pool = (cur >= 0) & match.any(-1)
            candidate = free_2d.gather(1, match.long().argmax(-1)[:, None])[:, 0]
            n_free = avail.sum(-1)
        if trial_base is None:
            return torch.where(has_pool, candidate, -1)
        base = torch.full((B,), int(trial_base), dtype=free_2d.dtype, device=free_2d.device)
        if ids.shape[1] > 0:
            base = torch.maximum(base, ids.amax(-1).to(free_2d.dtype) + 1)
        overflow = base + (cur - n_free).clamp_min(0)
        if trial_limit is not None:
            overflow = torch.where(overflow < trial_limit, overflow, -1)
        return torch.where(has_pool, candidate, overflow)
    if C == 0:
        used = torch.zeros_like(free_2d, dtype=torch.bool)
    else:
        # A journal can refer to an evicted introduction, so its id cannot be
        # reused within the same open reading. All six integer event fields are
        # checked; false conflicts with predicate symbols only withhold a seat.
        all_used = torch.cat(
            (ids, records[..., 2:8].flatten(1), records[..., 12], records[..., 24]),
            dim=1,
        )
        if all_used.shape[1] == 0:
            used = torch.zeros_like(free_2d, dtype=torch.bool)
        else:
            sorted_used, _ = all_used.to(free_2d.dtype).sort(dim=-1)
            pos = torch.searchsorted(sorted_used, free_2d.contiguous()).clamp_max(sorted_used.shape[1] - 1)
            used = sorted_used.gather(1, pos) == free_2d
    available = (free_2d >= 0) & ~used
    index = available.long().argmax(-1)
    candidate = free_2d.gather(1, index[:, None])[:, 0]
    fallback = torch.full_like(candidate,-1)
    if trial_base is not None:
        # One maximum over provenance replaces a quadratic candidate matrix
        # for journal-local names. Pool candidates remain bounded by mtmCapacity.
        if records.shape[1] > 0:
            rec_max = torch.cat(
                (records[..., 2:5], records[..., 6:7], records[..., 12:13], records[..., 24:25]),
                dim=-1,
            ).flatten(1).amax(-1)
            latest = torch.maximum(ids.amax(-1), rec_max)
        else:
            latest = ids.amax(-1)
        fallback = (latest+1).clamp_min(trial_base)
        fallback = torch.where(fallback < trial_limit,fallback,-1)
    return torch.where(available.any(-1),candidate,fallback)


def _push_core(state, scope, gate, word, index, resolved, free_ids, records,
               pending_ids, has_pending, trial_base, trial_limit, lexical_word, has_lexical,
               id_cursor, free_count, has_cursor, graph_mention=False):
    """Pure-tensor core of ChunkJournal.push for whole-region compilation."""
    physical = chunks.at(state)
    order = chunks.gather(chunks.orders(state), physical.clamp_min(0)[:, None])[:, 0]
    pending = (torch.zeros_like(word, dtype=torch.bool) if not has_pending else
               (word[:, None] == pending_ids[None]).any(-1) & word.ge(0))
    # A direct pump shift owns a trial occurrence independently of
    # the winning concept's order. This address is not a referent.
    named = gate.reshape(-1).bool() & ((order == 1) | pending | graph_mention)
    identity = fresh_identity(
        state, records, free_ids, trial_base=trial_base, trial_limit=trial_limit,
        cursor=id_cursor if has_cursor else None, free_count=free_count if has_cursor else None)
    torch._assert_async((~named | (identity >= 0)).all(), 'open reading exhausted its constructed transient id pool')
    next_cursor = id_cursor + (named & ~pending).long() if has_cursor else id_cursor
    identity = torch.where(pending, word, torch.where(named, identity, -1))
    resolved = resolved & ~pending
    if has_lexical:
        word = torch.where(pending & (lexical_word >= 0), lexical_word, word)
    result = list(state)
    result[chunks.IDENTITY] = chunks.write(state[chunks.IDENTITY], physical, identity, gate)
    refs = state[chunks.REFS].new_zeros(len(word), 2, 2)
    refs[:, 0, 0] = torch.where(resolved, chunks.SYMBOL, chunks.ACTION)
    refs[:, 0, 1] = torch.where(resolved, word, -index.expand_as(word) - 1)
    result[chunks.REFS] = chunks.write(state[chunks.REFS], physical, refs, gate)
    member = scope.new_zeros(len(word), SCOPE_WIDTH - 2)
    for field, value in ((IDENTITY, identity), (VERB, word), (RESOLVED, resolved.long()),
                         (WORD, word), (SOURCE, -index.expand_as(word) - 1), (LEAVES, torch.ones_like(word)),
                         (UNLOWERED, order)):
        member[:, field - 2] = value
    metadata = torch.cat((member[:, None], scope[:, 1:, 2:]), 1)
    new_scope = torch.cat((scope[:, :, :2], torch.where(gate[:, None, None], metadata, scope[:, :, 2:])), -1)
    return tuple(result), new_scope, next_cursor


def push(state, scope, gate, *, word, index, resolved, free_ids, records, trial_base=None, trial_limit=None,
         pending_ids=None, lexical_word=None, id_cursor=None, free_count=None, graph_mention=False, _regions=None):
    """Give a shifted individual a trial identity without admitting a concept."""
    has_pending = pending_ids is not None
    pending_t = word.new_full((0,), -1) if pending_ids is None else pending_ids
    has_lexical = lexical_word is not None
    lexical_t = torch.full_like(word, -1) if lexical_word is None else lexical_word
    has_cursor = id_cursor is not None
    cursor_t = torch.zeros(len(word), dtype=torch.long, device=word.device) if not has_cursor else id_cursor
    count_v = 0 if free_count is None else free_count
    fn = (_regions['chunk_journal_push']
          if _regions is not None and not torch.compiler.is_compiling()
          else _push_core)
    if fn is not _push_core:
        # Witness capacity belongs to the admitted bank, not the identity write.
        for slot in (chunks.PERCEPTS, chunks.PERCEPT_ACTIVITY):
            torch._dynamo.maybe_mark_dynamic(state[slot], 2)
    out = fn(state, scope, gate, word, index.reshape(-1) if torch.is_tensor(index) else torch.full_like(word, int(index)),
             resolved, free_ids, records, pending_t, has_pending, trial_base, trial_limit, lexical_t, has_lexical,
             cursor_t, count_v, has_cursor, graph_mention)
    return out if has_cursor else out[:2]


class ChunkJournal(nn.Module):
    def __init__(self, binary, unary, *, pool_capacity=64, percept_band=None, stm=None):
        super().__init__()
        import weakref
        self.percept_band = percept_band
        self._pool_capacity = int(pool_capacity)
        self._stm_ref = None if stm is None else weakref.ref(stm)
        # At most mtmCapacity unresolved pool identities can be prepended.
        # Canonical storage lives on STM; keep a fallback buffer only when standalone.
        if stm is None:
            self.register_buffer('_standalone_pending_ids', torch.full((self._pool_capacity,), -1, dtype=torch.long), persistent=False)
        else:
            stm.reserve_pending_ids(self._pool_capacity)
        self.trial_base = self.trial_limit = None
        def table(rules):
            return torch.tensor([(
                getattr(rule,'head_role',0),
                getattr(rule,'determiner_mode',None) in ('mint','bind'),
                rule.method_name == 'bind',
                getattr(rule,'clause_form',None) == 'VP',
                getattr(rule,'clause_form',None) == 'S',
                getattr(rule,'relation_kind',None) == 'equal',
                getattr(rule,'relation_kind',None) in ('part','whole','equal'),
                getattr(rule,'relation_kind',None) in ('part','whole'),
                rule.method_name == 'modifier',
                bool(getattr(rule, 'order_delta', 0)),
                TRUTH_ACTION.get(rule.method_name, 0),
                rule.method_name == 'pending',
            ) for rule in rules] or [(0,)*12], dtype=torch.long)
        self.register_buffer('binary',table(binary),persistent=False)
        self.register_buffer('unary',table(unary),persistent=False)

    @property
    def pending_ids(self):
        ref = self.__dict__.get('_stm_ref')
        stm = None if ref is None else ref()
        if stm is not None:
            return stm.pending_ids
        return self._buffers['_standalone_pending_ids']

    def attach_stm(self, stm):
        import weakref
        self._stm_ref = None if stm is None else weakref.ref(stm)
        if stm is not None:
            self._buffers.pop('_standalone_pending_ids', None)
            stm.reserve_pending_ids(self._pool_capacity)
        elif '_standalone_pending_ids' not in self._buffers:
            dev = self.binary.device
            self.register_buffer('_standalone_pending_ids', torch.full((self._pool_capacity,), -1, dtype=torch.long, device=dev), persistent=False)

    def rule(self, choice):
        return torch.where((choice.kind == 1)[:,None],
            self.binary[choice.local_op.clamp(0,len(self.binary)-1)],
            self.unary[choice.local_op.clamp(0,len(self.unary)-1)])

    @staticmethod
    def operands(scope, choice):
        unary = chunks.gather(scope, choice.position.clamp(0,scope.shape[1]-1)[:,None])[:,0]
        pair = choice.kind == 1
        if choice.stack_arity is not None:
            pair &= choice.stack_arity == 2
        left = torch.where(pair[:,None],scope[:,min(1,scope.shape[1]-1)],unary)
        return left, torch.where(pair[:,None],scope[:,0],unary)

    def choice(self, scope, selected):
        rule = self.rule(selected)
        left,right = self.operands(scope,selected)
        head = torch.where((rule[:,0] == 2)[:,None],right,left)
        event = rule[:,4].bool() | rule[:,5].bool() | rule[:,7].bool()
        modal = torch.where(event,right[:,MODAL].bool() & rule[:,4].bool(),head[:,MODAL].bool()) | rule[:,8].bool()
        timeline = torch.where(event,left[:,TIMELINE],head[:,TIMELINE])
        timeline = torch.where(modal,torch.ones_like(timeline),timeline)
        # Modality changes the timeline, never the grammar result's order.
        return selected._replace(timeline=torch.stack(
            (timeline, modal.long(), head[:, EVENT], selected.order), -1))

    @staticmethod
    def _publish_core(state, identity, timeline, value, active, percept_band, *, witness=False):
        """A node of the tree holds an identity's value (``STMChunks.NAMED``).
        The first publication names the mention at the end of the vine: it
        takes the identity and its value under its own percept stamp. A later
        one writes the value into the named node, which keeps its stamp.
        Nothing is placed beside the tree."""
        match = ((state[chunks.IDENTITY] == identity[:, None]) & (state[chunks.TIMELINE] == timeline[:, None])
                 & chunks.named(state) & (identity[:, None] >= 0))
        field = match & ((state[chunks.REFS][:, :, 0, 0] == chunks.SYMBOL)
                         | (state[chunks.REFS][:, :, 0, 0] == chunks.IDENTITY_REF))
        match = torch.where(field.any(-1)[:, None], field, match)
        found, index = match.max(-1)
        head = chunks.at(state)
        named = active & ~found & (identity >= 0) & (head >= 0)
        held = torch.where(found, index, torch.where(named, head, -1))
        where = chunks.gather(state[chunks.WHERE], held.clamp_min(0)[:, None])[:, 0]
        when = chunks.gather(state[chunks.WHEN], held.clamp_min(0)[:, None])[:, 0]
        if percept_band is not None and value.shape[-1] == percept_band[2]:
            start, end, _ = percept_band
            value = torch.cat((value[:, :start], where, when, value[:, end:]), -1)
        written = active & (held >= 0)
        result = list(state)
        result[0] = chunks.write(state[0], held, value, written)
        result[chunks.IDENTITY] = chunks.write(state[chunks.IDENTITY], held, identity, named)
        result[chunks.TIMELINE] = chunks.write(state[chunks.TIMELINE], held, timeline, named)
        result[chunks.NAMED] = chunks.write(state[chunks.NAMED], held, torch.ones_like(held), named)
        state = chunks.read(tuple(result), held, written)
        if witness:
            record = torch.stack((held, identity, timeline, found.long()), -1)
            return state, torch.where((active & (identity >= 0))[:, None], record, -1)
        return state

    def publish(self, state, identity, timeline, value, active, *, resolved=True, witness=False):
        return self._publish_core(state, identity, timeline, value, active, self.percept_band, witness=witness)

    @classmethod
    def _apply_core(cls, state, scope,
                    applied, valid, kind, local_op, position, order, candidate,
                    head_role, has_head_role, stack_arity, has_stack_arity,
                    chosen_identity, has_identity, selected_chunk, has_chunk,
                    selected_timeline, has_timeline,
                    witness, has_witness, held_refresh, has_refresh, held_bind, has_bind,
                    operands, references, records,
                    full_values, local_values, local_columns,
                    column, free_ids, pending_ids,
                    binary_tbl, unary_tbl,
                    cs_binary, cs_unary, cs_binary_det, cs_unary_det, cs_unary_interp, cs_binary_same_ref,
                    percept_band, trial_base, trial_limit, id_cursor, free_count, has_cursor):
        """Pure-tensor core of ChunkJournal.apply for whole-region compilation."""
        batch, size = scope.shape[:2]
        rule = torch.where((kind == 1)[:, None],
            binary_tbl[local_op.clamp(0, len(binary_tbl) - 1)],
            unary_tbl[local_op.clamp(0, len(unary_tbl) - 1)])
        unary_scope = chunks.gather(scope, position.clamp(0, size - 1)[:, None])[:, 0]
        pair_scope = kind == 1
        if has_stack_arity:
            pair_scope = pair_scope & (stack_arity == 2)
        left = torch.where(pair_scope[:, None], scope[:, min(1, size - 1)], unary_scope)
        right = torch.where(pair_scope[:, None], scope[:, 0], unary_scope)
        active = applied & ((kind == 1) | (kind == 2))
        bind = active & rule[:, 2].bool()
        determined = active & (rule[:, 1].bool() | rule[:, 9].bool()) & order.eq(1)
        pair = active & (kind == 1) & ~bind
        head = torch.where((rule[:, 0] == 2)[:, None], right, left)
        blank = empty_scope(scope[:, :1])[:, 0]
        blank[:, IDENTITY] = -1
        parent = torch.where(((kind == 2) | (rule[:, 0] > 0))[:, None], head, blank)
        chosen = chosen_identity if has_identity else torch.full_like(left[:, IDENTITY], -1)
        fresh = fresh_identity(
            state, records, free_ids, trial_base=trial_base, trial_limit=trial_limit,
            cursor=id_cursor if has_cursor else None, free_count=free_count if has_cursor else None)
        identity = torch.where(bind & (chosen > 0), chosen,
                    torch.where(bind & (head[:, IDENTITY] >= 0), head[:, IDENTITY], fresh))
        opening = bind | determined
        used_fresh = opening & ~(bind & ((chosen > 0) | (head[:, IDENTITY] >= 0)))
        next_cursor = id_cursor + used_fresh.long() if has_cursor else id_cursor
        torch._assert_async((~opening | (identity >= 0)).all(), 'open reading exhausted its constructed transient id pool')
        parent = parent.clone()
        parent[:, IDENTITY] = torch.where(opening, identity, parent[:, IDENTITY])
        provenance = torch.cat((scope[:, :, 2:], records[:, :, 12:24], records[:, :, 24:36]), 1)
        same = provenance[:, :, IDENTITY - 2] == chosen[:, None]
        known = (same & provenance[:, :, RESOLVED - 2].eq(1)).any(-1)
        changed_before = ((records[:, :, 3] == chosen[:, None]) & records[:, :, 7].eq(1)
                          & records[:, :, 11].eq(0)).any(-1)
        staged_resolved = ~(chosen[:, None] == pending_ids[None]).any(-1)
        resolved = torch.where(same.any(-1), known, staged_resolved) | changed_before
        parent[:, RESOLVED] = torch.where(bind & (chosen > 0), resolved.long(), parent[:, RESOLVED])
        parent[:, SOURCE] = column + 1
        parent[:, LEAVES] = torch.where(pair, left[:, LEAVES] + right[:, LEAVES], left[:, LEAVES])
        timeline = head[:, TIMELINE]
        if has_chunk:
            selected_tl = chunks.gather(state[chunks.TIMELINE], selected_chunk.clamp_min(0)[:, None])[:, 0]
            timeline = torch.where(bind & (selected_chunk >= 0), selected_tl, timeline)
        if has_bind:
            # A referent of the discourse: (place, identity, timeline).
            timeline = torch.where(bind & (held_bind[:, 1] >= 0), held_bind[:, 2], timeline)
        modal = head[:, MODAL]
        origin = head[:, ORIGIN]
        unlowered = order
        if has_timeline:
            timeline = torch.where(bind, timeline, selected_timeline[:, 0])
            modal, unlowered = selected_timeline[:, 1], selected_timeline[:, 3]
        reset = bind | determined
        modal = torch.where(reset, 0, modal)
        vp = active & rule[:, 3].bool()
        parent[:, IDENTITY] = torch.where(vp, -1, parent[:, IDENTITY])
        parent[:, VERB] = torch.where(vp, left[:, VERB], parent[:, VERB])
        parent[:, OBJECT] = torch.where(vp, right[:, IDENTITY], parent[:, OBJECT])
        parent[:, RESOLVED] = torch.where(vp, left[:, RESOLVED] & right[:, RESOLVED], parent[:, RESOLVED])
        sentence = active & (rule[:, 4].bool() | rule[:, 5].bool() | rule[:, 7].bool())
        # A completed pending application acts on the left participant.
        # SOURCE is one-based for operations and negative for shifted words.
        source = right[:, SOURCE]
        def cue_of(source):
            return chunks.gather(records[:, :, PENDING_CUE],
                                 (source - 1).clamp(0, records.shape[1]-1)[:, None])[:, 0]
        marked, reopened = cue_of(source), cue_of(left[:, SOURCE])
        application = pair & rule[:, 8].bool() & (source > 0) & marked.eq(CUE_PENDING) & (left[:, IDENTITY] >= 0)
        post = active & rule[:, 8].bool() & (left[:, EVENT] > 0) & ~application
        inherited = active & ~reset & ~sentence & ~application & (head[:, EVENT] > 0) & ((rule[:, 0] > 0) | (kind == 2))
        wrapped = inherited & (timeline > 0)
        event = sentence | post | wrapped
        # It asserts that participant's event on the participant's own
        # timeline. Only a modifier of a completed event is modal.
        timeline = torch.where(application, left[:, TIMELINE], timeline)
        modal = torch.where(application, left[:, MODAL], modal)
        # Reopening a completed VP binds its previous participant as the object.
        curried = active & rule[:, 11].bool() & (left[:, SOURCE] > 0) & reopened.eq(CUE_APPLIED)
        sentence = sentence | application
        event = event | application
        subject = torch.where(sentence, left[:, IDENTITY], head[:, IDENTITY])
        obj = torch.where(rule[:, 5].bool(), right[:, IDENTITY], right[:, OBJECT])
        verb = right[:, VERB]
        obj = torch.where(sentence, obj, head[:, OBJECT])
        verb = torch.where(sentence, verb, head[:, VERB])
        parent[:, IDENTITY] = torch.where(event, subject, parent[:, IDENTITY])
        parent[:, OBJECT] = torch.where(curried, left[:, IDENTITY], torch.where(event, obj, parent[:, OBJECT]))
        parent[:, VERB] = torch.where(event, verb, parent[:, VERB])
        parent[:, RESOLVED] = torch.where(sentence, right[:, RESOLVED], parent[:, RESOLVED])
        origin = torch.where(sentence, column + 1, origin)
        parent[:, EVENT] = torch.where(event, column + 1, torch.where(reset, 0, parent[:, EVENT]))
        parent[:, EVENT] = torch.where(curried, 0, parent[:, EVENT])
        origin = torch.where(curried, 0, origin)
        parent[:, ORIGIN] = origin
        parent[:, TIMELINE], parent[:, MODAL], parent[:, UNLOWERED] = timeline, modal, unlowered
        result_kind = torch.where(rule[:, 7].bool(), 5, torch.where(rule[:, 5].bool(), 4, 2))
        result = publication_value(result_kind, operands, candidate, candidate)
        update = event & (subject >= 0) & parent[:, RESOLVED].bool()
        candidate_for_stm = candidate
        if percept_band is not None and candidate.shape[-1] == percept_band[2]:
            start, end, _ = percept_band
            newest, older = chunks.at(state), chunks.at(state, 1)
            chosen_slot = chunks.at(state, position)
            head_r = head_role if has_head_role else torch.ones_like(newest)
            bind_apply = applied.bool() & (kind == 1) & (stack_arity == 1) if has_stack_arity else torch.zeros_like(applied, dtype=torch.bool)
            binary_apply = applied.bool() & (kind == 1) & ~bind_apply
            target_slot = torch.where(binary_apply, torch.where(head_r == 2, newest, older),
                                      torch.where(bind_apply, newest, chosen_slot))
            source_slot = target_slot.clamp_min(0)[:, None]
            where = chunks.gather(state[chunks.WHERE], source_slot)[:, 0]
            when = chunks.gather(state[chunks.WHEN], source_slot)[:, 0]
            candidate_for_stm = torch.cat((candidate[:, :start], where, when, candidate[:, end:]), -1)
        choice_view = _CoreChoice(
            applied, valid, kind, local_op, position, order, candidate_for_stm,
            head_role if has_head_role else None,
            stack_arity if has_stack_arity else None,
            chosen_identity if has_identity else None,
            selected_chunk if has_chunk else None, rule[:, 10],
        )
        state = chunks.apply_choice(state, choice_view, operand_actions=torch.stack((left[:, SOURCE], right[:, SOURCE]), -1))
        physical = chunks.at(state, torch.where(pair, 0, position))
        changed = list(state)
        for field, member in ((chunks.IDENTITY, parent[:, IDENTITY]), (chunks.TIMELINE, timeline)):
            changed[field] = chunks.write(state[field], physical, member, active)
        state = tuple(changed)
        prior = (left[:, EVENT] - 1).clamp(0, records.shape[1] - 1)
        prior_values = chunks.gather(full_values, prior[:, None])[:, 0]
        local_match = local_columns == prior[:, None]
        local_prior = chunks.gather(local_values, local_match.long().argmax(-1)[:, None])[:, 0]
        prior_values = torch.where(local_match.any(-1)[:, None], local_prior, prior_values)
        prior_values = prior_values[:, :state[0].shape[-1]]
        rec_pos = torch.arange(records.shape[1], device=records.device)[None]
        later_actual = ((rec_pos > prior[:, None])
            & (records[:, :, 3] == subject[:, None]) & records[:, :, 7].eq(1)
            & records[:, :, 9].eq(0) & records[:, :, 11].eq(0)).any(-1)
        state, restored = cls._publish_core(state, subject, torch.zeros_like(timeline),
            publication_value(1, operands, candidate, prior_values),
            post & (left[:, TIMELINE] == 0) & ~later_actual, percept_band, witness=True)
        suppress = (post | wrapped | curried) & (head[:, EVENT] > 0)
        mask = suppress[:, None] & (rec_pos == head[:, EVENT, None] - 1)
        suppressed_col = torch.where(mask, 1, records[:, :, 11]).unsqueeze(-1)
        records = torch.cat((records[:, :, :11], suppressed_col, records[:, :, 12:]), -1)
        joined_kind = torch.where(bind & (chosen > 0) & (timeline == 0), 3, 2)
        joined = publication_value(joined_kind, operands, candidate, candidate)
        state, opened = cls._publish_core(state, identity, timeline, joined, opening, percept_band, witness=True)
        state, updated = cls._publish_core(state, subject, timeline, result, update, percept_band, witness=True)
        event_record = torch.stack((parent[:, IDENTITY], torch.where(event, subject, -1),
            torch.where(event, obj, -1), torch.where(event, verb, -1), torch.where(bind, chosen, -1), update.long()), -1)
        # This is the grammar result (including lowering), independent
        # of the order of either operand's concept pointer.
        timeline_record = torch.stack((order, timeline, origin, torch.zeros_like(origin)), -1)
        publication = torch.where(opening, 3, torch.where(rule[:, 5].bool(), 1, torch.where(rule[:, 7].bool(), 2, 0)))
        record = torch.cat((references, event_record, timeline_record, left[:, 2:], right[:, 2:], publication[:, None]), -1)
        if not has_witness:
            witness = torch.cat((torch.zeros_like(references), torch.full_like(references, -1)), -1)
        record = torch.cat((record, witness), -1)
        previous = chunks.gather(records, column[:, None])[:, 0]
        refresh = held_refresh if has_refresh else references.new_full((batch, 2, 3), -1)
        bind_read = held_bind if has_bind else references.new_full((batch, 3), -1)
        writes = torch.stack((
            torch.cat((restored, torch.ones_like(prior[:, None]), prior[:, None]), -1),
            torch.cat((opened, joined_kind[:, None], torch.full_like(prior[:, None], -1)), -1),
            torch.cat((updated, result_kind[:, None], torch.full_like(prior[:, None], -1)), -1)), 1)
        cue_state = torch.where(application, CUE_APPLIED, rule[:, 11])
        record = torch.cat((record, previous[:, PRE_REFRESH:PRE_REFRESH + 6],
                            refresh.reshape(batch, 6), writes.reshape(batch, 18), bind_read, cue_state[:, None]), -1)
        records = chunks.write(records, column, record, valid)
        base, ended = ClauseScope._apply_core(
            scope[:, :, :2], cs_binary, cs_unary, cs_binary_det, cs_unary_det,
            cs_unary_interp, cs_binary_same_ref, applied, kind, local_op, position,
            stack_arity if has_stack_arity else None, column)
        metadata = scope[:, :, 2:]
        rewritten = torch.where((active & ~pair)[:, None, None] &
            (torch.arange(size, device=scope.device)[None, :, None] == position[:, None, None]), parent[:, None, 2:], metadata)
        folded = torch.cat((parent[:, None, 2:], metadata[:, 2:], torch.zeros_like(metadata[:, :1])), 1)[:, :size]
        metadata = torch.where(pair[:, None, None], folded, rewritten)
        swapped = torch.cat((scope[:, 1:2, 2:], scope[:, :1, 2:], scope[:, 2:, 2:]), 1)
        metadata = torch.where((applied & (kind == 3))[:, None, None], swapped, metadata)
        return state, torch.cat((base, metadata), -1), records, ended, next_cursor

    def apply(self, state, scope, selected, operands, references, records, values, *, column, free_ids, clause_scope,
              id_cursor=None, free_count=None, _regions=None):
        """Apply one kept operation inside a trial and journal its transaction."""
        device = scope.device
        regions = self.__dict__.get('_compiled_regions') if _regions is None else _regions
        fn = (regions.get('chunk_journal_apply', self._apply_core)
              if regions is not None and not torch.compiler.is_compiling()
              else self._apply_core)
        full_values, local_values, local_columns = values
        empty_1d = torch.full_like(selected.local_op, -1)
        empty_tl = references.new_full((len(selected.local_op), 4), 0)
        empty_w = torch.zeros_like(references)
        empty_r = references.new_full((len(selected.local_op), 2, 3), -1)
        empty_b = references.new_full((len(selected.local_op), 3), -1)
        has_cursor = id_cursor is not None
        cursor_t = torch.zeros(len(selected.local_op), dtype=torch.long, device=device) if not has_cursor else id_cursor
        count_v = 0 if free_count is None else free_count
        result = fn(
            state, scope,
            selected.applied, selected.valid, selected.kind, selected.local_op,
            selected.position, selected.order, selected.candidate,
            empty_1d if selected.head_role is None else selected.head_role, selected.head_role is not None,
            empty_1d if selected.stack_arity is None else selected.stack_arity, selected.stack_arity is not None,
            empty_1d if selected.identity is None else selected.identity, selected.identity is not None,
            empty_1d if selected.chunk is None else selected.chunk, selected.chunk is not None,
            empty_tl if selected.timeline is None else selected.timeline, selected.timeline is not None,
            empty_w if selected.reference_witness is None else selected.reference_witness, selected.reference_witness is not None,
            empty_r if selected.held_refresh is None else selected.held_refresh, selected.held_refresh is not None,
            empty_b if selected.held_bind is None else selected.held_bind, selected.held_bind is not None,
            operands, references, records,
            full_values, local_values, local_columns,
            column, free_ids, self.pending_ids,
            ClauseScope._table(self.binary, device),
            ClauseScope._table(self.unary, device),
            ClauseScope._table(clause_scope.binary, device),
            ClauseScope._table(clause_scope.unary, device),
            ClauseScope._table(clause_scope.binary_determined, device),
            ClauseScope._table(clause_scope.unary_determined, device),
            ClauseScope._table(clause_scope.unary_interpret, device),
            ClauseScope._table(clause_scope.binary_same_reference, device),
            self.percept_band, self.trial_base, self.trial_limit,
            cursor_t, count_v, has_cursor,
        )
        # The rule's node is its operator (the core applies the rule with a
        # choice of its own, which names none).
        stm_out = chunks.name_operator(result[0], selected)
        swapped_value = getattr(selected, 'swapped_value', None)
        if swapped_value is not None:
            swapped_node = getattr(selected, 'swapped_node', None)
            if swapped_node is None:
                swapped_node = chunks.swap_node(state, selected.candidate)
            transpose = selected.applied.bool() & (selected.kind == 3) & (swapped_node >= 0)
            stm_list = list(stm_out)
            stm_list[chunks.BUFFER] = chunks.write(stm_list[chunks.BUFFER], swapped_node, swapped_value, transpose)
            stm_out = tuple(stm_list)
        if has_cursor:
            return (stm_out, result[1], result[2], result[3], result[4])
        return (stm_out, result[1], result[2], result[3])


def leaf_orders(scope,records,*,batch,positions,orders):
    """Read the shifted order before lexical reference admission can change it."""
    members = torch.cat((records[batch,:,12:24],records[batch,:,24:36],scope[batch,:,2:]),0)
    stamps = positions.new_full(positions.shape, -1) if orders is None else orders
    if not members.shape[0]:
        return stamps.clone()
    match = (members[:, SOURCE-2] == -positions[:, None]-1) & (members[:, LEAVES-2] > 0)
    first = match.to(torch.int32).argmax(1)
    return torch.where(match.any(1), members[first, UNLOWERED-2], stamps)


def publication_sources(records, identities, held_ids, timelines, held, reference_kinds):
    """Locate the last journal write or first eligible node of the tree per timeline.

    The object write follows the subject write within a column. A node naming
    a lexical/identity reference takes precedence over another node.
    """
    subject = (identities[:, None] == records[:, 2]) & (records[:, 36] == 3)
    event = (identities[:, None] == records[:, 3]) & (records[:, 7] != 0) & (records[:, 11] == 0)
    actual = event & (records[:, 9] <= 0)
    alternative = event & (records[:, 9] > 0)
    column = torch.arange(len(records), device=records.device)
    # -1 means use the original MTM value. Odd addresses are object writes.
    moment = torch.stack((torch.where(actual, 2 * column + 1, torch.where(subject, 2 * column, -1)),
                          torch.where(alternative, 2 * column + 1, -1)), 1)
    if len(records):
        last = moment.amax(-1)
        at = last.clamp_min(0) // 2
        # Operand pairs for the publication. Equal indices denote one
        # operand, preserving its original autograd edge without a max.
        kind = records[:, 36][at]
        obj = (last % 2) == 1
        left = torch.where(obj, torch.where(kind == 1, 1, torch.where(kind == 2, 0, 2)),
                           torch.where(records[:, 6][at] > 0, 0, 2))
        right = torch.where(obj & ((kind == 1) | (kind == 2)), 1, 2)
        at = at.masked_fill(last < 0, -1)
    else:
        at = records.new_full((len(identities), 2), -1)
        left = right = at
    target = torch.arange(2, device=records.device)[None, :, None]
    match = (identities[:, None, None] == held_ids) & held & (timelines == target)
    field = match & ((reference_kinds == chunks.SYMBOL) | (reference_kinds == chunks.IDENTITY_REF))
    eligible = torch.where(field.any(-1, keepdim=True), field, match)
    seat = (eligible.int().argmax(-1).masked_fill(~eligible.any(-1), -1) if len(held_ids)
            else torch.full_like(at, -1))
    return torch.stack((at, left, right, seat), -1)


def identity_origins(identities, known, metadata, selected, journalled, positions):
    """Locate each new identity's introducing shift or operation in this stream."""
    from Meaning import require_sentence_tensor
    if not len(identities):
        return known, torch.zeros_like(positions)
    # A trailing empty record is the address of a missing shift or operation.
    metadata = torch.nn.functional.pad(metadata, (0, 0, 0, 1))
    member = identities[:, None] == metadata[:, IDENTITY-2]
    sources = metadata[:, SOURCE-2]
    shifted = member & (sources < 0)
    sequence = torch.arange(len(metadata), device=identities.device)
    first = torch.where(shifted, sequence, len(metadata)-1).amin(-1)
    has_shift = first < len(metadata)-1
    words = -sources[first]-1
    introduced = journalled & (selected[:, 3] < 0) & (selected[:, 2] == identities[:, None])
    actions = torch.nn.functional.pad(introduced, (0, 1), value=True).int().argmax(-1)
    local = (known[:, 0] == 0) & (identities > 0)
    require_sentence_tensor(~local | has_shift | (actions < len(journalled)),
                            'local identity in reading has no introducing operation in its journal', RuntimeError, streams=True)
    resolved = (member & (metadata[:, RESOLVED-2] != 0)).any(-1)
    new = torch.stack((torch.where(has_shift, 4, 3), torch.where(has_shift, words, actions),
                       torch.where(has_shift, metadata[first, RESOLVED-2], resolved)), -1)
    origins = torch.where(local[:, None], new, known)
    # Pending tokens mark every shifted mention. A new local identity only
    # marks its first shift. Later identities win when several name a leaf.
    pending = (known[:, 0] == 2) & (known[:, 2] == 0)
    marks = shifted & (pending[:, None] | (local[:, None] & (first[:, None] == sequence)))
    handles = torch.arange(1, len(identities)+1, device=identities.device)
    tickets = torch.where(marks, handles[:, None], 0).amax(0)
    # The final reading position owns a repeated source address.
    seats = torch.arange(len(positions), device=positions.device)
    same = (sources[:, None] < 0) & (-sources[:, None]-1 == positions)
    target = torch.nn.functional.pad(torch.where(same, seats, -1), (0, 1), value=-1).amax(-1)
    target = torch.where(target >= 0, target, len(positions))
    leaves = positions.new_zeros(len(positions)+1).scatter_reduce(0, target, tickets, 'amax')[:-1]
    return origins, leaves


def journal_associations(ledger, mentioned):
    """Stable first mention, known entries first, then zero padding."""
    from ReferenceLedger import _NONE
    sorted_ids, index = mentioned.sort(stable=True)
    first = torch.ones_like(mentioned, dtype=torch.bool)
    first[1:] = sorted_ids[1:] != sorted_ids[:-1]
    live = torch.zeros_like(mentioned, dtype=torch.bool).scatter(0, index, first) & (mentioned > 0)
    codes = ledger.journal_codes(mentioned)
    rank = torch.where(live, (codes == _NONE).long(), 2)
    order = rank.argsort(stable=True)
    return torch.where(live, mentioned, 0)[order], codes[order]


def identity_activity(scope, records):
    """Can this page's scope or any recorded operation introduce an identity?"""
    columns = (2, 3, 4, 6, 12 + IDENTITY - 2, 24 + IDENTITY - 2)
    return (scope[..., IDENTITY] > 0).any(1) | (records[..., columns] > 0).any((1, 2))


def publication_values(sources, held, journal, base):
    """Read both timelines in parallel. A held seat wins over an operation."""
    column, left, right, seat = sources.unbind(-1)
    result = base
    # An untouched retained identity can have a wider carrier than
    # this trial. Only a publication uses the trial's carrier.
    if base.shape[-1] != journal.shape[-1] // 3 or base.shape[-1] != held.shape[-1]:
        from Meaning import require_sentence_tensor
        require_sentence_tensor(((column < 0) & (seat < 0)).all(),
                                'journal publication and identity widths differ')
        return base
    if len(journal):
        operands = journal.reshape(len(journal), 3, -1)
        lhs = operands[column.clamp_min(0), left.clamp_min(0)]
        rhs = operands[column.clamp_min(0), right.clamp_min(0)]
        merged = torch.where((left == right)[..., None], lhs, torch.maximum(lhs, rhs))
        result = torch.where((column >= 0)[..., None], merged, result)
    if len(held):
        result = torch.where((seat >= 0)[..., None], held[seat.clamp_min(0)], result)
    return result


def capture(owner, state, scope, records, values, *, batch, positions, columns, actions,
            may_have_identities=True):
    """Translate the kept journal to closing handles, after the tensor walk.

    These compact host records have the Reading's lifetime. Their values are
    read from chunks or the existing numerical journal, never replayed.
    """
    from IdentityRows import allocator
    from Meaning import require_sentence_tensor
    pool = owner.mtm
    alloc = allocator(owner)
    row = records[batch]
    operation = (actions[:,0] == 1) | (actions[:,0] == 2)
    valid_column = (columns >= 0) & (columns < row.shape[0])
    require_sentence_tensor((~operation | valid_column), 'identity journal operations have invalid columns', streams=True)
    journalled = operation & valid_column
    # SHIFT and transpose have no identity transaction. The safe gather
    # address is not their provenance, including for identity enumeration.
    selected = row.index_select(0,torch.where(journalled,columns,0))
    selected = torch.where(journalled[:,None],selected,0)
    metadata = torch.cat((row[:,12:24],row[:,24:36],scope[batch,:,2:]),0)
    known = []
    actual, alternative = [], []
    if may_have_identities:
        mentioned = torch.cat((metadata[:, IDENTITY-2], selected[:, (2, 3, 4, 6)].reshape(-1)))
        ledger = pool.reference_ledger
        identity_ids, codes = journal_associations(ledger, mentioned)
        sources = publication_sources(row, identity_ids, state[chunks.IDENTITY][batch],
            state[chunks.TIMELINE][batch], chunks.named(state)[batch], state[chunks.REFS][batch, :, 0, 0])
        from BreakPacket import current
        resident = current() is not None and not pool.entries
        if resident:
            # No retained timelines to resolve. Leave zero padding behind
            # the live first mentions. Only a positive id can own a handle.
            pages, tokens = (), ()
        else:
            pages = [page for page in torch.stack((identity_ids, codes), 1).tolist() if page[0] > 0]
            identity_ids, sources = identity_ids[:len(pages)], sources[:len(pages)]
            tokens = ledger._decode('entry', (page[1] for page in pages))
    else:
        resident = False
        identity_ids = row.new_empty(0)
        sources = row.new_empty((0, 2, 4))
        pages, tokens = (), ()
    for page, token in zip(pages, tokens, strict=True):
        identity = page[0]
        if token is not None:
            entry = pool.entries[token]
            # Candidate counters are pool keys, never LTM occurrence addresses
            # (in particular, candidate zero is a valid retained candidate).
            known.append((5 if entry.order is not None else 2, token[-1], not entry.pending))
        elif identity in alloc.concepts and identity not in alloc.retired:
            # A durable symbol can be recalled without a current MTM token.
            # Its first bind in this journal is a use, not an introduction;
            # the closing must keep that symbol even if its chunk is evicted.
            known.append((1, identity, 1))
        else:
            known.append((0, 0, 0))
        base = (pool.value_of(entry).to(values) if token is not None else values.new_zeros(values.shape[-1]//3))
        branch = (pool.value_of(entry, timeline=len(entry.timelines)-1).to(values)
                  if token is not None and len(entry.timelines)>1 else base)
        actual.append(base)
        alternative.append(branch)
    width = values.shape[-1] // 3
    if resident:
        durable_ids = row.new_tensor(sorted(set(alloc.concepts).difference(alloc.retired)) + [-1])
        at = torch.searchsorted(durable_ids[:-1], identity_ids)
        durable = (identity_ids > 0) & (durable_ids[at] == identity_ids)
        known = torch.stack((durable, torch.where(durable, identity_ids, 0), durable), 1)
    else:
        known = row.new_tensor(known).reshape(-1, 3)
    base = (torch.stack((torch.stack(actual), torch.stack(alternative)), 1)
            if actual else values.new_zeros(len(identity_ids), 2, width))
    pair = publication_values(sources, state[0][batch], values[batch], base)
    pair = torch.where((identity_ids > 0)[:, None, None], pair, 0.)
    origins, leaves = identity_origins(identity_ids, known, metadata, selected, journalled, positions)
    events = selected[:, 2:8].clone()
    original = events[:, (0, 1, 2, 4)]
    keys = torch.cat((row.new_zeros(1), identity_ids))
    addresses = torch.arange(len(keys), device=row.device)
    translated = torch.where((keys > 0) & (original[..., None] == keys), addresses, 0).amax(-1)
    translated[:, 3] = torch.where((translated[:, 3] == 0) & (original[:, 3] != 0),
                                   -1, translated[:, 3])
    events[:, (0, 1, 2, 4)] = translated
    events = torch.where(journalled[:, None], events, 0)

    # The last journalled action for a column owns its reading handle.
    # The extra slot denotes a shift, transpose, or out-of-range source.
    size = row.shape[0]
    index = torch.where(journalled, columns, size)
    order = torch.arange(len(actions), device=row.device)
    by_column = row.new_full((size + 1,), -1).scatter_reduce(
        0, index, torch.where(journalled, order, -1), 'amax')
    def action_at(source):
        return by_column[torch.where((source >= 0) & (source < size), source, size)]
    timeline = selected[:, 8:12].clone()
    timeline[:, 2] = action_at(timeline[:, 2] - 1) + 1
    timeline = torch.where(journalled[:, None], timeline, 0)
    width = values.shape[-1]//3
    if row.size(-1) == REFERENCE_WITNESS:
        return dict(identity_ids=identity_ids, identity_origins=origins, identity_values=pair[:, 0],
                    identity_actions=events, identity_leaves=leaves, timeline_actions=timeline,
                    timeline_values=pair[:, 1], operation_resolved=journalled[:, None].expand(-1, 2),
                    operation_orders=selected.new_full((len(selected), 2), -1))
    writes = selected[:, IDEA_WRITES:IDEA_WRITES+18].reshape(-1, 3, 6).clone()
    restore = journalled & (writes[:, 0, 0] >= 0)
    earlier = action_at(writes[:, 0, 5])
    invalid = restore & (earlier < 0)
    require_sentence_tensor(~invalid, 'idea restoration reads an earlier event outside this reading',
                            streams=True)
    writes[:, 0, 5] = torch.where(restore, earlier, writes[:, 0, 5])
    writes = torch.where(journalled[:,None,None],writes,-1)
    # Only pending references need their grammatical witness at replay.
    operand_rows = alloc.layer(0).concept_rows(selected[:, :2])
    requested = selected[:, REFERENCE_WITNESS+2:REFERENCE_WITNESS+4]
    unresolved = torch.where(operand_rows >= 0, -1, requested)
    return dict(identity_ids=identity_ids,identity_origins=origins,identity_values=pair[:, 0],
        identity_actions=events,identity_leaves=leaves,timeline_actions=timeline,
        timeline_values=pair[:, 1],
        operation_resolved=selected[:,REFERENCE_WITNESS:REFERENCE_WITNESS+2].bool(),
        operation_orders=unresolved,
        held_refresh=torch.where(journalled[:,None,None],selected[:,OPERAND_REFRESH:OPERAND_REFRESH+6].reshape(-1,2,3),-1),
        held_bind=torch.where(journalled[:,None],selected[:,BIND_READ:BIND_READ+3],-1),
        held_writes=writes,
        # Includes STOP/wait reads, whose returned points have no consumer.
        held_round_reads=row[:,PRE_REFRESH:PRE_REFRESH+6].reshape(-1,2,3))
