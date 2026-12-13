"""Serial ideas addressed by their thought-step .when in constructed STM.

Sentence and thought ideas share the model clock and RowTime ladder. A new
deposit advances it once; reads and updates keep the original address.
"""
from dataclasses import replace
import struct
from weakref import WeakKeyDictionary
import torch
from architecture import WHERE_WIRES

_THOUGHT_META_CACHE = WeakKeyDictionary()

from Memory import STMChunks as chunks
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


def _when_key_fn(dtype):
    if dtype == torch.float32:
        return lambda vals: [struct.unpack('<f', struct.pack('<f', float(v)))[0] for v in vals]
    is_int = dtype in (torch.int64, torch.int32, torch.int16, torch.int8, torch.uint8)
    return lambda vals: [int(v) if is_int else float(v) for v in vals]


def _tensor_key(t):
    base = t._base if t._base is not None else t
    return (id(base), base._version, t.shape, t.storage_offset())


def _meta_cache_key(state):
    read_t = state[chunks.READ]
    when_t = state[chunks.WHEN]
    truth_t = state[chunks.TRUTH]
    if (torch.compiler.is_compiling() or read_t.is_inference()
            or when_t.is_inference() or truth_t.is_inference()):
        return None, when_t.dtype
    return (_tensor_key(read_t), _tensor_key(when_t), _tensor_key(truth_t)), when_t.dtype


def _init_meta_cache(stm, state, batch):
    key, _ = _meta_cache_key(state)
    if key is None:
        return
    n_nodes = state[chunks.READ].shape[1]
    rows = {r: ([False] * n_nodes, [[0.0, 0.0, 0.0, 0.0] for _ in range(n_nodes)],
                [[0.0, 0.0] for _ in range(n_nodes)]) for r in range(batch)}
    cache = _THOUGHT_META_CACHE.get(stm)
    if cache is None:
        cache = {}
        _THOUGHT_META_CACHE[stm] = cache
    else:
        cache.clear()
    cache[key] = rows


def _cached_rows(stm, state):
    key, _ = _meta_cache_key(state)
    return _THOUGHT_META_CACHE.get(stm, {}).get(key)


def _restamp_meta_cache(stm, state, rows):
    key, _ = _meta_cache_key(state)
    if key is None:
        return
    cache = _THOUGHT_META_CACHE.get(stm)
    if cache is None or rows is None:
        return
    cache[key] = rows
    while len(cache) > 8:
        cache.pop(next(iter(cache)))


def _update_meta_cache_slot(stm, state, row, slot_idx, when, pair, previous):
    key, when_dtype = _meta_cache_key(state)
    if key is None:
        return
    cache = _THOUGHT_META_CACHE.get(stm)
    if cache is None or previous is None:
        return
    rows = {r: (list(e[0]), [list(w) for w in e[1]], [list(t) for t in e[2]])
            for r, e in previous.items()}
    entry = rows.get(row)
    if entry is not None:
        entry[0][slot_idx] = True
        if when is not None:
            entry[1][slot_idx] = _when_key_fn(when_dtype)(when)
        entry[2][slot_idx] = [
            pair[0].detach() if torch.is_tensor(pair[0]) else float(pair[0]),
            pair[1].detach() if torch.is_tensor(pair[1]) else float(pair[1]),
        ]
    cache[key] = rows
    while len(cache) > 8:
        cache.pop(next(iter(cache)))


def _snapshot_meta_cache(stm):
    cache = _THOUGHT_META_CACHE.get(stm)
    if not cache:
        return None
    state = getattr(stm, 'state', None)
    key = _meta_cache_key(state)[0] if state is not None else None
    rows = cache.get(key) if key is not None else None
    if rows is None:
        return None
    return {r: (list(e[0]), [list(w) for w in e[1]], [list(t) for t in e[2]])
            for r, e in rows.items()}


def _restore_meta_cache(stm, state, snap):
    key, _ = _meta_cache_key(state)
    if key is None or snap is None:
        _THOUGHT_META_CACHE.pop(stm, None)
        return
    cache = _THOUGHT_META_CACHE.get(stm)
    if cache is None:
        cache = {}
        _THOUGHT_META_CACHE[stm] = cache
    cache[key] = {r: (list(e[0]), [list(w) for w in e[1]], [list(t) for t in e[2]])
                  for r, e in snap.items()}
    while len(cache) > 8:
        cache.pop(next(iter(cache)))


def _row_meta_host(stm, row):
    """Return cached (read_bools, when_keys, truth_pairs, when_dtype) for ``row``."""
    state = stm.state
    read_t = state[chunks.READ]
    when_t = state[chunks.WHEN]
    truth_t = state[chunks.TRUTH]
    key, when_dtype = _meta_cache_key(state)
    can_cache = key is not None
    cache = _THOUGHT_META_CACHE.get(stm)
    if cache is None:
        cache = {}
        _THOUGHT_META_CACHE[stm] = cache
    if can_cache:
        rows = cache.get(key)
        if rows is not None and row in rows:
            entry = rows[row]
            return entry[0], entry[1], entry[2], when_dtype
    if can_cache:
        # Fetch all active batch rows in one batched transfer so sibling rows hit cache.
        if when_dtype == truth_t.dtype:
            meta_all = torch.cat(
                ((read_t > 0).to(when_dtype)[..., None], when_t, truth_t),
                dim=-1,
            ).tolist()
            rows = {}
            for r_idx, row_vals in enumerate(meta_all):
                rows[r_idx] = (
                    [v[0] != 0.0 for v in row_vals],
                    [v[1:5] for v in row_vals],
                    [v[5:7] for v in row_vals],
                )
        else:
            meta_all = torch.cat(((read_t > 0).to(when_dtype)[..., None], when_t), dim=-1).tolist()
            truth_all = truth_t.tolist()
            rows = {}
            for r_idx, (row_vals, t_vals) in enumerate(zip(meta_all, truth_all)):
                rows[r_idx] = (
                    [v[0] != 0.0 for v in row_vals],
                    [v[1:5] for v in row_vals],
                    t_vals,
                )
        cache[key] = rows
        while len(cache) > 8:
            cache.pop(next(iter(cache)))
        entry = rows[row]
        return entry[0], entry[1], entry[2], when_dtype
    if when_dtype == truth_t.dtype:
        meta = torch.cat(
            ((read_t[row] > 0).to(when_dtype)[:, None], when_t[row], truth_t[row]),
            dim=-1,
        ).tolist()
        read_bools = [r[0] != 0.0 for r in meta]
        when_keys = [r[1:5] for r in meta]
        truth_pairs = [r[5:7] for r in meta]
    else:
        meta = torch.cat(((read_t[row] > 0).to(when_dtype)[:, None], when_t[row]), dim=-1).tolist()
        read_bools = [r[0] != 0.0 for r in meta]
        when_keys = [r[1:5] for r in meta]
        truth_pairs = truth_t[row].tolist()
    return read_bools, when_keys, truth_pairs, when_dtype


def _index_with_slot(stm, when, row):
    state = stm.state
    index = chunks.locate(state, when, band=chunks.WHEN)
    read_bools, when_keys, _truth_pairs, when_dtype = _row_meta_host(stm, row)
    target_key = _when_key_fn(when_dtype)(when)
    matches = [i for i, (r, wk) in enumerate(zip(read_bools, when_keys)) if r and wk == target_key]
    if len(matches) > 1:
        raise ValueError('multiple thought chunks occupy the same .when address')
    if not matches:
        raise ValueError('thought chunk is absent at its .when address')
    return index, matches[0]


def _index(stm, when, row):
    return _index_with_slot(stm, when, row)[0]


def held(stm, row):
    """Enumerating a menu neither reads nor retains an evicted chunk."""
    live_items = [(index, item) for index, item in enumerate(stm._thought_contents[row]) if item is not None]
    if not live_items:
        return ()
    read_bools, when_keys, truth_pairs, when_dtype = _row_meta_host(stm, row)
    when_key = _when_key_fn(when_dtype)
    matched = [
        (slot_i, item)
        for slot_i, item in live_items
        if read_bools[slot_i] and when_keys[slot_i] == when_key(item[0])
    ]
    if not matched:
        return ()
    result = []
    for slot_i, (when, view) in matched:
        meaning = view.read()
        result.append((when, with_slots(meaning, open_slots(meaning),
            pair=truth_pairs[slot_i])))
    return tuple(result)


def recalled(stm, row):
    """Recalled records are read from their live slot, never the trace copy."""
    result = []
    for when, meaning in held(stm, row):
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
    pair = _row_meta_host(stm, row)[2][slot_idx]
    next_state = chunks.read(state, index, gate)
    previous = _cached_rows(stm, state)
    stm.set_state(next_state)
    _restamp_meta_cache(stm, stm.state, previous)
    meaning = item[1].read()
    return with_slots(meaning, open_slots(meaning), pair=pair)


def put(stm, meaning, when=None, row=0, *, existing=False):
    state = stm.state
    if meaning.roles.shape[-1] != state[0].shape[-1]:
        raise ValueError('thought content differs from the constructed STM width')
    gate = torch.arange(state[0].shape[0], device=state[0].device) == row
    pair = (0., 0.) if open_slots(meaning) else evidence_pair_raw(meaning)
    # Working content is the occupied ideas' union. Relations remain references.
    value = meaning.roles[meaning.role_mask].amax(0).detach().to(state[0])
    truth_val = (torch.stack([
        x.detach().to(device=state[0].device, dtype=state[chunks.TRUTH].dtype)
        if torch.is_tensor(x) else state[chunks.TRUTH].new_tensor(float(x))
        for x in pair
    ]) if any(torch.is_tensor(x) for x in pair) else state[0].new_tensor(pair, dtype=state[chunks.TRUTH].dtype))
    if existing:
        index, slot_idx = _index_with_slot(stm, when, row)
        _row_meta_host(stm, row)
        result = list(state)
        for field, member in ((chunks.BUFFER, value), (chunks.TRUTH, truth_val)):
            result[field] = chunks.write(state[field], index,
                member.expand(state[0].shape[0], *member.shape), gate)
        state = chunks.read(tuple(result), index, gate)
    else:
        if when is not None:
            raise ValueError('a new thought idea takes its .when from model time')
        read_bools, when_keys, _, when_dtype = _row_meta_host(stm, row)
        _, available = chunks.allocate_chunk(state, gate)
        has_room = chunks.room(state)[row]
        avail_i, has_room_i = torch.stack((available[row].long(), has_room.long())).tolist()
        if avail_i < 0:
            # With every node of the tree held the new node is dropped: the
            # idea is not placed and keeps no address in STM.
            return meaning
        if not has_room_i:
            raise OverflowError('thought focus cannot exceed the constructed STM capacity')
        when = _next_when(stm, row)
        target_key = _when_key_fn(when_dtype)(when)
        if any(r and wk == target_key for r, wk in zip(read_bools, when_keys)):
            raise ValueError('thought .when address is already occupied; use existing=True to update')
        state, _ = chunks.deposit(state, value.expand(state[0].shape[0], -1), gate,
            where=(-1.,) * WHERE_WIRES, when=when, truth=truth_val)
        slot_idx = int(avail_i)
    previous = _cached_rows(stm, stm.state)
    meaning = retain(stm, meaning, when, row, slot_idx, pair=pair)
    stm.set_state(state)
    _update_meta_cache_slot(stm, stm.state, row, slot_idx, None if existing else when, pair, previous)
    return meaning


def retain(stm, meaning, when, row, index, *, pair):
    """Keep the semantic view at a deposited slot's existing time and address."""
    data = bindings(meaning)
    data['_chunk_when'] = tuple(when)
    meaning = with_slots(meaning.annotated(bindings=data), open_slots(meaning), pair=pair)
    rows = list(stm._thought_contents)
    contents = list(rows[row])
    from ThoughtStrata import write
    contents[index] = (tuple(when), write(stm._thought_stores[row][index], meaning, key=when))
    rows[row] = tuple(contents)
    stm._thought_contents = tuple(rows)
    if hasattr(stm, 'mark_thought_slot'):
        stm.mark_thought_slot(row, index, True)
    return meaning


def begin(memory, meaning, row):
    stm = getattr(memory, '_thought_stm', None)
    if stm is None:
        return None
    # The incoming request has selected these resident operands. Read them
    # before allocating its focus, which can replace the least-recently read.
    for reference in dict.fromkeys(meaning.role_refs):
        if reference is not None and reference[0] == 'chunk':
            read(stm, reference[1], row)
    return bindings(put(stm, meaning, row=row)).get('_chunk_when')


def _write_serial(context, value):
    """Write the selected content into the episode's focus node; where the
    focus was dropped (the tree held every node) the write is dropped."""
    stm, when, row = context.stm, context.focus_when, context.row
    if stm is None:
        raise ValueError('serial write requires an open addressed focus chunk')
    if when is None:
        return value
    if bindings(value).get('_producing_operation') == 'infer' and not open_slots(value):
        alternatives = []
        matching = []
        for other_when, other in held(stm, row):
            if (other.role_refs == value.role_refs and torch.equal(other.role_mask, value.role_mask)
                    and bindings(other).get('_evidence_kind') != 'intuition'):
                alternatives.append((other_when, evidence_pair(other)))
                pair = tuple(max(a, b) for a, b in zip(evidence_pair(other), evidence_pair(value)))
                value = with_slots(value, (), pair=pair)
                if other_when != when:
                    matching.append(other_when)
        value = replace(value, bindings=dict(bindings(value), _alternative_pairs=tuple(alternatives)))
        for other_when in matching:
            put(stm, value, other_when, row, existing=True)
    return put(stm, value, when, row, existing=True)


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
    state = memory.thought_state(b=row)
    context = SimpleNamespace(stm=memory._thought_stm, focus_when=state.focus_when, row=row)
    evidence = dict(result.evidence)
    data = bindings(value)
    data['_evidence_kind'] = result.evidence_kind
    value = _write_serial(context, replace(value, bindings=data))
    evidence['meaning'] = value
    evidence['support_true'], evidence['support_false'] = evidence_pair_raw(value)
    if result.semantic_id == 'infer' and ('derivation' in evidence or 'intuition_derivation' in evidence):
        evidence['alternatives'] = bindings(value).get('_alternative_pairs', ())
    return replace(result, evidence=_freeze_boundary_value(evidence))
