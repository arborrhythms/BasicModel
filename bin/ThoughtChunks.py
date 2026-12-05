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
from ThoughtReferences import bindings, evidence_pair, open_slots, with_slots


def _next_when(stm, row):
    model = stm._time_owner()
    if model is None:
        raise RuntimeError('thought time requires its live model clock')
    model._advance_when_time()
    return tuple(model.present_code().tolist())


def attach(memory, stm):
    if stm is None:
        raise ValueError('thinking requires the constructed STM owner')
    memory._thought_stm = stm


def _when_key_fn(dtype):
    if dtype == torch.float32:
        return lambda vals: [struct.unpack('<f', struct.pack('<f', float(v)))[0] for v in vals]
    is_int = dtype in (torch.int64, torch.int32, torch.int16, torch.int8, torch.uint8)
    return lambda vals: [int(v) if is_int else float(v) for v in vals]


def _meta_cache_key(state):
    read_t = state[chunks.READ]
    when_t = state[chunks.WHEN]
    truth_t = state[chunks.TRUTH]
    if (torch.compiler.is_compiling() or read_t.is_inference()
            or when_t.is_inference() or truth_t.is_inference()):
        return None, when_t.dtype
    return (id(read_t), read_t._version, id(when_t), when_t._version, id(truth_t), truth_t._version), when_t.dtype


def _init_meta_cache(stm, state, batch):
    key, _ = _meta_cache_key(state)
    if key is None:
        return
    n_nodes = state[chunks.READ].shape[1]
    cache = _THOUGHT_META_CACHE.get(stm)
    if cache is None:
        cache = {}
        _THOUGHT_META_CACHE[stm] = cache
    for r in range(batch):
        cache[r] = (key, [False] * n_nodes, [[0.0, 0.0, 0.0, 0.0] for _ in range(n_nodes)],
                    [[0.0, 0.0] for _ in range(n_nodes)])


def _restamp_meta_cache(stm, state):
    key, _ = _meta_cache_key(state)
    if key is None:
        return
    cache = _THOUGHT_META_CACHE.get(stm)
    if not cache:
        return
    for r, entry in list(cache.items()):
        cache[r] = (key, entry[1], entry[2], entry[3])


def _update_meta_cache_slot(stm, state, row, slot_idx, when, pair):
    key, when_dtype = _meta_cache_key(state)
    if key is None:
        return
    cache = _THOUGHT_META_CACHE.get(stm)
    if not cache:
        return
    entry = cache.get(row)
    if entry is not None:
        entry[1][slot_idx] = True
        entry[2][slot_idx] = _when_key_fn(when_dtype)(when)
        entry[3][slot_idx] = [float(pair[0]), float(pair[1])]
    for r, item in list(cache.items()):
        cache[r] = (key, item[1], item[2], item[3])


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
        entry = cache.get(row)
        if entry is not None and entry[0] == key:
            return entry[1], entry[2], entry[3], when_dtype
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
    if can_cache:
        cache[row] = (key, read_bools, when_keys, truth_pairs)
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
    stm.set_state(next_state)
    _restamp_meta_cache(stm, stm.state)
    meaning = item[1].read()
    return with_slots(meaning, open_slots(meaning), pair=pair)


def put(stm, meaning, when=None, row=0, *, existing=False):
    state = stm.state
    if meaning.roles.shape[-1] != state[0].shape[-1]:
        raise ValueError('thought content differs from the constructed STM width')
    gate = torch.arange(state[0].shape[0], device=state[0].device) == row
    pair = (0., 0.) if open_slots(meaning) else evidence_pair(meaning)
    # Working content is the occupied ideas' union. Relations remain references.
    value = meaning.roles[meaning.role_mask].amax(0).detach().to(state[0])
    if existing:
        index, slot_idx = _index_with_slot(stm, when, row)
        read_bools, when_keys, truth_pairs, when_dtype = _row_meta_host(stm, row)
        result = list(state)
        for field, member in ((chunks.BUFFER, value), (chunks.TRUTH, state[0].new_tensor(pair))):
            result[field] = chunks.write(state[field], index,
                member.expand(state[0].shape[0], *member.shape), gate)
        state = chunks.read(tuple(result), index, gate)
        truth_pairs[slot_idx] = [float(pair[0]), float(pair[1])]
        read_bools[slot_idx] = True
    else:
        if when is not None:
            raise ValueError('a new thought idea takes its .when from model time')
        read_bools, when_keys, truth_pairs, when_dtype = _row_meta_host(stm, row)
        _, available = chunks.allocate_chunk(state, gate)
        if int(available[row]) < 0:
            # With every node of the tree held the new node is dropped: the
            # idea is not placed and keeps no address in STM.
            return meaning
        when = _next_when(stm, row)
        target_key = _when_key_fn(when_dtype)(when)
        if any(r and wk == target_key for r, wk in zip(read_bools, when_keys)):
            raise ValueError('thought .when address is already occupied; use existing=True to update')
        state, index = chunks.deposit(state, value.expand(state[0].shape[0], -1), gate,
            where=(-1.,) * WHERE_WIRES, when=when, truth=pair)
        slot_idx = int(index[row])
        if slot_idx < 0:
            raise OverflowError('thought focus cannot exceed the constructed STM capacity')
        read_bools[slot_idx] = True
        when_keys[slot_idx] = target_key
        truth_pairs[slot_idx] = [float(pair[0]), float(pair[1])]
    meaning = retain(stm, meaning, when, row, slot_idx, pair=pair)
    stm.set_state(state)
    _restamp_meta_cache(stm, stm.state)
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
    evidence['support_true'], evidence['support_false'] = evidence_pair(value)
    if result.semantic_id == 'infer' and ('derivation' in evidence or 'intuition_derivation' in evidence):
        evidence['alternatives'] = bindings(value).get('_alternative_pairs', ())
    return replace(result, evidence=_freeze_boundary_value(evidence))
