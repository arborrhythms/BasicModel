"""Host-Boundary Step C: canonical MTM state lives in preallocated device tables."""

import copy

import torch

from Memory import MediumTermMemory
from ReferenceLedger import (
    E_KEY, E_TRANSIENT, N_TOKEN, P_STEP, Event, ReferenceLedger, Timeline, _LedgerTable,
)


def _mtm(capacity=3, horizon=2):
    return MediumTermMemory(capacity, horizon=horizon, n_vectors=16, field_width=4, streams=1, concept_dim=4)


def _open(mtm, index, when=None):
    return mtm.open(('ltm', 's', index), kind=5, when=index if when is None else when, value=torch.ones(4))


def test_tables_are_preallocated_buffers_that_follow_the_module():
    mtm = _mtm()
    ledger = mtm.reference_ledger
    buffers = dict(ledger.named_buffers())
    for name in ('entry_rows', 'entry_live', 'event_rows', 'event_live',
                 'name_rows', 'name_live', 'pending_rows', 'pending_live',
                 'transient_ids', 'transient_used'):
        assert name in buffers
    assert ledger.entry_rows.shape[0] == ledger.capacity == ledger.pending_rows.shape[0]
    pointer = ledger.entry_rows.data_ptr()
    for index in range(ledger.capacity):
        _open(mtm, index)
    # Filling to capacity never reallocates the entry table.
    assert ledger.entry_rows.data_ptr() == pointer
    # No tensor is pinned away from the module: every table moves with it.
    assert 'entry_rows' not in ReferenceLedger.state_dict(ledger)
    assert ReferenceLedger._apply is torch.nn.Module._apply


def test_entry_table_is_authoritative_and_payload_is_a_cold_dict():
    mtm = _mtm()
    ledger = mtm.reference_ledger
    key = _open(mtm, 0)
    assert isinstance(mtm.entries, dict) and isinstance(mtm.entries, _LedgerTable)
    seat = ledger.entry_live.nonzero().flatten().tolist()
    assert len(seat) == 1
    assert int(ledger.entry_rows[seat[0], E_TRANSIENT]) == mtm.entries[key].transient
    assert ledger.table_report()['consistent']
    # First free seat allocation: the freed seat is reused.
    _open(mtm, 1)
    mtm.forget(key)
    assert not bool(ledger.entry_live[seat[0]])
    _open(mtm, 2)
    assert bool(ledger.entry_live[seat[0]])
    assert ledger._entry_keys[seat[0]] == ('ltm', 's', 2)
    # Standalone copies are plain reports; copies with the module keep tables.
    assert type(copy.deepcopy(mtm.entries)) is dict
    clone = copy.deepcopy(mtm)
    assert type(clone.entries) is _LedgerTable and clone.reference_ledger.table_report()['consistent']
    clone.forget(('ltm', 's', 2))
    assert ('ltm', 's', 2) in mtm.entries and ledger.table_report()['consistent']


def test_masked_argmin_eviction_prefers_stale_unused_oldest():
    mtm = _mtm(capacity=3)
    for index in range(3):
        _open(mtm, index)
    # A current use (beyond the stream's kept close) protects the oldest.
    mtm.keep_access(('ltm', 's', 0), 0)
    _open(mtm, 3)
    assert list(mtm.entries) == [('ltm', 's', 0), ('ltm', 's', 2), ('ltm', 's', 3)]
    # Retained references are protected from eviction.
    _open(mtm, 4)
    assert ('ltm', 's', 0) in mtm.entries
    mtm.open(('ltm', 's', 5), kind=5, when=5, value=torch.ones(4), retain=(('ltm', 's', 3),))
    assert ('ltm', 's', 3) in mtm.entries and ('ltm', 's', 4) not in mtm.entries
    assert mtm.reference_ledger.table_report()['consistent']


def test_token_of_matches_keys_names_identities_and_actor_events_on_device():
    mtm = _mtm(capacity=4)
    ledger = mtm.reference_ledger
    key = _open(mtm, 0)
    mtm.bind(key, ('ltm', 's', 7), kind=5, when=1)
    assert mtm.token_of(('ltm', 's', 7)) == key
    assert ledger.names_of(key) == [(key, None), (('ltm', 's', 7), None)]
    names = ledger.name_live & (ledger.name_rows[:, N_TOKEN] == ledger.entry_rows[ledger.entry_live, E_KEY][0])
    assert int(names.sum()) == 2
    assert mtm.token_of(mtm.entries[key].transient) == key
    event = Event(('ltm', 's', 40), 3, 0, 2)
    mtm.entries[key] = mtm.entries[key].with_actual(events=(event,))
    assert int(ledger.event_live.sum()) == 1
    assert mtm.token_of(('ltm', 's', 40)) == key
    assert ledger.tokens_at(('ltm', 's', 40)) == [key]
    assert mtm.token_of(('ltm', 's', 41)) is None
    mtm.entries[key] = mtm.entries[key].with_actual(events=())
    assert int(ledger.event_live.sum()) == 0 and mtm.token_of(('ltm', 's', 40)) is None
    collection = ('collection', 'reference', ('ltm', 's', 0), None)
    mtm.entries[collection] = mtm.entries[key].__class__(
        (), None, 0, 3, (Timeline(()),), transient=ledger._allocate_id())
    assert mtm.token_of(collection) == collection
    del mtm.entries[collection]
    assert mtm.token_of(collection) is None and ledger.table_report()['consistent']


def test_pending_table_evicts_oldest_step_and_expires_on_close():
    from Meaning import ConceptualMeaning
    mtm = _mtm(capacity=2, horizon=1)
    ledger = mtm.reference_ledger

    def hold(index):
        reference = ('ltm', 's', index)
        meaning = ConceptualMeaning.from_description(
            torch.ones(4), role_refs=(reference, None, None),
            bindings={'_open_references': (('referent', 0),)})
        mtm.hold_pending(reference, meaning)

    hold(0)
    ledger.pending_step += 1
    hold(1)
    hold(2)
    assert list(mtm.pending) == [('ltm', 's', 1), ('ltm', 's', 2)]
    assert sorted(ledger.pending_rows[ledger.pending_live, P_STEP].tolist()) == [1, 1]
    mtm.close(None, stream=0)
    assert len(mtm.pending) == 2
    mtm.close(None, stream=0)
    assert not mtm.pending and not bool(ledger.pending_live.any())


def test_restore_rebuilds_tables_from_checkpoint():
    mtm = _mtm(capacity=4)
    ledger = mtm.reference_ledger
    key = _open(mtm, 0)
    mtm.bind(key, ('ltm', 's', 3), kind=5, when=1)
    _open(mtm, 1)
    state = mtm.state()
    mtm.restore(None)
    assert not bool(ledger.entry_live.any()) and not bool(ledger.name_live.any())
    mtm.restore(state)
    assert list(mtm.entries) == [key, ('ltm', 's', 1)]
    assert mtm.token_of(('ltm', 's', 3)) == key
    assert ledger.table_report() == dict(entries=2, names=3, pending=0, events=0, consistent=True)


def test_request_payload_survives_detachment_break_and_checkpoint():
    from BreakPacket import BreakPacket
    from HostReads import HostReads, accelerator_rules
    from Meaning import ConceptualMeaning
    ledger = _mtm().reference_ledger
    original = torch.rand(4)
    cue = original.clone()
    packet = BreakPacket()
    with accelerator_rules(), HostReads() as census, packet.brick(1, cue.device):
        handle = ledger.keep_request(dict(cue=cue, content=cue[:2], predicate=None))
        meaning = ConceptualMeaning.from_description(cue, bindings={'request': handle}).detached()
        cue.zero_()
        census.phase = 'packet'
    census.assert_boundary()
    tag, slot = dict(meaning.bindings)['request']
    assert tag == 'request_slot' and type(slot) is int
    ledger.finish_requests()
    other = ledger.keep_request(dict(cue=cue))
    assert other != handle
    restored = _mtm().reference_ledger
    restored.restore(ledger.state())
    for source in (ledger, restored):
        payload = source.request_payload(slot)
        assert torch.equal(payload['cue'], original)
        assert torch.equal(payload['content'], original[:2])
        assert payload['predicate'] is None


def test_request_pages_preserve_precision_and_release_history_at_reset():
    ledger = _mtm().reference_ledger
    ledger._request_capacity = 2
    first = torch.rand(3).bfloat16()
    second = torch.rand(5)
    third = torch.rand(2)
    for cue in (first, second, third):
        ledger.keep_request(dict(cue=cue))
    for slot, cue in enumerate((first, second, third)):
        assert torch.equal(ledger.request_payload(slot)['cue'].float(), cue.float())
    ledger.restore(None)
    assert not ledger._saved_cue.numel()
    assert ledger.keep_request(dict(cue=third)) == ('request_slot', 0)


def test_request_overflow_is_deferred_and_does_not_alias_the_last_slot():
    import pytest
    from BreakPacket import BreakPacket
    from HostReads import HostReads, accelerator_rules
    ledger = _mtm().reference_ledger
    ledger._request_capacity = 1
    packet = BreakPacket()
    cue = torch.rand(4)
    with pytest.raises(OverflowError, match='reference request slab exhausted'):
        with accelerator_rules(), HostReads() as census, packet.brick(2, cue.device):
            first = ledger.keep_request(dict(cue=cue))
            failed = ledger.keep_request(dict(cue=cue + 1))
            assert first != failed
            assert ledger.request_payload(failed[1])['cue'] is None
            live = packet.sound()
            census.phase = 'packet'
    census.assert_boundary()
    assert packet.reads == 1 and not live.any()
    assert torch.equal(ledger.request_payload(first[1])['cue'], cue)


def test_break_reclaims_request_storage_without_renumbering_live_handles():
    import pytest
    from Meaning import ConceptualMeaning
    ledger = _mtm().reference_ledger
    cue = torch.rand(4)
    ledger.keep_request(dict(cue=cue + 1))
    tag, slot = ledger.keep_request(dict(cue=cue))
    meaning = ConceptualMeaning.from_description(cue, bindings={
        '_open_references': (('referent', 0),),
        '_reference_sites': ((0, {'request': (tag, slot)}),)})
    key = ('ltm', 's', 20)
    ledger.hold_pending(key, meaning)
    for _ in range(12):
        ledger.keep_request(dict(cue=cue + 2))
        ledger.finish_requests(prune=True)
        assert ledger._saved_cue.shape == (1, 4)
        assert len(ledger._request_shapes) == 1
        assert torch.equal(ledger.request_payload(slot)['cue'], cue)
    saved = ledger.state()
    assert len(saved['requests']) == 1
    ledger.restore(saved)
    assert torch.equal(ledger.request_payload(slot)['cue'], cue)
    del ledger.pending[key]
    ledger.finish_requests(prune=True)
    assert not ledger._saved_cue.numel() and not ledger._request_shapes
    assert ledger.keep_request(dict(cue=cue))[1] > slot
    with pytest.raises(KeyError):
        ledger.request_payload(slot)


def test_journal_identity_codes_match_typed_lookup_with_holes_and_collisions():
    from HostReads import HostReads, accelerator_rules
    from ReferenceLedger import E_NATIVE, _NONE
    mtm = _mtm()
    ledger = mtm.reference_ledger
    a, b = _open(mtm, 0), _open(mtm, 1)
    first, second = (mtm.entries[k].transient for k in (a, b))
    ids = torch.tensor([first, second, 999, first])
    expected = [mtm.token_of(i) for i in ids.tolist()]
    with accelerator_rules(), HostReads() as census:
        codes = ledger.identity_codes(ids)
    census.assert_boundary()
    assert ledger._decode('entry', codes.tolist()) == expected == [a, b, None, a]
    # An ambiguous integer alone cannot choose either actor.
    ledger.entry_rows[1, E_NATIVE] = first
    assert ledger.identity_codes(ids).tolist() == [_NONE, codes[1].item(), _NONE, _NONE]
    ledger.entry_rows[1, E_NATIVE] = _NONE
    mtm.forget(a)
    assert ledger._decode('entry', ledger.identity_codes(ids).tolist()) == [None, b, None, None]


def test_batched_reference_resolution_retains_alias_and_event_precedence():
    from HostReads import accelerator_rules, HostReads
    from ReferenceLedger import _NONE
    mtm = _mtm(capacity=4)
    ledger = mtm.reference_ledger
    first, later = _open(mtm, 0), _open(mtm, 1)
    name, shared = ('ltm', 's', 11), ('ltm', 's', 15)
    mtm.bind(later, name, kind=5, when=2)
    for key in (first, later):
        mtm.entries[key] = mtm.entries[key].with_actual(events=(
            Event(shared, 3, 0, 3), Event(name, 3, 0, 3), Event(later, 3, 0, 3)))
    refs = (first, shared, name, later, None, ('ltm', 's', 999), mtm.entries[first].transient)
    with accelerator_rules(), HostReads() as census:
        codes = ledger.token_codes(refs)
    census.assert_boundary()
    own, other = map(ledger._codes.lookup, (first, later))
    assert codes.tolist() == [own, own, other, other, _NONE, _NONE, own]
    assert ledger.tokens_for(refs) == [first, first, later, later, None, None, first]


def test_typed_transient_key_is_numeric_inside_training_scope():
    from BreakPacket import BreakPacket
    from ReferenceLedger import typed_transients
    mtm = _mtm()
    ledger = mtm.reference_ledger
    with BreakPacket().training_brick(1, ledger.entry_live.device):
        key = _open(mtm, 0)
        grant = mtm.entries[key].transient
        assert torch.is_tensor(grant) and grant.ndim == 0
        entries = dict(typed_transients(mtm.entries))
        assert type(entries[key].transient) is int
        by_id = {entries[key].transient: key}
        assert by_id[int(grant.clone())] == key
        assert mtm.entries[key].transient is grant
    assert by_id[mtm.entries[key].transient] == key


def test_seat_resolution_bounds_scratch_and_keeps_duplicate_actors():
    from ReferenceLedger import E_BIRTH, E_NATIVE, V_CODE, V_ROLE, V_SEAT, N_MENTION
    from torch.utils._python_dispatch import TorchDispatchMode
    ledger = _mtm(512).reference_ledger
    ledger.entry_live[:3] = True
    ledger.entry_rows[:3, E_KEY] = torch.tensor([10, 11, 12])
    ledger.entry_rows[:3, E_BIRTH] = torch.tensor([9, 4, 6])
    ledger.entry_rows[:3, E_NATIVE] = torch.tensor([70, 70, 71])
    ledger.name_live[0] = True
    ledger.name_rows[0, N_MENTION] = 30
    ledger.name_rows[0, N_TOKEN] = 12
    ledger.event_live[:259] = True
    ledger.event_rows[:259, V_CODE] = 20
    ledger.event_rows[:259, V_SEAT] = 1
    ledger.event_rows[:259, V_ROLE] = 0
    ledger.event_rows[256:259, V_SEAT] = 0
    ledger.event_rows[257:259, V_CODE] = torch.tensor([30, 11])
    codes = torch.tensor([20, 30, 11, 20, 20, 20]).expand(2048, -1)
    identities = torch.tensor([-1, -1, -1, -1, 70, 71]).expand_as(codes)
    flags = torch.arange(6)
    scratch = []

    class Storage(TorchDispatchMode):
        def __torch_dispatch__(self, op, types, args=(), kwargs=None):
            out = op(*args, **(kwargs or {}))
            if torch.is_tensor(out) and not op._schema.returns[0].alias_info:
                scratch.append(out.numel() * out.element_size())
            return out

    with Storage():
        result = ledger.resolve_seats(codes, identities, flags == 3, flags < 3)
    assert torch.equal(result, torch.tensor([1, 2, 1, -1, -1, 2]).expand_as(codes))
    assert max(scratch) <= 4 << 20
