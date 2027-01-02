"""The device break preserves publication order, ties and lane isolation."""
import pytest
import torch

from BreakPacket import BreakPacket


def test_one_packet_mixed_columns_and_rejection():
    packet = BreakPacket()
    observed = []
    columns = [torch.tensor([True, False, True]), torch.arange(6.).reshape(2, 3).T,
               torch.tensor([2**57 + 1, -1]), torch.empty(0, dtype=torch.bfloat16),
               torch.arange(7).reshape(1, 7)[:, 3], torch.empty((0, 7), dtype=torch.long)[:, 0]]
    saved = [v.clone() for v in columns]
    with packet.training_brick(2, 'cpu', queued=True):
        packet.report_counts(torch.tensor([1, 3]), observed.append)
        packet.report_tensors(columns, observed.append)
        packet.before_step()
        columns[1].zero_()
        assert not observed
    assert packet.reads == 1 and observed[0] == [1, 3]
    for a, b in zip(observed[1], saved, strict=True):
        assert torch.equal(a, b) and a.dtype == b.dtype
    with pytest.raises(ValueError, match='bad'):
        with packet.training_brick(2, 'cpu', queued=True):
            packet.report_tensors(columns, observed.append)
            packet.require(torch.tensor(False), 'bad')
    assert len(observed) == 2


def test_device_parents_skip_transitions_and_missing_names():
    from BrickBreak import parents
    names = torch.tensor([50, 7, 9, 11])
    refs = torch.tensor([[50, 9], [50, 7], [7, 11], [11, 99], [99, 7]])
    mask = torch.tensor([True, True, False, True, True])
    fallback = torch.tensor([-1, 2, -1, -1])
    assert parents(names, refs, mask, fallback).tolist() == [1, 2, -1, -1]


def test_checked_update_program_and_masks():
    from BrickBreak import finite, publish, lanes
    p = [torch.zeros(2), torch.zeros(1, 3)]
    q = [torch.ones_like(v) for v in p]
    assert finite(q)
    publish(p, q)
    assert all(torch.equal(a, b) for a, b in zip(p, q))
    q[1][0, 1] = float('nan')
    assert not finite(q)
    x = torch.arange(12).reshape(3, 2, 2)
    y, = lanes([x], torch.tensor([True, False, True]), [-1])
    assert torch.equal(y[1], x[1]) and (y[[0, 2]] == -1).all()


def test_form_tally_uses_exact_bytes_and_keeps_first_occurrence():
    from BrickBreak import tally
    rows = torch.tensor([[2, 1, 3, 7], [1, 1, 4, 0], [2, 1, 3, 9], [0, 0, 0, 0], [2, 1, 0, 0]])
    count = tally(rows)
    assert count.tolist() == [2, 1, 0, 0, 1]


def test_text_receipt_survives_detaching_and_keeps_utf8():
    from Output import _AnswerBytes, AnswerConstruction
    from SentenceBoundary import detached
    packet = BreakPacket()
    ids = torch.tensor([[65, 0, 0], [0xc3, 0xa9, 0]], dtype=torch.uint8)
    with packet.training_brick(2, 'cpu', queued=True):
        original = AnswerConstruction(ids, None, texts=_AnswerBytes(ids, packet))
        copy = detached(original)
    assert original.texts == copy.texts == ('A', 'é')
    assert packet.reads == 1


def test_reconstruction_matches_eager_witness_and_padding():
    from BrickBreak import decode
    ids = torch.tensor([[2, 3, 4], [8, -1, 7]])
    strengths = torch.tensor([[.1, .8, .3], [0., 0., 0.]])
    at = torch.tensor([[1, 1, 2], [1, 0, 1]])
    where = torch.tensor([[2], [0]])
    live = torch.tensor([[True], [False]])
    selected, weight = decode(ids, strengths, at, 4, where, live, torch.tensor([[7], [4]]))
    assert selected.tolist() == [[0, 3, 7, 0], [0, 0, 0, 0]]
    assert torch.equal(weight, torch.tensor([[0., .8, 1., 0.], [0., 0., 0., 0.]]))


def test_native_cache_snapshot_and_late_writes(tmp_path, monkeypatch):
    from test_compiled_word_chunk import _tiny_canonical_model
    model = _tiny_canonical_model(tmp_path, monkeypatch, ltm_capacity=32)
    mtm = model._concept_owner().mtm
    mtm.resident_rows = 6
    try:
        packet = BreakPacket()
        with mtm.resident_ideas(model):
            c = mtm.idea_cache
            store = c.store
            store.append_idea(torch.ones(store.nDim), trust=.25)
            with packet.training_brick(2, 'cpu', queued=True):
                c.stage_break(packet)
                packet.before_step()
                store.trust[0] = .75
            assert c._snapshot[1]['trust'][0] == .25
        assert model.ltm.trust[0] == .75
        with pytest.raises(ValueError, match='invalid'):
            with mtm.resident_ideas(model):
                store.trust[0] = .5
                with packet.training_brick(2, 'cpu', queued=True):
                    c.stage_break(packet)
                    packet.require(torch.tensor(False), 'invalid')
        assert model.ltm.trust[0] == .75 and c._snapshot is None
    finally:
        model.End()


def test_admitted_counts_stay_on_device_and_cold_witnesses_retain_lane_order():
    from types import SimpleNamespace
    from BrickBreak import stage
    rows = torch.tensor([[2, 65, 66], [1, 222, 0], [2, 65, 66], [1, 222, 7], [0, 0, 0]])
    rows._observed_roots = torch.tensor([0, 1, 0, 1, -1])
    store = SimpleNamespace(_form_batches=[rows], _form_hits={})
    table = SimpleNamespace(count=torch.tensor([4, 1]), threshold=2)
    ps = SimpleNamespace(percept_store=store, form_links=table, form_word_rows=torch.tensor([3, -1]),
                         _last_brick_unit_tensor=(1, 5, 2, rows))
    model = SimpleNamespace(perceptualSpace=ps)
    packet = BreakPacket()
    with pytest.raises(ValueError, match='reject'):
        with packet.training_brick(1, 'cpu', queued=True):
            stage(model, packet)
            packet.require(torch.tensor(False), 'reject')
            packet.before_step()
    assert not store._form_hits and not hasattr(ps, '_accepted_form_roots')
    assert not store._form_batches
    store._form_batches.append(rows)
    with packet.training_brick(1, 'cpu', queued=True):
        stage(model, packet)
        packet.before_step()
        assert not store._form_hits
    assert store._form_hits == {bytes([222]): 2}
    assert ps._accepted_form_roots[0].tolist() == [0, -1, 0, -1, -1]
    assert ps._last_brick_unit_tensor[-1][:, 0].tolist() == [0, 1, 0, 1, 0]


def test_long_binary_spellings_are_exact():
    from BrickBreak import tally
    a = [16, *([255] * 16)]
    b = a.copy()
    b[9] = 254
    c = a.copy()
    c[16] = 0
    assert tally(torch.tensor([a, b, a, c, b])).tolist() == [2, 2, 0, 1, 0]


def test_validation_undo_runs_once_on_late_failure():
    packet = BreakPacket()
    events = []
    with pytest.raises(ValueError, match='bad'):
        with packet.training_brick(1, 'cpu', queued=True):
            packet.on_rejection('lane', lambda: lambda: events.append('undo'))
            packet.require(torch.tensor(False), 'bad')
            packet.before_step()
            packet.after_checks(lambda: events.append('publish'))
    assert events == ['undo']


def test_gap_report_is_informational_above_reference():
    from brick_timing import gap_report
    row = gap_report([{}, {'between_scans_cpu_ms': 105}, {'between_scans_cpu_ms': 115}])
    assert row == dict(gaps=2, cpu_reference_ms=100, between_scans_cpu_ms=110)


def test_post_packet_batch_restores_history_on_nonfinite_answer():
    from Layers import WhatInteractionMemory
    from types import SimpleNamespace
    owner = SimpleNamespace(_what_slots=[(), ()], _what_closure_pressure=[0., 0.])
    with pytest.raises(FloatingPointError, match='NaN/Inf'):
        with WhatInteractionMemory.answer_batch_checks(owner) as checks:
            owner._what_slots[0] = (1,)
            owner._what_closure_pressure[1] = .25
            WhatInteractionMemory._detach_what_value([torch.ones(1), {'bad': torch.tensor(float('nan'))}], checks)
    assert owner._what_slots == [(), ()] and owner._what_closure_pressure == [0., 0.]


def test_form_publication_matches_eager_across_threshold_and_reuse():
    from types import SimpleNamespace
    from BrickBreak import stage
    from FormLinks import FormLinks, OpeningIndex
    from Layers import RadixLayer
    from Spaces import PartSpace
    from WordIdentity import WordIdentity

    def run(compiled):
        table = FormLinks(512, longest=4, rounds=0)
        store = RadixLayer(64, initial_cap=512)
        identity = store.identity = WordIdentity(store)
        identity.bind_forms(table)
        ps = SimpleNamespace(form_links=table, percept_store=store,
                             form_word_rows=torch.full((table.capacity,), -1),
                             form_part_rows=torch.full((table.capacity,), -1))
        for name in ('retire_delimiter_ephemerals', '_order_zero_cleanup_helpers', '_owning_model'):
            setattr(ps, name, getattr(PartSpace, name).__get__(ps))
        for words in ((b'cab', b'cab', b'ab'), (b'cab', b'ab', b'ab'), (b'ab', b'ab', b'cab', b'x')):
            data = torch.tensor([list(raw.ljust(4, b'\0')) for raw in words])
            sizes = torch.tensor(list(map(len, words)))
            store.observe_forms(sizes, data)
            if compiled:
                whole = SimpleNamespace(delimiter_values=lambda device: torch.tensor([32], device=device))
                before = OpeningIndex.snapshot(ps, whole)
                saved = before.count.clone()
                store._form_batches[-1]._observed_roots = table.read(data, sizes, admit=False)
                with BreakPacket().training_brick(1, 'cpu', queued=True) as packet:
                    stage(SimpleNamespace(perceptualSpace=ps), packet)
            PartSpace.admit_counted_forms(ps)
            if compiled:
                assert torch.equal(before.count, saved)
                current = OpeningIndex.current(ps)
                assert current is not None
                for name in OpeningIndex.columns:
                    assert torch.equal(getattr(current, name), getattr(table, name)), name
                assert torch.equal(current.words, ps.form_word_rows)
                assert torch.equal(current.parts, ps.form_part_rows)
        return (store.form_hits, identity.word_rows, identity.atoms,
                ps.form_word_rows, ps.form_part_rows, table.count, table.code, table.holder_sum)

    reference, actual = run(False), run(True)
    assert reference[:3] == actual[:3]
    assert actual[0] == {b'x': 1}
    for left, right in zip(reference[3:], actual[3:], strict=True):
        assert torch.equal(left, right)


def test_overlapping_boundary_masks_reset_once(monkeypatch):
    from test_autobind_from_cs import _make_radix_model
    from Memory import ParseFrontier
    model = _make_radix_model()
    stm = model.conceptualSpaces[0].stm
    stm.ensure_batch(4)
    masks = []
    reset = ParseFrontier.soft_reset_rows

    def capture(state, gate):
        masks.append(gate.tolist())
        return reset(state, gate)

    monkeypatch.setattr(ParseFrontier, 'soft_reset_rows', staticmethod(capture))
    with stm.boundary_rows():
        stm.clear([0, 3], hard=False)
        with stm.boundary_rows():
            stm.clear(0, hard=False)
            stm.clear([1], hard=False)
    assert masks == [[True, True, False, True]]


def test_post_step_answer_joins_sealed_checks_without_publishing():
    packet = BreakPacket()
    events = []
    ids = torch.tensor([[255, 0, 10]], dtype=torch.uint8)
    with packet.training_brick(1, 'cpu', queued=True):
        packet.require(torch.tensor(True), 'bad')
        packet.report_tensors([torch.tensor([37])], lambda fields: events.append(fields[0].item()))
        packet.before_step(wait_for_answer=True)
        packet.after_checks(lambda: events.append('weights'))
        assert torch.equal(packet.final_ids(ids), ids)
        assert events == []
    assert events == [37, 'weights'] and packet.reads == 1
