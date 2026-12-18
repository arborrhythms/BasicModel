"""Fixed-width reads and allocation, including holes, misses and reuse."""
from contextlib import contextmanager
import torch
from chooser_fixtures import neutral_head

from HostReads import HostReads, accelerator_rules
from Memory import MediumTermMemory, Relations


@contextmanager
def checked_brick():
    with accelerator_rules(), HostReads() as census:
        yield
    census.assert_boundary()


def test_device_reservations_take_holes_in_order_and_never_wrap():
    pool = MediumTermMemory(capacity=4, n_vectors=16).reference_ledger
    pool.transient_used[1] = True
    active = torch.tensor([True, False, True, True, True])
    with checked_brick():
        ids = pool.reserve_transients(active)
        packed, count = pool.pack_free_transient_ids()
    assert ids.tolist() == [16, -1, 18, 19, -1]
    assert packed.tolist() == [-1] * 4
    assert torch.is_tensor(count) and count == 0
    pool.transient_used[2] = False
    reserve = torch.compile(pool.reserve_transients, backend='aot_eager', fullgraph=True)
    assert reserve(active).tolist() == [18, -1, -1, -1, -1]
    assert pool.transient_used.all()


def test_device_tagged_lookup_survives_reuse_and_checkpoint():
    rel = Relations(capacity=8)
    s, r = rel.SYMBOL, rel.RELATION
    a = rel.add(8, 9, truth_plus=.5)
    b = rel.add((r, a), 9, truth_minus=.75)
    refs = torch.tensor([[8, 9], [a, 9], [a, 9], [-1, -1]])
    tags = torch.tensor([[s, s], [r, s], [s, s], [0, 0]])
    read = torch.compile(rel.read_pairs, backend='aot_eager', fullgraph=True)
    with checked_brick():
        rows, evidence = rel.read_pairs(refs, tags)
    assert rows.tolist() == [a, b, -1, -1]
    assert evidence.tolist() == [[.5, 0.], [0., .75], [0., 0.], [0., 0.]]
    rel.retain([a])
    rel.add(11, 12, truth_plus=1.)
    restored = Relations(capacity=8)
    restored.load_state_dict(rel.state_dict())
    assert read(refs, tags)[0].tolist() == [a, -1, -1, -1]
    assert torch.equal(read(refs, tags)[1], restored.read_pairs(refs, tags)[1])


def test_thought_nodes_mask_missing_children_and_finished_lanes():
    from Language import OperationSelectionLayer
    from Memory import STMChunks
    from SentenceAttends import choose_nodes
    chooser = OperationSelectionLayer(d_model=8)
    stm = STMChunks.empty(3, 4, 8, order_caps=(1, 1))
    stm[STMChunks.READ][:, 0] = 1
    state = torch.rand(3, 6, 8)
    requests = torch.rand(3, 6, 3, 8)
    rows = torch.tensor([1, 2, 3])
    stops = torch.tensor([False, False, True])
    children = torch.tensor([[[0, -1], [0, 1], [-1, -1]]]).expand(3, -1, -1)
    legal = torch.tensor([[True, True, False], [False, True, True], [True, True, True]])
    remaining = torch.tensor([2, 1, 0])
    args = (chooser, stm, state, requests, rows, stops, children, legal, remaining)
    with checked_brick():
        result = choose_nodes(*args)
    assert result[0].tolist() == [0, 2, -1]
    assert result[1].tolist() == [[1., 0., 0.], [0., 0., 1.], [0., 0., 0.]]
    assert result[2].tolist() == [True, True, False]
    compiled = torch.compile(choose_nodes, backend='aot_eager', fullgraph=True)
    for x, y in zip(compiled(*args), result, strict=True):
        assert torch.equal(x, y)


def test_address_table_moves_with_encoder_and_is_rebuilt_from_layout():
    from WhereRegistry import WhereRegistry
    registry = WhereRegistry([('words', 4), ('image', (2, 2), (0, 1, 0))])
    registry.encoding.to(torch.get_default_device())
    layout = dict(registry.encoding.named_buffers())['box_table']
    assert layout.shape == (2, 7)
    assert 'box_table' not in registry.encoding.state_dict()
    addresses = torch.arange(8, device=layout.device)
    lookup = torch.compile(registry.place, fullgraph=True, backend='aot_eager')
    with checked_brick():
        places = lookup(addresses)
    assert torch.equal(registry.address(places), addresses)
    empty = WhereRegistry([('no words', 0)])
    assert (empty.place(addresses) == -1).all()


def test_thought_store_report_has_no_mutable_occupancy_shadow():
    from ThoughtStrata import construct
    row, = construct(1, 4, 8, episodic_concepts=4)
    row[1]
    snapshot = row.live_mask()
    snapshot.zero_()
    row[3]
    assert row.live_mask().tolist() == [False, True, False, True]


def test_capped_field_seats_do_not_overflow_into_another_order():
    from FieldProjection import field_seats
    reached = torch.tensor([[1, 0], [1, 1], [1, 0], [1, 1], [1, 1]], dtype=torch.bool)
    packed = torch.compile(field_seats, fullgraph=True, backend='aot_eager')
    for read in (field_seats, packed):
        rows, caps = read(reached, (4, 1), 1, live_caps=(1, 1))
        assert caps == (1, 1)
        assert rows.tolist() == [[0, 1], [4, 4]]


def test_resident_choice_rejects_stale_duplicate_and_unoccupied_roles():
    from Language import OperationSelectionLayer
    from SentenceAttends import choose_resident
    chooser = OperationSelectionLayer(d_model=8)
    reads = torch.tensor([[1, 0], [1, 1], [1, 0], [1, 0], [1, 0]])
    stamps = torch.ones(5, 2, 4)
    stamps[2, 0] = 0
    state = torch.rand(5, 6, 8)
    requests = torch.rand(5, 6, 2, 8)
    at = torch.tensor([[0], [0], [0], [0], [-1]])
    whens = torch.ones(5, 1, 4)
    occupied = torch.ones(5, 2, 3, dtype=torch.bool)
    occupied[3, 0, 0] = False
    args = (chooser, reads, stamps, state, requests, torch.tensor([0, 1]),
            torch.tensor([False, False]), torch.tensor([0, 1]), torch.tensor([True, False]),
            torch.ones(5, dtype=torch.long), at, whens, occupied)
    with checked_brick():
        actual = choose_resident(*args)
    assert actual[0].tolist() == [0, -1, -1, -1, 0]
    assert actual[2].tolist() == [True, False, False, False, True]
    compiled = torch.compile(choose_resident, backend='aot_eager', fullgraph=True)
    torch.testing.assert_close(compiled(*args), actual, atol=0, rtol=0)


def test_focused_unnamed_operands_offer_the_same_ordered_menu_without_reads():
    from test_normal_thought_controller import _catalog_world
    from Meaning import ConceptualMeaning, share_meaning_metadata
    from BreakPacket import BreakPacket
    model, registry, *_ = _catalog_world()
    v = torch.rand(model.shared_grammar.d_model)
    root = ConceptualMeaning.from_description(v, sentence_kind='idea')
    newer = ConceptualMeaning.from_description(v * .25, sentence_kind='idea')
    options = dict(result_meanings=(newer, newer), emissions=(root, newer))
    expected = registry.controller_candidates(root, root, root, **options)
    packet = BreakPacket()
    with share_meaning_metadata(), accelerator_rules(), HostReads() as census:
        with packet.brick(1, v.device):
            candidates = registry.controller_candidates(root, root, root, focused=True, **options)
            census.phase = 'packet'
    census.assert_boundary()
    actual = [item for item in candidates if item.enabled is None or bool(item.enabled)]
    assert [item.semantic_id for item in actual] == [item.semantic_id for item in expected]
    for item, reference in zip(actual, expected, strict=True):
        assert item.request.role_refs == reference.request.role_refs
        torch.testing.assert_close(item.request.roles, reference.request.roles, rtol=0, atol=0)


def test_stale_focus_cannot_supply_a_point_or_an_emission():
    from test_normal_thought_controller import _catalog_world
    from Meaning import ConceptualMeaning, share_meaning_metadata
    from BreakPacket import BreakPacket
    model, registry, *_ = _catalog_world()
    root = ConceptualMeaning.from_description(torch.rand(model.shared_grammar.d_model), sentence_kind='idea')
    stale = ConceptualMeaning.from_description(root.roles[0] + 1, sentence_kind='idea')
    expected = registry.controller_candidates(root, root, root, emissions=(root,))
    packet = BreakPacket()
    with share_meaning_metadata(), accelerator_rules(), HostReads() as census:
        with packet.brick(1, root.roles.device):
            proposed = registry.controller_candidates(root, root, root, focused=True,
                result_meanings=(stale,), emissions=(stale, root), premises=(((), stale),),
                matched=torch.zeros(1, dtype=torch.bool))
            census.phase = 'packet'
    census.assert_boundary()
    actual = [item for item in proposed if item.enabled is None or bool(item.enabled)]
    assert [item.semantic_id for item in actual] == [item.semantic_id for item in expected]
    for item, reference in zip(actual, expected, strict=True):
        torch.testing.assert_close(item.request.roles, reference.request.roles, rtol=0, atol=0)


def test_focus_repeated_existence_closes_only_the_same_operand():
    from SentenceAttends import choose_nodes, repeated_existence
    from Language import OperationSelectionLayer
    from types import SimpleNamespace as NS
    from Meaning import ConceptualMeaning, share_meaning_metadata
    chooser = OperationSelectionLayer(d_model=8)
    with torch.no_grad():
        neutral_head(chooser.chooser)
    value = torch.rand(8)
    previous = ConceptualMeaning.from_description(value, role_refs=(('sym', 4), None, None))
    changed = ConceptualMeaning.from_description(value + 1, role_refs=previous.role_refs)
    renamed = ConceptualMeaning.from_description(value, role_refs=(('sym', 5), None, None))
    state = torch.rand(4, 6, 8)
    requests = torch.rand(4, 6, 2, 8)
    reads = torch.ones(4, 2)
    rows = torch.tensor([0, 1])
    stops = torch.tensor([False, True])
    children = torch.full((4, 2, 3), -1, dtype=torch.long)
    legal = torch.ones(4, 2, dtype=torch.bool)
    remaining = torch.tensor([1, 2, 3, 0])
    # A sentence's meanings are admitted on the stream (no host read).
    with share_meaning_metadata(), checked_brick():
        repeats = torch.cat([repeated_existence((NS(semantic_id='exist', request=v), None), previous)
                             for v in (previous.detached(), changed, renamed, previous)])
        args = (chooser, reads, state, requests, rows, stops, children, legal, remaining, repeats)
        actual = choose_nodes(*args)
    assert actual[0].tolist() == [1, 0, 0, -1]
    assert actual[2].tolist() == [True, True, True, False]
    assert actual[1][0].tolist() == [0., 1.]
    compiled = torch.compile(choose_nodes, backend='aot_eager', fullgraph=True)
    torch.testing.assert_close(compiled(*args), actual, rtol=0, atol=0)


def test_signed_occurrence_winners_share_the_selected_work_budget():
    from ExtendedRecall import occurrence_winners
    scores = torch.tensor([[1., .5], [1., 0.], [.75, 0.], [0., .75]]).expand(4, -1, -1)
    trust = torch.tensor([.5, -.5, 1., 1.]).expand(4, -1)
    work = torch.tensor([4, 2, 0, 3])
    limit = torch.tensor([4, 4, 2, 1])
    with checked_brick():
        rows, winners, values, cutoff = occurrence_winners(trust, scores, limit, work)
    assert rows.tolist() == [[0, 1, 2, 3], [0, 1, -1, -1], [-1] * 4, [0, -1, -1, -1]]
    assert winners.tolist() == [[0, 1, 2, 3], [0, 1, 0, 1], [-1] * 4, [0, -1, 0, 0]]
    assert values.tolist() == [[.5, .5, .75, .75], [.5] * 4, [0.] * 4, [.5, 0., .5, .25]]
    assert cutoff.tolist() == [0, 2, 2, 1]
    compiled = torch.compile(occurrence_winners, backend='aot_eager', fullgraph=True)
    torch.testing.assert_close(compiled(trust, scores, limit, work),
                               (rows, winners, values, cutoff), rtol=0, atol=0)


def test_occurrence_ties_follow_window_order_even_when_admitted_in_reverse():
    from ExtendedRecall import occurrence_winners
    # Exact for buys the later occurrence first. Exact against then admits
    # the earlier occurrence, which wins the tied luminous for lane.
    scores = torch.tensor([[[.5, 1.], [1., 0.]]])
    trust = torch.tensor([[1., .5]])
    room = torch.tensor([2])
    with checked_brick():
        rows, winners, values, cutoff = occurrence_winners(trust, scores, room, room)
        empty = occurrence_winners(trust[:, :0], scores[:, :0], room, room)
    assert rows.tolist() == [[1, 0, -1, -1]]
    assert winners.tolist() == [[1, 0, 0, 0]]
    assert values.tolist() == [[.5, 1., .5, 1.]]
    assert cutoff.tolist() == [0]
    assert [part.tolist() for part in empty] == [[[-1] * 4], [[-1] * 4], [[0.] * 4], [0]]
