"""Device census for the tensor part of reference close and STM evaluation."""
from types import SimpleNamespace

import pytest
import torch

from BreakPacket import BreakPacket
from HostReads import HostReads, accelerator_rules
from Memory import STMChunks as C
from ReferenceLedger import Event
from TreeEvaluation import evaluate
from test_reference_ledger_tables import _mtm, _open


def test_reference_seats_and_clock_migration():
    mtm = _mtm(capacity=4)
    key = _open(mtm, 0)
    mtm.bind(key, ('ltm', 's', 7), kind=5, when=1)
    mtm.entries[key] = mtm.entries[key].with_actual(events=(Event(('ltm', 's', 40), 3, 0, 2),))
    ledger = mtm.reference_ledger
    ledger.closes[0] = 2
    ledger.accesses[key] = {0: 3}
    old = ledger._close_ticks._values, ledger._access_clocks._ticks
    ledger._apply(lambda t: t.clone())
    assert ledger._close_ticks._values is not old[0]
    assert ledger._access_clocks._ticks is not old[1]
    assert ledger.closes[0] == 2 and ledger.accesses[key][0] == 3
    refs = torch.full((1, 5, 2, 2), -1, dtype=torch.long)
    refs[0, :4, 0, 0] = C.OCCURRENCE
    refs[0, :4, 0, 1] = torch.tensor([0, 7, 40, 41])
    ids = torch.full((1, 5), -1, dtype=torch.long)
    ids[0, 4] = mtm.entries[key].transient
    with accelerator_rules(), HostReads() as census:
        seats = ledger.reference_seats(refs, ids, 's')
    census.assert_boundary()
    assert seats.tolist() == [[0, 0, 0, -1, 0]]


@pytest.mark.parametrize('seats', [3, 17])
def test_tree_forward_backward_packet_census(seats):
    # Binary node 0 consumes unary node 1 twice. The second lane has
    # no executable root. A third has a cycle and must not advance.
    layer = SimpleNamespace(ops=[torch.mul], unary_ops=[torch.square],
                            pair_rewrites=[False], bind_rules=[False])
    language = SimpleNamespace(
        language_layer=SimpleNamespace(operation_layer=layer),
        parts_of_speech=SimpleNamespace(_operation_symbols=torch.tensor([5, 6])),
        _parse_binary_operators=torch.tensor([0]), _parse_unary_operators=torch.tensor([1]),
        _compose_binary_rules=[SimpleNamespace(method_name='product')],
        _compose_unary_rules=[SimpleNamespace(method_name='square')])
    tree = [None] * len(C.FIELDS)
    tree[C.VINE] = torch.tensor([[0], [-1], [0]])
    tree[C.RESERVED] = torch.empty(3, 0, dtype=torch.long)
    tree[C.CHILDREN] = torch.full((3, seats, 2), -1, dtype=torch.long)
    tree[C.CHILDREN][0, 0] = 1
    tree[C.CHILDREN][0, 1, 0] = 2
    tree[C.CHILDREN][2, 0, 0] = 0
    tree[C.OPERATOR] = torch.tensor([[5, 6, -1], [-1, -1, -1], [6, -1, -1]])
    tree[C.OPERATOR] = torch.nn.functional.pad(tree[C.OPERATOR], (0, seats - 3), value=-1)
    values = torch.rand(3, seats, 4, requires_grad=True)
    def run():
        out, mask = evaluate(language, tree, leaves=values)
        return out, mask, torch.autograd.grad(out.sum(), values)[0]
    expected = run()
    packet = BreakPacket()
    with accelerator_rules(), HostReads() as census, packet.brick(3, values.device):
        actual = run()
        packet.require(actual[0].isfinite(), 'bad tree', streams=True)
        census.phase = 'packet'
    census.assert_boundary()
    assert census.count('packet') == packet.reads == 1
    for a, b in zip(actual, expected, strict=True):
        torch.testing.assert_close(a, b, atol=0, rtol=0)

def test_census_reports_in_brick_scalar_and_duplicate_packet():
    import pytest
    value = torch.ones(1)
    with accelerator_rules(), HostReads() as census:
        value.item()
    with pytest.raises(AssertionError, match='test_brick_host_boundary.py'):
        census.assert_boundary()
    with accelerator_rules(), HostReads() as census:
        census.phase = 'packet'
        value.tolist()
        value.tolist()
    with pytest.raises(AssertionError, match="1 packet"):
        census.assert_boundary()


def test_close_never_reopens_a_completed_field():
    from ThoughtStream import resolve_fields as close
    field = SimpleNamespace(thought_completed=True)
    fields = [field]
    assert not close(SimpleNamespace(_sentence_fields={}), fields, sentence=0, ready=[0])
    assert fields[0] is field


def test_shared_descent_matches_independent_address_charts():
    from test_open_attend import _read_kind
    owner, _, field = _read_kind()
    store = owner._concept_allocator.layer(0)
    value = field.expand(-1, 2, -1, -1).clone().requires_grad_()
    ids = torch.arange(len(value), device=value.device)[:, None].expand(-1, 2)

    def project(addresses):
        result, _ = owner._field_pi_columns(store, value, addresses, None, target_order=1)
        grad, = torch.autograd.grad(result.sum(), value)
        return result, grad

    for actual, expected in zip(project(ids), project(ids.contiguous()), strict=True):
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)


def test_timeline_writes_do_not_read_seats():
    mtm = _mtm()
    key = _open(mtm, 0)
    event = Event(('ltm', 's', 40), 3, 0, 2)
    updated = mtm.entries[key].with_actual(events=(event,))
    packet = BreakPacket()
    with accelerator_rules(), HostReads() as census, packet.brick(1, mtm.reference_ledger.entry_rows.device):
        mtm.entries[key] = updated
        census.phase = 'packet'
    census.assert_boundary()
    assert mtm.token_of(event.occurrence) == key


def test_stream_counts_and_checks_share_the_break():
    packet = BreakPacket()
    completed = []
    counts = torch.tensor([2, 0, 1])
    with accelerator_rules(), HostReads() as census, packet.brick(3, counts.device):
        packet.report_counts(counts, completed.extend)
        packet.require(counts >= 0, 'negative completion', streams=True)
        assert not completed
        census.phase = 'packet'
    census.assert_boundary()
    assert completed == [2, 0, 1]
    assert census.count('packet') == packet.reads == 1


def test_census_rejects_reads_after_packet():
    import pytest
    counts = torch.ones(2)
    with accelerator_rules(), HostReads() as census:
        census.phase = 'after'
        counts.tolist()
    with pytest.raises(AssertionError, match='after'):
        census.assert_boundary()


def test_compact_descent_preserves_active_gradients_and_reports_overflow():
    import pytest
    from Salience import _lower_rows
    values = torch.zeros(17, 3, 1, 2)
    values[[1, 5, 12, 16]] = torch.rand(4, 3, 1, 2) + 1
    values.requires_grad_()
    packet = BreakPacket()
    with accelerator_rules(), HostReads() as census, packet.brick(3, values.device):
        compact, ids = _lower_rows(values, 15, 4)
        gradient, = torch.autograd.grad(compact.sum(), values)
        census.phase = 'packet'
    census.assert_boundary()
    assert len(ids.unique()) == len(ids) == 4 and ids.max() < 15
    expected = values.detach().clone()
    expected[15:] = 0
    assert torch.equal(torch.zeros_like(values).index_copy(0, ids, compact), expected)
    assert torch.equal(gradient, (expected > 0).to(values))
    with pytest.raises(OverflowError, match='FieldPi'):
        with packet.brick(3, values.device):
            _lower_rows(values, 15, 2)
            assert not packet.sound().any()


def test_compact_field_pi_matches_exact_sparse_read_and_backward():
    from Salience import _lower_rows
    from test_open_attend import _read_kind
    owner, (x, y, _), field = _read_kind()
    store = owner._concept_allocator.layer(0)
    lo = store.order_start(1)
    values = torch.zeros_like(field).expand(-1, 2, -1, -1).clone()
    values[x, 0] = .5
    values[y, 1] = .25
    values.requires_grad_()

    def project(compact, ids):
        out, _ = owner._field_pi_columns(
            store, compact, ids[:, None].expand(-1, 2), None, target_order=1)
        return out, torch.autograd.grad(out.sum(), values)[0]

    active = (values[:lo].detach().amax((1, 2, 3)) > 0).nonzero().flatten()
    expected = project(values.index_select(0, active), active)
    with accelerator_rules():
        actual = project(*_lower_rows(values, lo, 4))
    for got, want in zip(actual, expected, strict=True):
        torch.testing.assert_close(got, want, rtol=0, atol=0)


def test_resident_roles_respect_occupied_placeholders_and_named_holes():
    from Meaning import ConceptualMeaning
    from ThoughtReferences import resident_roles, open_slots
    p = torch.rand(3, 8)
    named = (('sym', 1), ('sym', 2), None)
    slots = (
        ConceptualMeaning(p, (True, False, False)),
        ConceptualMeaning(p, (True, True, False), role_refs=named),
        ConceptualMeaning(p, (True, True, True)),
        ConceptualMeaning(p, (True, True, True), role_refs=named, sentence_kind='relation'),
        ConceptualMeaning(p, (True, True, True), role_refs=named,
            bindings={'_chain_view': True, '_open_references': (('referent', 0),)}),
        ConceptualMeaning(p, (True, True, True), role_refs=named,
            bindings={'_chain_view': True, '_open_references': (('referent', 0),),
                      '_bound_roles': (('referent', 0),)}),
        ConceptualMeaning(p, (True, True, True), role_refs=(*named[:2], ('sym', 3)),
            bindings={'_forward_references': ((2, 7),), '_open_references': (('referent', 2),)}))
    with accelerator_rules(), HostReads() as census:
        occupied, holes = resident_roles(slots)
    census.assert_boundary()
    assert torch.equal(occupied, torch.stack([s.role_mask for s in slots]))
    assert holes.tolist() == [[any(r == i for _, r in open_slots(s)) for i in range(3)] for s in slots]


def test_replaying_joint_imagination_preserves_both_query_gradients():
    from Salience import imagine
    from test_open_attend import _read_kind
    owner, _, concepts = _read_kind()
    width = (1 << 16) // (4 * len(concepts)) + 1
    a = concepts.detach().expand(-1, 1, width, -1).clone().requires_grad_()
    b = (a.detach() * torch.rand_like(a)).requires_grad_()
    dy = torch.rand_like(a), torch.rand_like(b)
    with accelerator_rules():
        reference = imagine(owner, (a, b), charted=False)
        expected = torch.autograd.grad(reference, (a, b), dy)
        actual = imagine(owner, (a, b), charted=False, replay=True)
    gradients = torch.autograd.grad(actual, (a, b), dy)
    torch.testing.assert_close(actual, reference, rtol=0, atol=0)
    torch.testing.assert_close(gradients, expected, rtol=0, atol=0)


def test_focus_idea_roundtrip_reads_no_occupancy_from_device():
    from Meaning import ConceptualMeaning
    from ThoughtStrata import construct, write
    from BreakPacket import BreakPacket
    from ThoughtReferences import with_slots

    value = torch.rand(8)
    stores = construct(1, 2, 8, episodic_concepts=1)
    meaning = with_slots(ConceptualMeaning.from_description(value, sentence_kind='idea'), ())
    slot = stores[0][0]
    packet = BreakPacket()
    with accelerator_rules(), HostReads() as census:
        with packet.brick(1, value.device):
            restored = write(slot, meaning, key=None, point=True).read()
            census.phase = 'packet'
    census.assert_boundary()
    torch.testing.assert_close(restored.roles, meaning.roles, rtol=0, atol=0)
    assert torch.equal(restored.role_mask, meaning.role_mask)


def test_reference_preview_keeps_fixed_device_pages_and_masks_evicted_seats():
    from test_reference_close import fixture
    from ReferenceLedger import _NONE
    resolver, store, atoms = fixture()
    pool = resolver.components.owner.mtm
    key = pool.open(('ltm', store.address_domain, 7), kind=5, when=1, value=atoms[0])
    chunks = C.empty(2, 4, len(atoms[0]), order_caps=(1, 1))
    chunks[C.REFS][:, 0, 0, 0] = C.OCCURRENCE
    chunks[C.REFS][:, 0, 0, 1] = 7
    chunks[C.READ][0, 0] = 1
    with accelerator_rules(), HostReads() as census:
        seats, codes = resolver.access_pages(chunks)
    census.assert_boundary()
    assert seats.shape == (*chunks[C.READ].shape, 7)
    assert codes.shape == (pool.reference_ledger.capacity,)
    assert seats[0, 0, -1] == pool.reference_ledger._codes.lookup(key)
    assert (seats[1, :, -1] == _NONE).all()


def test_completed_field_keeps_signed_trust_and_validates_at_break():
    from Meaning import ConceptualMeaning
    from Understanding import SentenceEndState
    value = ConceptualMeaning.from_description(torch.ones(8))
    weight = torch.tensor(-.5)
    packet = BreakPacket()
    with accelerator_rules(), HostReads() as reads:
        with packet.brick(1, weight.device):
            state = SentenceEndState(value, trust=weight, evidence=(weight.clamp_min(0), -weight))
            saved = state.detached()
            weight.zero_()
            reads.phase = 'packet'
    reads.assert_boundary()
    assert packet.reads == 1
    assert saved.trust == -.5 and saved.evidence == (0., .5)
    with pytest.raises(ValueError, match='source trust'):
        with packet.brick(1, weight.device):
            SentenceEndState(value, trust=torch.tensor(2.))
            assert packet.reads == 1


def test_requested_transient_and_known_payloads_need_no_selection_read():
    pool = _mtm(capacity=4)
    ledger = pool.reference_ledger
    key = _open(pool, 0)
    alias = ('ltm', 's', 2)
    pool.bind(key, alias, kind=5, when=1)
    requested = int(ledger.transient_ids[-1])
    packet = BreakPacket()
    with accelerator_rules(), HostReads() as census:
        with packet.brick(1, ledger.transient_ids.device):
            assert ledger.tokens_for((key, alias)) == [key, key]
            assert ledger._allocate_id(requested) == requested
            census.phase = 'packet'
    census.assert_boundary()
    before = ledger.transient_used.clone()
    with pytest.raises(RuntimeError, match='already in use'):
        with packet.brick(1, before.device):
            ledger._allocate_id(requested)
            assert packet.reads == 1
    assert torch.equal(ledger.transient_used, before)


def test_stored_extension_merges_members_and_ignores_padding_on_device():
    from Extension import _stored_values
    parents = torch.tensor([4, 4, 7])
    children = torch.tensor([1, 2, 2])
    owner = SimpleNamespace(_concept_allocator=SimpleNamespace(
        symbolic_part_edges=lambda: (parents, children)))
    ids = torch.tensor([4, 7, 5, -1, 8])
    votes = torch.tensor([[.2, .7], [.6, .1], [.5, .4], [1., 1.], [0., 0.]], requires_grad=True)
    packet = BreakPacket()
    with accelerator_rules(), HostReads() as census:
        with packet.brick(1, ids.device):
            names, lanes = _stored_values(owner, ids, votes)
            census.phase = 'packet'
    census.assert_boundary()
    assert names[names >= 0].tolist() == [1, 2, 5]
    assert not lanes[names < 0].any()
    assert torch.equal(lanes[names >= 0], torch.tensor([[.2, .7], [.6, .7], [.5, .4]]))
    lanes.sum().backward()
    assert votes.grad.tolist() == [[1., 2.], [1., 0.], [1., 1.], [0., 0.], [0., 0.]]


def test_journal_publication_uses_held_then_operation_then_original():
    from ChunkJournal import publication_values
    held = torch.tensor([[11., 12.]])
    journal = torch.tensor([[1., 4., 2., 3., 5., 6.]], requires_grad=True)
    sources = torch.tensor([[[0, 0, 1, -1], [0, 1, 2, 0]],
                            [[-1, -1, -1, -1], [0, 2, 2, -1]]])
    base = torch.full((2, 2, 2), .5)
    with accelerator_rules(), HostReads() as census:
        values = publication_values(sources, held, journal, base)
    census.assert_boundary()
    assert values.tolist() == [[[2., 4.], [11., 12.]], [[.5, .5], [5., 6.]]]
    values.sum().backward()
    assert journal.grad.tolist() == [[0., 1., 1., 0., 1., 1.]]


def test_overlap_reservation_covers_nested_and_repeated_forms():
    from BasicPercepts import run_capacity
    import itertools
    forms = (b'aa', b'aaa', b'aba', b'ab', b'ba')
    for width in range(8):
        capacity = run_capacity(forms, width)
        for units in itertools.product(b'ab', repeat=width):
            raw = bytes(units)
            count = sum(raw.startswith(form, i) for form in forms for i in range(width))
            assert count <= capacity
    assert run_capacity((b'ab',), 8) == 4
    assert run_capacity((b'aa',), 8) == 7


def test_large_field_factor_keeps_neutral_rows_and_tie_derivatives():
    from BasicPercepts import field_factor, lesser
    lanes = torch.rand(8, 256, 4, 2, requires_grad=True)
    rows = torch.rand(65, 4, 2)
    rows[0] = 0.
    rows[1] = lanes[0, 0].detach()
    rows.requires_grad_()
    with accelerator_rules(), HostReads() as census:
        actual = field_factor(lanes, rows)
    census.assert_boundary()
    total = rows.sum((-1, -2))[:, None, None]
    shared = lesser(lanes[None], rows[:, None, None]).sum((-1, -2))
    expected = torch.where(total > 0, shared / total.clamp_min(torch.finfo(rows.dtype).tiny), 1.)
    assert torch.equal(actual, expected)
    assert torch.equal(actual[0], torch.ones_like(actual[0]))
    assert torch.equal(torch.autograd.grad(actual.sum(), rows)[0],
                       torch.autograd.grad(expected.sum(), rows)[0])


def test_new_thought_store_allocates_in_the_writers_device_scope():
    from ThoughtStrata import construct
    stores = construct(1, 2, 8, episodic_concepts=1)
    like = torch.ones(8)
    with accelerator_rules(), HostReads() as reads:
        store = stores[0].ideas_of(0, device=like.device)
        store.episodic_values[0].copy_(like[:1])
        store.activity.index_copy_(0, like.new_zeros(1, dtype=torch.long), like[:1])
    reads.assert_boundary()
    assert stores[0][0] is store
    assert store.slots.device == store.parts.refs.device == like.device


def test_masked_silence_keeps_live_rows_and_stable_occurrence_names():
    from Interpret import SilenceLayer
    from Memory import LTM0
    from Occurrence import operand_name
    from architecture import WHERE_WIRES, WHEN_WIRES
    width = WHERE_WIRES + WHEN_WIRES
    reference, actual = (LTM0(width, capacity=5, episodic_concepts=2) for _ in range(2))
    for store in (reference, actual):
        store.append_idea(torch.ones(width), trust=.5)
    depth = torch.tensor([-1, 1, 3, -1, -1, 0])
    active = torch.tensor([True, True, True, False, True, True])
    expected = [-1] * len(depth)
    for lane in (0, 4):
        row = SilenceLayer.write(reference, reference.slots[0])
        expected[lane] = operand_name(reference.row_name(row))
    packet = BreakPacket()
    with accelerator_rules(), HostReads() as census:
        with packet.brick(len(depth), depth.device):
            heads = SilenceLayer.write_masked(actual, SilenceLayer.silent(depth, active))
            census.phase = 'packet'
    census.assert_boundary()
    assert packet.reads == 1 and heads.tolist() == expected
    assert len(reference) == len(actual) == 3
    for name in (*reference.columns, 'names_issued'):
        assert torch.equal(getattr(reference, name), getattr(actual, name)), name
    before = actual.row_names.clone()
    with pytest.raises(OverflowError, match='LTM0 construction capacity'):
        with packet.brick(3, depth.device):
            SilenceLayer.write_masked(actual, torch.ones(3, dtype=torch.bool))
            assert packet.reads == 1
    assert len(actual) == 3 and torch.equal(before, actual.row_names)


def test_staged_event_reuses_only_its_own_composed_point():
    from ClauseRow import Clause, Composition
    from Comprehension import from_stack
    from Meaning import ConceptualMeaning
    point = torch.rand(8)
    term = Composition(point)
    staged = point.clone()
    for result in (point, point.clone()):
        clause = Clause(ConceptualMeaning.from_description(point), point=point,
                        composition=term, identity=dict(event=1, result=result))
        with accelerator_rules(), HostReads() as census:
            resolved = from_stack(clause, {id(term): staged})
        census.assert_boundary()
        assert resolved.composition.point is staged
        assert resolved.identity['result'] is (staged if result is point else result)
        assert clause.identity['result'] is result


def test_transient_seat_is_resident_until_break():
    from ReferenceLedger import E_TRANSIENT
    mtm = _mtm(capacity=4)
    first = _open(mtm, 0)
    ledger = mtm.reference_ledger
    packet = BreakPacket()
    with accelerator_rules(), HostReads() as census:
        with packet.training_brick(1, ledger.entry_live.device):
            key = _open(mtm, 1)
            identity = mtm.entries[key].transient
            assert torch.is_tensor(identity)
            packet.require((ledger.entry_live & (ledger.entry_rows[:, E_TRANSIENT] == identity)).any(),
                           'missing reserved token')
            census.phase = 'packet'
    census.assert_boundary()
    assert packet.reads == 1
    assert type(mtm.entries[key].transient) is int
    assert mtm.entries[key].transient == mtm.entries[first].transient + 1
    assert ledger.table_report()['consistent']


def test_failed_brick_decodes_transient_for_rollback_without_publishing():
    mtm = _mtm()
    packet = BreakPacket()
    published = []
    with pytest.raises(ValueError, match='reject'):
        with packet.training_brick(1, 'cpu'):
            key = _open(mtm, 0)
            packet.report_bit(torch.tensor(True), published.append)
            packet.require(torch.tensor(False), 'reject')
    assert packet.reads == 1 and not published
    assert type(mtm.entries[key].transient) is int
    mtm.forget(key)
    assert not mtm.reference_ledger.transient_used.any()


def test_binding_an_actor_address_keeps_event_and_does_not_decode_it():
    mtm = _mtm(capacity=4)
    actor, target = _open(mtm, 0), _open(mtm, 1)
    address = ('ltm', 's', 10)
    event = Event(address, 3, 0, 2)
    mtm.entries[actor] = mtm.entries[actor].with_actual(events=(event,))
    assert mtm.token_of(address) == actor
    packet = BreakPacket()
    with accelerator_rules(), HostReads() as census:
        with packet.brick(1, 'cpu'):
            mtm.reference_ledger.bind(target, address, kind=5, when=3)
            census.phase = 'packet'
    census.assert_boundary()
    assert mtm.token_of(address) == target
    assert mtm.entries[actor].events == (event,)


def test_clocked_mention_closes_without_exporting_the_ledger():
    mtm = _mtm()
    key = _open(mtm, 0)
    ledger = mtm.reference_ledger
    ledger.keep_access(key, 0)
    with accelerator_rules(), HostReads() as census:
        ledger.close(None, stream=0, references=(key,))
    census.assert_boundary()
    assert ledger.closes[0] == 1
    assert ledger.accesses[key][0] == 1
    assert ledger.entries[key].refinement['mentions'][key] == (0, 1)


def test_packed_memory_mixed_lanes_and_second_append_stay_on_device():
    from Interpret import SilenceLayer
    from Memory import LTM0
    from architecture import WHERE_WIRES, WHEN_WIRES
    width = WHERE_WIRES + WHEN_WIRES
    store = LTM0(width, capacity=6, episodic_concepts=2)
    slots = torch.rand(5, 3, width)
    depth = torch.tensor([-1, 1, -1, 1, 1])
    active = torch.tensor([True, True, True, False, True])
    sound = torch.tensor([True, True, True, True, False])
    partial = torch.tensor([0, 0, 2, 0, 0])
    slots[3:] = torch.nan
    packet = BreakPacket()
    with accelerator_rules(), HostReads() as census:
        with packet.brick(len(depth), slots.device):
            heads = SilenceLayer.write_packed(store, slots, depth, active & sound, partial)
            more = SilenceLayer.write_masked(store, depth < 0)
            census.phase = 'packet'
    census.assert_boundary()
    assert packet.reads == 1
    assert heads.tolist() == [-3, -4, -6, -1, -1]
    assert more.tolist() == [-7, -1, -8, -1, -1]
    assert len(store) == 6
    assert store.row_names.tolist() == list(range(1, 7))
    assert torch.equal(store.slots[1:4], torch.stack((slots[1, 0], slots[2, 1], slots[2, 0])))
    assert not store.slots[[0, 4, 5]].any()


@pytest.mark.parametrize('sentences,batch', [(1, 8), (2, 4), (2, 8)])
def test_packed_training_one_packet(monkeypatch, eager_reading, sentences, batch):
    """Exercise the packed grammar after initialization, including backward."""
    _packed_packet(monkeypatch, sentences, batch)


@pytest.mark.parametrize('sentences', [1, 2])
def test_single_pump_one_packet(tmp_path, monkeypatch, eager_reading, sentences):
    from pathlib import Path
    base = Path(__file__).resolve().parents[1] / 'data' / 'BasicModel_dev4096.xml'
    config = tmp_path / 'pump.xml'
    config.write_text(base.read_text().replace(
        '<architecture>', '<architecture><singlePump>true</singlePump><viterbiCredit>true</viterbiCredit>'))
    _packed_packet(monkeypatch, sentences, 2, config)


def _packed_packet(monkeypatch, sentences, batch, config=None):
    from contextlib import contextmanager
    from pathlib import Path
    from Models import BaseModel
    from data import Data, SentenceStreamDataset
    from test_item10_sentence_bricks import _install_space_cut

    config = config or Path(__file__).resolve().parents[1] / 'data' / 'BasicModel_dev4096.xml'
    data = Data()
    data.load('math_chain')
    data.refresh_math_chain(answer_line=False)
    model, _ = BaseModel.from_config(str(config), data=data)
    try:
        model.train()
        # The batch is supplied here, by a loader that gives ``batch`` streams
        # whatever is asked of it. The configuration sizes its streams to
        # memory (``batchSize`` 0): 29 on this host alone, 8 or 4 under the
        # bounded runner's 8 GiB worker cap, where ``batch`` either exceeds
        # the streams or equals the estimate and the first epoch calibrates
        # at one stream against this loader's ``batch``. Size the model to
        # the batch it is given, as a driver does once it has calibrated.
        model.resize_streams(batch)
        model.set_run_marks(batch_size_calibrated=True)
        model._install_unit_span_fn()
        _install_space_cut(monkeypatch, model)
        model.sentences_per_brick = sentences
        texts = list('abcd') * (batch * sentences)
        model.inputSpace.data.train_input = texts
        ds = SentenceStreamDataset(texts, batch)
        monkeypatch.setattr(model.inputSpace.data, 'data_loader', lambda *a, **kw: SimpleNamespace(dataset=ds))
        optimizer = model.getOptimizer()
        model._optimizer = optimizer
        model.runEpoch(optimizer=optimizer, batchSize=batch, split='train', max_batches=1)
        packet = model.environment.packet
        brick = packet.brick
        census = HostReads()

        @contextmanager
        def measured(*args, **kwargs):
            with accelerator_rules(), census, brick(*args, **kwargs):
                yield packet

        monkeypatch.setattr(packet, 'brick', measured)
        enqueued, reads = packet.enqueued, packet.reads
        model.runEpoch(optimizer=optimizer, batchSize=batch, split='train', max_batches=1)
        # A training brick queues its one packet (485b8d6e78, 38f1778f02): the
        # producer reads nothing inside the brick, and the queued delivery is
        # the one host read, made after the brick has closed.
        census.assert_boundary()
        assert not census.reads
        assert packet.enqueued == enqueued + 1
        assert packet.reads == reads + 1
    finally:
        model.End()


def test_omission_targets_keep_negative_lane_and_duplicate_names_on_device():
    from LookForecast import LookForecast
    forecast = object.__new__(LookForecast)
    forecast.rows = (1, 3)
    forecast.index = torch.tensor([-1, 0, -1, 1, -1])
    form = torch.tensor([[0, 0, 1], [2, -1, 1]])
    targets = dict(bytes=True, word_bytes=(), withheld_form_rows=form,
                   draw=SimpleNamespace(forms=torch.ones(2, 3, 1, dtype=torch.bool)))
    # The third word exists in the inventory but is outside this forecast.
    table = SimpleNamespace(concept_rows=lambda names: torch.where(names > 0, names - 10, -1))
    forecast.owner = SimpleNamespace(_model=SimpleNamespace(_omission_targets=targets),
        form_identity=SimpleNamespace(form_names=torch.tensor([13, 11, 12])),
        _concept_allocator=SimpleNamespace(layer=lambda _: table))
    values = torch.rand(2, 2, 2, requires_grad=True)
    extent = torch.tensor([[True, True, False], [True, True, True]])
    with accelerator_rules(), HostReads() as census:
        restored = forecast._with_withheld_targets(values, extent)
        grad, = torch.autograd.grad(restored.sum(), values)
    census.assert_boundary()
    expected = values.detach().clone()
    expected[0, 1, 0] = expected[1, 0, 0] = 1.
    assert torch.equal(restored, expected)
    assert torch.equal(grad, (expected != 1.).to(grad))


def test_metal_sentence_regions_do_not_compile_scalar_branch_selectors(monkeypatch):
    """Metal currently lowers each full-order cond to a Python item()."""
    import FieldReverse
    import SentenceAttends
    import util
    from Models import BasicModel
    model = SimpleNamespace(conceptualSpaces=(), attention=SimpleNamespace(control=None))
    compiled = []
    def capture(fn, **kwargs):
        compiled.append(fn)
        return object()
    monkeypatch.setattr(util, 'compile', capture)
    import torch._functorch.config as config
    with config.patch(donated_buffer=False):
        for key in ('IOBUF', 'FUSE', 'REALIZE'):
            monkeypatch.setenv('BASICMODEL_MPS_' + key, '16')
        BasicModel._enable_sentence_regions(model, 'inductor', 'mps')
    regions = model._compiled_sentence_regions
    assert not model._compiled_narrow
    assert regions['narrow'] is SentenceAttends.narrow
    assert regions['field_reverse'] is FieldReverse._reverse_core
    from ChunkJournal import ChunkJournal
    assert regions["chunk_journal_apply"] == ChunkJournal._apply_core
    assert len(compiled) == len(regions) - 3
    assert SentenceAttends.Attends._look_and_spread_core in compiled


def test_feature_table_reads_live_sigma_without_decoding_pairs():
    from FeatureTable import FeatureTable
    table = FeatureTable()
    basic = SimpleNamespace(index=(0, 1), occurrences=(), revision=1, identity_width=2,
                            place_rows={}, width=2, value_codes=torch.eye(2), full=True,
                            what_weights=lambda at: torch.eye(2).index_select(0, at))
    # Two signs address the same percept. As in order_zero_reads the
    # last physical place wins. A delayed column cannot supply a form.
    weights = torch.tensor([5., 1., 3., -2., 2., 3.])
    sigma = SimpleNamespace(value=weights, _topology=0, nOutput=3, nInput=4,
        occupied_places=lambda: torch.arange(6),
        entry_addresses=lambda: torch.tensor([[0, 0], [0, 0], [0, 1], [1, 1], [1, 3], [2, 1]]),
        weights=lambda: weights)
    owner = SimpleNamespace(order_zero=sigma, basic_percepts=basic, nVectors=3,
                            _oz_keyed_rows=lambda device: torch.arange(2, device=device))
    rows, fallback = torch.arange(3), torch.tensor([-1, 0, -1])
    with accelerator_rules(), HostReads() as census:
        first = table.forms(owner, rows, fallback)
        weights[3] = 1.
        second = table.forms(owner, rows, fallback)
    census.assert_boundary()
    assert torch.equal(first, torch.tensor([[.25, .75], [1., 0.], [0., 0.]]))
    assert torch.equal(second, torch.tensor([[.25, .75], [0., 1.], [0., 0.]]))


def test_device_definition_fold_uses_admitted_witnesses_without_row_enumeration():
    import DefinitionFold
    # One class with one live witness in the first stream only.
    field = torch.zeros(1, 2, 1, 2)
    field[0, 0, 0, 0] = .75
    read = torch.tensor(.25, requires_grad=True)
    owner = SimpleNamespace(
        _field_inventory_rows=lambda device: torch.tensor([1], device=device),
        _concept_rung_presence=lambda *args, **kwargs: read.expand(1, 1, 1, 2),
        _def_fold_host=(torch.tensor([2]), torch.tensor([1]), torch.tensor([[1., 0.]]),
                        torch.tensor([2]), torch.tensor([0])))
    packet = BreakPacket()
    with accelerator_rules(), HostReads() as census:
        with packet.training_brick(2, field.device):
            costs = DefinitionFold.loss(owner, DefinitionFold.prepare(owner, field, staged=True))
            costs.sum().backward()
            census.phase = 'packet'
    census.assert_boundary()
    assert torch.equal(costs, torch.tensor([.25, 0.]))
    assert read.grad == -1.
