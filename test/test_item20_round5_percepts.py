"""Basic percept boundaries, live reads, recurrence and fixed construction."""
from Memory import Ideas
from types import SimpleNamespace as NS
import torch
import pytest
from torch import nn

from BasicPercepts import BasicPercepts
from test_item20_round5_memory import receipt
from nomination_fixtures import recurrent_word, nominated_forms


def percepts(capacity=4):
    from Spaces import Codebook
    from test_form_subspaces import property_book
    native = Codebook(); native.W = nn.Parameter(torch.tensor([
        [1., 0., 0.], [0., 1., 0.], [0., 0., 1.]]))
    whole = property_book(rows=2)
    with torch.no_grad():
        whole.primitive_properties.members[0, 97] = .4
        whole.primitive_properties.members[1, 97] = .7
        whole.primitive_properties.observed[:, 97] = True
    whole.begin_forward()
    from test_form_subspaces import P
    basic = BasicPercepts(NS(_basis=native), 3, P, capacity)
    basic.bind(whole)
    return basic, native, whole


def test_basic_table_is_preallocated_and_full_raises_without_resize():
    basic, native, whole = percepts(2)
    pointer, shape = basic.promoted.data_ptr(), basic.promoted.shape
    a = basic.reserve((0,), (0,), word=10)
    b = basic.reserve((0, 1), (1,), word=11)
    assert a != b and int(basic.count) == 0
    torch.testing.assert_close(basic.code(a), torch.cat((native.W[0], whole.lookup_rows(0)[3:])))
    torch.testing.assert_close(basic.code(b)[:3], native.W[:2].amax(0))
    with pytest.raises(OverflowError, match='capacity'): basic.reserve((2,), ())
    assert (basic.promoted.data_ptr(), basic.promoted.shape) == (pointer, shape)
    receipt('basic-construction', dict(capacity=2, reserved=2, promoted=0, shape=list(shape),
        full_raises=True, resized=False, centroid=True))


def test_basic_read_ties_both_towers_and_teaches_the_properties():
    basic, native, whole = percepts()
    row = basic.reserve((0,), (0,))
    primitive = whole.primitive_properties
    spans = torch.tensor([[[0, 1]]])
    source = (torch.tensor([[0]]), spans, primitive, torch.tensor([[97]]), spans)
    field = basic.read(source, spans, (row,))
    # A basic percept is a row of the first Pi (rule 6): its run of parts is
    # its presence on both lanes, its whole read on its own lanes. Its part
    # is present wholly, its whole .4 for; nothing is read against (item
    # 1.4, §10.2).
    presence, whole_pair = 1., torch.tensor([.4, 0.])
    torch.testing.assert_close(field.values[0, 0, 0], presence * whole_pair)
    # The read gives the memberships their gradient: order zero's read of
    # which bytes belong to a property takes its error.
    assert field.values.requires_grad
    absent = (torch.tensor([[1]]), spans, primitive, torch.tensor([[97]]), spans)
    assert basic.read(absent, spans, (row,)).values.count_nonzero() == 0
    from FormContainment import audit
    result = audit(basic)
    assert result['premises'] == 'basic_percepts'
    assert not result['tower0']['violating_pairs'] and not result['tower1']['violating_pairs']
    receipt('basic-read-gradient', dict(positive=.4, negative=.6, absent=0,
        member_gradient=0., audit=result))


def test_basic_read_preserves_ordered_part_witnesses_after_native_fusion():
    from Layers import RadixLayer
    from WordIdentity import WordIdentity
    _, _, whole = percepts()
    # The store has a part map: each character a part of its own, and the
    # run of a row's parts that spells no stored form a part of its own.
    native = RadixLayer(64, initial_cap=16)
    native.identity = WordIdentity(native)
    a, b, ab = [native.insert(value) for value in (b'a', b'b', b'ab')]
    native.part_groups[ab] = (a, b)
    basic = BasicPercepts(native, 64, 0, 4)
    forward, reverse, repeat = [basic.reserve(parts, ()) for parts in ((a, b), (b, a), (a, a))]
    spans = torch.tensor([[[0, 2]]])
    field = basic.read((torch.tensor([[ab]]), spans, whole.primitive_properties,
        torch.tensor([[97, 98]]), spans), spans, (forward, reverse, repeat))
    assert field.values[:, 0, 0, 0].tolist() == [1., 0., 0.]
    # The fused part is descended to its two part events, and the forward
    # row is read at the occurrence that holds its run in order.
    assert field.spans[0, :2].tolist() == [[0, 1], [1, 2]]
    whole = [a for a, span in enumerate(field.spans[0].tolist()) if span == [0, 2]]
    assert whole and float(field.events[0, 0, whole[0], 0]) == 1.
    receipt('basic-native-descent', dict(fused_rows=1, part_events=2,
        preserved_order=True, preserved_multiplicity=True, byte_retiling=False))


def test_stored_forms_of_one_set_of_characters_are_told_apart():
    """(a, b), (b, a) and (a, a) stored as forms: each row reads for at its
    own form and nothing at the other two. They are told apart by their
    parts, a stored form being a part of its own: the three codes in the
    parts half differ. The wholes half is a set (item 1.5, 49bcfe83c9: a
    form's whole is the OR of its characters' groups), so ``ab`` and ``ba``,
    of one set of characters, have one tightest whole, and it holds that of
    ``aa``."""
    from test_item17_code import coded, _read_form
    forms = (b'ab', b'ba', b'aa')
    identity, basic, book, rows = coded(forms)
    read = torch.stack([_read_form(basic, book, form, [rows[w] for w in forms]) for form in forms])
    torch.testing.assert_close(read[..., 0].cpu(), torch.eye(3))
    parts = [identity.form(form) for form in forms]
    assert all(not torch.equal(parts[i], parts[j]) for i in range(3) for j in range(i))
    ab, ba, aa = (identity.tightest(identity.parts(form)) for form in forms)
    assert torch.equal(ab, ba) and bool(ab.any())
    assert bool((aa <= ab).all()) and bool(aa.any())


def test_basic_compose_presence_keeps_the_existing_weighted_mean_pullback():
    from FormCentroids import BasicSpanWholes, presence_read
    basic, native, whole = percepts()
    a, b = basic.reserve((0,), (0,)), basic.reserve((1,), (1,))
    rows = torch.tensor([[a, b]])
    counts = torch.nn.functional.one_hot(torch.tensor([[97, 97]]), 256).float()
    weights, codes = basic.word_weights(counts, rows)
    weights = torch.diag_embed(weights)
    prefix = torch.cat((weights.new_zeros(1, 1, 2), weights.cumsum(1)), 1)
    bank = BasicSpanWholes(prefix, codes)
    whole_read = bank.read_presence(torch.tensor([[[0, 2]]]))
    expected = presence_read(weights.sum(1, keepdim=True), codes)
    torch.testing.assert_close(whole_read.carrier, expected.carrier)
    gradients = torch.autograd.grad(whole_read.carrier.sum(), (whole.primitive_properties.members, native.W))
    assert all(torch.isfinite(value).all() and bool(value.abs().any()) for value in gradients)
    receipt('basic-compose-gradient', dict(member_norm=float(gradients[0].norm()),
        native_norm=float(gradients[1].norm()), finite=True, weighted_presence_unchanged=True))


def test_recurring_basic_collection_does_not_promote_by_count():
    from test_cs_sparse_weights import _cs
    from Memory import LTM0
    from ClauseRow import attach_clause_index
    from MemoryLink import Occurrence
    basic, native, whole = percepts()
    owner = _cs(nS=64, dim=basic.width)
    object.__setattr__(owner, '_basic_percepts', basic)
    store = Ideas(basic.width, capacity=8, percept_width=0, relation_capacity=8192, address_domain='stm-v1', working=True)
    attach_clause_index(NS(), store, owner)
    assert not hasattr(owner, 'concept_mint_count')
    row = basic.reserve((0,), (0,), word=10)
    concept_ids = set(owner._concept_allocator.symbol_types)
    collection = None
    for clock in range(3):
        point = basic.code(row)
        index = store.append_idea(point)
        key = owner.link(Occurrence(store.occurrence_of(index), concept=('bp', row), kind='percept', order=-1), {},
            value=point, where=None, when=clock, stream=0)
        assert collection is None or key == collection
        collection = key
        owner.mtm.close(store, stream=0)
        assert int(basic.count) == 0
    assert not basic.promoted[row] and owner.mtm.entries[collection].symbol is None
    assert set(owner._concept_allocator.symbol_types) == concept_ids
    receipt('basic-recurrence', dict(closes=3, promoted_rows=0, new_order_zero_concepts=0,
        transient_released=owner.mtm.entries[collection].transient is None))


def test_supplied_training_form_declares_the_basic_percept_at_admission(monkeypatch):
    from test_mm_xor import _fresh_model
    import util
    from Corpus import admit_training_forms
    monkeypatch.setattr(util, 'TheCompileBackend', 'none')
    model, _, _ = _fresh_model('data/XOR_grammar.xml')
    try:
        words = nominated_forms(model, ('hello world',))
        model._flush_partspace_promotions()
        table = model._concept_owner().basic_percepts
        assert words and all(bool(table.promoted[table.words[word]]) for _, word in words)
        assert table.capacity == 256
        receipt('basic-declared', dict(forms=len(words), declared=len(words), capacity=table.capacity))
    finally:
        model.End(); model.symbolSpace.soft_reset()


def test_basic_centroid_small_mass_pullback_preserves_the_presence_repair():
    """§45.8's local reciprocal-mass failure mechanism on the new percept bank."""
    from FormCentroids import BasicSpanWholes, weighted_mean
    basic, native, whole = percepts()
    basic = basic.double(); native = native.double(); whole = whole.double()
    basic.native._basis = native
    basic.bind(whole)
    mass = 1.23036884e-7
    with torch.no_grad():
        whole.primitive_properties.members[:, 97] = torch.tensor([.25, .75], dtype=torch.double) * mass
    whole.begin_forward()
    a, b = basic.reserve((0,), (0,)), basic.reserve((1,), (1,))
    counts = torch.nn.functional.one_hot(torch.tensor([[97, 97]]), 256).double()
    weights, codes = basic.word_weights(counts, torch.tensor([[a, b]]))
    weights = torch.diag_embed(weights)
    weights.retain_grad()
    bank = BasicSpanWholes(torch.cat((weights.new_zeros(1, 1, 2), weights.cumsum(1)), 1), codes)
    read = bank.read_presence(torch.tensor([[[0, 2]]]))
    cotangent = torch.linspace(.1, .9, codes.shape[-1], dtype=torch.double)[None, None]
    actual = torch.autograd.grad((read.carrier*cotangent).sum(),
        (weights, whole.primitive_properties.members), retain_graph=True)
    mean, total = weighted_mean(weights.sum(1, keepdim=True), codes)
    hypothetical = torch.autograd.grad((mean*cotangent).sum(),
        (weights, whole.primitive_properties.members), retain_graph=True)
    expected = torch.autograd.grad(((weights.sum(1, keepdim=True)@codes)*cotangent).sum(),
        (weights, whole.primitive_properties.members))
    for gradient, wanted in zip(actual, expected):
        torch.testing.assert_close(gradient, wanted)
        assert torch.isfinite(gradient).all()
    assert hypothetical[0].norm() > actual[0].norm()*1e4
    receipt('basic-small-mass-attribution', dict(mass=float(total.detach()),
        source='basic-percept compose centroid', registered_objective=False,
        probe='local carrier cotangent; native objective attribution is recorded separately',
        normalized_mean_is_hypothetical=True, archived_trajectories_replayed=False,
        cotangent_norm=float(cotangent.norm()),
        presence_weight_norm=float(actual[0].norm()), presence_member_norm=float(actual[1].norm()),
        normalized_weight_norm=float(hypothetical[0].norm()), normalized_member_norm=float(hypothetical[1].norm()),
        reciprocal_mass_absent_from_consumer=True))


def test_one_admitted_form_uses_one_basic_percept_and_only_two_pole_columns(monkeypatch):
    from test_mm_xor import _fresh_model
    from Corpus import admit_training_forms
    import util
    monkeypatch.setattr(util, 'TheCompileBackend', 'none')
    model, _, _ = _fresh_model('data/XOR_grammar.xml')
    try:
        owner = model._concept_owner()
        first = nominated_forms(model, ('hello',))
        basic = owner.basic_percepts
        before = len(basic.index)
        second = nominated_forms(model, ('hello',))
        assert first == second and len(basic.index) == before
        _, word = first[0]
        bp = basic.words[word]
        parts, wholes = basic.occurrences[bp]
        expected = torch.cat(basic.subspace_bounds(bp))
        torch.testing.assert_close(basic.code(bp), expected)
        word_row = owner._concept_row_of(word)
        assert {percept for row, percept, _ in owner.order_zero_reads()
                if row == word_row} == {bp}
        receipt('basic-admission-layout', dict(forms=1, repeated_admission_new_rows=0,
            basic_rows=before, word_column=2*bp, stride=2, capacity=basic.capacity,
            parts=len(parts), wholes=len(wholes), centroid=True))
    finally:
        model.End(); model.symbolSpace.soft_reset()


@pytest.mark.usefixtures('taught_models')
@pytest.mark.usefixtures('property_wholes')
def test_native_typed_slots_and_composed_whole_keep_the_basic_member_pullback(tmp_path, monkeypatch):
    from test_compiled_word_chunk import _tiny_canonical_model
    from reading_fixtures import force_absolute_reading
    from FormCentroids import stage, BasicSpanWholes
    import util
    monkeypatch.setattr(util, 'TheCompileBackend', 'none')
    # The pullback reaches the taught primitive properties: since
    # 077c6932c0 a new inventory starts from ignoto unless
    # ``perceptsFromIgnoto`` is false.
    # A previous numeric lesson in the same worker used supervised data.
    from data import TheData
    monkeypatch.setattr(TheData, 'has_supervised_outputs', True)
    monkeypatch.setattr(TheData, 'input_presence', False)
    model = _tiny_canonical_model(tmp_path, monkeypatch, word_buckets='8',
        concept_rows=256, part_rows=128, architecture_overrides={'perceptsFromIgnoto': False})
    assert model.inputSpace.data is not TheData
    assert not model.inputSpace.data.has_supervised_outputs
    model._tensor_peer_while_eager = True
    model.reconstruction_placement = 'eager'
    model._chart_compose_per_word = lambda: None
    force_absolute_reading(model)
    try:
        member = model.wholeSpace.subspace.what.primitive_properties.members
        # The model comes with its parameters out of autograd, the local
        # session's rule (4011121613). The pullback is still a derivative:
        # the rows are recorded here for this measurement alone, and
        # nothing is trained by it.
        assert not member.requires_grad
        member.requires_grad_(True)
        # The forms are words, nominated by MTM before this reading.
        nominated_forms(model, ('a b',))
        # The model drops the sentence's graph at its end, so the test takes
        # both pullbacks inside the sentence, once the typed slots are staged
        # (retaining the graph the rest of the reading goes on to use).
        held = {}
        native = model._stage_serial_concept_rows
        def staged():
            result = native()
            slots = model.inputSpace._ar_whole_reference_vectors
            if 'slot' not in held and torch.is_tensor(slots):
                held['slot'], = torch.autograd.grad(slots.sum(), member, retain_graph=True)
                bank = stage(model.wholeSpace, basic=model._concept_owner().basic_percepts,
                             word_rows=model.inputSpace._ar_basic_percept_ids)
                held['bank'] = bank
                if isinstance(bank, BasicSpanWholes):
                    whole = bank.read_presence(torch.tensor([[[0, 2]]]))
                    direction = torch.linspace(.1, .9, whole.carrier.shape[-1])[None, None]
                    held['compose'], = torch.autograd.grad((whole.carrier*direction).sum(), member,
                                                           retain_graph=True)
                    held['whole'] = whole
            return result
        monkeypatch.setattr(model, '_stage_serial_concept_rows', staged)
        model.forward(model.inputSpace.prepInput(['a b']))
        bank = held.get('bank')
        assert isinstance(bank, BasicSpanWholes)
        slot_gradient, gradient, whole = held['slot'], held['compose'], held['whole']
        for value in (slot_gradient, gradient):
            assert torch.isfinite(value).all() and bool(value.abs().any())
        receipt('basic-native-pullbacks', dict(typed_slot_norm=float(slot_gradient.norm()),
            compose_member_norm=float(gradient.norm()), mass=whole.total.detach().tolist(),
            native_forward=True, supplied_forms=2, bank=type(bank).__name__,
            finite=True, extra_training_steps=0))
    finally:
        model.End()


def test_admitted_form_remains_known_without_a_denotation():
    """A word is known before anything reads it: until an object is stated
    for it, interpret gives none and invents none."""
    from test_cs_sparse_weights import _cs
    owner = _cs()
    word = recurrent_word(owner.interpret, (97,), (), form='weak-definition')
    assert owner.interpret.no_object(word) and not owner.definitions.objects(word)
    assert recurrent_word(owner.interpret, (97,), (), form='weak-definition') == word
    before = dict(owner._concept_allocator.concepts)
    assert owner.interpret.forward(word) is None
    assert owner._concept_allocator.concepts == before
    with pytest.raises(ValueError, match='admitted word'):
        owner.interpret.forward(999999)
    receipt('weak-definition-admission', dict(admitted_forms=1, denotations=0,
        invented_objects=0, unknown_identity_rejected=True))
