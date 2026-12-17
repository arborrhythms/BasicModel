"""Refinement precedes a raise; geometry belongs to the current field."""
from basic_fixtures import feature as basic_feature, with_property_half
from types import SimpleNamespace

import math

import pytest
import torch

import Spaces
from test_cs_sparse_weights import _cs, _mint_row
from test_concept_memberships import binary_features
from symbol_fixtures import store_parameters, weigh


def field_case(raw, patience=2, second=False):
    """Concept 100 (order zero) reads where property 0 holds and concept 110
    (order zero) where property 1 holds; the individual 101 (order one)
    reads 100 plain and 110 through a Not at -1, so that it is both where
    each is found: a concept of order zero is never both. ``second``: a
    second individual 103 (order one), both the other way about (100
    through a Not, 110 plain), whose row the case also returns."""
    from PerceptProperties import PrimitiveProperties
    cs = with_property_half(_cs(nS=128, order=2))
    cs._mereology_raise = True
    cs.mereology_refine_patience = patience
    from clock_fixtures import install
    object.__setattr__(cs, '_model', install(SimpleNamespace(
        environment=SimpleNamespace(training_step_count=0), conceptualSpace=cs), tick=1))
    _mint_row(cs, 0, 100)
    other = _mint_row(cs, 0, 110)
    individual = _mint_row(cs, 1, 101)
    primitive = PrimitiveProperties(2)
    primitive.teach(0, [48, 49], [0., 1.])
    primitive.teach(1, [48, 49], [1., 0.])
    basic_feature(cs, 0, 'ws', 0, size=1.0, parts=(48, 49))
    basic_feature(cs, other, 'ws', 1, size=1.0, parts=(48, 49))
    # Each concept of order zero reads the rows that carry its property
    # alone: the order-zero Sigma begins each weight its wiring reads at random.
    from symbol_fixtures import write_place
    zero = cs.install_order_zero()
    for row, prop in ((0, 0), (other, 1)):
        own = set(cs.basic_percepts.carrying('ws', (prop,)))
        for read in zero.inputs_read(row):
            if read not in own:
                write_place(zero, row, read, 0.)
    weigh(cs, cs.add_concept_edge(individual, 0), 1.)
    weigh(cs, cs.add_concept_edge(individual, other), 1., negated=True)
    if second:
        second = _mint_row(cs, 1, 103)
        weigh(cs, cs.add_concept_edge(second, 0), 1., negated=True)
        weigh(cs, cs.add_concept_edge(second, other), 1.)
    raw = torch.tensor([raw])
    b, length = raw.shape
    ix = torch.arange(length)
    spans = torch.stack((ix, ix + 1), -1)[None].expand(b, -1, -1)
    extents = torch.tensor([[[0, length]]]).expand(b, -1, -1)
    cs.cs_read_memberships((raw, spans, primitive, raw, spans), extents)
    field = cs.refinement_field(cs._percept_field)
    cs._refinement_field = field
    if second:
        return cs, individual, second, field
    return cs, individual, field


def observe(cs, field, step):
    cs._model.environment.training_step_count = step
    return cs.refine_over_collected(field=field)


def test_contiguous_both_stays_in_the_field_after_stalled_learning():
    cs, row, field = field_case([49, 48])
    for step in range(5):
        requests = observe(cs, field, step)
    assert any(r['sym'] == 101 and r['op'] == 'refine' for r in requests)
    assert not cs._refinement_raise_ready[row].any()
    assert not Spaces._concept_alloc_of(cs).retired


def test_scattered_both_requires_completed_updates_before_a_raise():
    # The unrelated middle position cannot bridge the two supports.
    cs, row, field = field_case([49, 65, 48])
    for _ in range(5):
        observe(cs, field, 0)
    assert not cs._refinement_raise_ready[row].any()
    observe(cs, field, 1)
    assert not cs._refinement_raise_ready[row].any()
    requests = observe(cs, field, 2)
    assert cs._refinement_raise_ready[row, 0]
    assert any(r['sym'] == 101 and r['op'] == 'raise' and r['runs'] == 2
               for r in requests)


def test_improvement_restarts_refinement_and_pure_reading_clears_it():
    cs, row, field = field_case([49, 65, 48])
    observe(cs, field, 0)
    observe(cs, field, 1)
    improved = field.clone()
    improved[row, ..., 1] *= .5
    observe(cs, improved, 2)
    assert not cs._refinement_raise_ready[row].any()
    observe(cs, improved, 3)
    assert not cs._refinement_raise_ready[row].any()
    observe(cs, improved, 4)
    assert cs._refinement_raise_ready[row].any()
    improved[row, ..., 1] = 0
    observe(cs, improved, 5)
    assert not cs._refinement_raise_ready[row].any()


def test_convergence_state_roundtrips_with_definition_inventory():
    cs, row, field = field_case([49, 65, 48])
    observe(cs, field, 0)
    observe(cs, field, 1)
    store = Spaces._concept_alloc_of(cs).layer()
    saved = store.parts_extras()
    other, other_row, other_field = field_case([49, 65, 48])
    Spaces._concept_alloc_of(other).layer().load_parts_extras(saved)
    observe(other, other_field, 2)
    assert other._refinement_raise_ready[other_row].any()
    # A new attended slot does not own this history.
    # Its best is the both of the order-zero member through the Sigma, tanh(1).
    assert float(store.refinement_best[row]) == pytest.approx(math.tanh(1.))


def test_pure_or_unknown_scattered_reading_never_requests_a_raise():
    for raw in ([49, 65, 49], [65, 65, 65]):
        cs, row, field = field_case(raw)
        for step in range(5):
            observe(cs, field, step)
        assert not cs._refinement_raise_ready[row].any()


def test_context_observer_cannot_bypass_refinement_before_assigning_a_kind():
    # The refinement field holds the both measure, which is read one order
    # up: the context is a second individual of order one that is both (one
    # of its parts satisfies and one falsifies), not a concept of order zero.
    cs, focal, context, field = field_case([49, 65, 48], second=True)
    assert all(float(field[row].amax()) > cs.concept_use_floor for row in (focal, context))
    alternative = _mint_row(cs, 1, 102)
    cs._promotion_enabled = True
    store = Spaces._concept_alloc_of(cs).layer()
    store.witnessed[[focal, context, alternative]] = True
    from FamiliarTier import observe_candidate
    observe_candidate(cs, 1, {context: 1.}, focal=alternative)
    before = cs._concept_allocator.next_id
    for step in range(3):
        cs._model.environment.training_step_count = step
        cs.observe_open_field(field.detach())
        assigned = [entry for entry in cs.mtm.entries.values() if entry.order == 2]
        assert not assigned
        assert cs._concept_allocator.next_id == before
        assert bool(cs._refinement_raise_ready[focal].any()) == (step == 2)


def test_releasing_one_batch_row_preserves_the_other_fields():
    cs, row, field = field_case([49, 65, 48])
    cs._refinement_field = field.expand(-1, 2, -1, -1).detach().clone()
    cs._refinement_raise_ready = torch.ones(cs.nVectors, 2, dtype=torch.bool)
    cs._clear_percept_field(batch=0)
    assert not cs._refinement_field[:, 0].any()
    torch.testing.assert_close(cs._refinement_field[:, 1], field[:, 0])
    assert not cs._refinement_raise_ready[:, 0].any()
    assert cs._refinement_raise_ready[:, 1].all()


@pytest.mark.parametrize('grouped', [False, True])
def test_extent_containment_does_not_fill_gaps_between_part_witnesses(grouped):
    cs = _cs(nS=128, order=2)
    cs._mereology_raise = True
    cs.mereology_refine_patience = 2
    from clock_fixtures import install
    object.__setattr__(cs, '_model', install(SimpleNamespace(
        environment=SimpleNamespace(training_step_count=0), conceptualSpace=cs), tick=1))
    # A concept of order zero is never both: the individual (order one) is
    # both across the two witnesses, reading one for and the other against.
    _mint_row(cs, 0, 100)
    other = _mint_row(cs, 0, 110)
    individual = _mint_row(cs, 1, 101)
    weigh(cs, cs.add_concept_edge(individual, 0), 1.)
    weigh(cs, cs.add_concept_edge(individual, other), 1., negated=True)
    basic_feature(cs, 0, 'ps', (1, 2) if grouped else 1, size=1.0)
    basic_feature(cs, other, 'ps', (3, 4) if grouped else 2, size=1.0)
    # Each reads its witness's rows alone (each weight its wiring reads begins at random).
    from symbol_fixtures import write_place
    zero = cs.install_order_zero()
    for row, codes in ((0, (1, 2) if grouped else (1,)), (other, (3, 4) if grouped else (2,))):
        own = set(cs.basic_percepts.carrying('ps', codes))
        for read in zero.inputs_read(row):
            if read not in own:
                write_place(zero, row, read, 0.)
    ids = torch.tensor([[1, 2, 99, 3, 4] if grouped else [1, 99, 2]])
    starts = torch.arange(ids.shape[1])
    spans = torch.stack((starts, starts + 1), -1)[None]
    extents = torch.tensor([[[0, ids.shape[1]]]])
    read = cs.cs_read_memberships((ids, spans, None, ids, spans), extents)
    # Extent pooling must leave the intervening native event unsupported.
    gap = 2 if grouped else 1
    assert not cs._percept_field.events[..., gap, :].any()
    # Both native literals are contained. The concept is one value on one
    # lane, nothing against it.
    assert float(read[0, 0, 0, 1].detach()) == 0
    field = cs.refinement_field(cs._percept_field)
    for step in range(3):
        requests = observe(cs, field, step)
    # The extent does not fill the gap between the two witnesses: each
    # request finds them in two runs, never one.
    assert requests and all(r['runs'] == 2 for r in requests)


@pytest.mark.parametrize('run', range(3))
def test_scattered_reading_does_not_allocate_a_class(run):
    cs, felix, _ = field_case([49, 49])
    garfield = _mint_row(cs, 1, 102)
    weigh(cs, cs.add_concept_edge(garfield, 0), 1., negated=True)
    cs._promotion_enabled = True
    store = Spaces._concept_alloc_of(cs).layer()
    # Both primitive poles are now directly observed. Learn the particular's
    # link to that predicate instead of relearning its already-known absence.
    weigh(cs, cs.concept_entries(felix, 0)[0], 0.)
    optimizer = torch.optim.Adam(store_parameters(store), lr=.03)
    # Preserve the two distinct primitive readers installed by field_case.
    # Re-adding both properties to row zero aliases the training examples.
    readers = store.concept_rows(torch.tensor([100, 110])).tolist()
    native, extents = binary_features(cs, torch.tensor([[49], [48], [65]]), property_rows=readers)
    dictionary = torch.rand(cs.nVectors, cs.nDim)  # no selected initialization
    target = torch.tensor([[1., 0.], [0., 1.], [0., 0.]])
    initial = None
    for step in range(32):
        optimizer.zero_grad()
        read = cs.cs_read_memberships(native, extents)
        field = cs.cs_forward_content(read)
        loss = (field[felix, :, 0] - target).square().mean()
        if initial is None:
            initial = float(loss.detach())
        loss.backward()
        optimizer.step()
        cs._model.environment.training_step_count += 1
    assert initial > .1
    native, extents = binary_features(cs, torch.tensor([[49, 49]]), property_rows=readers)
    read = cs.cs_read_memberships(native, extents)
    field = cs.cs_forward_content(read)
    # The particular is read for, and not against: a pure reading.
    assert float(field[felix, 0, 0, 0].detach()) > .5 and float(field[felix, 0, 0, 1].detach()) == 0
    observe(cs, cs.refinement_field(cs._percept_field), 32)
    before = cs._concept_allocator.next_id
    # The same learned property over separated particulars cannot become
    # pure by further fitting this definition: both supports remain witnessed.
    native, extents = binary_features(cs, torch.tensor([[49, 65, 48]]), property_rows=readers)
    for step in range(33, 37):
        optimizer.zero_grad()
        read = cs.cs_read_memberships(native, extents)
        field = cs.cs_forward_content(read)
        loss = (field[felix, 0, 0] - torch.tensor([1., 0.])).square().mean()
        loss.backward()
        optimizer.step()
        observe(cs, cs.refinement_field(cs._percept_field), step)
    assert not hasattr(cs, 'maybe_raise_order')
    assert cs._concept_allocator.next_id == before
    cs._clear_percept_field()
    assert cs._concept_allocator.next_id == before


def test_reset_attributes_the_opening_after_a_narrower_look():
    cs, row, field = field_case([49, 48])
    cs.stash_refinement()
    cs._refinement_field[0, 0, 0] = .5
    expected = cs.refine_over_collected()
    assert expected
    cs._cs_order0_raw = cs._cs_order0_raw[:, :, :0]
    cs._percept_field = None
    assert cs.refine_over_collected() == expected
    cs._clear_percept_field()
    assert cs.refine_over_collected() == []


def test_readiness_only_matches_inspection_and_defers_witness_search(monkeypatch):
    cs, row, field = field_case([49, 65, 48])
    calls = []
    attribute = cs.cs_percept_attribution

    def traced(*args, **kwargs):
        calls.append(True)
        return attribute(*args, **kwargs)

    monkeypatch.setattr(cs, 'cs_percept_attribution', traced)
    for step in range(3):
        cs._model.environment.training_step_count = step
        calls.clear()
        assert cs.refine_over_collected(field=field, collect_requests=False) == []
        if step == 0:
            assert not calls
        ready = cs._refinement_raise_ready.clone()
        both = cs._refinement_both.clone()
        # A second observation of the same step cannot advance patience.
        observe(cs, field, step)
        assert torch.equal(ready, cs._refinement_raise_ready)
        assert torch.equal(both, cs._refinement_both)
    assert ready[row, 0]
