"""Placement mechanism certificates on the layout gate-4 native-row fixture."""
import copy
import json
import math
from types import SimpleNamespace

import pytest
import torch
from torch.nn import functional as F

from MeaningCodes import DEFINEDNESS_RECURRENCE, identity_code, defined_code
from MereologicalCodes import placement_step
from test_review13_subspaces import fixture, word


def lesson(monkeypatch):
    # The layout gate-4 form fixture, with eight pole pairs so different
    # directions can be measured (its original one pair cannot separate codes).
    cs, cb, ps, alloc = fixture(meaning_pairs=8)
    rows = [word(cs, [(4 if i % 2 == 0 else 7, 1.)]) for i in range(7)]
    names = dict(zip(rows, (b'p', b'q', b'r', b's', b't', b'u', b'v')))
    monkeypatch.setattr(cs, 'word_surface_for_row', names.get)
    reading = SimpleNamespace(word_rows=torch.tensor([rows[0], rows[1], rows[0]]), concept_ids=None)
    derived = cb.mereology
    # Five already placed, inactive symbols supply the specified negatives.
    derived.place_rows(rows[2:], torch.zeros(len(cb.W)), b'background')
    cs._sentence_seen_rows[0, :2] = torch.tensor(rows[:2])
    cs._observed_knowing[0, rows[:2], 0] = 1.
    return cs, derived, rows, reading


def test_layout_lesson_context_rises_without_random_collapse(monkeypatch, tmp_path):
    cs, derived, rows, reading = lesson(monkeypatch)
    rng = torch.get_rng_state().clone()
    series = []
    # Two definedness recurrences: eight closes, fixed before observing results.
    for close in range(2 * DEFINEDNESS_RECURRENCE):
        cs.prime_seen(torch.tensor([rows[:2]]))
        derived.observe_close(reading)
        series.append(derived.collapse_audit(rows[:2]))
        assert derived.placement_witnesses[rows[:2]].tolist() == [close+1, close+1]
    (tmp_path/'certificate.json').write_text(json.dumps(dict(series=series), indent=2))
    assert series[-1]['context'] > series[0]['context']
    assert series[-1]['random'] <= series[0]['random'] + 1e-6
    assert torch.equal(rng, torch.get_rng_state())
    from MereologicalCodes import MereologicalCodes
    assert not hasattr(MereologicalCodes, 'occurrence_terms')


def test_meet_step_uses_candidate_mass_and_negative_subgradient():
    q = F.normalize(torch.tensor([1., 2., 0.]), dim=0)
    context = torch.tensor([[.8, .6, 0.]])
    negatives = torch.tensor([[0., .6, .8]])
    weights = torch.tensor([2.])
    gradient = (q < context[0]).float() * 2/context.sum() - (q < negatives[0]).float()/negatives.sum()
    expected = F.normalize((q + .1*gradient).clamp_min(0), dim=0)
    torch.testing.assert_close(placement_step(q, context, weights, negatives), expected)


def test_prediction_and_placement_reads_never_write_each_other(monkeypatch):
    cs,derived,rows,reading=lesson(monkeypatch)
    a,b=rows[:2]
    cs._expected_knowing[0,b]=torch.tensor([.2,.8])
    cs.prime_seen(torch.tensor([[a]]))
    stored,seen=cs._expected_knowing.clone(),cs._priming_seen.clone()
    context=cs.placement_context(0)
    torch.testing.assert_close(context,cs._observed_knowing[0].amax(-1),rtol=0,atol=0)
    assert stored[0,b,1]==.8 and seen[0,b]==1
    first,second=cs.relevance_weights(batch=1),cs.relevance_weights(batch=1)
    assert torch.equal(first,second) and torch.equal(stored,cs._expected_knowing)
    assert torch.equal(seen,cs._priming_seen)
    calls=[];original=cs.placement_context
    monkeypatch.setattr(cs,'placement_context',lambda batch=0:calls.append(batch) or original(batch))
    derived.observe_close(reading)
    assert calls==[0] and torch.equal(stored,cs._expected_knowing)


def test_unchanged_forward_reuses_edges_bridge_forms_and_witnesses(monkeypatch):
    cs, derived, rows, reading = lesson(monkeypatch)
    from Spaces import _concept_alloc_of
    parts = _concept_alloc_of(cs).parts
    a, b = (cs.concept_id_at_row(row) for row in rows[:2])
    parts.add(a, b)
    from Priming import part_edges
    part_edges(cs)
    cs.project_priming_to_towers(None, None, batch=1)
    derived.begin_forward()
    cs.components.begin_forward()
    counts = cs._priming_edge_rebuilds, cs._priming_bridge_rebuilds, derived.form_rows_derived, cs.components._inventory_rebuilds
    from Priming import part_edges
    part_edges(cs)
    cs.project_priming_to_towers(None, None, batch=1)
    derived.begin_forward()
    cs.components.begin_forward()
    assert counts == (cs._priming_edge_rebuilds, cs._priming_bridge_rebuilds, derived.form_rows_derived, cs.components._inventory_rebuilds)
    assert derived.last_rederived_rows == 0
    # Appending a chain, even one mentioning the same symbol, is not taxonomy.
    revision = parts.symbol_revision
    parts.add((parts.OCCURRENCE, -7), (parts.SYMBOL, a))
    from Priming import part_edges
    part_edges(cs)
    assert parts.symbol_revision == revision and cs._priming_edge_rebuilds == counts[0]
    with pytest.raises(ModuleNotFoundError):
        __import__('PartRead')


def test_promotion_keeps_its_id_seed_and_has_no_higher_order_form(monkeypatch):
    import weakref
    from ClauseRow import attach_clause_index
    from Memory import LTM0
    from MemoryConsolidation import consolidate
    from Meaning import ConceptualMeaning
    cs, derived, rows, reading = lesson(monkeypatch)
    cs._symbolic_order = 3
    cb = cs.similarity_codebook
    from Memory import Ideas
    store = Ideas(cb.W.shape[-1], capacity=32, percept_width=3, relation_capacity=8192, address_domain='stm-v1', working=True)
    object.__setattr__(cs, '_clause_store_ref', weakref.ref(store))
    attach_clause_index(SimpleNamespace(), store, cs)
    values = []
    addresses = []
    for i, weight in enumerate((1., .5, .25)):
        value = torch.zeros(cb.W.shape[-1]); value[:3] = torch.tensor([.2,.4,.6]) + i*.1
        value[3:] = .2*(i+1)
        row = store.append_meaning(ConceptualMeaning.from_description(value),
            evidence=(weight,0.), )
        values.append(value)
        addresses.append(store.occurrence_of(row))
        if i == 0:
            cs.mtm.open(addresses[0], kind=None, value=value, when=i)
        else:
            cs.mtm.bind(addresses[0], addresses[-1], kind=None, value=value, when=i)
        cs.mtm.event(addresses[0], addresses[-1], verb=cs.concept_id_at_row(rows[0]),
                     role=0, when=i, before=value)
    cs.prime_seen(torch.tensor([rows[:2]]))
    context = derived.observe_close(reading)
    before_codes = derived.placement.clone()
    placed = derived.placement_witnesses > 0
    key = derived.reading_key(reading)
    cs._mtm_placement_contexts = {0: (context,key)}
    from FamiliarTier import promote_candidates
    actions = promote_candidates(cs)
    assert actions
    symbol = cs.mtm.entries[addresses[0]].symbol
    row = cs._concept_row_of(symbol)
    cb.lookup_rows(row)
    assert not cb.W[row,:3].any()
    from ConceptPlacement import seed
    expected = seed(symbol, derived.placement[row])
    torch.testing.assert_close(derived.placement[row], expected, rtol=0, atol=0)
    assert int(derived.placement_witnesses[row]) == 0
    torch.testing.assert_close(derived.placement[placed], before_codes[placed], rtol=0, atol=0)
    radius = cb.trust.lengths[row, 0]
    assert float(radius) == pytest.approx(1 - math.exp(-3/3))
    torch.testing.assert_close(cb.W[row,3:11], F.normalize(expected.clamp_min(0),dim=0) * radius)
    assert not cb.W[row,11:].any()



def test_placement_checkpoint_is_versioned_and_fixed_capacity(monkeypatch):
    cs, derived, rows, reading = lesson(monkeypatch)
    cs.prime_seen(torch.tensor([rows[:2]])); derived.observe_close(reading)
    state = copy.deepcopy(derived.state_dict())
    saved = derived.placement_extras()
    pointers = derived.placement.data_ptr(), derived.placement_witnesses.data_ptr()
    derived.load_placement_extras(saved)
    derived.load_state_dict(state)
    assert pointers == (derived.placement.data_ptr(), derived.placement_witnesses.data_ptr())
    with pytest.raises(ValueError, match='placement checkpoint version'):
        derived.load_placement_extras(None)
    bad = dict(state); bad.pop('placement_version')
    with pytest.raises(ValueError, match='placement checkpoint version'):
        derived.load_state_dict(bad)
    bad = dict(saved, placement=torch.zeros(1, derived.meaning_pairs))
    with pytest.raises(ValueError, match='constructed column'):
        derived.load_placement_extras(bad)
    with pytest.raises(RuntimeError, match='resizing is forbidden'):
        cs.prime_seen(torch.zeros(cs.nStreams+1,1,dtype=torch.long))


def test_a_seed_is_drawn_on_the_processor_whatever_the_default_device():
    """The draw is made on the processor and then moved, so its values are
    those the processor's generator gives, on any default device."""
    from ConceptPlacement import seed
    like = torch.zeros(3, 7)
    generator = torch.Generator(device='cpu').manual_seed(11)
    before = F.normalize(torch.randn(like.shape, generator=generator).abs(), dim=-1)
    torch.testing.assert_close(seed(11, like), before, rtol=0, atol=0)
    if not torch.backends.mps.is_available() and not torch.cuda.is_available():
        return
    device = 'mps' if torch.backends.mps.is_available() else 'cuda'
    previous = torch.get_default_device()
    torch.set_default_device(device)
    try:
        drawn = seed(11, torch.zeros(3, 7))
    finally:
        torch.set_default_device(previous)
    assert drawn.device.type == device
    torch.testing.assert_close(drawn.cpu(), before, rtol=0, atol=1e-7)
