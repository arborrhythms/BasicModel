"""Order-zero sigma over pi uses native percepts as its literals."""
from basic_fixtures import feature as basic_feature, order_zero_expected, published_presence
import pytest
import torch
from types import SimpleNamespace

import Spaces
from PerceptProperties import PrimitiveProperties
from test_cs_sparse_weights import _cs
from nomination_fixtures import recurrent_interpretation
from order_fixtures import order_zero_reads
from symbol_fixtures import weigh


@pytest.mark.usefixtures('reduced_evidence')
@pytest.mark.parametrize('conceptual_pi', [False, True])
def test_order0_unions_alternative_percept_conjunctions(conceptual_pi):
    _check_alternatives(reduced=True)


def test_order0_alternative_percepts_keep_both_piles(monkeypatch):
    from util import TheXMLConfig
    get = TheXMLConfig.get
    monkeypatch.setattr(TheXMLConfig, 'get', lambda key, *args, **kwargs:
        'no' if key == 'architecture.collapseEveryOrder' else get(key, *args, **kwargs))
    _check_alternatives(reduced=False)


def _check_alternatives(*, reduced):
    from basic_fixtures import with_own_codes
    from test_cs_sparse_weights import _mint_row
    cs = with_own_codes(_cs(), (65,))
    # Two rows that hold concepts of order zero.
    concepts = [_mint_row(cs, 0, 9001), _mint_row(cs, 0, 9002)]
    primitive = PrimitiveProperties(4)
    with torch.no_grad():
        primitive.members[:, 65] = torch.tensor([.25, .36, .81, .49])
    basic_feature(cs, concepts[0], 'ws', 0, size=1.0, parts=(65,))
    basic_feature(cs, concepts[0], 'ws', 1, size=1.0, parts=(65,))
    basic_feature(cs, concepts[1], 'ws', 2, size=1.0, parts=(65,))
    basic_feature(cs, concepts[1], 'ws', 3, size=1.0, parts=(65,))
    basic_feature(cs, concepts[0], 'ws', 2, size=1.0, negated=True, parts=(65,))
    basic_feature(cs, concepts[0], 'ws', 3, size=1.0, negated=True, parts=(65,))
    basic_feature(cs, concepts[1], 'ws', 0, size=1.0, negated=True, parts=(65,))
    basic_feature(cs, concepts[1], 'ws', 1, size=1.0, negated=True, parts=(65,))
    # Order zero's alternatives are entries of the order-zero Sigma; the
    # concept store holds kinds above order zero only.
    with pytest.raises(ValueError, match='order-zero Sigma'):
        weigh(cs, cs.add_concept_edge(concepts[0], concepts[1]), 1.)
    raw = torch.tensor([[65]])
    spans = torch.tensor([[[0, 1]]])
    result = cs.cs_read_memberships((raw, spans, primitive, raw, spans), spans)
    basic, field = cs.basic_percepts, cs._percept_field
    rows = [basic.index[((65,), (prop,))] for prop in range(4)]
    members = primitive.members[:, 65].detach()
    # Item 1.4, §10.2: each property is read for at the basic percept that
    # carries it, its part's presence (1) times its degree, and nothing is
    # read against.
    slots = [field.keys.index(('bp', r)) for r in rows]
    torch.testing.assert_close(field.values[slots, 0, 0], torch.stack((members, torch.zeros_like(members)), -1))
    # Each concept has an entry on each member's row, written at one; a
    # negated literal is written below zero (order zero's weights are
    # signed, rule 62).
    def entries(signs):
        return sorted((r, float(sign)) for r, sign in zip(rows, signs))
    sigma = cs.order_zero
    assert sorted(e for e in sigma.entries(concepts[0]) if e[0] in rows) == entries((1, 1, -1, -1))
    assert sorted(e for e in sigma.entries(concepts[1]) if e[0] in rows) == entries((-1, -1, 1, 1))
    # The chart decides whether the two piles cancel before the cut at one.
    presence = published_presence(cs)
    seats = cs._field_inventory_rows().tolist()
    for i, concept in enumerate(concepts):
        if reduced:
            _, lanes = order_zero_expected(cs, concept, presence)
        else:
            lanes = members.reshape(2, 2).sum(1).clamp(max=1.)
            if i:
                lanes = lanes.flip(0)
        torch.testing.assert_close(result[seats.index(concept), 0, 0], lanes.to(result), atol=1e-5, rtol=1e-5)


def test_witnesses_write_alternatives_without_conjoining_their_literals():
    cs = _cs()
    word, A = recurrent_interpretation(cs, [7], [1], key='word')
    # A word that no concept reads back has no object (it stands for
    # itself); the concept is the row its first witness brought.
    assert A is None
    store = Spaces._concept_alloc_of(cs).layer()
    basic = cs.basic_percepts
    first = basic.index[((7,), (1,))]
    row = cs.concept_of_basic_percept(first)
    recurrent_interpretation(cs, [8], [2], key='word')
    second = basic.index[((8,), (2,))]
    assert cs.concept_of_basic_percept(second) == row
    # The second witness joins the concept as an alternative, recorded as
    # brought by its row and given no weight: no concept is made for it, no
    # edge, and no conjunction of the two.
    assert cs.concept_weights(row) == []
    assert cs.concept_percepts(row) == sorted((first, second))
    assert not any(w == 1. for (r, _), w in order_zero_reads(cs).items() if r == row)
    assert not basic.conjunctions
    sigma = cs.order_zero
    # With the unit delay (item 1.4) each alternative's row one step back is
    # also read (the Sigma is full), its entry at the random start, as is
    # every entry on its rows now.
    back = {cs.delayed_input(p) for p in (first, second)} if cs.percept_delay else set()
    entries = sigma.entries(row)
    assert {p for p, _ in entries if p in (first, second)} == {first, second}
    delayed = [e for e in entries if e[0] in back]
    assert {p for p, _ in delayed} == back
    # Every entry at the random start: the row's diagonal (its slot's own
    # symbol) at one plus the start, every other place at the start alone.
    W, diagonal = sigma.w(), sigma.diagonal(row)
    places = [int(row) * sigma.K + k for k, i in enumerate(sigma.owner_table()[int(row)].tolist()) if i >= 0]
    assert len(places) == len(entries)
    assert diagonal is None or 1. <= float(W[diagonal]) < 2.
    assert all(abs(float(W[p])) < 1. for p in places if p != diagonal)
    before = (store.nnz, len(cs.order_zero_reads()), Spaces._concept_alloc_of(cs).next_id)
    weights = sigma.value.detach().clone()
    recurrent_interpretation(cs, [8], [2], key='word')
    assert before == (store.nnz, len(cs.order_zero_reads()), Spaces._concept_alloc_of(cs).next_id)
    assert torch.equal(sigma.value.detach(), weights)
    from test_structural_checkpoint import _model_with
    saved = _model_with(cs, SimpleNamespace())._collect_structural_extras()
    restored = _cs()
    _model_with(restored, SimpleNamespace())._restore_structural_extras(saved)
    # The entries are the Sigma's parameters: they come back with the state dict.
    restored.install_order_zero()
    restored.load_state_dict(cs.state_dict())
    assert order_zero_reads(restored) == order_zero_reads(cs)
    assert restored.concept_weights(row) == cs.concept_weights(row)


def test_word_group_becomes_a_recurrent_row_without_changing_its_read(tmp_path):
    from test_grounded_xor import grounded_model
    model, _ = grounded_model(tmp_path, pool=8)
    ps, cs, ws = model.perceptualSpace, model.conceptualSpaces[0], model.wholeSpace
    # The percept field's values as read, not divided by their reading's sum
    # (the default since ca71a1bfbf): the word's row is present at one.
    cs.normalize_percepts = False
    letters = ps.percept_store.spell_out(b'love')
    whole = ws.property_rows_for_bytes(b'love')
    assert whole
    word, A = recurrent_interpretation(cs, letters, whole, key='love')
    identity = ps.percept_store.identity
    atom_ids = tuple(identity.admit(b'love'))
    assert set(cs.concept_parts(word)) == set(atom_ids)
    fused = identity.word_rows[b'love']
    store = Spaces._concept_alloc_of(cs).layer()
    # The word has no object (no concept reads it back): the concept is the
    # row its basic percept brought.
    assert A is None
    bp = cs.basic_percepts.words[word]
    row = cs.concept_of_basic_percept(bp)
    assert cs.basic_percepts.occurrences[bp][0] == atom_ids
    raw = torch.tensor([[108, 111, 118, 101]])
    parts = torch.tensor([[[0, 1], [1, 2], [2, 3], [3, 4]]])
    extent = torch.tensor([[[0, 4]]])
    # The word's weight on the row that brought it written at one by hand
    # (the model begins it at random), nothing elsewhere.
    from symbol_fixtures import centre_only
    centre_only(cs, row)
    result = cs.cs_read_memberships((torch.tensor([letters]), parts,
        ws.subspace.what.primitive_properties, raw, extent), extent)
    # The word's concept reads its own row, at one and as its column gives it.
    y, lanes = order_zero_expected(cs, row, published_presence(cs))
    assert y > .76
    seat = cs._cs_field_concept_ids.reshape(-1).tolist().index(word)
    torch.testing.assert_close(result[seat, 0, 0], lanes.to(result), atol=1e-5, rtol=1e-5)
    after = cs.cs_read_memberships((torch.tensor([[fused]]), extent,
        ws.subspace.what.primitive_properties, raw, extent), extent)
    torch.testing.assert_close(after, result)
    count = (store.nnz, len(cs.order_zero_reads()), Spaces._concept_alloc_of(cs).next_id)
    fused_word, fused_object = recurrent_interpretation(cs, [fused], whole, key='love')
    assert (fused_word, fused_object) == (word, A)
    assert count == (store.nnz, len(cs.order_zero_reads()), Spaces._concept_alloc_of(cs).next_id)
    cs.refine_over_collected()
    assert A not in Spaces._concept_alloc_of(cs).retired


def test_alternatives_do_not_trigger_conjunctive_overcollection():
    cs = _cs()
    for n in range(6):
        word, A = recurrent_interpretation(cs, [20 + n], [10 + n], key='word')
    store = Spaces._concept_alloc_of(cs).layer()
    before = order_zero_reads(cs)
    cs.refine_over_collected()
    assert A not in Spaces._concept_alloc_of(cs).retired
    assert order_zero_reads(cs) == before
