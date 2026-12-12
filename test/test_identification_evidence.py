"""Round 3a: testimony enters the pair; field order and both poles persist."""
from Memory import Ideas
from dataclasses import replace

import pytest
from generation_fixtures import undeclared_arguments
import torch

from ClauseRow import Clause
from Memory import LTM0
from Meaning import ConceptualMeaning


def store_and_clause():
    from part_fixtures import native_store
    store, _ = native_store(points=torch.eye(4), capacity=8, order_limit=3)
    point = torch.tensor([.2, .4, .6, .8])
    return store, Clause(ConceptualMeaning.from_description(point), point=point, evidence=(1., 0.))


def test_source_authority_enters_the_positive_pole():
    store, clause = store_and_clause()
    with store.clause_assertions(trust=.8):
        row = store.write_clause(clause)
    assert store.row(row)['trust'] == pytest.approx(.8)
    assert store.row(row)['evidence'] == pytest.approx((.8, 0.))
    assert 'trust' in store.state_dict()




def recorded_clause(store, clause, order, evidence):
    from ClauseRow import Composition
    from order_fixtures import force_order
    owner = store._concept_owner()
    concept = owner.new_concept()
    force_order(owner, concept, order)
    owner._concept_allocator.symbol_types[concept] = {'concept'}
    return replace(clause, composition=Composition(clause.point, reference=concept, order=order),
                   order=order, evidence=evidence)


def test_clause_order_and_evidence_are_stored_without_a_program():
    store, clause = store_and_clause()
    clause = recorded_clause(store, clause, 3, (.75, .5))
    row = store.write_clause(clause)
    assert store.row(row)['order'] == 3
    assert store.trust[row:row+2].tolist() == pytest.approx([.75, -.5])
    restored = Ideas(4, capacity=8, relation_capacity=8192, address_domain='stm-v1', working=True)
    from types import SimpleNamespace
    from ClauseRow import attach_clause_index
    attach_clause_index(SimpleNamespace(), restored, store._concept_owner())
    restored.load_state_dict(store.state_dict(), strict=True)
    assert restored.row(row)['order'] == 3
    assert restored.row(row)['trust'] == pytest.approx(.75)
    assert restored.trust[row:row+2].tolist() == pytest.approx([.75, -.5])
    assert not hasattr(restored, 'clause_derivation')


def test_row_compaction_preserves_each_order_and_pole():
    store, clause = store_and_clause()
    first = store.write_clause(recorded_clause(store, clause, 1, (.2, .1)))
    second = store.write_clause(recorded_clause(store, clause, 3, (.6, .5)))
    occurrence = store.occurrence_of(second)
    store.compact_rows([second, second+1])
    assert store.occurrence_of(0) == occurrence
    assert store.row(0)['order'] == 3
    assert store.trust[:2].tolist() == pytest.approx([.6, -.5])
    assert store.row(0)['trust'] == pytest.approx(.6)


def test_embedded_identification_does_not_grant_source_authority():
    store, clause = store_and_clause()
    child = replace(clause, evidence=(.8, .4), order=2)
    parent = replace(clause, children=(child,), refs=(('clause', 0), -1, -1),
                     evidence=(.9, .3), order=2)
    with store.clause_assertions(trust=.7):
        row = store.write_clause(parent)
    assert row == 0 and len(store) == 2
    assert store.row(row)['evidence'] == pytest.approx((.63, 0.))
    assert store.row(row + 1)['evidence'] == pytest.approx((0., .21))
    torch.testing.assert_close(store.slots[row], store.slots[row + 1])
    assert not len(store.parts)


def test_open_reading_keeps_both_poles_and_its_order(monkeypatch):
    from reading_fixtures import finish_reading
    from test_clause_acceptance import SentenceFixture
    fixture = SentenceFixture(monkeypatch)
    for word in ('cat', 'animal'):
        fixture.noun(word, order=3)
    reading = replace(fixture.program(('add', 'cat', 'animal')),
        leaf_orders=torch.tensor([3, 3]),
        leaf_evidence=torch.tensor([[.8, .7], [.6, 0.]]))
    clause = finish_reading(fixture.language, reading, registry=fixture.registry)
    row = fixture.store.write_clause(clause)
    assert clause.order == 3
    # §27.2 reads the actual concept's block, rather than the old leaf stamp
    # that disagreed with the fixture's order-zero allocation.
    assert fixture.store.row(row)['order'] == 3
    assert fixture.store.trust[row:row+2].tolist() == pytest.approx([.6, -.7])
    assert fixture.store.row(row)['trust'] == pytest.approx(.6)




def test_abstract_unfold_descends_each_sigma_rung():
    from types import SimpleNamespace
    from MemoryIndex import unfold_idea
    basis = torch.eye(3)
    language = undeclared_arguments(SimpleNamespace(_generate_binary_ops=(), _generate_unary_ops=(),
        generate_policy_logits=lambda value,features=None: value.new_zeros(len(value), 1)))
    calls = []
    def descend(code, order):
        calls.append((code, order))
        return (basis[code - 1],)
    result = unfold_idea(language, basis, basis[2], 8, activation=torch.ones(3) * 2,
                         order=2, order_of=int, sigma_inverse=descend)
    assert result['complete'] and result['codes'] == (2, 1, 0)
    assert calls == [(2, 2), (1, 1)]
    assert result['spent'] == 3




def test_native_word_reference_accepts_both_without_touching_its_signed_value():
    from types import SimpleNamespace
    from Language import SymbolSpace
    owner = SimpleNamespace()
    signed = torch.tensor([[[.2]]])
    result = SymbolSpace.commit_word_reference_slab(owner, torch.tensor([[1]]), signed,
        torch.tensor([[True]]), orders=torch.tensor([[3]]), evidence=torch.tensor([[[.8, .6]]]))
    torch.testing.assert_close(result, signed, rtol=0, atol=0)
    torch.testing.assert_close(owner._word_reference_evidence, torch.tensor([[[.8, .6]]]), rtol=0, atol=0)




def test_luminosity_view_reads_signed_testimony_from_the_pair():
    from Layers import TruthLayer
    store, clause = store_and_clause()
    with store.clause_assertions(trust=-.3):
        store.write_clause(replace(clause, evidence=(.8, .6)))
    light = TruthLayer(4, max_truths=8)
    light.attach_ltm(store)
    assert light.sync_from_ltm() == 2
    assert light._trusts == pytest.approx([.18, -.24])
    assert light.luminosity() == pytest.approx((.18 - .24 - min(.18, .24)) * clause.point.mean().item())
    with store.clause_assertions(trust=.9):
        store.write_clause(clause)
    light.sync_from_ltm()
    assert light._trusts == pytest.approx([.18, -.24, .9])
    assert store.trust[:3].tolist() == pytest.approx([.18, -.24, .9])


@pytest.mark.usefixtures('taught_models')
def test_native_sentence_carries_paired_identification_to_its_row(tmp_path, monkeypatch):
    import util
    from Language import SymbolSpace
    from test_meronomy_ladder import _build_ladder_variant
    monkeypatch.setattr(util, 'TheCompileBackend', 'none')
    # A model that has learned no grammar: its reading's operators are named.
    from test_item18_expect import LADDER_READING
    model = _build_ladder_variant(tmp_path, 'row_schema', [
        ('<architecture>', '<architecture><ltmConsolidation>true</ltmConsolidation>'),
        ('</grammar>', f'</grammar><rulesAvailable>{LADDER_READING}</rulesAvailable>')])
    model._tensor_peer_while_eager = True
    model.inputSpace.data.has_supervised_outputs = False  # Input/storage probe has no answer target.
    model._chart_compose_per_word = lambda: None
    model._install_unit_span_fn()
    model.reconstruct_in_loop = False
    model.loss.reconstruction_scale = 0.
    from test_definition_rows import admit
    supplied = [admit(model, form) for form in ('1', 'plus', '2')]
    operand_minimum = 1.
    # Supply an absolute reading for this evidence-storage contract; an
    # untrained exclusion operator deliberately removes positive support.
    from reading_fixtures import force_absolute_reading, read_in_source_order
    read_in_source_order(model, monkeypatch)
    force_absolute_reading(model)
    from reading_fixtures import take_binary_rules
    take_binary_rules(model, monkeypatch, operation='sum')
    commit = SymbolSpace.commit_word_reference_slab
    calls = []
    def paired(owner, rows, activations, active, **kwargs):
        calls.append(rows.shape)
        kwargs['evidence'] = activations.new_tensor([.8, .6]).expand(*rows.shape, 2)
        return commit(owner, rows, activations, active, **kwargs)
    monkeypatch.setattr(SymbolSpace, 'commit_word_reference_slab', paired)
    try:
        inputs = model.inputSpace.prepInput(['1 plus 2'])
        model.runBatch(train=False, batchSize=1, split='runtime',
                       batch_override=(inputs, torch.zeros(1, 1, 0)))
        # Admission keeps the input field in recall. A closing thought can
        # update the answer's evidence while retaining that input address.
        field = model._recall_sentence_history()[0][-1]
        assert model._sentence_fields[0][0].row_id == field.row_id
        store = model.symbolSpace.ltm_store
        row = store.location(field.row_id)
        assert calls and row is not None
        t = operand_minimum if isinstance(row, tuple) else 1.
        if isinstance(row, tuple):
            assert (float(store.parts.truth_plus[row[1]]), float(store.parts.truth_minus[row[1]])) == pytest.approx((.8, .6))
        assert t == pytest.approx(operand_minimum) and t >= .5
        assert field.evidence == store.row(row)['evidence']
        if isinstance(row, int):
            # An occurrence keeps the measured difference of both poles
            # in one signed row. (.8 - .6) / (1 - .8 * .6) = 5/13.
            assert store.row(row)['evidence'] == pytest.approx((5/13, 0.))
        else:
            assert store.row(row)['evidence'] == pytest.approx((.8*t, .6*t))
        assert store.row(row)['order'] == field.order
        assert store.row(row)['trust'] == pytest.approx((.2 if isinstance(row, tuple) else 5/13)*t)
    finally:
        model.End()
        model.symbolSpace.soft_reset()
        torch._dynamo.reset()
