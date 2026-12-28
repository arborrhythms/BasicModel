"""The scalar grammar, compiled attachment, discourse memory and speech agree."""
from types import SimpleNamespace

import pytest
import torch

from OrderContract import Contract, attachment_tables, catalog, rule_id


def test_determiners_stop_at_individuals_and_verbs_require_positive_order():
    lower = catalog()['lower']
    assert lower.result((torch.arange(4),), 4).tolist() == [-1, 0, 1, 2]
    assert lower.result((lower.result((1,)),)) == -1
    assert lower.reverse(0, 4) == ((1,),)
    verb = Contract.parse('verb', ('IDEA', 'IDEA'), 'k:k')
    assert verb.combinations(4) == ((1, 1), (2, 2), (3, 3))
    from ReferenceContext import denoted_order
    for k in range(4):
        assert denoted_order(SimpleNamespace(method_name='verb'), (k,), (), None) == (k or -1)


def test_partial_order_is_compiled_and_judgments_have_no_semantic_level():
    full, orders, *_ = attachment_tables(torch.zeros(1, 4, dtype=torch.long))
    for name in ('part', 'whole', 'complement'):
        contract = catalog()[name]
        for i in range(4):
            for j in range(4):
                legal = i >= j if name == 'whole' else i <= j
                assert contract.semantic_type((i, j), ('IDEA', 'IDEA'), 4) == (
                    ('R', None) if legal else None)
                assert bool(full[rule_id(name), i+1, j+1] > 4) == legal
                assert bool(orders[rule_id(name), i+1, j+1] >= 0) == legal
    with pytest.raises(ValueError, match='constraint'):
        Contract.parse('part', ('NODE', 'NODE', 'R'), 'i j:j', constraint='i<=unknown')


@pytest.mark.parametrize('level', [0, 1, 2])
def test_unseated_thought_projects_only_to_its_own_order(level):
    from ClauseRow import Clause
    from IntensionProjection import Inventory
    from Meaning import ConceptualMeaning
    from ThoughtStream import write
    from part_fixtures import native_store
    store, owner = native_store(width=4, capacity=16, order_limit=4, episodic_concepts=1)
    model = SimpleNamespace(symbolSpace=SimpleNamespace(ltm_store=store))
    point = torch.tensor([1., 0., 0., 0.])
    meaning = ConceptualMeaning.from_description(point, sentence_kind='idea')
    clause = Clause(meaning, point=point, order=catalog()['lower'].result((level + 1,)))
    index = write(model, clause.meaning, row=0)
    from ReferenceContext import SituationFrame
    assert SituationFrame.from_store(store, index).order == level
    assert store.referent_of(index) is None
    assert store.order_of_row(index) == store.raw_meaning_of(index).order == level
    restored, other = native_store(width=4, capacity=16, order_limit=4, episodic_concepts=1)
    restored.load_state_dict(store.state_dict(), strict=True)
    inventory = Inventory(point.expand(4, -1), torch.arange(4),
                          torch.ones(4, dtype=torch.bool), torch.arange(4))
    field = inventory.recall(restored, [index])
    assert field.nonzero().tolist() == [[0, level, 0]]


def test_local_order_cost_exempts_judgments_and_rejected_actions():
    from LocalLearning import order_charge
    from Memory import STMChunks as C
    stm = [None] * (C.TYPES + 1)
    stm[C.TYPES] = torch.tensor([[[0, 1]], [[1, 1]], [[2, 1]], [[2, 2]], [[1, 1]]])
    node = torch.tensor([0, 0, 0, 0, -1])
    assert torch.equal(order_charge(stm, node, .001), torch.tensor([0., .001, .002, 0., 0.]))
    assert not order_charge(stm, node, 0.).any()


def test_basho_order_ceiling_and_speech_across_a_batch():
    from pathlib import Path
    from util import XMLConfig
    from Understanding import MotorCortex
    arch = XMLConfig(path=Path(__file__).resolve().parents[1] / 'data/Basho.xml').data['architecture']
    assert arch['eventLevelSpeech'] and int(arch['conceptLayers']) == 2
    assert catalog()['lift'].combinations(int(arch['conceptLayers'])) == ((0, 1),)
    states = [SimpleNamespace(order=k, meaning=SimpleNamespace(sentence_kind=kind))
              for k, kind in [(0, 'idea'), (1, 'idea'), (2, 'idea'), (0, 'relation')]]
    field = MotorCortex(torch.arange(1), torch.ones(1, 4, 1, 2), torch.ones(4, 1, 4),
                        torch.ones(4, 1, 4), None, motor_activity=torch.ones(1, 4, 1))
    spoken = field.event_speech(states)
    assert spoken.motor_activity.flatten().tolist() == [1., 1., 0., 0.]
    assert spoken.evidence[0, :, 0, 0].tolist() == [1., 1., 0., 0.]


def test_projection_retypes_parent_over_recalled_free_leaf():
    from IntensionProjection import Inventory
    from Memory import STMChunks as C
    tree = list(C.empty(1, 2, 4, order_caps=(1, 1, 1, 1)))
    tree[C.CHILDREN][0, 1, 0] = 0
    tree[C.RULE][0, 1] = rule_id('lower')
    types = torch.zeros(1, tree[C.ROWS].size(1), 2, dtype=torch.long)
    types[0, :2] = torch.tensor([[2, 1], [3, 1]])
    inventory = Inventory(torch.eye(4), torch.arange(4), torch.ones(4, dtype=torch.bool), torch.arange(4))
    _, orders = inventory.typed((*tree, types))
    assert orders[0, :2].tolist() == [2, 1]


def test_menu_does_not_share_order_results_across_different_constraints():
    from ReferenceContext import menu_orders
    rules = [SimpleNamespace(order_contract=catalog()[name]) for name in
             ('part', 'surface', 'whole', 'modifier')]
    left = torch.tensor([0, 1])
    right = torch.tensor([1, 0])
    assert [v.tolist() for v in menu_orders(rules, (left, right))] == [
        [1, -1], [1, 0], [-1, 1], [0, 1]]
