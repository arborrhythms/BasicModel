"""Item 0.8: provenance, explicit readouts, and defined graph boundaries."""
from types import SimpleNamespace

import pytest
import torch

from FieldLogic import align, collapse, logic_lanes, measure, node_state, TRUTH_ACTION
from Memory import STMChunks as C
from OrderContract import catalog, rule_id


def test_double_negation_transforms_form_and_swaps_meaning_independently():
    from Language import NotLayer
    op = NotLayer()
    op.meaning_layout = (2, 6)
    value = torch.tensor([[.8, .2, .7, .3, .1, .9]])
    from Intensions import positive
    pair = positive(value)
    result = op(pair)
    torch.testing.assert_close(result, pair.swapped(), rtol=0, atol=0)
    torch.testing.assert_close(op(result), pair, rtol=0, atol=0)
    assert ((result.packed() >= 0) & (result.packed() <= 1)).all()
    torch.testing.assert_close(NotLayer()(positive(torch.tensor([.8]))).neg, torch.tensor([.8]))


def test_oa_fa_alignment_and_speaker_interference_are_independent():
    state = node_state(torch.tensor([[.8, .5]]), torch.tensor([[.25, .75]]))
    frozen = state.clone()
    torch.testing.assert_close(align(state), torch.tensor([[.575, .725]]))
    torch.testing.assert_close(align(state, negate=True), torch.tensor([[.725, .575]]))
    torch.testing.assert_close(state, frozen, rtol=0, atol=0)
    torch.testing.assert_close(align(torch.ones(1, 4)), torch.full((1, 2), 2.))


def test_explicit_state_readouts_and_oriented_ties():
    poles = torch.tensor([[0., 0.], [1., 0.], [0., 1.], [1., 1.], [.8, .5]])
    frozen = poles.clone()
    torch.testing.assert_close(measure(poles), torch.tensor([[0.,0.],[1.,0.],[0.,1.],[0.,0.],[.3,0.]]))
    torch.testing.assert_close(measure(poles, mode='not-neither'), torch.tensor([[1.,1.],[1.,0.],[0.,1.],[1.,1.],[1.,.7]]))
    torch.testing.assert_close(collapse(poles), torch.tensor([[1.,0.],[1.,0.],[0.,1.],[1.,0.],[1.,0.]]))
    torch.testing.assert_close(collapse(poles.flip(-1), beta=-1), collapse(poles, beta=1).flip(-1))
    state = node_state(poles)
    lanes = logic_lanes(state)
    assert lanes.shape == (5, 3, 2)
    mask = torch.tensor([False, True, False, True, False])
    negated = logic_lanes(state, negate=mask)
    torch.testing.assert_close(negated, torch.where(mask[:,None,None], lanes.flip(-1), lanes))
    torch.testing.assert_close(poles, frozen, rtol=0, atol=0)
    compiled = torch.compile(logic_lanes, backend='eager', fullgraph=True)
    torch.testing.assert_close(compiled(state, negate=mask), negated)


def sample():
    state = C.empty(1, 4, 6, order_caps=(16, 16))
    return C.deposit(state, torch.full((1, 6), .3), torch.tensor([True]),
                     row=torch.tensor([0]), truth=torch.tensor([[.8,.5]]),
                     chunk_phase=torch.tensor([[.2,.9]]))[0]


def chosen(name):
    return SimpleNamespace(kind=torch.tensor([2]), applied=torch.tensor([True]),
        position=torch.tensor([0]), head_role=None, stack_arity=None,
        operator=torch.tensor([18]), referent_row=torch.tensor([18]), rule_id=torch.tensor([rule_id(name)]),
        candidate=torch.ones(1, 6), chunk=None, identity=None,
        truth_action=torch.tensor([TRUTH_ACTION[name]]))


@pytest.mark.parametrize('name,expected', [('is', [.575,.725]), ('is_not',[.725,.575]),
    ('measure_rel',[0.,.15]), ('measure_lp',[.85,1.]), ('collapse',[0.,1.])])
def test_state_relations_keep_syntax_and_source_oa(name, expected):
    before = sample()
    before = C.set_attention(before, torch.tensor([0]), torch.tensor([[.25,.75]]), torch.tensor([True]))
    frozen = tuple(v.clone() for v in before)
    after = C.apply_choice(before, chosen(name))
    root = C.at(after).item()
    assert root != 0
    assert after[C.RULE][0,root] == rule_id(name)
    assert after[C.CHILDREN][0,root].tolist() == [0,-1]
    torch.testing.assert_close(after[C.TRUTH][0,root], torch.tensor(expected))
    torch.testing.assert_close(after[C.STATE][0,0], torch.tensor([.8,.5,.25,.75]))
    torch.testing.assert_close(after[C.PHASE][0,0], torch.tensor([.2,.9]))
    torch.testing.assert_close(before, frozen, rtol=0, atol=0)


def test_stm_intensions_reject_relation_operands_and_graph_requires_nodes():
    from OrderContract import permits
    for name in ('non','lift','lower','marker','measure','symbolize','interpret','modifier','surface','bind'):
        contract = catalog()[name]
        assert contract.category(('REL',)*contract.arity) is None
    for name in ('part','whole','implies','define','overlap','underlap','complement','connected',
                 'internalIdentity','externalIdentity','referentialIdentity'):
        assert catalog()[name].sentence[:2] == ('NODE','NODE')
    tree = sample()
    tree = C.apply_choice(tree, chosen('is'))
    root = C.at(tree)
    args = (torch.tensor([rule_id('is')]), root, torch.tensor([-1]), torch.tensor([False]))
    assert permits(tree,*args).item()  # a relational application is itself a defined node
    tree = list(tree)
    tree[C.ROWS] = tree[C.ROWS].clone()
    tree[C.ROWS][0,root.item()] = -1
    assert not permits(tuple(tree),*args).item()
    tree[C.IDENTITY] = tree[C.IDENTITY].clone()
    tree[C.IDENTITY][0,root.item()] = 41  # preallocated temporary bind identity
    assert permits(tuple(tree),*args).item()


def test_shared_attention_updates_do_not_rewrite_perception():
    from CognitiveState import CognitiveState
    from SensoryField import SensoryField
    oa = torch.tensor([[[.8,.2],[.1,.6]]])
    fa = torch.tensor([[[.3,.7],[.9,.1]]])
    cognitive = CognitiveState.from_open(oa).with_symbols(fa)
    torch.testing.assert_close(cognitive.state, torch.cat((oa,fa),-1))
    torch.testing.assert_close(cognitive.opened, oa, rtol=0, atol=0)
    torch.testing.assert_close(cognitive.alignment(fa.flip(-1)), align(node_state(oa, fa.flip(-1))))
    sensory = SensoryField(oa, torch.ones(1,2,dtype=torch.int32), fa, torch.ones(1,2,dtype=torch.int32))
    torch.testing.assert_close(sensory.state, cognitive.state)
    torch.testing.assert_close(sensory.logic_lanes(), cognitive.logic_lanes())
    original = sample()
    attended = C.attend(original, fa)
    torch.testing.assert_close(attended[C.STATE][0,0], torch.tensor([.8,.5,.3,.7]))
    torch.testing.assert_close(original[C.STATE][0,0], torch.tensor([.8,.5,1.,0.]))


def test_nested_phrase_negation_preserves_all_lanes_and_tie_orientation():
    original = sample()
    original = C.set_attention(original, torch.tensor([0]), torch.tensor([[.5,.5]]), torch.tensor([True]))
    first = C.apply_choice(original, chosen('is_not'))
    second = C.apply_choice(first, chosen('is_not'))
    a,b = C.at(first).item(),C.at(second).item()
    before = C.logic_lanes(original)[0,0]
    torch.testing.assert_close(C.logic_lanes(first)[0,a], before.flip(-1))
    torch.testing.assert_close(C.logic_lanes(second)[0,b], before)
    torch.testing.assert_close(second[C.STATE][0,0], original[C.STATE][0,0], rtol=0, atol=0)


def test_state_views_share_lane_readouts_and_legacy_phase_is_not_evidence():
    original = sample()
    upgraded = C.upgrade(original[:26])
    torch.testing.assert_close(upgraded[C.PHASE], original[C.PHASE], rtol=0, atol=0)
    torch.testing.assert_close(upgraded[C.STATE], original[C.STATE], rtol=0, atol=0)
    view = C.flat_view(upgraded)
    torch.testing.assert_close(view.logic[0,0], C.logic_lanes(upgraded)[0,0])
    alignment = view.speaker_alignment(torch.full_like(view.state[..., :2], .5))
    torch.testing.assert_close(alignment.tau_pos[0,0], torch.tensor(.65))
    torch.testing.assert_close(alignment.tau_neg[0,0], torch.tensor(.65))
    torch.testing.assert_close(view.state[0,0], torch.tensor([.8,.5,1.,0.]))


def test_thought_measure_uses_exact_k3_on_scalar_and_tensor_evidence():
    from ThoughtFaces import measure as thought_measure
    for positive, negative in ((.8, .5), (torch.tensor(.8), torch.tensor(.5))):
        result = thought_measure(None, {'argin1': (positive, negative)})
        assert float(result['support_true']) == pytest.approx(.8 - .5)
        assert float(result['support_false']) == 0.


def test_extension_nodes_keep_oa_fa_and_explicit_relational_trace():
    from Extension import ConceptSet, Context, Node
    source = Node(ConceptSet(torch.tensor([7]), torch.tensor([[.8, .5]])),
                  attention=torch.tensor([[.25, .75]]))
    torch.testing.assert_close(source.state, torch.tensor([[.8, .5, .25, .75]]))
    for name, expected in (('is', [.575, .725]), ('is_not', [.725, .575]),
                           ('measure_rel', [0., .15]), ('measure_lp', [.85, 1.]),
                           ('collapse', [0., 1.])):
        result = Node(source.field, (source,), context=Context(name=name))
        assert result.children == (source,)
        torch.testing.assert_close(result.field.values, torch.tensor([expected]))
        torch.testing.assert_close(result.state[..., :2], source.state[..., :2])
    negated = Node(source.field, (source,), context=Context(name='is_not'))
    torch.testing.assert_close(negated.logic_lanes(), source.logic_lanes().flip(-1))
    torch.testing.assert_close(source.field.values, torch.tensor([[.8, .5]]))


@pytest.mark.parametrize('name', ['AddLayer', 'SubtractLayer', 'MultiplyLayer', 'DivideLayer',
    'SumLayer', 'ProductLayer', 'ConjunctionLayer', 'DisjunctionLayer'])
def test_intensional_binary_kernels_operate_independently_on_both_rails(name):
    import Language
    from Intensions import Intension
    op = getattr(Language, name)()
    left = Intension(torch.tensor([[.2, .7]]), torch.tensor([[.8, .3]]))
    right = Intension(torch.tensor([[.4, .6]]), torch.tensor([[.1, .5]]))
    result = op(left, right)
    expected = Intension(op.compose_blocks(op.compose, left.pos, right.pos),
                         op.compose_blocks(op.compose, left.neg, right.neg))
    torch.testing.assert_close(result, expected, rtol=0, atol=0)
    assert ((result.packed() >= 0) & (result.packed() <= 1)).all()


def test_stm_retains_opposing_mass_until_the_graph_boundary():
    from Intensions import Intension, collapse_edge
    pair = Intension(torch.tensor([[.8, .1, 0.]]), torch.tensor([[.3, .5, 0.]]))
    tree = C.empty(1, 3, 3)
    tree, node = C.deposit(tree, pair, torch.tensor([True]))
    torch.testing.assert_close(C.gather(tree[C.INTENSION], node), pair.packed(), rtol=0, atol=0)
    torch.testing.assert_close(C.gather(tree[C.BUFFER], node), collapse_edge(pair), rtol=0, atol=0)
    # Real operator stores read the uncollapsed pair, including hidden NEG.
    from OperatorStores import OperatorStores
    from Language import NotLayer
    stores = OperatorStores().open(tree)
    op = NotLayer()
    op.stores = stores
    op()
    after = stores.close()
    actual = C.gather(after[C.INTENSION], C.at(after))
    torch.testing.assert_close(actual, pair.swapped().packed(), rtol=0, atol=0)
    torch.testing.assert_close(C.gather(after[C.BUFFER], C.at(after)),
                               collapse_edge(pair.swapped()), rtol=0, atol=0)


def test_edge_collapse_cancels_common_mass_without_changing_intensions():
    from Intensions import Intension, collapse_edge
    pair = Intension(torch.tensor([[0., 1., .75, .25]]), torch.tensor([[0., 1., .25, .75]]))
    before = pair.packed().clone()
    expected = torch.tensor([[0., 0., .5, 0.]])
    torch.testing.assert_close(collapse_edge(pair), expected, rtol=0, atol=0)
    torch.testing.assert_close(pair.packed(), before, rtol=0, atol=0)
    compiled = torch.compile(collapse_edge, backend='eager', fullgraph=True)
    torch.testing.assert_close(compiled(pair), expected, rtol=0, atol=0)
