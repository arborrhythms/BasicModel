"""Certificates for the reviewed item 1.8 defects, without selected seeds."""
import copy
import pytest
import torch

def test_empty_intuition_does_not_close_an_open_question():
    from test_thought_infer import setup, invoke
    from ThoughtReferences import with_slots, open_slots
    from Meaning import ConceptualMeaning
    from ThoughtStream import integrate
    model, registry, store, refs = setup()
    goal = with_slots(ConceptualMeaning.from_description(registry._payload(refs[0])),
                      (('referent', 0),))
    result = invoke(model, registry, registry.form('intuit', goal))
    concluded = integrate(registry, goal, result, (), stm=model.conceptualSpace.stm)
    assert open_slots(concluded) == open_slots(goal)
    assert concluded.role_refs == goal.role_refs
    torch.testing.assert_close(concluded.roles, goal.roles)


def test_perceived_class_keeps_its_own_content_beside_the_reading():
    from types import SimpleNamespace
    from ReferenceClose import ReferenceClose
    from Understanding import ConceptualField
    concept = torch.tensor([.2, .7])
    reading = torch.tensor([.5, 0.])
    occurrence = ('ltm', 'test', 17)
    model = SimpleNamespace(_sentence_open_fields={0: ConceptualField(
        torch.tensor([1]), torch.ones(1, 1, 1, 2), None, None, None)},
        _opening_things={0: (dict(point=reading, occurrence=occurrence, candidate=('candidate', 3), where=0),)})
    owner = SimpleNamespace(_model=model,
        _concept_allocator=SimpleNamespace(individuals={1}, retired=set()),
        similarity_codebook=SimpleNamespace(W=concept[None]), _concept_row_of=lambda cid: 0,
        _closed_clause_store=lambda: SimpleNamespace(location=lambda ref: 0))
    records = ReferenceClose(SimpleNamespace(owner=owner)).perceived_records(0)
    torch.testing.assert_close(records[1][1]['mention_value'], concept)
    torch.testing.assert_close(records[occurrence][1]['mention_value'], reading)

@pytest.fixture
def meaning_blocks(monkeypatch):
    from util import TheXMLConfig
    config=copy.deepcopy(TheXMLConfig.data)
    config.setdefault('architecture',{}).setdefault('data',{})['dataType']='embedding'
    config.setdefault('PartSpace',{})['nDim']=4
    config.setdefault('ConceptualSpace',{})['nDim']=12
    monkeypatch.setattr(TheXMLConfig,'_data',config)

@pytest.mark.parametrize('lanes',[(.7,0.),(0.,.8),(.7,.8)])
@pytest.mark.parametrize('operation',['not','non'])
def test_negation_agrees_across_meaning_field_and_layer_forms(meaning_blocks,lanes,operation):
    from MeaningCodes import compose
    from FieldLogic import reduce
    from Language import NotLayer, NonLayer
    cls=NotLayer if operation=='not' else NonLayer
    pair=torch.tensor(lanes)
    expected=pair.flip(-1) if operation=='not' else torch.zeros_like(pair)
    torch.testing.assert_close(compose(operation,pair),expected)
    torch.testing.assert_close(reduce(pair,operation=operation),expected)
    torch.testing.assert_close(cls(representation='field')(pair),expected)
    form=torch.tensor([.1,.2,.3,.4])
    code=torch.cat((form,pair[:1].expand(4),pair[1:].expand(4)))
    result=cls(representation='idea')(code)
    if operation == 'not':
        from Intensions import Intension
        torch.testing.assert_close(result, Intension(torch.zeros_like(code), code))
        return
    torch.testing.assert_close(result[:4], form)
    torch.testing.assert_close(result[4:],torch.cat((expected[:1].expand(4),expected[1:].expand(4))))

def test_surface_projects_and_recovers_right_meaning(meaning_blocks):
    from Language import SurfaceLayer
    marker=torch.linspace(.1,.4,12)
    content=torch.linspace(.5,.8,12)
    op=SurfaceLayer(12,12)
    parent=op.compose(marker,content)
    torch.testing.assert_close(parent[4:],content[4:],rtol=0,atol=0)
    restored_marker,restored_content=op.reconstruct(parent,marker,'left')
    torch.testing.assert_close(restored_marker,marker)
    torch.testing.assert_close(restored_content,content)


def test_free_inverse_cannot_erase_both_named_operands_to_fit_an_empty_meaning(meaning_blocks):
    from Language import ConjunctionLayer, DisjunctionLayer, OperatorControl
    conjunction, disjunction = ConjunctionLayer(12, 12), DisjunctionLayer(12, 12)
    left = torch.tensor([[1., 0., 0., 0., 1., 0., 0., 0., 0., 0., 0., 0.]])
    right = torch.tensor([[0., 1., 0., 0., 0., 1., 0., 0., 0., 0., 0., 0.]])
    parent = conjunction.compose(left, right)
    bank = torch.stack((left, right), 1)
    valid = torch.ones(1, 2, dtype=torch.bool)
    absent = torch.zeros(1, dtype=torch.bool)
    for operation, expected in ((conjunction, True), (disjunction, False)):
        a, b, available = OperatorControl._bounded_binary_reconstruction(
            operation, parent, torch.zeros_like(parent), absent, absent,
            bank, valid, 2, require_progress=True)
        assert available.tolist() == [expected]
        if expected:
            torch.testing.assert_close(operation.compose(a, b), parent)
            assert a[:, 4:].any() and b[:, 4:].any()

def test_stimulation_reads_positive_and_negative_meaning_lanes_independently():
    from types import SimpleNamespace
    from FieldProjection import wholes
    from test_cs_sparse_weights import _cs, _mint_row
    # The rows are a percept event of 4 and two lanes of 2; this concept
    # holds no band, so it keeps its own width of 8 (not the fixtures' _D).
    owner = _cs(dim=8)
    rows = [_mint_row(owner, 0, 700 + i) for i in range(2)]
    with torch.no_grad():
        owner.similarity_codebook.W[rows] = torch.tensor([
            [1., 1., 1., 1., 1., 0., 0., 0.],
            [1., 1., 1., 1., 0., 1., 0., 0.]])
    owner.similarity_codebook.mereology = SimpleNamespace(percept_event_width=4,
        derive=lambda indices, b=None: owner.similarity_codebook.W[indices])
    point = torch.tensor([[1., 1., 1., 1., .3, 0., .8, 0.]])
    field = wholes(owner, point)
    torch.testing.assert_close(field.evidence[:, 0, 0], torch.tensor([[.3, .8], [0., 0.]]))


def test_thought_records_accept_each_native_executors_evidence_kind():
    from dataclasses import replace
    from Meaning import ConceptualMeaning
    from Queries import THOUGHT_EXECUTORS
    from Thoughts import ThoughtRecord

    meaning = ConceptualMeaning.from_description(torch.ones(8))
    for operation, descriptor in THOUGHT_EXECUTORS.items():
        record = ThoughtRecord(1, 0, 'thought', 0, meaning,
                               operation=operation, evidence_kind=descriptor.evidence_kind)
        assert record.evidence_kind == descriptor.evidence_kind
    with pytest.raises(ValueError, match='unknown thought evidence kind'):
        replace(record, evidence_kind='unregistered')


def test_thought_faces_have_exact_ltm_method_grants():
    from Queries import THOUGHT_EXECUTORS
    # A stated part edge is read from LTM and bounded by geometry.
    expected = dict(exist=('existence_evidence','end_evidence'), bind=('bind_reference',), part=('relation_evidence',), isPart=('relation_evidence',),
        isEqual=('relation_evidence',), **{'is-a': ('relation_evidence',), 'has-a': ('relation_evidence',)}, implies=('relation_evidence',), infer=('relation_evidence','implication_rules'),
        intuit=(), isTrue=('end_evidence','truth_evidence','resolve_description'),
        recall=('recall','resolve_description'), ask=('recall','resolve_description'))
    for name, descriptor in THOUGHT_EXECUTORS.items():
        assert dict(descriptor.method_grants).get('ltm', ()) == expected.get(name, ())


def test_native_relation_does_not_alias_a_thought_store_local_relation():
    from types import SimpleNamespace as NS
    from MemberRead import read
    from Memory import SYMBOL
    def shadowed(_):
        raise AssertionError('a local thought relation shadowed the native relation')
    local = NS(location=lambda address: ('sym', 17), point_of_row=shadowed)
    parts = NS(references=lambda relation: ((SYMBOL, 1), (SYMBOL, 2)))
    store = NS(location=lambda address: ('sym', 17), parts=parts)
    codes = torch.eye(2)
    owner = NS(_concept_row_of=lambda cid: {1:0, 2:1}.get(cid),
        similarity_codebook=NS(lookup_rows=lambda rows: codes[rows]),
        stm=NS(_thought_stores=((local,),)), _closed_clause_store=lambda: store)
    torch.testing.assert_close(read(owner, ('sym', 17)), torch.ones(2))


def test_percept_definition_uses_the_same_conjunction_lanes_as_the_field():
    from test_cs_sparse_weights import _cs
    from basic_fixtures import feature
    cs = _cs()
    feature(cs, 0, 'ps', 1, size=1.0)
    feature(cs, 0, 'ps', 2, size=1.0, negated=True)
    ids = torch.tensor([[1, 99, 2]])
    starts = torch.arange(3)
    spans = torch.stack((starts, starts+1), -1)[None]
    extents = torch.tensor([[[0, 3]]])
    field = cs.cs_read_memberships((ids, spans, None, ids, spans), extents)
    # A concept of order zero is one signed value, tanh of its column's read
    # of the combined vector, for less against (sigma-pi §21, rules 3, 7, 8
    # and 54), computed here from the codes and the column; never both.
    from basic_fixtures import order_zero_expected, published_presence
    y, lanes = order_zero_expected(cs, 0, published_presence(cs))
    assert float(lanes.amin()) == 0.
    torch.testing.assert_close(field[0, 0, 0], lanes.to(field), atol=1e-5, rtol=1e-5)




def test_a_completed_reference_answer_realizes_its_binding():
    from dataclasses import replace
    from types import SimpleNamespace
    from Meaning import ConceptualMeaning
    from ThoughtReferences import with_slots
    from Output import thought_answer_meanings
    meaning = ConceptualMeaning(torch.eye(3), torch.ones(3, dtype=torch.bool),
        role_refs=(('sym', 7), ('sym', 8), ('sym', 9)), sentence_kind='relation')
    meaning = with_slots(replace(meaning, bindings={
        '_bound_roles': (('referent', 2),), '_evidence_kind': 'perception'}), (), pair=(.8, .1))
    answer, = thought_answer_meanings(SimpleNamespace(meaning=meaning, result=None))
    assert answer.role_mask.tolist() == [True, False, False]
    assert answer.role_refs == (('sym', 9), None, None)
    torch.testing.assert_close(answer.roles[0], meaning.roles[2])
