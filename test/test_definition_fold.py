"""Independent signed witnesses teach sparse sigma, never the codebook."""
from basic_fixtures import feature as basic_feature
from types import SimpleNamespace
import pytest
import torch
from test_familiar_tier import placed_fixture
from definition_fixtures import declared_parent
from DefinitionFold import examples, prepare, loss
from Memory import SYMBOL
from symbol_fixtures import entry_factor, joined_grad, store_parameters, weigh


def fixture():
    cs, cb, alloc, store, (a,b,base) = placed_fixture()
    ids = [cs.concept_id_at_row(row) for row in (a,b,base)]
    cid = declared_parent(cs, ids[0], ids[2])
    row = cs._concept_row_of(cid)
    witness = alloc.parts.find((SYMBOL,ids[0]),(SYMBOL,cid))
    alloc.parts.add(ids[0],cid,truth_minus=.8)
    field = torch.zeros(sum(cs._order_caps()),1,2,2,requires_grad=True)
    with torch.no_grad():
        field[a,0,0,0]=.6
    return cs,cb,alloc,cid,row,a,witness,field


@pytest.mark.usefixtures('reduced_evidence')
def test_witnessed_lanes_merge_by_max_without_absence_as_a_label():
    cs,cb,alloc,cid,row,a,witness,field=fixture()
    staged=prepare(cs,field)
    matrix=alloc.layer(0)
    # Each Sigma's numbers are its orders' parameters, not the store's
    # joined values: the entry written by hand.
    weigh(cs, cs.concept_entries(row,a)[0], .2)
    records=examples(cs,field)
    assert [(e.concept,e.witness,e.source) for e in records]==[(cid,witness,a)]
    assert records[0].names==() and not records[0].activation.requires_grad
    cost=loss(cs,staged)
    cost.sum().backward()
    # The Sigma's read: check its cotangent with the same held teacher
    # used by this backward.
    report = cs._last_definition_fold['readings'][0]
    target = torch.maximum(report['readings'], report['teacher'])
    mask = report['witnessed']
    def held_cost():
        loss(cs,staged)
        q = cs._last_definition_fold['readings'][0]['readings']
        return torch.where(mask, (q-target).square(), 0.).sum()/mask.sum().clamp_min(1)
    index = cs.concept_entries(row,a)[0]
    sigma, place = entry_factor(matrix, index)
    with torch.no_grad():
        sigma.value[place] += 1e-3
        above = held_cost()
        sigma.value[place] -= 2e-3
        below = held_cost()
        sigma.value[place] += 1e-3
    torch.testing.assert_close(joined_grad(matrix)[index], (above-below)/.002, atol=2e-4, rtol=.01)
    # One signed entry on the symbol, by either option: no opposite
    # parameter (its sign is the Not's option).
    assert len(cs.concept_entries(row,a))==1
    assert field.grad is None and cb.W.grad is None
    assert alloc.parts.truth_plus.grad is None and alloc.parts.truth_minus.grad is None
    report=cs._last_definition_fold['readings'][0]
    assert report['teacher'][0,0].tolist()==[.6,.6] or torch.allclose(report['teacher'][0,0],torch.tensor([.6,.6]))
    assert not report['witnessed'][0,1].any()
    # Repeated testimony remains idempotent in each independent lane.
    alloc.parts.add(cs.concept_id_at_row(a),cid,truth_plus=.2,truth_minus=.3)
    torch.testing.assert_close(loss(cs,prepare(cs,field)),cost)


def test_named_and_unnamed_classes_share_the_teacher_and_opposite_edges_keep_adam():
    cs,cb,alloc,cid,row,a,witness,field=fixture()
    matrix=alloc.layer(0)
    parameters=store_parameters(matrix)
    optimizer=torch.optim.Adam(parameters,lr=.01)
    sum(p.sum() for p in parameters).backward();optimizer.step();optimizer.zero_grad()
    old=[optimizer.state[p]['exp_avg'].clone() for p in parameters]
    word=cs.new_concept(order=0)
    alloc.symbol_types[word]={'word'}
    word_row=cs._csw_concept_row(0,word)
    basic_feature(cs, word_row, "ps", 4, size=1.0)
    from definition_fixtures import agreeing_views
    agreeing_views(cs, word, cid)
    owner=SimpleNamespace(_optimizer=optimizer)
    object.__setattr__(cs,'_model',owner)
    staged=prepare(cs,field)
    assert all(torch.equal(optimizer.state[p]['exp_avg'][:len(o)],o) for p,o in zip(parameters,old))
    unnamed=loss(cs,staged).detach()
    assert cs.interpret.define(word,cid,description=dict(forms=('label',),parts=((4,),),wholes=())) is not None
    named=loss(cs,prepare(cs,field))
    torch.testing.assert_close(named,unnamed)
    assert any(e.names==(word,) for e in examples(cs,field))
    assert all(e.concept!=word for e in examples(cs,field))


@pytest.mark.usefixtures('reduced_evidence')
def test_existing_stronger_pole_is_not_erased_and_missing_lane_has_no_gradient():
    cs,cb,alloc,cid,row,a,witness,field=fixture()
    alloc.parts.truth_minus[witness]=0
    alloc.parts.truth_plus[witness]=.2
    staged=prepare(cs,field)
    value=loss(cs,staged)
    assert value.eq(0).all()
    value.sum().backward()
    grad = joined_grad(alloc.layer(0))
    assert grad is None or not grad.any()


def test_definition_fold_uses_the_kept_row_mask_under_its_existing_writer():
    from Layers import Error
    from ObjectiveOwnership import registry_costs
    parameter=torch.nn.Parameter(torch.tensor([.1,.2]))
    registry=Error(row_mask=torch.ones(2,dtype=torch.bool))
    registry.error('reconstruction.definition_fold',parameter.square(),1.,category='reconstruction')
    cost=registry_costs(registry,definition_rows=torch.tensor([False,True]))['reconstruction']
    cost.backward()
    assert parameter.grad[0]==0 and parameter.grad[1]>0


@pytest.mark.usefixtures('reduced_evidence')
def test_admitted_definition_witnesses_match_direct_read_and_gradient():
    from DefinitionFold import prepare_host
    cs, _, alloc, _, row, source, _, field = fixture()
    prepare_host(cs, field.device)
    index = cs.concept_entries(row, source)[0]
    matrix = alloc.layer(0)
    weigh(cs, index, .2)
    sigma, _ = entry_factor(matrix, index)
    direct = loss(cs, prepare(cs, field))
    direct_grad, = torch.autograd.grad(direct.sum(), sigma.value)
    resident = loss(cs, prepare(cs, field, staged=True))
    resident_grad, = torch.autograd.grad(resident.sum(), sigma.value)
    assert torch.equal(resident, direct)
    assert torch.equal(resident_grad, direct_grad)
