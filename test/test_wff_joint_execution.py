"""Both WFF faces share dependencies, with independent values and groundings."""
from types import SimpleNamespace
import torch
from Intensions import Intension, collapse_edge
from Language import NotLayer, AddLayer, ConjunctionLayer
from Memory import STMChunks as C
from OrderContract import rule_id
from WffExecution import advance, start, root


def fixture():
    tree = list(C.empty(1, 4, 2, nodes=8, order_caps=(8,)))
    tree[C.READ][:, :4] = 1
    tree[C.ROWS][:, :4] = torch.tensor([0, 1, 2, 3])
    tree[C.CHILDREN][0, 2] = torch.tensor([0, 1])
    tree[C.CHILDREN][0, 3] = torch.tensor([2, -1])
    tree[C.RULE][0, 2:] = -1
    tree[C.RULE][0, 2:4] = torch.tensor([rule_id('conjunction'), rule_id('not')])
    tree[C.OPERATOR][0, 2:4] = torch.tensor([2,3])
    tree[C.INTENSION][0, 0] = torch.tensor([[.8, .1], [.3, .2]])
    tree[C.INTENSION][0, 1] = torch.tensor([[.4, .2], [.6, .1]])
    tree[C.BUFFER] = collapse_edge(Intension.from_packed(tree[C.INTENSION]))
    tree[C.TRUTH][0, :2] = torch.tensor([[.9,.2],[.5,.4]])
    tree[C.STATE][0, :2] = torch.tensor([[.9,.2,1.,0.],[.5,.4,1.,0.]])
    tree = C.with_roots(tuple(tree), torch.tensor([[3,-1,-1,-1]]))
    codes = torch.tensor([[1.,.5],[.25,1.],[1.,0.],[0.,1.]])
    table=((rule_id('conjunction'),2,'conjunction',ConjunctionLayer()),
           (rule_id('not'),1,'not',NotLayer()))
    return tree, codes, table


def test_joint_frontier_computes_both_faces_before_root_publication():
    tree,codes,table=fixture()
    updated,state=advance(tree,tree,start(tree),table,codes,torch.tensor([True]))
    pair=Intension.from_packed(tree[C.INTENSION])
    expected=table[0][3].compose_intension(Intension(pair.pos[:,0],pair.neg[:,0]),
                                         Intension(pair.pos[:,1],pair.neg[:,1])).swapped()
    actual_i,actual_e,live=root(state,updated)
    torch.testing.assert_close(actual_i,expected.packed(),rtol=0,atol=0)
    a=codes[0,:,None]*tree[C.TRUTH][0,0]
    b=codes[1,:,None]*tree[C.TRUTH][0,1]
    expected_e=torch.stack((torch.minimum(a[:,0],b[:,0]),torch.maximum(a[:,1],b[:,1])),-1).flip(-1)
    torch.testing.assert_close(actual_e[0],expected_e,rtol=0,atol=0)
    assert live.item()
    assert state.ready[0,:4].all()
    torch.testing.assert_close(updated[C.INTENSION][0,3],expected.packed()[0],rtol=0,atol=0)


def test_inactive_and_cyclic_applications_do_not_publish():
    tree,codes,table=fixture()
    updated,state=advance(tree,tree,start(tree),table,codes,torch.tensor([False]))
    torch.testing.assert_close(updated,tree,rtol=0,atol=0)
    assert not root(state,tree)[2].any()
    broken=list(tree);broken[C.CHILDREN]=tree[C.CHILDREN].clone();broken[C.CHILDREN][0,2,0]=3
    updated,state=advance(tuple(broken),tuple(broken),start(tree),table,codes,torch.tensor([True]))
    assert not root(state,updated)[2].any()


def test_same_snapshot_extensions_do_not_depend_on_intension_collapse():
    tree,codes,table=fixture()
    _,first=advance(tree,tree,start(tree),table,codes,torch.tensor([True]))
    changed=list(tree);changed[C.INTENSION]=1-tree[C.INTENSION]
    _,second=advance(tuple(changed),tuple(changed),start(changed),table,codes,torch.tensor([True]))
    torch.testing.assert_close(first.extension,second.extension,rtol=0,atol=0)
    assert not torch.equal(first.intension,second.intension)


def test_joint_frontier_is_fullgraph_and_has_no_host_reads():
    from HostReads import HostReads, accelerator_rules
    tree,codes,table=fixture()
    expected=advance(tree,tree,start(tree),table,codes,torch.tensor([True]))
    compiled=torch.compile(advance,backend='eager',fullgraph=True)
    initial, active = start(tree), torch.tensor([True])
    compiled(tree,tree,initial,table,codes,active)
    with accelerator_rules(), HostReads() as reads:
        actual=compiled(tree,tree,initial,table,codes,active)
    reads.assert_boundary()
    torch.testing.assert_close(actual,expected,rtol=0,atol=0)


def test_negated_extension_matches_extend_of_projected_dual_rail_intension():
    from test_intension_process import _build_two_order_world
    from IntensionProjection import project
    from IntensionProcess import extend
    owner, _, basic, _ = _build_two_order_world()
    width=owner.nVectors
    codes=torch.eye(width)
    tree=list(C.empty(1,2,width,nodes=4,order_caps=(width,)))
    tree[C.READ][0,:2]=1
    tree[C.ROWS][0,:2]=torch.tensor([basic[0],basic[1]])
    tree[C.CHILDREN][0,1,0]=0
    tree[C.RULE][0,1]=rule_id('not')
    tree[C.INTENSION][0,0,basic[0]]=torch.tensor([1.,.25])
    tree[C.TRUTH][0,0]=torch.tensor([1.,.25])
    tree[C.STATE][0,0]=torch.tensor([1.,.25,1.,0.])
    tree=C.with_roots(tuple(tree),torch.tensor([[1,-1]]))
    table=((rule_id('not'),1,'not',NotLayer()),)
    updated,state=advance(tree,tree,start(tree),table,codes,torch.tensor([True]))
    intension,direct,live=root(state,updated)
    projected=project(intension,codes,torch.zeros(width,dtype=torch.long),
                      torch.ones(width,dtype=torch.bool),torch.zeros(1,dtype=torch.long),budget=width)
    with torch.no_grad():
        from WffExecution import realize
        actual=realize(owner,torch.zeros(1,width,2),codes,direct,live).transpose(0,1).unsqueeze(2)
        independent=extend(owner,projected.transpose(0,1))
    torch.testing.assert_close(actual,independent,rtol=0,atol=0)
    assert actual[basic[0],0,0,1] > actual[basic[0],0,0,0]
    assert not collapse_edge(Intension.from_packed(intension)).any()


def test_changed_grounding_invalidates_both_faces_together():
    tree,codes,table=fixture()
    first,state=advance(tree,tree,start(tree),table,codes,torch.tensor([True]))
    updated,changed=advance(first,first,state,table,codes*.5,torch.tensor([True]))
    _,fresh=advance(first,first,start(first),table,codes*.5,torch.tensor([True]))
    torch.testing.assert_close(changed.extension,fresh.extension,rtol=0,atol=0)
    torch.testing.assert_close(changed.intension,fresh.intension,rtol=0,atol=0)
    frozen=advance(updated,updated,changed,table,codes,torch.tensor([False]))[1]
    torch.testing.assert_close(frozen,changed,rtol=0,atol=0)


def test_resident_page_records_joint_frontier_without_reading_readiness():
    from MLXTraining import Page
    from HostReads import HostReads, accelerator_rules
    tree, codes, table = fixture()
    initial, active = start(tree), torch.tensor([True])
    expected = advance(tree, tree, initial, table, codes, active)[1]
    with accelerator_rules(), HostReads() as reads, Page(None, resident=True) as page:
        _, actual = advance(tree, tree, initial, table, codes, active)
        page.graph.output(tuple(page.node(x) for x in actual))
    reads.assert_boundary()
    graph = page.graph.module()
    values = tuple(page.inputs.values())
    torch.testing.assert_close(graph(*values), tuple(expected), rtol=0, atol=0)
    assert len(page.graph.programs) == 1
