"""Finite examples for the Item 1.0 code contract."""
import torch
import CodeMereology as m


def test_every_four_atom_pair_and_a_typed_lift():
    # Independent oracle uses finite sets. Exclude the empty set as a witness.
    sets = [set(i for i in range(4) if n & (1 << i)) for n in range(1, 16)]
    x = torch.tensor([[float(i in s) for i in range(4)] for s in sets])
    expected = torch.tensor([[s <= t for t in sets] for s in sets])
    for codes in (x, torch.cat((x, x.sum(-1, keepdim=True)), -1)):
        assert torch.equal(m.parts(codes, codes), expected.T)
        assert torch.equal(m.wholes(codes, codes), expected)
        assert torch.equal(m.proper_part(codes[:, None], codes), expected & ~expected.T)
        assert torch.equal(m.equal(codes[:, None], codes), torch.eye(15).bool())
        assert torch.equal(m.overlap(codes[:, None], codes, codes),
                           expected.T[:, None] & expected.T[None])
        assert torch.equal(m.underlap(codes[:, None], codes, codes),
                           expected[:, None] & expected[None])
    assert torch.equal(m.degree(x[:, None], x) == 1, expected)


def test_strictly_increasing_map_can_invent_parthood():
    a, b = torch.tensor([[1., 0.], [0., 2.]])
    assert not m.part(a, b) and not m.part(b, a)
    assert m.proper_part(a.sum(0, keepdim=True), b.sum(0, keepdim=True))


def test_two_wheels_need_a_represented_car():
    x = torch.eye(3)
    a, b, c = x
    assert not m.underlap(a, b, x).any()
    inventory = torch.vstack((x, a+b, a+b+c))
    assert m.underlap(a, b, inventory).tolist() == [False, False, False, True, True]
    assert not m.overlap(a, b, inventory).any()
    assert torch.equal(m.fusion(x[:2]), a+b)
    direct = torch.zeros(5, 5, dtype=torch.bool)
    direct[3, :2] = True
    direct[4, [2, 3]] = True
    assert m.boundary(0, 1, direct).tolist() == [False, False, False, True, False]
    direct[4, 0] = True
    assert not m.boundary(2, 3, direct).any()
    assert m.part(a, inventory[4])


def test_face_witnesses_and_self_overlap():
    cells = torch.tensor([[0, 0], [1, 0], [1, 1], [0, 1], [0, 1]])
    contact = m.faces(cells, torch.tensor([0, 0, 0, 1, -1]))
    x = torch.eye(5)
    assert m.connected(x[0], x[1], x, contact).tolist() == [True, True, False, False, False]
    assert m.connected(x[0], x[0], x, contact)[0]
    for b in x[2:]:
        assert not m.connected(x[0], b, x, contact).any()


def test_graded_fields_and_identity():
    a = torch.tensor([[.25, 0.], [0., 0.]])
    b = torch.tensor([[.75, 0.], [1., 0.]])
    assert m.copart(a[:, 0], b[:, 0]).item() == (1 - torch.tensor(.25/1.75)).item()
    assert m.complement(a, b).tolist() == [[.5, .25], [1., 0.]]
    assert not m.complement(b, a).any()
    assert m.identity(a, b).tolist() == [0., 1.]
    assert m.identity(a, a).tolist() == [1., 0.]
    assert not m.identity(a, b * 0).any()
    assert not m.identity(a[:0], b[:0]).any()
    assert torch.equal(m.intersection(a, b), a)
    assert torch.equal(m.union(a, b), b)


def test_lift_into_a_higher_whole_and_a_second_lift():
    # Three source atoms. The fourth coordinate belongs to a new whole.
    low = torch.eye(3)
    lifted = torch.nn.functional.pad(low, (0, 1))
    wheel, axle, stone = lifted
    car = torch.tensor([1., 1., 0., 1.])
    inventory = torch.vstack((lifted, car))
    assert m.parts(car, inventory).tolist() == [True, True, False, True]
    assert m.proper_part(wheel, car) and m.proper_part(axle, car)
    assert not m.part(stone, car)
    again = torch.nn.functional.pad(inventory, (0, 1))
    assert torch.equal(m.parts(again, again), m.parts(inventory, inventory))
    # A lossy join of wheel and axle omits the car's own constituent.
    assert m.proper_part(m.fusion(lifted[:2]), car)


def test_degree_can_rise_or_fall_as_the_first_operand_grows():
    b = torch.tensor([1., 0.])
    a = torch.tensor([.5, .5])
    assert m.degree(a + torch.tensor([.5, 0.]), b) > m.degree(a, b)
    assert m.degree(a + torch.tensor([0., .5]), b) < m.degree(a, b)


def test_structural_projection_without_graph_access(monkeypatch):
    import StructureRead, FieldProjection, Salience
    from Extension import ConceptSet, restrict
    # Diamond with a redundant edge and a disconnected item.
    edges = {0: (), 1: (0,), 2: (0,), 3: (1, 2, 0), 4: ()}
    def below(node):
        return {node}.union(*(below(child) for child in edges[node]))
    expected = torch.tensor([[i in below(j) for i in edges] for j in edges])
    ids = torch.arange(5) + 10
    codes = torch.tensor([[1.,0,0,0], [1.,1,0,0], [1.,0,1,0], [1.,1,1,0], [0.,0,0,1]])
    domain = m.CodeDomain(ids, torch.zeros_like(ids), codes, codes)

    def forbidden(*args, **kwargs):
        raise AssertionError('graph read during code query')
    for module, name in ((StructureRead, '_direct'), (FieldProjection, 'close'),
                         (FieldProjection, 'project_parts'), (Salience, 'reverse_lanes')):
        monkeypatch.setattr(module, name, forbidden)
    locations = torch.arange(10).view(1, 5, 2)
    below, above = FieldProjection.extend(domain, ids[None], where=locations, with_wholes=True)
    assert torch.equal(below.evidence[:, 0, :, 0], expected.T.float())
    assert torch.equal(above.evidence[:, 0, :, 0], expected.float())
    assert torch.equal(below.where, locations) and torch.equal(above.where, locations)
    for downward in (False, True):
        result = StructureRead.structural_witnesses(domain, ids, downward=downward)
        assert torch.equal(result, expected if downward else expected.T)
        candidate = ConceptSet(ids, torch.tensor([[1., 0.]]).expand(5, 2))
        for i in edges:
            reference = ConceptSet(ids[i:i+1], torch.tensor([[1., 0.]]))
            actual = restrict(domain, candidate, reference, 'part' if downward else 'whole')
            assert torch.equal(actual.values[:, 0], result[i].float())
    evidence = torch.tensor([[[.5, .25], [.75, .125]]], requires_grad=True)
    projected = FieldProjection.structural_projection(domain, ids[3:4], evidence, downward=True)
    assert torch.equal(projected[:4], evidence.expand(4, 2, 2))
    projected.sum().backward()
    assert evidence.grad.eq(4).all()


def test_inclusion_audit_checks_both_implications_and_every_order_pair():
    orders = torch.arange(4).repeat_interleave(2)
    index = torch.arange(len(orders))
    truth = (orders[:, None] <= orders) & (index[:, None] % 2 == index % 2)
    exact = truth.T.float()
    assert not m.inclusion_errors(exact, orders, truth, tile=2).any()
    # Independent order coordinates forget the links. Joining both branches
    # preserves every inclusion but invents cross-branch comparisons.
    lost, extra = m.inclusion_errors(torch.eye(8), orders, truth)
    assert torch.equal(lost, torch.triu(torch.full((4, 4), 2), 1)) and not extra.any()
    lost, extra = m.inclusion_errors(exact.reshape(8, 4, 2).amax(-1), orders, truth)
    assert not lost.any() and torch.equal(extra, torch.triu(torch.full((4, 4), 2)))


def learned_lifts():
    from test_cs_sparse_weights import _cs, _mint_row
    from test_open_attend import _order_zero
    from symbol_fixtures import readable, weigh
    from ConceptPlacement import embed_opening, positions

    cs = _cs(nS=128, order=4)
    orders = torch.arange(4).repeat_interleave(2)
    rows = [_mint_row(cs, k, cs.new_concept()) for k in orders.tolist()]
    readable(cs, *rows)
    _order_zero(cs, (rows[0], 0, 1.), (rows[1], 1, 1.))
    for i in range(2, len(rows)):
        weigh(cs, cs.add_concept_edge(rows[i], rows[i-2]), 1.)
    column = torch.arange(8) % 2
    truth = (orders[:, None] <= orders) & (column[:, None] == column)
    activity = torch.zeros(cs.nVectors, 2, 1, 2)
    activity[rows, column, 0, 0] = 1
    for _ in range(8):
        embed_opening(cs, activity, torch.ones(2, dtype=torch.bool))
    return orders, truth, dict(similarity=cs.similarity_codebook.W[rows],
                               placement=positions(cs)[rows],
                               decoded=m.cross_order_codes(cs, rows, percept_rows=[0, 1]))


def test_published_lift_geometry():
    orders, truth, tables = learned_lifts()
    for label, table in tables.items():
        lost, extra = m.inclusion_errors(table, orders, truth, tile=2)
        print(label, lost.tolist(), extra.tolist())
        # Independent scalar pair enumeration also catches swapped order axes.
        expected = torch.zeros(2, 4, 4, dtype=torch.long)
        for i, a in enumerate(table):
            for j, b in enumerate(table):
                actual = all(x <= y for x, y in zip(a.tolist(), b.tolist(), strict=True))
                if actual != bool(truth[i, j]):
                    expected[int(actual), orders[i], orders[j]] += 1
        assert torch.equal(expected, torch.stack((lost, extra)))
    # A unary lift has the same percept support as its child. This is
    # a concrete counterexample to inferring both directions from support.
    lost, extra = m.inclusion_errors(tables['decoded'], orders, truth)
    assert not lost.any()
    assert torch.equal(extra, torch.tril(torch.full((4, 4), 2), -1))
