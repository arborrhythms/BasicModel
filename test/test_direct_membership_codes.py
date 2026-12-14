"""Immediate membership parity with the Sigma/Pi spread graph as an oracle."""
from unittest.mock import patch

import torch

import ConceptSpread
import StructureRead
from test_orders_learned import equality_fixture


def _oracle(owner, graph, cid, upward):
    row = owner._concept_row_of(cid)
    lookup = (graph.child if upward else graph.parent)
    target = (graph.parent if upward else graph.child)
    found = {}
    for at in (lookup == row).nonzero().flatten().tolist():
        symbol = int(target[at])
        if graph.concepts <= symbol < graph.percept_start:
            pairs = [(int(target[e]), e if upward else at)
                     for e in (lookup == symbol).nonzero().flatten().tolist()]
        else:
            pairs = [] if upward else [(symbol, at)]
        for seat, index in pairs:
            value = float(graph.weight[index])
            if not value or value < StructureRead.threshold():
                continue
            if seat < graph.concepts:
                concept = owner.concept_id_at_row(seat)
                if concept is None or concept < 0:
                    continue
                key = ('sym', int(concept))
            elif graph.percept_start <= seat < graph.part_start:
                key = ('percept', seat - graph.percept_start)
            else:
                continue
            found.setdefault(key, (value, float(graph.swap[index])))
    return list(found.items())


def _check(owner, ids):
    # Construct a fresh oracle outside the read. Disable graph access even
    # during the first query following a structural change.
    owner.__dict__.pop('_structure_cache', None)
    with torch.no_grad():
        graph = ConceptSpread.structure(owner)
    with patch.object(ConceptSpread, 'structure', side_effect=AssertionError('graph read')):
        for cid in ids:
            for upward, read in enumerate((StructureRead.parts, StructureRead.wholes)):
                actual = [(e.reference, (e.weight, e.swap)) for e in read(owner, cid)]
                assert actual == _oracle(owner, graph, cid, upward)


def test_membership_after_pi_sigma_and_weight_changes():
    owner, _, alloc = equality_fixture()
    a, b, kind, higher = ids = [owner.new_concept(order=o) for o in (0, 0, 1, 2)]
    for parent, child in ((kind, a), (higher, b), (higher, kind)):
        assert owner.kind_entry(parent, child) is not None
    _check(owner, ids)
    store = alloc.layer(0)
    row, source = owner._concept_row_of(kind), owner._concept_row_of(a)
    store.symbol_table.admit(source, b, .5)
    _check(owner, ids)
    sigma, place = store.entry_place(store._index[row, source])
    sigma.set_w(place, .625)
    _check(owner, ids)
    assert [e.weight for e in StructureRead.parts(owner, kind)] == [.625, .625]
    assert store.remove_edges([(row, source)]) == 1
    _check(owner, ids)
    assert not StructureRead.parts(owner, kind)


def test_percept_membership_and_work_budget():
    from Layers import SelectedSigma
    owner, _, _ = equality_fixture()
    a = owner.new_concept(order=0)
    row = owner._concept_row_of(a)
    sigma = owner.order_zero = SelectedSigma(4, owner._order_caps()[0], 2)
    sigma.select([row], torch.tensor([[1, 3 + sigma.nSymbols]]))
    sigma.set_w(sigma.find(row, 1), .75)
    sigma.set_w(sigma.find(row, 3), .5)
    _check(owner, [a])
    with patch.object(ConceptSpread, 'structure', side_effect=AssertionError('graph read')):
        parts = StructureRead.parts(owner, a)
        assert [e.swap for e in parts] == [1., -1.]
        for entry in parts:
            reader, = StructureRead.readers(owner, entry.reference[1])
            assert reader.reference == ('sym', a)
            assert (reader.weight, reader.swap) == (entry.weight, entry.swap)
        class Budget:
            def consume(self, category):
                assert category == 'expansion'
                return next(self.allowed)

        budget = Budget()
        budget.allowed = iter((True, False))
        assert StructureRead.parts(owner, a, work=budget) == parts[:1]
