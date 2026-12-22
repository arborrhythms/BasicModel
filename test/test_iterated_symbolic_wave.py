from definition_fixtures import class_over
"""Adjacent sigma orders propagate in one pass and cannot self-reference."""
import pytest
import math
import torch
import Spaces
from test_basicmodel import _populate_test_config
from test_cs_sparse_weights import _evidence
from order_fixtures import force_order
from nomination_fixtures import recurrent_interpretation
from symbol_fixtures import weigh

_D = 8


def _cs(nS=64, order=3, word_brackets=False):
    nP = 4
    _populate_test_config(
        inputDim=_D, perceptDim=_D, conceptDim=_D, symbolDim=_D,
        wordDim=_D, outputDim=_D,
        nInput=nP, nPercepts=nP, nConcepts=nS, nSymbols=nS,
        nWords=nS, nOutput=nS, nWhere=0, nWhen=0,
    )
    # These tests assert each Sigma's literal sum over the weights as
    # written, with no column normalization (the default since ca71a1bfbf).
    from util import TheXMLConfig
    TheXMLConfig.data['architecture']['NormalizeConcepts'] = False
    cs = Spaces.ConceptualSpace([nP, _D], [nS, _D], [nS, _D], order_limit=order)
    object.__setattr__(cs, "_symbolic_order", order)
    cs.normalize_percepts = False
    from definition_fixtures import with_definitions
    return with_definitions(cs)


def _layer(cs):
    return Spaces._concept_alloc_of(cs).layer(0)


def _rowp(cs, cid):
    """Global row of relation cid across the per-order namespaces (rev 2)."""
    for k, r in _layer(cs)._tensor_rows.items():
        if (isinstance(k, tuple) and len(k) == 2 and k[0] != "snap"
                and int(k[1]) == int(cid)):
            return r
    return None


def test_depth_d_sigma_path_completes_in_one_pass():
    cs = _cs(nS=64, order=3)
    for order, cid in ((1, 100), (1, 101), (2, 102), (3, 103)):
        force_order(cs, cid, order)
    rows = [cs._csw_concept_row(order, cid)
            for order, cid in ((1, 100), (1, 101), (2, 102), (3, 103))]
    from symbol_fixtures import readable
    readable(cs, 0, 1, 2, 3)
    for row, sources in zip(rows, ((0, 1), (2, 3), rows[:2], (rows[2],))):
        for source in sources:
            weigh(cs, cs.add_concept_edge(row, source), 1.)
    a0 = torch.zeros(cs._order_caps()[0], 1)
    a0[:4, 0] = torch.tensor([.25, .5, .75, 1.])
    what = torch.randn(64, _D)
    a = cs.cs_forward_content(_evidence(a0))
    # Each order's Sigma sums its members' values, to one at most. Stating a
    # row also gives it reads at their random start, so the expectation is
    # computed from the weights each Sigma holds (``sigma.w()``, signed), in
    # one pass up the orders.
    layer = _layer(cs)
    value = {source: float(a0[source, 0]) for source in range(4)}
    for row in rows:
        total = 0.
        for (at, source), index in layer._index.items():
            if at == row:
                sigma, place = layer.entry_place(index)
                total += float(sigma.w()[place]) * value[source]
        value[row] = max(-1., min(1., total))
    torch.testing.assert_close(a[rows, 0, 0, 0], torch.tensor([value[row] for row in rows]))
    # Removing both first-rung alternatives removes the only path upward.
    # A row's diagonal scales its other places, so they are written off
    # before it.
    def diagonal(index):
        sigma, place = layer.entry_place(index)
        return place == sigma.diagonal(int(sigma.entry_row[place]))
    first_rung = [index for (row, _), index in layer._index.items() if row in rows[:2]]
    for index in sorted(first_rung, key=diagonal):
        weigh(cs, index, 0.)
    absent = cs.cs_forward_content(_evidence(a0))
    assert absent[rows[-1]].count_nonzero() == 0


def test_no_self_edge_via_populate():
    cs = _cs(nS=16, order=2)
    alloc = Spaces._concept_alloc_of(cs)
    other = alloc.new_concept()                      # min-support filler
    C = alloc.new_concept()
    alloc.add(C, "part", ("sym", C))                 # x = {x}: the Quine atom
    alloc.add(C, "part", ("sym", other))             # >= 2 sym constituents
    cs._populate_concept_weights(C)
    assert alloc.parts.find(C, C) is not None
    assert ('sym', C) not in cs.concept_parts(C)
    assert _layer(cs).nnz == 0
    # An explicitly proposed recursive definition still fails at its writer.
    with pytest.raises(ValueError, match='self-edge'):
        cs._populate_concept_weights(C, witness=([('sym', C), ('sym', other)], []))


def test_relate_x_x_merges_to_one_edge():
    cs = _cs(nS=16, order=2)
    A, obj = recurrent_interpretation(cs, [1], 2, key="w")   # the word stands for itself
    assert obj is None
    sx = class_over(cs, [('sym', A)])                     # the unit set {A}
    C = cs._concept_allocator.parts.add(sx, sx, truth_plus=1.)                     # part- AND whole-leg on sx
    parts = Spaces._concept_alloc_of(cs).parts
    assert parts.refs[C].tolist() == [sx, sx]
    assert parts.find(sx, sx) == C
    assert cs._concept_allocator.parts.add(sx, sx, truth_plus=1.) == C
    assert sum(parts.refs[edge].tolist() == [sx, sx] for edge in parts.indices()) == 1
