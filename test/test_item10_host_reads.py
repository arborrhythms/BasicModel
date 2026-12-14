"""Device work inside the sentence must not extract Python scalars."""
import torch
from bench_sentence_speed import _run_host_read_census


def test_mask_is_read_once_across_copy_and_close():
    import Comprehension
    import SentenceBoundary
    from Meaning import ConceptualMeaning
    from dataclasses import replace

    mask = torch.tensor([True, False, True])
    roles = torch.ones(3, 5, requires_grad=True)
    def copies():
        m = ConceptualMeaning.from_payload(roles, depth=3, layout='infix', role_mask=mask)
        return (m, m.detached(), m.snapshot(), m.annotated(bindings=()),
                replace(m), Comprehension.detached(m), SentenceBoundary.detached(m))

    results, reads = _run_host_read_census(copies)
    assert reads['total'] <= 1, reads
    mask.zero_()
    flags, reads = _run_host_read_census(lambda: [v.role_mask_flags() for v in results])
    assert flags == [(True, False, True)] * len(results)
    assert reads['total'] == 0
    assert all(not v.roles.requires_grad for v in results[-2:])


def test_tree_and_reachability_without_host_predicates():
    from test_item10_order_contract import tree, apply
    from Memory import STMChunks as C
    from OrderContract import tree_types
    from TemporaryPools import BindSymbolLinks
    state = apply(tree([4, 7]), 'part')
    children = torch.tensor([[[1, 2], [2, -1], [3, -1], [0, -1], [-1, -1]]])
    start = torch.tensor([[True, False, False, False, False]])
    for row, expected in ((7, 2), (-1, -1)):
        state[C.ROWS][0, 1] = row
        (orders, reach), reads = _run_host_read_census(
            lambda: (tree_types(state)[0], BindSymbolLinks.reachable(children, start)))
        assert reads['total'] == 0, reads
        assert orders[0, 2] == expected
        assert reach.tolist() == [[True, True, True, True, False]]


def test_ambiguous_paired_inverse_stays_on_device():
    from SigmaPi4 import SparseSigma4
    layer = SparseSigma4(5, 2, 4, n_candidates=1)
    layer.full_start = 1
    inputs = torch.arange(2, 5)
    a = torch.rand(2, 2, 2)
    sparse = torch.zeros(3, 2)
    def solve():
        return layer._complete_inverse(sparse, a, inputs, None, None, nonneg_both_lanes=True)
    for occupied in (False, True):
        if occupied:
            layer.set_w(layer.add_read(0, 2), .5)
        value, reads = _run_host_read_census(solve)
        assert reads['total'] == 0, reads
        assert value.isfinite().all()
        if occupied:
            supported = layer._complete_inverse(sparse, a, inputs, None, torch.ones(3, dtype=torch.bool),
                                                nonneg_both_lanes=True)
            assert torch.equal(value, supported)
