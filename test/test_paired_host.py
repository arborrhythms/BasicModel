"""Numerical contracts for paired edges and ordered host work."""
import pytest
import torch

from SigmaPiOperator import paired
from MemberCut import observe_ordered
from FieldReverse import _form_cover


@pytest.mark.parametrize('batch', [(), (5,), (2, 3, 4)])
@pytest.mark.parametrize('wd,xd', [(torch.float32, torch.float32), (torch.float64, torch.float64),
                                   (torch.float64, torch.float32), (torch.float32, torch.float64)])
def test_paired_reference(batch, wd, xd):
    w = torch.tensor([[1., 0., -.5], [-.25, .75, 0.]], dtype=wd, requires_grad=True)
    x = torch.rand(3, *batch, 2, dtype=xd, requires_grad=True)
    dtype = torch.promote_types(wd, xd)
    a = w.to(dtype)
    flat = x.to(dtype).reshape(3, -1, 2)
    ref = (torch.where(a >= 0, a, 0.) @ flat.flatten(1) +
           (-a).relu() @ flat.flip(-1).flatten(1)).reshape(2, *batch, 2).to(x)
    result = paired(w, x)
    torch.testing.assert_close(result, ref)
    grad = torch.rand_like(result)
    actual = torch.autograd.grad(result, (w, x), grad)
    expected = torch.autograd.grad(ref, (w, x), grad)
    for got, want in zip(actual, expected):
        torch.testing.assert_close(got, want)
    assert (actual[0][w == 0] > 0).all()
    empty = paired(w[:, :0], x[:0])
    assert torch.equal(empty, torch.zeros_like(result))


def test_ordered_units_are_serial():
    counts = torch.randint(4, (17, 8)).float()
    counts[3].zero_()
    state = [torch.rand(8, 4), torch.rand(6, 4), torch.rand(6, 4), torch.rand(6),
             torch.arange(6)]
    inputs = [counts, counts.sum(1, True), counts > 0, torch.rand(17, 6) > .5,
              torch.randint(8, counts.shape)]
    actual = observe_ordered(state + inputs, .03, .997)
    sides = []
    for i in range(len(counts)):
        *state, side = observe_ordered(state + [x[i:i+1] for x in inputs], .03, .997)
        sides.append(side)
    for got, want in zip(actual, [*state, torch.cat(sides)], strict=True):
        assert torch.equal(got, want)


def test_ordered_form_cover():
    padded = torch.rand(3, 8, 11, requires_grad=True)
    words = torch.tensor([[0, 1, -1, -1], [4, 3, 1, 1], [7, -1, -1, -1]])
    result = _form_cover(padded, words, 7)
    expected = []
    for word in words.tolist():
        run = [byte for byte in word if byte >= 0]
        presence = padded[:, run[0], :7]
        for offset, byte in enumerate(run[1:], 1):
            presence = presence * padded[:, byte, offset:offset + 7]
        cover = presence
        for offset in range(1, len(run)):
            cover = cover + torch.nn.functional.pad(presence[:, :-offset], (offset, 0))
        expected.append(cover)
    ref = torch.stack(expected, 1)
    with torch.no_grad():
        assert torch.equal(_form_cover(padded, words, 7), ref)
    assert torch.equal(result, ref)
    torch.testing.assert_close(torch.autograd.grad(result.sum(), padded)[0],
                               torch.autograd.grad(ref.sum(), padded)[0])


def test_compact_text_tiles_preserve_full_softmax_and_ties():
    from architecture import WHERE_WIRES
    from WhereRegistry import WhereRegistry
    from FieldReverse import where_match
    registry = WhereRegistry([('text', 256, (1, 0, 0)),
                              ('image', (5, 7), (1, 1, 1)),
                              ('symbols', (1, 1, 600), (0, 0, 1), 400)])
    grid = registry.grid.detach()
    wires = torch.rand(4, 64, WHERE_WIRES, device=grid.device)
    wires[0].zero_()
    wires[1, :2, :grid.size(1)] = grid[:2]
    with torch.no_grad():
        reference = where_match(wires, grid, registry.axes, 3.)
        expected = reference[..., :256] * ((reference.argmax(-1) < 256) & wires.ne(0).any(-1))[..., None]
        actual = where_match(wires, grid, registry.axes, 3., text_range=(0, 256),
                             distance_maps=registry.distance_maps, tiled=True)
        assert torch.equal(actual, expected)


def test_sentence_orders_follow_live_handles_without_rebuilding_inventory():
    from types import SimpleNamespace
    from Interpret import InterpretLayer

    class Owner:
        def _seated_concept_order(self, row):
            return int(row >= 4)

        def _order_caps(self):
            return (4, 4)

        def _concept_source_order(self, name):
            seen.append(name)
            return 2

    seen = []
    cs = Owner()
    mask = torch.zeros(8, dtype=torch.bool)
    matrix = SimpleNamespace(_tensor_rows={('concept', k): k for k in (2, 4, 7)},
                             concept_rows=lambda ids: ids)
    cs._concept_allocator = SimpleNamespace(layer=lambda _: matrix, concepts={2, 4, 7},
                                            order_from_row=cs._seated_concept_order,
                                            parts=SimpleNamespace(handle_mask=lambda: mask))
    reader = SimpleNamespace(owner=cs, mandatory=False)
    ids = torch.tensor([[2, 4, 4, -1]])
    mask[7] = True
    for live in (False, True, False):
        mask[4] = live
        _, _, orders = InterpretLayer.sentence_objects(reader, ids)
        value = 2 if live else 1
        assert orders.tolist() == [[0, value, value, -1]]
    assert seen == [4]


def test_paired_single_contraction():
    from torch.fx.experimental.proxy_tensor import make_fx
    graph = make_fx(paired)(torch.rand(5, 4), torch.rand(4, 3, 2))
    assert sum(node.target == torch.ops.aten.mm.default for node in graph.graph.nodes) == 1
