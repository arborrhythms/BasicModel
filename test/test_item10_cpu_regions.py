"""Dynamic reading axes and empty inventories retain the same tensor program."""
import torch
from torch._dynamo.testing import CompileCounter

from ConceptPlacement import _motion
from ConceptEvidence import simultaneous
from FieldReverse import spelling_scores
from Layers import Layer
from Symbols import FieldPi
from TemporaryPools import BindSymbolLinks


def test_varying_extent_count_keeps_one_graph():
    counter = CompileCounter()

    def regions(directions, weights, parents, products, lanes):
        return (_motion(directions, weights, parents, products),
                FieldPi.field(directions, lanes),
                simultaneous(lanes, torch.eye(lanes.shape[2], dtype=torch.bool)[None]))

    compiled = torch.compile(regions, backend=counter, fullgraph=True)
    direction, parents, products = torch.rand(9, 65), torch.rand(4, 9), torch.rand(9, 3)
    for width in (11, 10, 7, 12):
        weights = torch.rand(4 * width, 9)
        lanes = torch.rand(9, 4, width, 2)
        torch._dynamo.mark_dynamic(weights, 0)
        torch._dynamo.mark_dynamic(lanes, 2)
        args = direction, weights, parents, products, lanes
        torch.testing.assert_close(compiled(*args), regions(*args))
    assert counter.frame_count == 1


def test_absent_spelling_edges_have_zero_value_and_gradient():
    held = torch.rand(4, 2, 3, requires_grad=True)
    codes = torch.rand(4, 8, requires_grad=True)
    for count in (0, 1):
        def scores(padded):
            whole = torch.zeros(2 if padded else count, dtype=torch.long)
            parts = torch.full_like(whole, -1)
            parts[:count] = 2
            result = spelling_scores(held, codes, (torch.arange(4), (whole, parts)))
            return result, torch.autograd.grad(result.sum(), (held, codes))
        torch.testing.assert_close(scores(True), scores(False), rtol=0, atol=0)


def test_promotion_and_reclamation_change_without_new_graphs():
    pool = BindSymbolLinks(2, bind_slots=2, width=3)
    counter = CompileCounter()
    def step(weights, changes):
        _, _, promote = Layer.promotion_plan(weights, 2, .1, .75)
        carry = pool.initial_loop_carry(2, width=3, device='cpu', dtype=weights.dtype)
        updated = pool.allocate_in_carry(carry, promote, intension=weights,
            order=torch.zeros(2, dtype=torch.long), evidence=weights[:, :2])
        added = pool.sync_from_carry(updated)
        pool.update_refs(changes)
        return added, pool.sweep_deleted()

    compiled = torch.compile(step, backend=counter, fullgraph=True)
    for count in (0, 1, 2, 0):
        weights = torch.zeros(2, 3)
        weights[:count, 0] = 1.
        added, reclaimed = compiled(weights, -torch.ones(2, 2, dtype=torch.long))
        assert added == reclaimed == count
        assert not pool.sigma_active.any()
    assert counter.frame_count == 1
