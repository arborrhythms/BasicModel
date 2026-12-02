"""Concept placement learns coactivation inside a reading."""
from types import SimpleNamespace

import torch

from ConceptPlacement import embed_opening


def test_primed_concepts_approach_and_an_absent_concept_moves_toward_the_antipode():
    table = torch.eye(3)
    store = SimpleNamespace(_tensor_row_keys={i: ('concept', i) for i in range(3)})
    owner = SimpleNamespace(similarity_codebook=SimpleNamespace(W=table),
                            _concept_allocator=SimpleNamespace(layer=lambda _: store),
                            _order_caps=lambda: (3,), _frozen_rows=set)
    activity = torch.zeros(3, 2, 1, 2)
    activity[0, 0, 0, 0] = activity[1, 0, 0, 1] = 1.
    activity[2, 1] = 1.
    embed_opening(owner, activity, torch.tensor([True, False]))
    assert table[0] @ table[1] > 0
    assert table[0] @ table[2] < 0 and table[1] @ table[2] < 0
    torch.testing.assert_close(table.norm(dim=-1), torch.ones(3))
    before = table.clone()
    embed_opening(owner, activity, torch.tensor([False, False]))
    assert torch.equal(table, before)
