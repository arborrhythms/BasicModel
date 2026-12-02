"""A weak image percept contributes a proportionally weak intensity."""
from types import SimpleNamespace

import torch

from ImagePercepts import put_back
from Understanding import ConceptualField
from symbol_fixtures import wire_percepts, write_place
from test_cs_sparse_weights import _cs, _mint_row


def test_the_image_inverse_uses_the_recovered_degree():
    owner = _cs(nS=64, order=2)
    row = _mint_row(owner, 0, 9001)
    basic = owner.basic_percepts
    pixel = basic.promote(basic.perceive_intensity(.8))
    sigma = wire_percepts(owner, row, pixel)
    write_place(sigma, row, pixel, 1.)
    evidence = torch.tensor([.25, .5, 1., 0.])
    lanes = torch.stack((evidence, torch.zeros_like(evidence)), -1)[None, None]
    field = owner.order_zero_field(lanes, [pixel], [row])
    where = torch.tensor([[[0, 1], [1, 2], [2, 3], [3, 4]]])
    observed = ConceptualField(torch.tensor([9001]), field, where, where, None)
    model = SimpleNamespace(_concept_owner=lambda: owner, where_registry=SimpleNamespace(slices={'scene': (0, 4)}))
    back = put_back(model, observed)
    torch.testing.assert_close(back[0], basic.felt([pixel])[0] * evidence)
