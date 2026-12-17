"""An image percept recovered at any degree gives back its own intensity:
an intensity is a codebook value, its magnitude independent of the strength
of its recognition (0388e3957a, ``ImagePercepts._identified_pixels``)."""
from types import SimpleNamespace

import torch

from ImagePercepts import put_back
from Understanding import ConceptualField
from symbol_fixtures import wire_percepts, write_place
from clock_fixtures import install
from test_cs_sparse_weights import _cs, _mint_row


def test_the_image_inverse_gives_the_intensity_at_any_recovered_degree():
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
    # The inverse decodes intensities from their forward codes at the
    # model's present (0388e3957a): the stand-in owns a clock.
    from WhereRegistry import WhereRegistry
    model = install(SimpleNamespace(_concept_owner=lambda: owner, where_registry=WhereRegistry([('scene', 4)])))
    back = put_back(model, observed)
    # 0388e3957a: the recognized level is given back where the pixel is
    # read at all, at .25 as at 1; nothing where it is not read.
    torch.testing.assert_close(back[0], basic.felt([pixel])[0] * (evidence > 0))


def test_recovered_black_pixel_meets_a_bright_thing_at_the_same_place():
    from WhereRegistry import WhereRegistry

    owner = _cs(nS=64, order=2)
    basic = owner.basic_percepts
    black, white = [basic.promote(basic.perceive_intensity(v)) for v in (0., 1.)]
    thing = basic.promote(basic.perceive_thing((((0, 0, 0), white), ((1, 0, 0), white))))
    inputs = [black, thing]
    rows = [_mint_row(owner, 0, cid) for cid in (9001, 9002)]
    for row, percept in zip(rows, inputs):
        # A shape is given back by the concept it brought.
        assert owner.bring_concept(percept, row)
        sigma = wire_percepts(owner, row, percept)
        write_place(sigma, row, percept, 1.)
    # Black was read at the first pixel. The bright thing spans both.
    presence = torch.eye(2)[:, None, :]
    lanes = torch.stack((presence, torch.zeros_like(presence)), -1)
    where = torch.tensor([[[0, 1], [0, 2]]])
    field = ConceptualField(torch.tensor([9001, 9002]), owner.order_zero_field(lanes, inputs, rows),
                            where, where, None)
    model = install(SimpleNamespace(_concept_owner=lambda: owner, where_registry=WhereRegistry([('scene', 2)])))
    torch.testing.assert_close(put_back(model, field), torch.tensor([[.5, 1.]]))
