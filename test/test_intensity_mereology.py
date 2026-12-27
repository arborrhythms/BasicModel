"""A lesser intensity is a part of a greater (rule 55): .3 is a part of .6."""
import itertools

import pytest
import torch

from BasicPercepts import BasicPercepts
from Layers import Ops


@pytest.fixture(scope="module")
def basic():
    table = BasicPercepts(None, 64, 64, 64)
    table.bind(None)
    return table


def _row(basic, value):
    return basic.perceive_intensity(torch.tensor(value))


def test_three_tenths_is_a_part_of_six_tenths_and_not_the_other_way(basic):
    low, high = _row(basic, .3), _row(basic, .6)
    assert basic.part(low, high)
    assert not basic.part(high, low)
    # It is in the rows' own codes: the lesser's parts are among the greater's.
    width = basic.identity_width
    assert bool(Ops.partOf(basic.code(low)[:width], basic.code(high)[:width]))
    assert not bool(Ops.partOf(basic.code(high)[:width], basic.code(low)[:width]))
    # Each is the segment from zero to itself: more bins for the greater.
    assert int(basic.code(low)[:width].sum()) < int(basic.code(high)[:width].sum())


def test_the_line_from_zero_to_one_is_ordered_with_its_two_anchors(basic):
    values = (0., .1, .3, .6, .9, 1.)
    rows = {value: _row(basic, value) for value in values}
    for a, b in itertools.product(values, repeat=2):
        assert basic.part(rows[a], rows[b]) == (a <= b), (a, b)
    # Zero is a part of every intensity, and every intensity a part of one.
    assert all(basic.part(rows[0.], row) and basic.part(row, rows[1.]) for row in rows.values())
    # Transitive, and antisymmetric between different bins.
    for a, b, c in itertools.product(values, repeat=3):
        if basic.part(rows[a], rows[b]) and basic.part(rows[b], rows[c]):
            assert basic.part(rows[a], rows[c])


def test_part_is_read_between_intensities_only(basic):
    with pytest.raises(ValueError, match="between two intensities"):
        basic.part(_row(basic, .3), basic.reserve((0,), ()))
