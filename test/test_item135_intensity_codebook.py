"""The intensity bank admits percepts as their levels are encountered."""
import torch

from test_item16_alphabet import _table


def test_interior_levels_share_ignoto_until_encountered():
    table = _table()
    levels = torch.tensor([0., .25, .75, 1.])
    initial = table.intensity_what(levels)
    iw = table.identity_width
    assert torch.equal(initial[1], initial[2])
    assert initial[1, :iw].eq(0).all() and initial[1, iw:].eq(1).all()
    assert len(initial.unique(dim=0)) == 3
    assert table.value_count == 0

    row = table.perceive_intensity(levels[1])
    learned = table.intensity_what(levels)
    assert torch.equal(learned[[0, 2, 3]], initial[[0, 2, 3]])
    assert not torch.equal(learned[1], initial[1])
    assert table.perceive_intensity(levels[1]) == row
    assert table.value_count == 1


def test_inserting_a_level_splits_its_neighbours_and_updates_their_seats():
    table = _table()
    low, middle, high = (int(table.fall(torch.tensor(v))) for v in (.2, .5, .8))
    table.perceive_intensities(table.levels[[low, high]])
    assert table.adjacent_percepts(low) == [0, high]
    table.perceive_intensity(table.levels[middle])
    assert table.adjacent_percepts(low) == [0, middle]
    assert table.adjacent_percepts(middle) == [low, high]
    before = table.levels.clone()
    table.levels_fixed = False
    table.learn(middle, before[middle])
    assert table.levels[low] > before[low] and table.levels[high] < before[high]
    assert torch.equal(table.felt_of(table.level_seats[[low, high]]), table.levels[[low, high]])
