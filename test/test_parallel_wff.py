"""Parallel construction and closed-root evaluation contracts."""
import torch

from Attention import stage_choices
from Memory import STMChunks as C


def test_parallel_intake_and_motor_do_not_displace_binary():
    # look, done, binary, enqueue, act
    scores = torch.tensor([[0., 0., 2., 4., 1.], [0., 0., 2., -1., 1.]])
    live = torch.ones(2, dtype=torch.bool)
    choice = stage_choices(scores, torch.ones_like(scores, dtype=torch.bool),
                           torch.zeros(2, 3), ~live, live, live, live,
                           2, 3, 4, 5, 4, 0., synchronous=True, single_pump=True, parallel=True)
    assert choice['push'].tolist() == [True, False]
    assert choice['rule'].tolist() == [0, 0]
    assert choice['stroke'].all()


def make_tree(n=3):
    from WffRound import start
    tree = C.empty(1, n, 4, nodes=16, percepts=1)
    for i in range(n):
        tree, _ = C.deposit(tree, torch.full((1, 4), float(i)), torch.tensor([True]))
    columns = [None]*26
    columns[17] = torch.zeros(1, n, 2, dtype=torch.long)
    columns[22] = torch.full((1, n), -1)
    columns[24] = torch.zeros(1, n, 1)
    columns[25] = torch.zeros(1, 10, 2, 2, dtype=torch.long)
    return start(((), (), (tree, tuple(columns), ()), (), (), (), ()))


def test_spill_keeps_oldest_operand_live_and_ordered():
    from WffRound import spill, replace, reset
    g = spill(make_tree(), torch.tensor([True]))
    tree, cols, _ = g[2]
    assert C.vine(tree).tolist() == [[1, 2, -1]]
    assert C.held(tree)[0, 0]
    tree, slot = C.deposit(tree, torch.ones(1, 4), torch.tensor([True]))
    assert slot.item() == 3
    tree = C.with_roots(tree, torch.tensor([[1, 2, -1]]))
    g = spill(replace(g, tree, cols), torch.tensor([False]))
    assert C.vine(g[2][0]).tolist() == [[0, 1, 2]]
    tree, _ = reset(g[2][0], g[4], torch.tensor([True]))
    assert not C.held(tree).any()
