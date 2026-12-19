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
