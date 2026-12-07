import torch

from Memory import STMChunks
from MotorQueue import MotorBuffer


def test_two_patterns_keep_order_activity_location_and_gradient():
    ids = torch.full((2, 2, 1), -1)
    zeros = torch.zeros_like(ids, dtype=torch.float)
    motor = MotorBuffer.empty((ids, zeros, zeros))
    both = torch.tensor([True, True])
    first = torch.tensor([True, False])
    none = ~both
    weight = torch.tensor([[0.2], [0.4]], requires_grad=True)

    def pattern(i):
        return torch.full((2, 1), i), weight * i, torch.full((2, 1), i + 10.)

    motor = motor.prepare(pattern(1), both).step(both, none)
    motor = motor.prepare(pattern(2), both).step(first, none)
    motor = motor.prepare(pattern(3), both).step(first, none)
    assert motor.count.tolist() == [2, 1]
    motor = motor.step(none, both)
    stream = (ids, zeros, zeros, ids.new_zeros(2))
    stream = STMChunks.paint(stream, motor.emission(both))
    motor = motor.step(none, both)
    stream = STMChunks.paint(stream, motor.emission(first))
    assert motor.count.tolist() == [0, 0]
    assert stream[0].squeeze(-1).tolist() == [[1, 2], [1, -1]]
    assert stream[2].squeeze(-1).tolist() == [[11, 12], [11, 0]]
    stream[1].sum().backward()
    assert weight.grad.tolist() == [[3.], [1.]]



def test_drop_discards_the_head_without_overwriting_the_action_buffer():
    ids = torch.full((1, 2, 1), -1)
    zeros = torch.zeros_like(ids, dtype=torch.float)
    motor = MotorBuffer.empty((ids, zeros, zeros))
    yes, no = torch.tensor([True]), torch.tensor([False])

    def pattern(i):
        return torch.tensor([[i]]), torch.tensor([[i / 10]]), torch.tensor([[float(i)]])

    for i in (1, 2):
        motor = motor.prepare(pattern(i), yes).step(yes, no)
    motor = motor.prepare(pattern(3), yes).step(no, no, drop=yes)
    assert motor.count.item() == 1
    assert all(torch.equal(a, b) for a, b in zip(motor.prepared, pattern(3)))
    motor = motor.step(no, yes)
    assert motor.count.item() == 0
    assert all(torch.equal(a, b) for a, b in zip(motor.prepared, pattern(2)))
    assert motor.step(no, no, drop=yes).count.item() == 0
