import torch


def test_merge_before_overflow():
    from MemoryCache import empty_requests, submit
    cues = torch.arange(66.).view(-1, 1)
    state = empty_requests(cues)
    state = submit(state, cues[:64], torch.ones(64, dtype=torch.bool))
    values, valid, dropped = submit(state, cues[[0, 64, 65]], torch.tensor([True, True, False]))
    assert valid.all() and dropped.item() == 1
    assert values[:, 0].tolist() == [*range(2, 64), 0, 64]
