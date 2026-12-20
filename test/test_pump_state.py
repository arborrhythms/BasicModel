"""Activation, time and the percept delay as the pump moves them."""
import torch


def test_a_pump_only_adds_evidence():
    from SentenceAttends import pump_symbols
    current = torch.tensor([[[.8, 0.], [.2, 0.], [.5, .1]]]).repeat(2, 1, 1)
    evidence = torch.tensor([[[[.3, 0.]]], [[[.6, .4]]]]).repeat(1, 2, 1, 1)
    out = pump_symbols(torch.tensor([0, 1]), evidence, torch.tensor([True, False]), current)
    torch.testing.assert_close(out[0], torch.tensor([[.8, 0.], [.6, .4], [.5, .1]]))
    assert torch.equal(out[1], current[1])


def test_the_present_advances_with_each_pump_of_each_stream():
    from types import SimpleNamespace as NS
    from Environment import Clock
    from GraphPump import pump_time
    from RowTime import encoder
    clock = Clock()
    clock.when_time.fill_(7)
    model = NS(conceptualSpace=NS(stm=NS(model_state=clock)))
    now = pump_time(model, torch.tensor([0, 1, 5]))
    torch.testing.assert_close(now, encoder().encode(torch.tensor([7, 8, 12])).to(now))
    assert len(torch.unique(now, dim=0)) == 3


def test_the_way_down_reads_what_the_last_pump_found():
    from types import SimpleNamespace as NS
    from Salience import past
    owner = NS(percept_delay=True, basic_percepts=NS(capacity=5))
    sensed = torch.tensor([[[.4, 0.]], [[.9, 0.]]])
    known = past(owner, torch.zeros(3, 1), held=(torch.tensor([3, 1]), sensed))
    assert known.ids.tolist() == [5, 6, 7, 8, 9]
    torch.testing.assert_close(known.values[:, 0], torch.tensor([0., .9, 0., .4, 0.]))
