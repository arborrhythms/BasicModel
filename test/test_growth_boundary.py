import pytest
import torch

from BreakPacket import BreakPacket
from HostReads import HostReads, accelerator_rules
from SparseGraph import promotion_room, reserve, adopt, Pi
from test_reference_ledger_tables import _mtm


def test_second_page_admits_without_moving_first_page():
    from Layers import OrderFieldPi
    layer = OrderFieldPi(12, 17, 1)
    layer.seat_candidates(0, 0)
    layer.full_start = 0
    reserve(layer, 1, 16)
    with torch.no_grad():
        layer.rf_live[:8] = True
        layer.rf_indices[:8, -1] = 0
        layer.rf_weights[:8, -1] = 1.
        layer.candidate_weight.zero_()
        layer.candidate_weight[0, 1] = .5
        layer.rf_previous[0, -1] = 1
        layer.rf_stability[0] = 1
    first = layer.rf_indices[:8].clone()
    bank = Pi(layer)
    sample = torch.zeros(17, 1)
    sample[-1] = 1.
    bank.op.record_sample(torch.zeros(12, 1), sample)
    with accelerator_rules(), HostReads() as census:
        adopt([bank], .1)
    census.assert_boundary()
    assert layer.rf_live[:9].all() and not layer.rf_live[9:].any()
    assert torch.equal(layer.rf_indices[:8], first)
    assert layer.rf_indices[8].tolist() == [1] + [-1]*7


def test_page_holes_before_growth_and_full_backpressure():
    live = torch.arange(20) < 7
    assert promotion_room(live, 10).nonzero().flatten().tolist() == [7]
    live[7] = True
    assert promotion_room(live, 10).nonzero().flatten().tolist() == list(range(8,16))
    assert not promotion_room(live.fill_(True), 10).any()


def test_close_queue_only_sweeps_after_success():
    memory = _mtm()
    ledger = memory.reference_ledger
    ledger.reserve_admission(4, 3)
    assert len(ledger.entry_live) >= 12
    address = ledger.entry_live.data_ptr()
    packet = BreakPacket()
    with pytest.raises(RuntimeError, match='reject'):
        with memory.training_closes(True), packet.training_brick(1, 'cpu', queued=True):
            memory.close(None, stream=0)
            packet.require(torch.tensor(False), 'reject', RuntimeError)
    assert ledger.pending_step == 0
    with memory.training_closes(True), packet.training_brick(1, 'cpu', queued=True):
        memory.close(None, stream=0)
        memory.close(None, stream=0)
        assert ledger.pending_step == 0
    assert ledger.pending_step == 2 and ledger.closes[0] == 2
    assert address == ledger.entry_live.data_ptr()
