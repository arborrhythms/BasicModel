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


def test_reserve_all_clock_axes_before_acquiring_views():
    ledger = _mtm().reference_ledger
    ledger.closes[0] = 9
    ledger.accesses['prior'] = {0: 7}
    ledger.reserve_admission(97, 2)
    assert len(ledger.pending_live) >= 194
    tensors = (ledger.closes._values, ledger.accesses._ticks, ledger.accesses._row_codes)
    with BreakPacket().training_brick(97, 'cpu', queued=True):
        ledger.closes[96] = 1
        ledger.accesses['new'] = {96: 3}
        with pytest.raises(RuntimeError, match='reserve MTM'):
            ledger.closes[100000] = 42
    assert ledger.closes[0] == 9 and ledger.accesses['prior'][0] == 7
    assert ledger.accesses['new'][96] == 3
    assert all(x is y for x,y in zip(tensors, (ledger.closes._values,
        ledger.accesses._ticks, ledger.accesses._row_codes), strict=True))


def test_phrase_catalog_is_frozen_until_the_next_admission():
    from types import SimpleNamespace
    from Spaces import ConceptualSpace
    state = SimpleNamespace(CHUNK_TABLE_CAPACITY=2, _chunk_rows={(5, 7): 9})
    table = ConceptualSpace.chunk_row_table
    admitted = table(state, 'cpu')
    with BreakPacket().training_brick(1, 'cpu', queued=True):
        state._chunk_rows[(7, 9)] = 10
        assert table(state, 'cpu') is admitted
        assert admitted[1].tolist() == [-2]*3
    assert table(state, 'cpu') is admitted
    assert admitted[1].tolist() == [7,9,10]
    state._chunk_rows[(1,2)] = 3
    with pytest.raises(OverflowError):
        table(state, 'cpu')


def test_write_pending_ids_after_wide_admission_reserve():
    from types import SimpleNamespace
    from Memory import ShortTermMemory
    from ReferenceLedger import E_PENDING, E_SYMBOL, E_TRANSIENT

    memory = _mtm()
    ledger = memory.reference_ledger
    ledger.reserve_admission(48, 4)
    needed = max(memory.capacity, len(ledger.entry_live))
    assert needed >= 192

    # Stub only the buffer host attributes needed by reserve_pending_ids.
    stm = SimpleNamespace(
        _live_buffer=torch.empty(0),
        pending_ids=torch.full((64,), -1, dtype=torch.long),
    )
    stm.register_buffer = lambda name, value, persistent=False: setattr(stm, name, value)
    pending = ShortTermMemory.reserve_pending_ids(stm, needed, device='cpu')
    assert pending.shape == (needed,)
    assert ShortTermMemory.reserve_pending_ids(stm, 64, device='cpu') is pending

    ledger.entry_live[70] = True
    ledger.entry_rows[70, E_SYMBOL] = 42
    ledger.entry_rows[70, E_TRANSIENT] = -1
    ledger.entry_rows[70, E_PENDING] = 1

    with accelerator_rules(), HostReads() as census:
        ledger.write_pending_ids(pending)
    census.assert_boundary()
    assert int(pending[70]) == 42
    assert (pending[pending != 42] == -1).all()
