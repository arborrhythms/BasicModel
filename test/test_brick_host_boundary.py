"""Device census for the tensor part of reference close and STM evaluation."""
from types import SimpleNamespace

import torch

from BreakPacket import BreakPacket
from HostReads import HostReads, accelerator_rules
from Memory import STMChunks as C
from ReferenceLedger import Event
from TreeEvaluation import evaluate
from test_reference_ledger_tables import _mtm, _open


def test_reference_seats_and_clock_migration():
    mtm = _mtm(capacity=4)
    key = _open(mtm, 0)
    mtm.bind(key, ('ltm', 's', 7), kind=5, when=1)
    mtm.entries[key] = mtm.entries[key].with_actual(events=(Event(('ltm', 's', 40), 3, 0, 2),))
    ledger = mtm.reference_ledger
    ledger.closes[0] = 2
    ledger.accesses[key] = {0: 3}
    old = ledger._close_ticks._values, ledger._access_clocks._ticks
    ledger._apply(lambda t: t.clone())
    assert ledger._close_ticks._values is not old[0]
    assert ledger._access_clocks._ticks is not old[1]
    assert ledger.closes[0] == 2 and ledger.accesses[key][0] == 3
    refs = torch.full((1, 5, 2, 2), -1, dtype=torch.long)
    refs[0, :4, 0, 0] = C.OCCURRENCE
    refs[0, :4, 0, 1] = torch.tensor([0, 7, 40, 41])
    ids = torch.full((1, 5), -1, dtype=torch.long)
    ids[0, 4] = mtm.entries[key].transient
    with accelerator_rules(), HostReads() as census:
        seats = ledger.reference_seats(refs, ids, 's')
    census.assert_boundary()
    assert seats.tolist() == [[0, 0, 0, -1, 0]]


def test_tree_forward_backward_packet_census():
    # Binary node 0 consumes unary node 1 twice. The second lane has
    # no executable root. A third has a cycle and must not advance.
    layer = SimpleNamespace(ops=[torch.mul], unary_ops=[torch.square],
                            pair_rewrites=[False], bind_rules=[False])
    language = SimpleNamespace(
        language_layer=SimpleNamespace(operation_layer=layer),
        parts_of_speech=SimpleNamespace(_operation_symbols=torch.tensor([5, 6])),
        _parse_binary_operators=torch.tensor([0]), _parse_unary_operators=torch.tensor([1]),
        _compose_binary_rules=[SimpleNamespace(method_name='product')],
        _compose_unary_rules=[SimpleNamespace(method_name='square')])
    tree = [None] * len(C.FIELDS)
    tree[C.VINE] = torch.tensor([[0], [-1], [0]])
    tree[C.CHILDREN] = torch.full((3, 3, 2), -1, dtype=torch.long)
    tree[C.CHILDREN][0, 0] = 1
    tree[C.CHILDREN][0, 1, 0] = 2
    tree[C.CHILDREN][2, 0, 0] = 0
    tree[C.OPERATOR] = torch.tensor([[5, 6, -1], [-1, -1, -1], [6, -1, -1]])
    values = torch.rand(3, 3, 4, requires_grad=True)
    def run():
        out, mask = evaluate(language, tree, leaves=values)
        return out, mask, torch.autograd.grad(out.sum(), values)[0]
    expected = run()
    packet = BreakPacket()
    with accelerator_rules(), HostReads() as census, packet.brick(3, values.device):
        actual = run()
        packet.require(actual[0].isfinite(), 'bad tree', streams=True)
        census.phase = 'packet'
    census.assert_boundary()
    assert census.count('packet') == packet.reads == 1
    for a, b in zip(actual, expected, strict=True):
        torch.testing.assert_close(a, b, atol=0, rtol=0)

def test_census_reports_in_brick_scalar_and_duplicate_packet():
    import pytest
    value = torch.ones(1)
    with accelerator_rules(), HostReads() as census:
        value.item()
    with pytest.raises(AssertionError, match='test_brick_host_boundary.py'):
        census.assert_boundary()
    with accelerator_rules(), HostReads() as census:
        census.phase = 'packet'
        value.tolist()
        value.tolist()
    with pytest.raises(AssertionError, match="1 packet"):
        census.assert_boundary()


def test_close_never_reopens_a_completed_field():
    from ThoughtClosing import close
    field = SimpleNamespace(thought_completed=True)
    fields = [field]
    assert not close(SimpleNamespace(_sentence_fields={}), fields, sentence=0, ready=[0])
    assert fields[0] is field


def test_shared_descent_matches_independent_address_charts():
    from test_open_attend import _read_kind
    owner, _, field = _read_kind()
    store = owner._concept_allocator.layer(0)
    value = field.expand(-1, 2, -1, -1).clone().requires_grad_()
    ids = torch.arange(len(value), device=value.device)[:, None].expand(-1, 2)

    def project(addresses):
        result, _ = owner._field_pi_columns(store, value, addresses, None, target_order=1)
        grad, = torch.autograd.grad(result.sum(), value)
        return result, grad

    for actual, expected in zip(project(ids), project(ids.contiguous()), strict=True):
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)


def test_timeline_writes_do_not_read_seats():
    mtm = _mtm()
    key = _open(mtm, 0)
    event = Event(('ltm', 's', 40), 3, 0, 2)
    updated = mtm.entries[key].with_actual(events=(event,))
    packet = BreakPacket()
    with accelerator_rules(), HostReads() as census, packet.brick(1, mtm.reference_ledger.entry_rows.device):
        mtm.entries[key] = updated
        census.phase = 'packet'
    census.assert_boundary()
    assert mtm.token_of(event.occurrence) == key
