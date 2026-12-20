"""One descent for a round's committed requests and sparse motor credit."""
from types import SimpleNamespace

import torch

import Salience
from MotorCortex import MotorNetwork, SparseMotor, empty_canvas, sum_stroke
from Proprioception import SEATS, adopt_checkpoint, seated, sources, width
from test_open_attend import _read_kind


def test_shared_imagination_matches_independent_requests(monkeypatch):
    owner, (x, y, upper), _ = _read_kind()
    fields = []
    for scale in (.125, .25, .375):
        a = torch.zeros(owner.nVectors, 2, 1, 2)
        a[[x, y, upper], :, 0, 0] = scale
        a[y, 1, 0, 1] = scale
        fields.append(a.requires_grad_())
    def render(down):
        look, motor, image = down
        result = (Salience.visualize(owner, look, [0, 1]),
                  Salience.visualize(owner, motor, [0, 1], signed=True, present_only=True),
                  Salience.visualize(owner, image, [0, 1]))
        return result, torch.autograd.grad(sum(t.square().sum() for t in result), fields)
    expected = render([Salience.descend_orders(owner, x, charted=True) for x in fields])
    calls = []
    above = Salience.descend_orders
    def count(owner, values, **kw):
        calls.append((values.size(1), kw['queries']))
        return above(owner, values, **kw)
    monkeypatch.setattr(Salience, 'descend_orders', count)
    actual = render(Salience.imagine(owner, fields, present_only=(False, True, False)))
    assert calls == [(6, 3)]
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


def test_nominal_proprioception_and_writer_upgrade():
    layout = sources(32, 64)
    record = torch.rand(2, width(32))
    own = torch.rand(2, 64)
    values = seated(record, own)
    assert values.shape == (2, SEATS, 2)
    assert torch.equal(values[:, layout['attention'], 0], own)
    assert torch.equal(values[:, :record.size(1), 0], record)
    assert not values[..., 1].any() and values.min() >= 0 and values.max() <= 1
    assert layout['motor_fill'] < layout['attention'].start
    old = torch.rand(16, 8)
    key = 'attention_network.write.'
    state = {key+'weight': old, key+'bias': torch.rand(16)}
    adopt_checkpoint(state, 32, 64)
    assert torch.equal(state[key+'weight'][-16:], old)
    assert not state[key+'weight'][:-16].any()


def test_sparse_motor_learns_tonic_and_conditional_activity():
    net = SparseMotor(16, SEATS, 64)
    fields = torch.zeros(4, 16)
    fields[2:] = 1
    tail = torch.zeros(4, SEATS)
    tail[1::2] = 1
    # Same concepts, different proprioception. Same tonic target
    # regardless of either source on the other output.
    target = torch.tensor([[.25, -.25], [.25, .25]]).repeat(2, 1)
    optimizer = torch.optim.Adam(net.parameters(), lr=1/32)
    for _ in range(128):
        optimizer.zero_grad()
        prediction = net(fields, tail)[:, :2]
        loss = (prediction - target).square().mean()
        loss.backward()
        optimizer.step()
    assert (prediction - target).abs().max() < .0625
    assert net.pi.grad.abs().sum() > 0 and net.sigma.grad.abs().sum() > 0
    m = torch.zeros(4, requires_grad=True)
    stroke = (torch.ones(4, 1, 1, dtype=torch.long), net(fields, tail)[:, None, :1],
              torch.ones(4, 1, 1))
    canvas = empty_canvas(4, 2, 1, 1, device=m.device, dtype=m.dtype)
    result = sum_stroke(canvas, stroke, m)
    assert all(torch.equal(a, b) for a, b in zip(canvas, result))
    gain, *weights = torch.autograd.grad((1 - result[1]).square().sum(), (m, *net.parameters()))
    assert gain.lt(0).all() and all(not w.any() for w in weights)


def test_native_unit_reuses_only_unchanged_routes():
    owner, _, _ = _read_kind()
    motor = SimpleNamespace(sparse=True, select_bias=torch.zeros(1))
    read = lambda: MotorNetwork._native_unit(motor, owner, range(2))
    first = read()
    assert first is read() and not first.requires_grad
    with torch.no_grad():
        owner.order_zero.four_routes.mul_(.5)
    assert not torch.equal(first, read())


def test_assessment_restores_payload_without_replaying_ledger_mutations():
    from Assessment import _State
    from test_reference_ledger_tables import _mtm, _open
    mtm = _mtm()
    _open(mtm, 1)
    ledger = mtm.reference_ledger
    snapshot = _State(mtm)
    before = ledger.entry_rows.clone()
    keys = tuple(ledger.entries)
    _open(mtm, 2)
    snapshot.restore()
    assert torch.equal(before, ledger.entry_rows) and tuple(ledger.entries) == keys
    _open(mtm, 2)
    assert len(ledger.entries) == 2
