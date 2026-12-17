"""Conceptual Pi algebra and one evaluation per finalized source order."""
import torch

from Layers import OrderFieldPi, membership_log


def test_log_chart_mass_missing_inputs_and_conjunction():
    for width in (1, 8, 1040):
        layer = OrderFieldPi(width, 8, 8)
        torch.testing.assert_close(layer.candidate_weight.clamp_min(0).sum(1), torch.full((8,), .25))
    layer = OrderFieldPi(2, 2, 3)
    with torch.no_grad():
        layer.candidate_weight.copy_(torch.tensor([[.5, .5], [1., 1.], [0., 0.]]))
        layer.coordinates[0] = torch.tensor([0, 1])
        layer.exponents[0] = .5
    x = torch.tensor([[.25, 1.], [0., 1.], [0., 0.]], requires_grad=True)
    sparse, dense = layer(x, torch.zeros(2, 3))
    torch.testing.assert_close(sparse[0], torch.tensor([.5, 0., 0.]))
    torch.testing.assert_close(dense, torch.tensor([[.5, .001, 0.], [.25, 0., 0.], [0., 0., 0.]]))
    (dense.sum() + sparse.sum()).backward()
    assert x.grad.isfinite().all() and x.grad[1, 0] == 0
    assert layer.exponents.grad.isfinite().all() and layer.candidate_weight.grad.isfinite().all()


def test_inverse_uses_the_same_log_coordinates_as_forward():
    from types import SimpleNamespace
    from InverseLearning import InverseConceptualOrderTrainer
    trainer = object.__new__(InverseConceptualOrderTrainer)
    layer = OrderFieldPi(3, 2, 1)
    layer.full_start = 1
    trainer.store = SimpleNamespace(field_pi=[layer], symbol_table=SimpleNamespace(pi=SimpleNamespace(_n=0)))
    trainer._pending = None
    trainer._precision_scale = lambda name, x: x
    x = torch.tensor([[[[.25, 1., 0.], [.5, .5, .5]]]])
    err = torch.tensor([[[[-.02, .01]]]])
    with torch.no_grad():
        layer.candidate_weight.fill_(.1)
        trainer._products(torch.tensor([1]), err, torch.zeros(2), [x], .001)
        expected = .1 + .001 * (err.flatten(1) @ membership_log(x.flatten(0, -2))) / 2
        torch.testing.assert_close(layer.candidate_weight, expected, atol=1e-8, rtol=1e-6)
        # A missing mandatory input suppresses credit for the entire conjunction.
        layer.coordinates[0, :2] = torch.tensor([0, 2])
        layer.exponents[0, :2] = 1.
        layer.candidate_weight[0, 2] = 1.
        before = layer.exponents.clone(), layer.candidate_weight.clone()
        err[..., 1] = 0.
        trainer._products(torch.arange(2), err.expand(2, -1, -1, -1), torch.zeros(2), [x], .001)
        assert torch.equal(layer.exponents, before[0])
        assert torch.equal(layer.candidate_weight, before[1])


def test_ascent_reuses_source_products_with_equal_values_and_gradients(monkeypatch):
    from test_cs_sparse_weights import _cs, _mint_row
    from symbol_fixtures import weigh
    cs = _cs(nS=256, order=4)
    ids = [_mint_row(cs, i, 9000+i) for i in range(5)]
    for src, dst in zip(ids, ids[1:]):
        weigh(cs, cs.add_concept_edge(dst, src), .8)
    store = cs._concept_allocator.layer(0)
    addresses = torch.tensor(ids)[:, None].expand(-1, 2)
    a = torch.rand(1, 2, 3, 2, requires_grad=True)
    calls = []
    original = OrderFieldPi.forward
    def observe(layer, *args, **kwargs):
        calls.append(layer)
        return original(layer, *args, **kwargs)
    monkeypatch.setattr(OrderFieldPi, 'forward', observe)
    def run():
        return cs._compose_at_rows(a, (1,)*5, addresses, packed=True)[0]
    actual = run()
    assert calls == list(store.field_pi[:4])
    calls.clear()
    rung = cs._concept_rung_presence
    def independent(*args, **kw):
        kw.pop('ascent', None)
        return rung(*args, **kw)
    monkeypatch.setattr(cs, '_concept_rung_presence', independent)
    expected = run()
    assert len(calls) == 10
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    dy = torch.randn_like(actual)
    torch.testing.assert_close(torch.autograd.grad(actual, a, dy), torch.autograd.grad(expected, a, dy))
