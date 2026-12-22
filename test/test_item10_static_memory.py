"""CPU parity and saved-tensor checks for OrderFieldPi custom ops and narrow checkpointing."""
import pytest
import torch


def _reference_product(x, weight, *, dense=False):
    """Explicit log reduction, independent of the fused matrix product."""
    power = torch.where(weight > 0, weight, 0.)
    if dense:
        from Layers import EPS_LOG
        live = (x > EPS_LOG) & (x <= 1)
        logs = torch.where(live, x, x.detach().clamp(EPS_LOG, 1.)).log()
        required = power >= 1
    else:
        logs = torch.where(x > 0, x, 1.).log()
        required = power > 0
    valid = power.any(-1) & ~((x <= 0) & required).any(-1)
    return torch.where(valid, (power * logs).sum(-1).exp(), 0.)


@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
def test_order_field_pi_dense_parity_and_memory(dtype):
    field = torch.rand(4, 5, 2, 73, dtype=dtype)
    with torch.no_grad():
        field[0, 0, 0, :3] = 0.0
        field[1, 1, 1, 10] = 1.0
        field[2, 2, 0] = 0.0
    field.requires_grad_(True)

    weight = torch.empty(6, 73, dtype=dtype)
    with torch.no_grad():
        weight.uniform_(-0.2, 2.5)
        weight[0, :5] = torch.tensor([-0.3, 0.0, 0.4, 1.0, 1.8], dtype=dtype)
        weight[1].zero_()
        weight[2, 10:15] = 0.0
    weight.requires_grad_(True)

    ref = _reference_product(field.unsqueeze(-2), weight, dense=True) * field.any(-1, keepdim=True)
    dy = torch.randn_like(ref)
    ref_df, ref_dw = torch.autograd.grad(ref, (field, weight), dy)

    saved = []
    with torch.autograd.graph.saved_tensors_hooks(lambda t: saved.append(t.numel()) or t, lambda t: t):
        actual = torch.ops.basicmodel.order_field_pi_dense(field, weight)
    assert sum(saved) <= 2 * (field.numel() + weight.numel())
    tol = dict(rtol=1e-4, atol=1e-7) if dtype == torch.float32 else dict(rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(actual, ref, **tol)
    act_df, act_dw = torch.autograd.grad(actual, (field, weight), dy)
    torch.testing.assert_close(act_df, ref_df, **tol)
    torch.testing.assert_close(act_dw, ref_dw, **tol)

    compiled = torch.compile(torch.ops.basicmodel.order_field_pi_dense, backend='aot_eager', fullgraph=True)
    comp_out = compiled(field, weight)
    torch.testing.assert_close(comp_out, actual, rtol=0, atol=0)
    comp_df, comp_dw = torch.autograd.grad(comp_out, (field, weight), dy)
    torch.testing.assert_close(comp_df, act_df, rtol=0, atol=0)
    torch.testing.assert_close(comp_dw, act_dw, rtol=0, atol=0)


@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
@pytest.mark.parametrize('empty', [True, False])
def test_order_field_pi_sparse_parity_and_empty_fastpath(dtype, empty):
    from Layers import OrderFieldPi
    room = 16
    layer = OrderFieldPi(24, room, candidates=0)
    if not empty:
        with torch.no_grad():
            layer.coordinates[2, :2] = torch.tensor([0, 5])
            layer.coordinates[9, :3] = torch.tensor([3, 7, 11])
            layer.exponents[2, :2] = torch.tensor([0.5, 1.5])
            layer.exponents[9, :3] = torch.tensor([0.0, 2.0, -0.3])

    field = torch.rand(2, 3, 2, 24, dtype=dtype, requires_grad=True)
    stated = torch.rand(room, 2, 3, 2, dtype=dtype, requires_grad=True)

    indices = layer.coordinates
    vals = field[..., indices.clamp_min(0)]
    w_ref = layer.exponents.to(field) * (indices >= 0)
    permanent = _reference_product(vals, w_ref).movedim(-1, 0)
    active = (indices[:, 0] >= 0).view(-1, 1, 1, 1)
    ref = torch.where(active, permanent * field.any(-1), stated)
    dy = torch.randn_like(ref)
    ref_df, ref_de, ref_ds = torch.autograd.grad(ref, (field, layer.exponents, stated), dy)

    saved = []
    with torch.autograd.graph.saved_tensors_hooks(lambda t: saved.append(t.numel()) or t, lambda t: t):
        actual, dense = layer(field, stated)
    assert dense is None
    assert sum(saved) <= field.numel() + indices.numel() + layer.exponents.numel()
    tol = dict(rtol=1e-5, atol=1e-5) if dtype == torch.float32 else dict(rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(actual, ref, **tol)
    act_df, act_de, act_ds = torch.autograd.grad(actual, (field, layer.exponents, stated), dy)
    torch.testing.assert_close(act_df, ref_df, **tol)
    torch.testing.assert_close(act_de, ref_de, **tol)
    torch.testing.assert_close(act_ds, ref_ds, **tol)

    compiled = torch.compile(lambda f, s: layer(f, s)[0], backend='aot_eager', fullgraph=True)
    comp_out = compiled(field, stated)
    torch.testing.assert_close(comp_out, actual, rtol=0, atol=0)
    comp_df, comp_de, comp_ds = torch.autograd.grad(comp_out, (field, layer.exponents, stated), dy)
    torch.testing.assert_close(comp_df, act_df, rtol=0, atol=0)
    torch.testing.assert_close(comp_de, act_de, rtol=0, atol=0)
    torch.testing.assert_close(comp_ds, act_ds, rtol=0, atol=0)


def test_gradient_projection_disables_outer_autocast_in_backward():
    import torch.nn.functional as F
    from GradientProjection import _gradients

    def run_case(dev_type, backend=None):
        device = torch.device(dev_type)
        x = torch.randn(4, 10, 28, device=device, dtype=torch.float32, requires_grad=True)
        w1 = torch.randn(28, 28, device=device, dtype=torch.float32, requires_grad=True)
        w2 = torch.randn(16, 28, device=device, dtype=torch.float32, requires_grad=True)

        def fn(x_in, w1_in, w2_in):
            h = F.linear(x_in, w1_in)
            with torch.amp.autocast(dev_type, enabled=False):
                return F.linear(h.float(), w2_in.float())

        target = torch.compile(fn, backend=backend) if backend else fn
        with torch.amp.autocast(dev_type, dtype=torch.bfloat16):
            loss = target(x, w1, w2).sum()
            grads = list(_gradients((x, w1, w2), loss, None))
        for r_grad, a_grad in grads:
            assert a_grad is None
            assert r_grad is not None and torch.isfinite(r_grad).all()
            assert r_grad.dtype == torch.float32

    run_case('cpu', backend=None)
    if torch.backends.mps.is_available():
        run_case('mps', backend='inductor')
