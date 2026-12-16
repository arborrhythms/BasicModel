"""Route snapshots, product rails and bounded tiles on the packed field path."""
import pytest
import torch

from Layers import OrderFieldPi, _pi_tile
from Symbols import FieldPi, _pool_tile
from test_item10_static_memory import _reference_product


@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
def test_sparse_routes_stay_static_and_survive_next_sentence(dtype, monkeypatch):
    layer = OrderFieldPi(8, 5, 0)
    with torch.no_grad():
        layer.coordinates.copy_(torch.tensor([
            [1, 1, 3, -1], [-1, 2, -1, -1], [3, 4, 2, 1],
            [0, 4, -1, -1], [2, 3, -1, -1]]))
        layer.exponents.copy_(torch.tensor([
            [.5, 1., 2., 0.], [.25, 1., 0., 0.], [-1., 0., .5, 1.5],
            [0., -1., 0., 0.], [1., 1., 0., 0.]]))
    field = torch.rand(2, 3, 2, 8, dtype=dtype)
    field[0, 0] = 0
    field[1, 1, :, 2:4] = 0
    field.requires_grad_()
    stated = torch.rand(5, 2, 3, 2, dtype=dtype, requires_grad=True)
    idx = layer.coordinates.clone()
    exp = layer.exponents.detach().clone().requires_grad_()
    mask = idx.ge(0)
    # Exponent gradients accumulate in parameter precision, including
    # when each individual factor is evaluated in bf16.
    expanded = exp.expand(*field.shape[:-1], *exp.shape)
    raw = _reference_product(field[..., idx.clamp_min(0)], expanded.to(field) * mask)
    expected = torch.where(mask[:, 0, None, None, None],
                           raw.movedim(-1, 0) * field.any(-1), stated)
    dy = torch.randn_like(expected)
    grads = torch.autograd.grad(expected, (field, exp, stated), dy)

    def forbidden(*args, **kwargs):
        raise AssertionError('sparse field read compacted rows on the host')

    with monkeypatch.context() as guard:
        guard.setattr(torch.Tensor, 'nonzero', forbidden)
        guard.setattr(torch, 'nonzero', forbidden)
        actual, _ = layer(field, stated)
        with torch.no_grad():
            layer.coordinates.fill_(-1)
            layer.exponents.zero_()
        got = torch.autograd.grad(actual, (field, layer.exponents, stated), dy)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(got, grads)


def exclusive(factors):
    one = torch.ones_like(factors[..., :1])
    prefix = torch.cat((one, factors[..., :-1]), -1).cumprod(-1)
    suffix = torch.cat((one, factors[..., 1:].flip(-1)), -1).cumprod(-1)
    return prefix * suffix.flip(-1)


def dense_reference(field, weight, dy):
    # Use the original 32-coordinate reduction order. An untiled prod
    # divides by the factor in backward when there are no zeros, which
    # changes cancellation in the signed exponent-gradient reduction.
    x = field.unsqueeze(-2)
    p = weight.clamp_min(0)
    safe = x.clamp_min(torch.finfo(x.dtype).tiny)
    base = safe.pow(p)
    factor = torch.where(p < 1, 1 - p * (1 - x), torch.where(x > 0, base, 0.))
    groups = factor.split(32, -1)
    reduced = torch.stack([g.prod(-1) for g in groups], -1)
    others = exclusive(reduced)
    df = torch.cat([(dy * others[..., i]).unsqueeze(-1) * exclusive(g)
                    for i, g in enumerate(groups)], -1)
    dx = torch.where(p < 1, p, torch.where(x > 0, p * safe.pow((p - 1).clamp_min(0)), 0.))
    dp = torch.where(p < 1, x - 1, torch.where(x > 0, base * safe.log(), 0.))
    return (df * dx).sum(-2), (df * dp).sum((0, 1, 2)) * (weight > 0)


@pytest.mark.parametrize('width', [256, 513, 1040])
def test_dense_tile_boundaries_and_zero_factors(width):
    field = torch.rand(2, 3, 2, width, requires_grad=True)
    weight = torch.empty(5, width).uniform_(0., .003).requires_grad_()
    with torch.no_grad():
        field[0, 1, 0, ::256] = 0.
        weight[1, 0] = 1.
        weight[2, ::256] = 2.
        weight[3, -1] = -.25
        weight[4, -1] = 0.
    expected = _reference_product(field.unsqueeze(-2), weight)
    dy = torch.randn_like(expected)
    ref = tuple(
        t.to(device=field.device, dtype=field.dtype)
        for t in dense_reference(
            field.detach().cpu().double(),
            weight.detach().cpu().double(),
            dy.detach().cpu().double(),
        )
    )
    actual = torch.ops.basicmodel.order_field_pi_dense(field, weight)
    got = torch.autograd.grad(actual, (field, weight), dy)
    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-7)
    torch.testing.assert_close(got, ref, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize('shared', [False, True])
@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
def test_pool_keeps_split_gradient_order_across_saturated_and_clear_groups(shared, dtype):
    width = 547
    codes = torch.rand((9, width) if shared else (9, 2, width), dtype=dtype)
    lanes = torch.rand(9, 2, 3, 2, dtype=dtype)
    codes[:2, ..., 0] = codes[0, ..., 256] = codes[0, ..., -1] = 1.
    lanes[:2, 0, 0, 0] = 1.
    codes.requires_grad_()
    lanes.requires_grad_()
    a = lanes.clamp(0, 1).unsqueeze(-1)
    c = codes.clamp(0, 1).reshape(9, 1 if shared else 2, 1, 1, width)
    ref = torch.cat([1 - (1 - a * tile).prod(0) for tile in c.split(32, -1)], -1)
    dy = torch.randn_like(ref)
    want = torch.autograd.grad(ref, (codes, lanes), dy)
    out = FieldPi.field(codes, lanes)
    got = torch.autograd.grad(out, (codes, lanes), dy)
    torch.testing.assert_close(out, ref, rtol=0, atol=0)
    if codes.device.type == 'cpu':
        torch.testing.assert_close(got, want, rtol=0, atol=0)
    else:
        tol = 4 * torch.finfo(dtype).eps
        torch.testing.assert_close(got, want, rtol=tol, atol=tol)


def test_tile_budget_scales_down_for_large_seat_and_place_counts():
    for batch in (4, 8):
        for seats, places in ((40, 11), (512, 128)):
            a = torch.empty(seats, batch, places, 2, 1, device='meta')
            x = torch.empty(batch, places, 2, 1040, device='meta')
            w = torch.empty(seats, 1040, device='meta')
            tile = _pool_tile(a)
            assert tile == min(128, _pi_tile(x, w))
            assert 32 <= tile <= 256 and tile % 32 == 0
            assert tile * a.numel() <= max(1 << 20, 32 * a.numel())
            assert tile == (128 if seats == 40 else 32)
            assert _pi_tile(x, w) == (256 if seats == 40 and batch == 4 else tile)


@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
def test_inductor_backward_owns_its_route_snapshot(dtype):
    # AOT can fold ordinary clone operations in setup_context and save
    # the original buffers. Exercise the actual compiler across mutation.
    layer = OrderFieldPi(16, 8, 0)
    with torch.no_grad():
        layer.coordinates[3, :3] = torch.tensor([0, 5, 9])
        layer.exponents[3, :3] = torch.tensor([.5, 1., 2.])
    field = torch.rand(2, 3, 2, 16, dtype=dtype, requires_grad=True)
    stated = torch.rand(8, 2, 3, 2, dtype=dtype, requires_grad=True)
    dy = torch.randn_like(stated)
    variables = (field, layer.exponents, stated)
    ref, _ = layer(field, stated)
    expected = torch.autograd.grad(ref, variables, dy)
    compiled = torch.compile(layer, backend='inductor', fullgraph=True)
    actual, _ = compiled(field, stated)
    with torch.no_grad():
        layer.coordinates.fill_(-1)
        layer.exponents.zero_()
    got = torch.autograd.grad(actual, variables, dy)
    torch.testing.assert_close(actual, ref, rtol=0, atol=0)
    torch.testing.assert_close(got, expected, rtol=0, atol=0)


@pytest.mark.parametrize('active_rows', [False, True])
def test_custom_ops_inductor_noncontiguous_strides(active_rows):
    field = torch.rand(96, 2, 3, 2).movedim(0, -1).detach().requires_grad_(True)
    stated = torch.rand(2, 3, 2, 5).movedim(-1, 0).detach().requires_grad_(True)
    codes = torch.rand(96, 5).transpose(0, 1).detach().requires_grad_(True)
    lanes = torch.rand(2, 3, 2, 5).movedim(-1, 0).detach().requires_grad_(True)
    assert not field.is_contiguous()
    assert not stated.is_contiguous()
    assert not codes.is_contiguous()
    assert not lanes.is_contiguous()

    layer = OrderFieldPi(96, 5, 3)
    if active_rows:
        with torch.no_grad():
            layer.coordinates[1, :2] = torch.tensor([0, 5])
            layer.exponents[1, :2] = torch.tensor([0.5, 1.5])

    def fn(f, s, c, l):
        pooled = FieldPi.field(c, l)
        symbols, dense = layer(f, s)
        return pooled.sum() + symbols.sum() + dense.sum()

    variables = (field, stated, layer.exponents, codes, lanes)
    ref_out = fn(field, stated, codes, lanes)
    ref_grads = torch.autograd.grad(ref_out, variables)

    compiled = torch.compile(fn, backend='inductor', fullgraph=True)
    try:
        out = compiled(field, stated, codes, lanes)
        got_grads = torch.autograd.grad(out, variables)
    finally:
        torch._dynamo.reset()

    torch.testing.assert_close(out, ref_out, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(got_grads, ref_grads, rtol=1e-4, atol=1e-5)


def test_empty_cpu_routes_are_invalidated_by_assignment_and_replacement():
    layer = OrderFieldPi(3, 2, 0)
    field = torch.full((1, 1, 2, 3), .5, requires_grad=True)
    stated = torch.zeros(2, 1, 1, 2, requires_grad=True)
    for _ in range(2):
        out, _ = layer(field, stated)
        assert torch.equal(out, stated)
        dx, dw, ds = torch.autograd.grad(out.sum(), (field, layer.exponents, stated))
        assert not dx.any() and not dw.any() and ds.eq(1).all()
    layer.coordinates[0, 0] = 0
    with torch.no_grad():
        layer.exponents[0, 0] = 1
    assert layer(field, stated)[0][0].eq(.5).all()
    layer.coordinates = torch.full_like(layer.coordinates, -1)
    assert torch.equal(layer(field, stated)[0], stated)


@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
def test_fusable_single_tile_avoids_custom_op(monkeypatch, dtype):
    import Symbols
    def forbidden(*args):
        raise AssertionError("small field escaped to opaque op")
    monkeypatch.setattr(Symbols, '_pool_field', forbidden)
    x = torch.rand(10, 24, dtype=dtype)
    y = torch.rand(10, 2, 3, 2, dtype=dtype)
    x[:2, 0] = y[:2, 0, 0, 0] = 1
    x.requires_grad_()
    y.requires_grad_()
    ref = 1 - (1 - y.clamp(0, 1)[..., None] * x.clamp(0, 1)[:, None, None, None]).prod(0)
    dy = torch.randn_like(ref)
    want = torch.autograd.grad(ref, (x, y), dy)
    for fn in (FieldPi.field, torch.compile(FieldPi.field, backend='aot_eager', fullgraph=True)):
        result = fn(x, y)
        assert torch.equal(result, ref)
        torch.testing.assert_close(torch.autograd.grad(result, (x, y), dy), want, rtol=0, atol=0)


@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
def test_exclusive_scan_reduction_on_cpu(dtype):
    from Symbols import _tiled_pool_vjp
    a = torch.rand(9, 2, 3, 2, 1, dtype=dtype)
    c = torch.rand(9, 1, 1, 1, 547, dtype=dtype)
    a[:2, 0, 0, 0] = c[:2, ..., 0] = c[0, ..., 256] = 1
    a.requires_grad_()
    c.requires_grad_()
    out = torch.cat([1 - (1 - a * tile).prod(0) for tile in c.split(32, -1)], -1)
    dy = torch.randn_like(out)
    want = torch.autograd.grad(out, (a, c), dy)
    with torch.no_grad():
        got = _tiled_pool_vjp(a, c, dy, cpu_shortcut=False)
    tol = 4 * torch.finfo(dtype).eps
    torch.testing.assert_close(got, want, rtol=tol, atol=tol)


def test_cpu_dense_fractional_cache_tracks_parameter_changes():
    layer = OrderFieldPi(4, 3, 2)
    field = torch.rand(2, 3, 2, 4, requires_grad=True)
    stated = torch.zeros(3, 2, 3, 2)
    for power in (.25, 2., .5):
        with torch.no_grad():
            layer.candidate_weight.fill_(power)
        actual = layer(field, stated)[1]
        expected = torch.ops.basicmodel.order_field_pi_dense(field, layer.candidate_weight).movedim(-1, 0)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        params = field, layer.candidate_weight
        torch.testing.assert_close(torch.autograd.grad(actual.sum(), params),
                                   torch.autograd.grad(expected.sum(), params), rtol=0, atol=0)


@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
def test_paired_order_pool_keeps_each_orders_saturation_and_gradient(dtype):
    codes = torch.rand(9, 2, 355, dtype=dtype)
    fields = [torch.rand(9, 2, 3, 2, dtype=dtype) for _ in range(2)]
    codes[:2, 0, 0] = fields[0][:2, 0, 0, 0] = 1
    codes[0, 1, 136] = fields[1][0, 1, 1, 0] = 1
    for value in fields:
        value.requires_grad_()
    expected = tuple(FieldPi.field(codes, f) for f in fields)
    dy = tuple(torch.randn_like(v) for v in expected)
    grads = torch.autograd.grad(expected, fields, dy)
    for fn in (FieldPi.order_fields, torch.compile(FieldPi.order_fields, backend='inductor', fullgraph=True)):
        actual = fn(codes, fields)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        torch.testing.assert_close(torch.autograd.grad(actual, fields, dy), grads, rtol=0, atol=0)


@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
@pytest.mark.parametrize('orders', [0, 2])
def test_pool_vjp_sub_tiling_matches_reference(monkeypatch, dtype, orders):
    import Symbols
    from Symbols import _tiled_pool_vjp
    dev = 'mps' if (torch.backends.mps.is_available() and torch.get_default_device().type == 'mps') else 'cpu'
    if orders > 1:
        a = torch.rand(9, 2, 3, 2, orders, 1, dtype=dtype, device=dev)
        c = torch.rand(9, 1, 1, 1, 1, 70, dtype=dtype, device=dev)
        a[:2, 0, 0, 0, 0] = c[:2, ..., 0] = 1
        a[:2, 1, 1, 1, 1] = c[:2, ..., 33] = 1
    else:
        a = torch.rand(9, 2, 3, 2, 1, dtype=dtype, device=dev)
        c = torch.rand(9, 1, 1, 1, 70, dtype=dtype, device=dev)
        a[:2, 0, 0, 0] = c[:2, ..., 0] = c[0, ..., 40] = 1
    dy = torch.randn(a.shape[1:-1] + (70,), dtype=dtype, device=dev)
    with torch.no_grad():
        ref = _tiled_pool_vjp(a, c, dy, cpu_shortcut=False, orders=orders)
        monkeypatch.setattr(Symbols, '_POOL_VOLUME_LIMIT', a.numel() * 4)
        got = _tiled_pool_vjp(a, c, dy, cpu_shortcut=False, orders=orders)
    tol = 8 * torch.finfo(dtype).eps
    torch.testing.assert_close(got[0], ref[0], rtol=tol, atol=tol)
    if orders == 0:
        torch.testing.assert_close(got[1], ref[1], rtol=tol, atol=tol)
    else:
        assert got[1] is None and ref[1] is None
