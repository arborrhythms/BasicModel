"""The unexplained mass each concept normalization inherits.

A source's unused outgoing weight belongs to its inventory column, whatever
seat presents it. What a Sigma leaves unexplained is measured on the symbols
it reads, never on the kinds it returns, at openings and looks alike.
"""
import contextlib
from types import SimpleNamespace

import pytest
import torch

CAPS = (5, 4, 4)


@pytest.fixture
def ascent(tmp_path, monkeypatch, request):
    """Compose a small field at scattered seats, recording every reference."""
    import SigmaPiOperator
    import util
    from SparseGraph import prepared
    from test_compiled_word_chunk import _tiny_canonical_model
    monkeypatch.setattr(util, 'TheCompileBackend', 'none')
    model = _tiny_canonical_model(tmp_path, monkeypatch, word_buckets='8', input_width=32, concept_rows=1024,
        architecture_overrides={"piProductNormalization": getattr(request, "param", True)})
    owner = model._concept_owner()
    store = owner._concept_allocator.layer(0)
    for pi in store.field_pi:
        pi.prepare_routes()
    biases, pi_reads = [], []
    softmax, rung = SigmaPiOperator.concept_softmax, owner._concept_rung_presence

    def normalize(values, **kw):
        biases.append(kw.get('incoming_bias'))
        return softmax(values, **kw)

    def read(field, start, end, **kw):
        pi_reads.append((field[:start].detach().clone(), kw.get('incoming_bias')))
        return rung(field, start, end, **kw)

    monkeypatch.setattr(SigmaPiOperator, 'concept_softmax', normalize)
    monkeypatch.setattr(owner, '_concept_rung_presence', read)

    @contextlib.contextmanager
    def unassigned(mass):
        """Replace each source column's unused weight, before windows bind."""
        simplex = SigmaPiOperator.column_simplex
        with monkeypatch.context() as patch:
            patch.setattr(SigmaPiOperator, 'unused_outgoing_mass', lambda w: mass(w.size(-1)).to(w.device))
            patch.setattr(SigmaPiOperator, 'column_simplex',
                          lambda w, *a: (simplex(w, *a)[0], mass(w.size(1)).to(w.device)))
            with prepared(model):
                yield

    def compose(zero, *, held=None, reading=None, padding=0):
        biases.clear()
        pi_reads.clear()
        seats = [torch.tensor([11, 3, 7, 2, 5])]
        for k in (1, 2):
            # The live candidates follow the empty reserved rows.
            op = store.orders[k-1]._graph_matrix.op
            rows = op.rows[op.narrow:]
            seats.append(owner.order_slice(k)[0] + rows[torch.tensor([7, 2, 5, 0])].cpu())
        inventory = torch.cat((*seats, torch.full((padding,), -1))).to(zero.device)
        caps = (*CAPS[:-1], CAPS[-1] + padding)
        scales = []
        owner._compose_at_rows(zero, caps, inventory, packed=True, held=held, scales=scales, reading=reading)
        return SimpleNamespace(inventory=inventory, scales=scales, pi=list(pi_reads), softmax=list(biases))

    zero = torch.rand(CAPS[0], 2, 3, 2, generator=torch.Generator().manual_seed(3)).to(store.orders[0].value.device)
    try:
        with torch.no_grad():
            yield SimpleNamespace(owner=owner, store=store, compose=compose, unassigned=unassigned, zero=zero)
    finally:
        model.End()


def scattered(size):
    return torch.rand(size, generator=torch.Generator().manual_seed(size))


def gain_of(state):
    return getattr(state, 'gain', state)


@pytest.mark.parametrize("ascent", [False], indirect=True)
def test_unused_mass_follows_the_column_each_seat_presents(ascent):
    # Percept rows are scattered too. One is padding, which has no weight assigned.
    rows = torch.tensor([20, 4, -1, 9], device=ascent.zero.device)
    values = torch.rand(4, 2, 3, 2, device=rows.device) * .05
    reading = SimpleNamespace(values=values, gain=1 - values.sum((0, -1), keepdim=True), when=None,
                              row_tensor=rows, keys=tuple(('bp', int(r)) for r in rows))
    with ascent.unassigned(scattered):
        held = []
        result = ascent.compose(ascent.zero, held=held, reading=reading)
        # Order zero reads percept columns.
        unused = ascent.owner.order_zero._graph_matrix.op.unknown
        mass = torch.where(rows >= 0, unused[rows.clamp_min(0)], 1.)
        expected = torch.einsum('sbep,s->be', values, mass) + reading.gain[0, ..., 0]
        torch.testing.assert_close(result.softmax[0][0, ..., 0], expected)
        for k in (1, 2):
            # The Pi of each higher order reads the concepts one order below.
            field, bias = result.pi[k-1]
            source = slice(sum(CAPS[:k-1]), sum(CAPS[:k]))
            column = result.inventory[source] - ascent.owner.order_slice(k-1)[0]
            unused = ascent.store.field_pi[k-1]._graph_matrix.op.unassigned
            activation = field[source]
            assert (activation.sum((-1, -2, -3)) > 0).all()
            expected = torch.einsum('sbep,s->be', activation, unused[column]) + gain_of(result.scales[k-1])[0, ..., 0]
            torch.testing.assert_close(bias[0, ..., 0], expected)
            # Its Sigma reads the symbols, held once per inventory column.
            sigma, order = ascent.store.orders[k-1], held[k-1]
            symbols = slice(0, sigma._bias_column)
            expected = torch.einsum('sbep,s->be', order.lanes[symbols], sigma._graph_matrix.op.unknown[symbols])
            expected = expected + gain_of(order.gain)[0, :, -1:, 0]
            torch.testing.assert_close(result.softmax[k][0, ..., 0], expected)


def test_opening_measures_the_symbols_its_sigma_reads(ascent):
    with ascent.unassigned(scattered):
        together = ascent.compose(ascent.zero)
        for place in range(ascent.zero.size(2)):
            # A look at one reading holds exactly the symbols its Sigma reads.
            alone = ascent.compose(ascent.zero[:, :, place:place+1], held=[])
            for k in (1, 2):
                torch.testing.assert_close(together.softmax[k][:, :, place:place+1], alone.softmax[k])


@pytest.mark.parametrize('route', ['window', 'gradient', 'inventory'])
def test_opening_with_nothing_learned_keeps_the_unit_reference(ascent, route):
    """With no weight assigned the inherited reference is one on every route."""
    # A field wider than the inventory leaves the occupied window.
    padding = ascent.store.field_pi[0].nOutput if route == 'inventory' else 0
    with ascent.unassigned(torch.ones), torch.set_grad_enabled(route == 'gradient'):
        result = ascent.compose(ascent.zero, padding=padding)
    for bias in result.softmax[1:]:
        torch.testing.assert_close(bias, torch.ones_like(bias))


@pytest.mark.parametrize('inherited', [False, True])
def test_compiled_window_returns_the_same_reference(inherited):
    from SparseGraph import window_tensors
    from SigmaPiOperator import divider, unexplained_bias
    page, product = torch.rand(4, 2, 3, 2), torch.rand(1, 2, 3, 2)
    unused = torch.rand(4)
    options = dict(normalized=True, normalization_bias=True, unused=unused)
    if inherited:
        options['incoming_bias'] = torch.rand(1, 2, 3, 1)
    args = (product, torch.tensor([1]), None, torch.rand(2, 4), torch.rand(2, 1), torch.ones(1, 2, 1, 2),
            torch.tensor([[0, 1], [1, 0]]), torch.ones(2, 2, dtype=torch.bool))
    compiled = torch.compile(window_tensors, backend='eager', fullgraph=True)
    with torch.no_grad():
        actual, expected = (fn(page.clone(), *args, **options)[3] for fn in (compiled, window_tensors))
        # The last column is the product, which also replaces principal 1.
        symbols = torch.cat((page[:1], torch.zeros_like(page[:1]), page[2:3], product))
        normalized, state = divider(symbols, bias=True, incoming_bias=options.get('incoming_bias'))
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    torch.testing.assert_close(actual, unexplained_bias(normalized, unused, prev_gain=state))


def test_product_reference_takes_each_streams_own_mass():
    from SigmaPiOperator import unexplained_log_bias
    activation = torch.rand(4, 2, 3, 2)
    mass = torch.rand(4, 2)
    together = unexplained_log_bias(activation * .2 + .8, mass)
    for stream in range(2):
        alone = unexplained_log_bias(activation[:, stream:stream+1] * .2 + .8, mass[:, stream])
        torch.testing.assert_close(together[:, stream:stream+1], alone)


def test_opening_sigma_reads_product_normalized_symbols():
    from SparseGraph import _window_core
    page, unused = torch.rand(5, 2, 3, 2) * .2, torch.rand(5)
    result = _window_core(page.clone(), page[:0], torch.zeros(0, dtype=torch.long), None, torch.eye(5),
                          torch.zeros(5, 1), torch.ones(1, 2, 1, 2), torch.zeros(1, 2, dtype=torch.long),
                          torch.ones(1, 2, dtype=torch.bool), normalized=True, normalization_bias=True,
                          product_norm=True, unused=unused)
    from SigmaPiOperator import multiplier
    symbols, state = multiplier(page, dims=(0, -1))
    # Product mass lives in log space, including the vertical reserve.
    mass = -torch.where(state.active, symbols.log(), 0.)
    expected = 1. - state.gain.log() + (mass * unused[:, None, None, None]).sum((0, -1), keepdim=True)
    torch.testing.assert_close(result[3], expected.clamp_min(1e-6))


def test_product_flag_binds_bias_and_window_together(ascent):
    from SigmaPiOperator import ProductState, unexplained_log_bias
    assert ascent.owner.pi_product_normalization
    assert all(pi.pi_product_normalization for pi in ascent.store.field_pi)
    with ascent.unassigned(lambda n: torch.zeros(n)):
        held = []
        result = ascent.compose(ascent.zero, held=held)
        assert len(held) == len(result.pi) == 2
        for k, (field, bias) in enumerate(result.pi):
            assert isinstance(held[k].gain, ProductState)
            source = field[sum(CAPS[:k]):sum(CAPS[:k+1])]
            expected = unexplained_log_bias(source, source.new_zeros(len(source)), result.scales[k])
            torch.testing.assert_close(bias, expected)
            assert (bias > 1.).all()


def test_bound_look_retains_previous_sigma_gain(ascent, monkeypatch):
    """Exercise the public look without supplying an external gains list."""
    owner = ascent.owner
    with ascent.unassigned(lambda n: torch.zeros(n)):
        reference = ascent.compose(ascent.zero, held=[])
        monkeypatch.setattr(owner, '_active_order_zero_rows', lambda *a: (None, None))
        monkeypatch.setattr(owner, '_bind_attended_concepts', lambda *a, **kw: (CAPS, reference.inventory, None))
        monkeypatch.setattr(owner, '_read_percept_rows', lambda *a, **kw: ascent.zero)
        seen = []
        original = owner._concept_rung_presence

        def capture(*args, **kwargs):
            seen.append(kwargs['incoming_bias'])
            return original(*args, **kwargs)

        monkeypatch.setattr(owner, '_concept_rung_presence', capture)
        owner.bound_content(SimpleNamespace(when=None), held=[])
        assert len(seen) == 2
        for k, bias in enumerate(seen):
            torch.testing.assert_close(bias, gain_of(reference.scales[k]).exp())
