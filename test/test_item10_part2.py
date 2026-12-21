"""CPU checks for the mixed precision ladder and bounded field reduction."""
from types import SimpleNamespace
import pytest
import torch


def test_bfloat_priority(monkeypatch):
    import Spaces
    layer = SimpleNamespace(priority_spread=lambda rows, p, n: p.float())
    monkeypatch.setattr(Spaces, '_concept_alloc_of', lambda _: SimpleNamespace(layer=lambda _: layer))
    owner = SimpleNamespace(nVectors=2, _relevance_priority=torch.ones(2),
                            _concept_rung_presence=lambda field, *a, **kw: field[:1].float())
    a = torch.ones(1, 8, 3, 2, dtype=torch.bfloat16)
    with torch.autocast('cpu', dtype=torch.bfloat16):
        field, _, _ = Spaces.ConceptualSpace._compose_at_rows(
            owner, a, (1, 1), torch.arange(2), packed=True)
    assert field.dtype == a.dtype and torch.equal(field[1:], a)


@pytest.mark.parametrize('batch', [4, 8])
def test_bounded_field(batch):
    from Symbols import FieldPi
    x = torch.rand(32, 401, requires_grad=True)
    y = torch.rand(32, batch, 3, 2, requires_grad=True)
    with torch.no_grad():
        x[:2, 0] = y[:2, 0, 0, 0] = 1
        x[0, 1] = y[0, 1, 0, 1] = 1
    a = y.clamp(0, 1)[..., None]
    c = x.clamp(0, 1)[:, None, None, None]
    ref = torch.cat([1 - (1 - a * tile).prod(0) for tile in c.split(32, -1)], -1)
    dy = torch.randn_like(ref)
    expected = torch.autograd.grad(ref, (x, y), dy)
    saved = []
    with torch.autograd.graph.saved_tensors_hooks(lambda t: saved.append(t.numel()) or t, lambda t: t):
        out = FieldPi.field(x, y)
    assert sum(saved) <= 2 * (x.numel() + y.numel())
    assert torch.equal(out, ref)
    for actual, want in zip(torch.autograd.grad(out, (x, y), dy), expected):
        assert torch.equal(actual, want), (actual-want).abs().max()
    compiled = torch.compile(FieldPi.field, backend='aot_eager', fullgraph=True)(x, y)
    assert torch.equal(compiled, ref)
    for actual, want in zip(torch.autograd.grad(compiled, (x, y), dy), expected):
        assert torch.equal(actual, want)


def test_batched_high_order_roots():
    from TemporaryPools import BindSymbolLinks
    links = BindSymbolLinks(8, bind_slots=3, width=4)
    links.forest_order = 5
    ids = torch.arange(8)
    gate = ids % 2 == 0
    bind = torch.compile(links.bind_batch, fullgraph=True, backend='eager')
    slot = bind(gate, ids, ids+10, torch.ones(8, 4), torch.ones(8, 12), ids)
    assert torch.equal(slot, gate.long()-1)
    assert (links.sigma_order[gate, 0] == 4).all()
    carry = links.initial_loop_carry(8, width=4, device='cpu', dtype=torch.float32)
    links.sync_from_carry(links.allocate_in_carry(
        carry, ~gate, intension=torch.ones(8, 4), order=ids, evidence=torch.ones(8, 2)))
    assert (links.sigma_order[~gate, 0] == 5).all()
    assert not links.sigma_weight[:, 1:].any()
    links.update_refs(links.sigma_ledger.long())
    links.release_identity(0)
    assert links.sigma_refcount[0, 0] == 1
    assert not links.sweep_deleted()
    links.update_refs(-links.sigma_refcount.clone())
    assert links.sweep_deleted() == 8
    assert not links.sigma_weight.any() and not links.tail_activations().any()


def test_cross_weight_support_preserves_both_poles():
    from SigmaPi4 import SparseSigma4
    sigma = SparseSigma4(4, 2, 2, n_candidates=1)
    sigma.full_start = 0
    with torch.no_grad():
        sigma.candidate_weight.fill_(.1)
        sigma.candidate_against.fill_(.1)
    assert all(torch.equal(t, torch.full_like(t, .1)) for t in sigma._full_weights_lanes(range(4)))
    with torch.no_grad():
        sigma.candidate_weight[0, 0] = 4
    plus, minus = sigma._full_weights_lanes(range(4))
    assert plus[0, 0] == 4 and minus[0, 0] == .1
    assert not plus[:, 1:].any() and not minus[:, 1:].any()
    assert sigma.candidate_weight[0, 1] == .1


@pytest.mark.parametrize('relation', [False, True])
def test_sleep_trains_seated_layers(relation):
    from test_item11_joint_candidates import student
    from Sleep import sleep
    model = student()
    # This case asserts the optional L1 budget after replay.
    model.normalize_candidates = True
    try:
        owner = model._concept_owner()
        assert owner.mtm.bind_links.forest_order == owner._order_limit
        store = owner._concept_allocator.layer(0)
        ltm = model.symbolSpace.ltm_store
        from test_reference_close import known_concept
        points = torch.rand(2, ltm.slots.shape[-1])
        # The order's Pi reads concept activations, so a recalled idea
        # teaches through a concept it resembles.
        a = known_concept(owner, points[0], order=0)
        if relation:
            b = known_concept(owner, points[1], order=1)
            ltm.append_relation(a, b, truth_plus=.75, truth_minus=.25)
        else:
            ltm.append_idea(points[0], trust=0.)
        params = [store.field_pi[0].candidate_weight, *(s.candidate_weight for s in store.orders)]
        before = [p.detach().clone() for p in params]
        report = sleep(model)
        assert report['presented']['s1' if relation else 's0'] > 0
        assert all(not torch.equal(a, b) for a, b in zip(before, params))
        assert all((s.candidate_against >= 0).all() for s in store.orders)
        assert all((pi.candidate_weight >= 0).all()
                   and (pi.candidate_weight.sum(-1) <= 1 + 1e-4).all()
                   for pi in store.field_pi if pi.n_candidates)
        for sigma in store.orders:
            if sigma.n_candidates:
                # The budget covers the columns a row can read, not the
                # storage reserved for the other orders.
                lo, hi = sigma.source_range
                mass = sigma.candidate_weight + sigma.candidate_against
                assert (mass[:, lo:hi].sum(-1) + mass[:, sigma._bias_column:].sum(-1) <= 1 + 1e-4).all()
    finally:
        model.End()


@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
def test_cross_weight_gate_finite_fp32_and_bf16(dtype):
    from Layers import Layer
    x = torch.tensor([
        [4.0, 4.0, 4.0, 4.0],
        [1e-7, 1e-7, 1e-7, 1e-7],
        [4.1, 0.2, 0.2, 0.2],
        [0.0, 0.0, 0.0, 0.0],
    ], dtype=dtype, requires_grad=True)
    gate = Layer.cross_weight_gate(x)
    assert torch.isfinite(gate).all()
    assert (gate >= 0).all() and (gate <= 1).all()
    assert torch.allclose(gate[0], torch.ones(4, dtype=dtype))
    assert gate[2, 0] == 1 and not gate[2, 1:].any()
    assert not gate[3].any()
    if dtype == torch.float32:
        tiny = torch.tensor([[1e-38, 1e-38, 1e-38, 1e-38]], dtype=dtype, requires_grad=True)
        g_tiny = Layer.cross_weight_gate(tiny)
        (d_tiny,) = torch.autograd.grad(g_tiny.sum(), tiny)
        assert torch.isfinite(g_tiny).all() and torch.isfinite(d_tiny).all()
    (grad,) = torch.autograd.grad(gate.sum(), x)
    assert torch.isfinite(grad).all()


def test_admit_pending_does_not_drain_relations(monkeypatch):
    from test_item11_joint_candidates import student
    model = student()
    try:
        owner = model._concept_owner()
        owner.queue_relation(0, 1, row_handle=0, kind='has-a', trust=0.5)
        model._open_sentence_slot = 0
        with monkeypatch.context() as guard:
            guard.setattr(owner, 'consolidate_pending',
                          lambda *a, **kw: pytest.fail('sentence-close relation consolidation'))
            owner.admit_pending()
            assert len(owner.pending_relations()) == 1
        owner.clear_pending_relations()
    finally:
        model._open_sentence_slot = None
        model.End()


def test_bind_and_allocate_concept_default_forest_orders():
    from TemporaryPools import BindSymbolLinks
    links = BindSymbolLinks(2, bind_slots=3, width=4)
    links.forest_order = 5
    assert not links.sigma_weight.any()
    _, s_bind = links.bind(0, {'occ_id': 1, 'order': 1}, {'occ_id': 2, 'order': 1})
    _, s_idea = links.allocate_concept(1, intension=torch.ones(4))
    assert links.sigma_order[0, s_bind] == 4
    assert links.sigma_order[1, s_idea] == 5
    assert not links.sigma_weight[0, 1:].any() and not links.sigma_weight[1, 1:].any()


def test_ledger_reuse_does_not_rebind_pinned_root():
    from Memory import MediumTermMemory
    mtm = MediumTermMemory(capacity=4, n_vectors=12, concept_dim=4)
    links = mtm.bind_links
    links.forest_order = 3
    a, b, c = [('ltm', 'test', i) for i in range(3)]
    mtm.open(a, kind=None, when=0, value=torch.ones(4))
    mtm.bind(a, b, kind=None, when=1, value=torch.ones(4))
    assert links.sigma_order[0, 0] == 2 and links.sigma_refcount[0, 0] == 1
    links.update_refs(links.sigma_active.long())
    mtm._detach(a)
    assert links.sigma_refcount[0, 0] == 1 and not links.sigma_ledger[0, 0]
    mtm.open(a, kind=None, when=2, value=torch.ones(4))
    mtm.bind(a, c, kind=None, when=3, value=torch.ones(4))
    assert links.sigma_ledger[0, 1] and links.sigma_occ[0, 1, 1] == 2
    assert links.sigma_occ[0, 0, 1] == 1


@pytest.mark.parametrize('empty_pairs', [True, False])
def test_pile_sums_preserves_bfloat16_under_autocast(empty_pairs):
    from SigmaPi4 import SparseSigma4
    sigma = SparseSigma4(4, 2, 2)
    if not empty_pairs:
        sigma.select([0], [(0, 1)])
    symbols = torch.ones(sigma.nSlots + 1, 2, 2, 2, dtype=torch.bfloat16)
    slots = torch.arange(sigma.nSlots + 1, dtype=torch.long)
    unique = torch.arange(2, dtype=torch.long)
    with torch.autocast('cpu', dtype=torch.bfloat16):
        out = sigma._pile_sums(symbols, slots, unique, filtered_presence=False)
    assert out.dtype == torch.bfloat16
    assert out.shape == (len(slots), 2, 2, 2)
    assert torch.isfinite(out).all()


def test_form_witnesses_stay_on_device_until_close(monkeypatch):
    from Layers import RadixLayer
    radix = RadixLayer(4, initial_cap=16, promotion_threshold=2)
    lengths, data = torch.tensor([2, 0, 2]), torch.tensor([[97, 98], [0, 0], [97, 98]])
    with monkeypatch.context() as guard:
        guard.setattr(torch.Tensor, 'tolist', lambda *_: pytest.fail('forward host read'))
        radix.observe_forms(lengths, data)
    assert radix.form_hits == {b'ab': 2} and not radix._form_batches
