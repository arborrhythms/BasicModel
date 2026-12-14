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
    try:
        owner = model._concept_owner()
        assert owner.mtm.bind_links.forest_order == owner._order_limit
        store = owner._concept_allocator.layer(0)
        ltm = model.symbolSpace.ltm_store
        from test_reference_close import known_concept
        points = torch.rand(2, ltm.slots.shape[-1])
        if relation:
            a = known_concept(owner, points[0], order=0)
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
    finally:
        model.End()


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


def test_form_witnesses_stay_on_device_until_close(monkeypatch):
    from Layers import RadixLayer
    radix = RadixLayer(4, initial_cap=16, promotion_threshold=2)
    lengths, data = torch.tensor([2, 0, 2]), torch.tensor([[97, 98], [0, 0], [97, 98]])
    with monkeypatch.context() as guard:
        guard.setattr(torch.Tensor, 'tolist', lambda *_: pytest.fail('forward host read'))
        radix.observe_forms(lengths, data)
    assert radix.form_hits == {b'ab': 2} and not radix._form_batches
