"""One intervention at a time on the six live expectation interfaces."""
from types import SimpleNamespace

import pytest
import torch


def test_request_credit_detachment_removes_the_look_gradient():
    from LookForecast import OccurrenceCredit
    from test_open_attend import _read_kind
    owner, (a, b, whole), _ = _read_kind()
    field = torch.zeros(owner.nVectors, 2, 1, 2)
    field[[a, b, whole], :, :, 0] = .25
    request = torch.full((owner.nVectors, 2, 2), .5, requires_grad=True)
    credit = OccurrenceCredit.__new__(OccurrenceCredit)
    credit.owner, credit.choose_extent = owner, False
    credit.bank = SimpleNamespace(rows=(0, 1), span=torch.tensor([[[0, 1]], [[0, 1]]]),
                                  activity=torch.ones(2, 1), surface_width=1,
                                  registry=None, place_axes=None, table=None)
    live = credit.forecast(request, field)
    frozen = credit.forecast(request.detach(), field)
    credit.observed = torch.ones_like(live)
    span = credit.bank.span[:, 0]
    error, _, active = credit.measure(live, span)
    control = credit.measure(frozen, span)[0]
    assert active.all() and torch.equal(error, control)
    # The inverse itself still has parameters. Isolate just the request path.
    assert torch.autograd.grad(control.sum(), request, allow_unused=True) == (None,)
    grad, = torch.autograd.grad(error.sum(), request)
    assert grad.any() and not grad[..., 1].any()


def test_visible_context_teaches_distinct_omitted_properties():
    from Expectation import ConceptExpectation
    from LookForecast import LookForecast
    reader = ConceptExpectation(8, hidden=32, orders=1)
    keys = torch.eye(8)[:4]
    view = LookForecast.__new__(LookForecast)
    view.owner = SimpleNamespace(concept_expectation=reader)
    view.allocated_keys, view.allocated_orders = keys, torch.zeros(4, dtype=torch.long)
    view.rows = view.address = torch.arange(4)
    view.basic_count = view.width = 4
    evidence = torch.zeros(2, 2, 4, 2)
    evidence[0, 0, 0, 0] = evidence[1, 0, 1, 0] = 1
    evidence[0, 1, 2, 0] = evidence[1, 1, 3, 0] = 1
    extent = torch.tensor([[False, True], [False, True]])
    _, context = view._outside_allocated(extent, observations=evidence)
    target = evidence[:, 1]
    opt = torch.optim.Adam(reader.parameters(), lr=1/32)
    for _ in range(128):
        opt.zero_grad()
        loss = reader.loss_concepts(keys, context, target, key_orders=view.allocated_orders, omitted=True)
        loss.sum().backward()
        opt.step()
    with torch.no_grad():
        full = view.forecast(extent, observations=evidence)
        changed = evidence.clone()
        changed[:, 1] = target.flip(0)
        assert torch.equal(full, view.forecast(extent, observations=changed))
        assert full[..., 0].argmax(1).tolist() == [2, 3]
        changed[:, 0] = 0
        assert not view.forecast(extent, observations=changed).any()


@pytest.mark.parametrize('relation', (False, True))
def test_removing_concept_reader_disables_replay(monkeypatch, relation):
    from Sleep import sleep
    from test_reference_close import fixture, known_concept
    resolver, store, points = fixture(percept=True)
    owner = resolver.components.owner
    host = SimpleNamespace(conceptualSpace=owner, symbolSpace=SimpleNamespace(ltm_store=store))
    if relation:
        a = known_concept(owner, points[0], order=0)
        b = known_concept(owner, points[1], order=1)
        store.append_relation(a, b, truth_plus=.75, truth_minus=.25)
    else:
        store.append_idea(points[0], trust=0., surprise=.95)
    reader = owner.concept_expectation
    before = [p.detach().clone() for p in reader.parameters()]
    monkeypatch.setattr(owner, 'concept_expectation', None)
    assert sleep(host, batch_size=1)['presented'] == {'s0': 0, 's1': 0}
    assert all(torch.equal(x, p) for x, p in zip(before, reader.parameters(), strict=True))


def test_percept_history_changes_error_without_changing_content():
    from Expectation import PerceptExpectation
    reader = PerceptExpectation(2, streams=1, capacity=4)
    def bank():
        yield torch.arange(2), torch.eye(2)[None]
    live = torch.ones(1, dtype=torch.bool)
    cold = reader.forecast(bank, 1)
    reader.arrive(cold, torch.tensor([[1., 0.]]), live, training=True)
    warm = reader.forecast(bank, 1)
    actual = torch.tensor([[0., 1.]])
    observed = reader.arrive(warm, actual, live, training=True)
    local = reader.last_arrival['local_loss']
    baseline = reader.arrive(cold, actual, live, training=True)
    assert torch.equal(observed.content, baseline.content)
    assert not torch.equal(observed.residual, baseline.residual)
    grad = torch.autograd.grad(local.sum(), tuple(reader.parameters()), allow_unused=True)
    assert any(g is not None and g.any() for g in grad)


def test_symbol_delay_disambiguates_identical_current_inputs():
    from Layers import SymbolExpectation
    reader = SymbolExpectation(n_symbols=4, max_depth=8, n_dim=4, concept_dim=4, batch=2)
    reader.set_symbol_bank(torch.eye(4))
    now = torch.zeros(2, 4, 2)
    now[:, 0, 0] = 1
    prior = torch.zeros_like(now)
    prior[0, 1, 0] = prior[1, 2, 0] = 1
    target = torch.tensor([2, 3])
    opt = torch.optim.Adam(reader.parameters(), lr=1/32)
    for _ in range(128):
        opt.zero_grad()
        scores = reader.sequence_logits(now, previous=prior)[..., 0]
        torch.nn.functional.cross_entropy(scores, target).backward()
        opt.step()
    both = reader.sequence_logits(now, previous=prior)
    ablated = reader.sequence_logits(now)
    assert torch.equal(ablated[0], ablated[1])
    assert torch.equal(both[..., 0].argmax(1), target)


def test_removing_idea_teacher_drops_its_independent_term(tmp_path, monkeypatch):
    import IdeaRead
    from Layers import Error
    from test_item18_expect import lesson
    model = lesson(tmp_path, monkeypatch)
    try:
        owner = model._concept_owner()
        observation = torch.rand(1, owner._order_caps()[0], 2, requires_grad=True)
        root = torch.rand(1, owner.outputShape[-1], requires_grad=True)
        record = SimpleNamespace(meaning_root=root)
        IdeaRead.open_read(model, observation)
        enabled, disabled = Error(), Error()
        IdeaRead.complete(model, record, torch.tensor([True]), enabled)
        # The term reads the open field and the kept root as fixed values:
        # nothing of it leads back to either.
        assert not model._idea_observation.requires_grad
        assert not enabled.total().requires_grad
        assert float(enabled.total()) > 0
        monkeypatch.setattr(owner, 'idea_stack', None)
        IdeaRead.complete(model, record, torch.tensor([True]), disabled)
        assert set(enabled._terms) == {'expectation.idea'} and not disabled._terms
    finally:
        model.End()
