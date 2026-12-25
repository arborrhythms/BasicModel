"""Batch boundaries and fixed-shape sentence kernels."""
from types import SimpleNamespace

import pytest
import torch


@pytest.mark.parametrize('batch', [4, 8])
def test_reset_replays_the_matching_opening_across_bricks(batch, monkeypatch):
    from test_refine_raise import field_case
    from test_concept_memberships import binary_features
    from Models import BasicModel
    # Only a stalled definition is witnessed at a boundary (9a43f3007f):
    # the definition's history is observed over two earlier steps, and each
    # brick follows one more completed optimizer step.
    cs, _, history = field_case([49, 48], patience=1)
    for step in range(2):
        cs._model.environment.training_step_count = step
        cs.refine_over_collected(field=history, collect_requests=False)
    ws = SimpleNamespace(subspace=SimpleNamespace(what=cs.similarity_codebook))
    ps = torch.nn.Module()
    for key, value in [('terminalSymbolSpace_ref', ws), ('wholeSpace_ref', ws),
                       ('perceptualSpace_ref', ps)]:
        object.__setattr__(cs, key, value)
    monkeypatch.setattr(cs, '_populate_cs_symbols', lambda *args, **kw: None)
    observed = []
    reverse = cs.cs_reverse_presence
    def read(field, **kwargs):
        assert field.shape == kwargs['observed'].shape
        result = reverse(field, **kwargs)
        assert result.shape == field.shape
        observed.append(field.shape)
        return result
    monkeypatch.setattr(cs, 'cs_reverse_presence', read)
    model = SimpleNamespace(spaces=[cs], inputSpace=SimpleNamespace(_end_of_stream=[], look_network=None),
                            outputSpace=SimpleNamespace(motor_network=None),
                            _clear_recall_history=lambda rows: None)
    for step, length in enumerate((2, 3), 2):
        cs._model.environment.training_step_count = step
        # Each brick stages its own input, which its first reset settles once.
        ps._forward_input = dict(indices=torch.full((batch, 1), -1),
            seed_event=torch.zeros(batch, 1, 2), percept_where=torch.zeros(batch, 1, 2))
        raw = torch.tensor([[49, 48, 49][:length]] * batch)
        native, spans = binary_features(cs, raw, property_rows=())
        ws._staged_analysis_spans = spans
        cs.cs_read_memberships(native, spans)
        cs.stash_refinement()
        cs._refinement_field[0, -1, 0] = .5
        cs._cs_order0_raw = cs._cs_order0_raw[:, :, :0]
        previous = len(observed)
        BasicModel.dispatch_per_row_reset(model, [True] + [False] * (batch - 1))
        assert len(observed) > previous


def test_checkpoint_owns_requested_percept_indices():
    from test_open_attend import _cs, _mint_row, wire_percepts
    cs = _cs(nS=64, order=2)
    row = _mint_row(cs, 0, 9001)
    sigma = wire_percepts(cs, row, 0)
    sigma.set_w(sigma.find(row, 0), 1.)
    sums = torch.rand(sigma.nOutput, 8, 2, requires_grad=True)
    indices = torch.arange(2)
    expected = sigma.back_presence(sums, indices)
    grad, = torch.autograd.grad(expected[0].sum(), sums)
    result = sigma.back_presence(sums, indices, checkpointed=True)
    indices.copy_(indices.flip(0))
    actual, = torch.autograd.grad(result[0].sum(), sums)
    assert torch.equal(actual, grad)


def test_fixed_reservations_prefer_free_before_sweeping():
    from TemporaryPools import BindSymbolLinks
    from torch._dynamo.testing import CompileCounter
    pool = BindSymbolLinks(8, bind_slots=3, width=2)
    counter = CompileCounter()
    plan = torch.compile(pool.reservation_plan, backend=counter, fullgraph=True)
    for occupied in (0, 3, 2, 1):
        pool.sigma_active.copy_((torch.arange(3) < occupied).expand(8, -1))
        pool.sigma_refcount[:, 0] = 1
        pool.sigma_scheduled_delete[:, :2] = True
        slot, reclaim = plan()
        assert (slot == (1 if occupied == 3 else occupied)).all()
        assert reclaim.sum() == (8 if occupied == 3 else 0)
        assert not reclaim[:, 0].any()
    assert counter.frame_count == 1


def test_type_reuse_owns_outputs_and_invalidates_on_unseating(monkeypatch):
    import OrderContract as contract
    from Memory import STMChunks as C
    from test_item10_order_contract import tree
    state = tree([4, 7])
    calls = []
    resolve = contract._resolve_tree_types
    def record(state, *args, **kwargs):
        calls.append(1)
        return resolve(state, *args, **kwargs)
    monkeypatch.setattr(contract, '_resolve_tree_types', record)
    order, _ = contract.tree_types(state)
    before = order.clone()
    order.fill_(-1)
    assert torch.equal(contract.tree_types(state)[0], before)
    assert len(calls) == 1
    state[C.ROWS][0, 0] = -1
    assert contract.tree_types(state)[0][0, 0] == -1
    assert len(calls) == 2
