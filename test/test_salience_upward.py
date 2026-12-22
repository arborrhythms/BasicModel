"""Upward occupied-product parity and post-integration regression checks."""
from types import SimpleNamespace

import pytest
import torch

from test_item11_joint_candidates import student


@pytest.mark.parametrize('linked', [False, True])
def test_occupied_upward_products_match_all_columns(linked):
    model = student()
    try:
        owner = model._concept_owner()
        store = owner._concept_allocator.layer(0)
        table = store.symbol_table
        a, b = table.made()[:2]
        if linked:
            table.admit(a, table.brought[b], .5, lanes=(1, 0))
        addresses = torch.tensor([[a, b], [b, a], [a, -1], [-1, -1]])
        field = torch.rand(4, 2, 2, 2, requires_grad=True)
        previous = torch.rand(owner.nVectors, 2, 2, requires_grad=True)
        # A model is built with autograd off; the parity of the two reads'
        # derivatives in the product's weights is asked for here alone.
        table.pi.value.requires_grad_(True)
        params = (field, previous, table.pi.value)
        target = store.column_lanes_at(torch.arange(store.nInput), field, addresses, previous)
        error = torch.randn_like(target)
        expected = torch.autograd.grad(target, params, error, allow_unused=True)
        for read in (store.full_column_lanes_at,
                     torch.compile(store.full_column_lanes_at, backend='aot_eager', fullgraph=True)):
            actual = read(field, addresses, previous)
            torch.testing.assert_close(actual, target, rtol=0, atol=0)
            grads = torch.autograd.grad(actual, params, error, allow_unused=True)
            torch.testing.assert_close(grads, expected)
    finally:
        model.End()


def test_sentence_attends_lower_and_with_own_accept_none():
    from CognitiveState import CognitiveState
    from SentenceAttends import LookInputs, lower

    bank = SimpleNamespace(token=torch.tensor([[0, 1]]))
    assert lower(None, bank, torch.tensor([0]), torch.tensor([True])) is None
    state = CognitiveState(
        symbols=torch.zeros(1, 2, 2),
        primed=torch.zeros(1, 2, 2),
        observed=torch.zeros(1, 2, 2),
        previous=torch.zeros(1, 2, 2),
        opened=torch.zeros(1, 2, 2),
    )
    inputs = LookInputs(state=state, where=torch.zeros(1, 2), observations=None, history=None)
    assert inputs.with_own(None) is inputs
    assert LookInputs.of(None, None, None, state.symbols, None, None, None, None).own is None
    empty_bank_inputs = LookInputs.of(torch.zeros(1, 0), state.primed, None, state.symbols,
                                      torch.zeros(1, 2), None, None, None)
    assert empty_bank_inputs.own is not None and empty_bank_inputs.own.shape == (1, 0)


@pytest.mark.parametrize('sigma_pi', (False, True), ids=('linear', 'sigma_pi'))
def test_action_respects_lane_rollover_opening_before(monkeypatch, sigma_pi):
    from BasicPercepts import attended_capacity
    from MotorCortex import empty_canvas
    from SentenceAttends import Attends, LookInputs
    from chooser_fixtures import randomize_head
    from util import TheXMLConfig

    get = TheXMLConfig.get
    monkeypatch.setattr(TheXMLConfig, 'get', lambda key, *args, **kwargs: (
        sigma_pi if key == 'architecture.sigmaPiPredictors' else get(key, *args, **kwargs)))
    model = student()
    try:
        with torch.no_grad():
            model.understand(model.inputSpace.prepInput(['a']))
        owner = model._concept_owner()
        V = int(owner.nVectors)
        B = 2
        net = model.outputSpace.motor_network
        assert net.use_sigma_pi == sigma_pi
        with torch.no_grad():
            owner.order_zero.candidate_weight.uniform_(.2, .6)
            if net.use_sigma_pi:
                # The Sigma/Pi heads' zero-start last stages.
                for head in (net.previous_band_sp, net.current_band_sp, net.pressure_sp):
                    randomize_head(head, std=0.25)
            else:
                for param in (net.previous_gain, net.previous_band, net.current_gain, net.pressure):
                    param.normal_(std=0.25)
            net.select_bias.fill_(2.0)
            net.emit_bias.fill_(-2.0)

        seen_previous = []
        import Legacy
        original_stroke = Legacy.motor_stroke

        def capture_stroke(network, owner_arg, cognitive_state, **kwargs):
            seen_previous.append(cognitive_state.previous[:, :V].detach().amax((-2, -1)).tolist())
            return original_stroke(network, owner_arg, cognitive_state, **kwargs)

        Legacy.motor_stroke = capture_stroke
        try:
            walker = object.__new__(Attends)
            walker._walk_state = SimpleNamespace(
                owner=owner, bind_slots=0, motor_network=net, motor_text_grid=None,
            )

            # A sentence's state is sparse. On an accelerator the lower
            # orders' static chart holds a bounded number of active rows
            # (Salience._lower_rows); a state live on every row exceeds it.
            live = torch.zeros(1, V, 1)
            live[:, :64] = 1
            prev = (torch.full((B, V, 2), 0.5) * live).requires_grad_()
            current = torch.rand(B, V, 2) * 0.5 * live
            # Simulate brick-wide opening_before remaining active after lane 0 rolls over.
            walker.opening_before = prev.detach().clone()
            inputs = LookInputs.of(
                None, torch.zeros(B, V, 2), torch.zeros(B, V, 2), current,
                torch.zeros(B, 2), None, prev, None,
            )
            encoded = model.shared_encoding(inputs.cognitive_state(), None)
            acting = torch.ones(B, dtype=torch.bool)
            canvas = empty_canvas(B, 2, attended_capacity(), device=current.device, dtype=current.dtype)

            base_painted = Legacy.attends_act(walker, inputs, acting, canvas, encoded=encoded)
            grad_base, = torch.autograd.grad(base_painted[1].sum(), prev, retain_graph=True)

            reset_inputs = Attends._reset_lane_inputs(inputs, torch.tensor([True, False]), None)
            assert reset_inputs.opening_before.abs().amax((-2, -1)).tolist() == [0.0, 0.5]

            reset_painted = Legacy.attends_act(walker, reset_inputs, acting, canvas, encoded=encoded)
            grad_reset, = torch.autograd.grad(reset_painted[1].sum(), prev)

            assert seen_previous[-1] == [0.0, 0.5]
            assert torch.equal(grad_reset[0], torch.zeros_like(grad_reset[0]))
            assert grad_base[1].abs().max().item() > 0
            torch.testing.assert_close(grad_reset[1], grad_base[1], atol=1e-6, rtol=1e-5)
        finally:
            Legacy.motor_stroke = original_stroke
    finally:
        model.End()
