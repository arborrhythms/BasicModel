"""Tests for scalar Bellman/Viterbi credit backup and opt-in SigmaPi predictors."""
from pathlib import Path
from typing import NamedTuple
import xml.etree.ElementTree as ET

import torch

from Expectation import ActivationPredictor
from HostReads import HostReads, accelerator_rules
from ViterbiCredit import bellman_trace_backup, detach_carry, tree_bellman_backup


class _CarrySample(NamedTuple):
    live: torch.Tensor
    extra: tuple


def test_bellman_trace_backup_single_and_multisegment_zero_host_reads():
    step_costs = torch.tensor([
        [0.1, 0.2, 0.3, 0.05, 0.05],
        [0.1, 0.1, 0.1, 0.0, 0.0],
    ])
    # Segment 0 ends at t=2 with terminal cost 1.0; segment 1 starts at t=3 with terminal 2.0.
    # Second stream has a single segment ending at t=2 with terminal cost 0.5.
    term = torch.tensor([
        [1.0, 2.0],
        [0.5, 0.0],
    ])
    seg_ids = torch.tensor([
        [0, 0, 0, 1, 1],
        [0, 0, 0, 0, 0],
    ])
    taken = torch.tensor([
        [True, True, True, True, True],
        [True, True, True, False, False],
    ])
    values = torch.tensor([
        [1.0, 1.0, 1.0, 2.0, 2.0],
        [0.6, 0.6, 0.6, 0.0, 0.0],
    ], requires_grad=True)

    with accelerator_rules(), HostReads() as census:
        adv, targets, critic_loss = bellman_trace_backup(
            step_costs, term, taken, values=values, td_lambda=1.0, segment_ids=seg_ids, num_segments=2,
        )
    census.assert_boundary()

    expected_targets = torch.tensor([
        [1.6, 1.5, 1.3, 2.1, 2.05],
        [0.8, 0.7, 0.6, 0.0, 0.0],
    ])
    assert torch.allclose(targets, expected_targets, atol=1e-6)
    assert torch.allclose(adv, (expected_targets - values.detach()) * taken, atol=1e-6)
    assert critic_loss is not None and critic_loss.shape == (2,)
    critic_loss.sum().backward()
    assert values.grad is not None and torch.isfinite(values.grad).all()
    assert (values.grad[1, 3:] == 0).all()


def test_tree_bellman_backup_routes_credit_to_constituents():
    # Parse tree for batch 0: root=4=(1, 3), inner=1=(0, -1); slot 2 is an unrelated distractor.
    B, N = 1, 5
    node_costs = torch.tensor([[0.1, 0.2, 0.9, 0.3, 0.4]])
    terminal = torch.tensor([2.0])
    left = torch.tensor([[-1, 0, -1, -1, 1]])
    right = torch.tensor([[-1, -1, -1, -1, 3]])
    valid = torch.tensor([[True, True, False, True, True]])
    root_slot = torch.tensor([4])

    with accelerator_rules(), HostReads() as census:
        ret = tree_bellman_backup(node_costs, terminal, left, right, valid, root_slot)
    census.assert_boundary()

    # Root 4 gets 2.0 + 0.4 = 2.4; sends 2.4 to 1 and 3;
    # Node 1 gets 2.4 + 0.2 = 2.6 -> sends to node 0 -> 2.7;
    # Node 3 gets 2.4 + 0.3 = 2.7; invalid node 2 stays 0.0.
    expected = torch.tensor([[2.7, 2.6, 0.0, 2.7, 2.4]])
    assert torch.allclose(ret, expected, atol=1e-6)


def test_detach_carry_preserves_structure_and_cuts_grad():
    a = torch.randn(3, 4, requires_grad=True)
    b = torch.randn(2, requires_grad=True)
    sample = _CarrySample(live=a, extra=[{'inner': b}, None, 'meta', 7])
    out = detach_carry(sample)
    assert isinstance(out, _CarrySample)
    assert not out.live.requires_grad
    assert not out.extra[0]['inner'].requires_grad
    assert out.extra[1] is None and out.extra[2] == 'meta' and out.extra[3] == 7


def test_activation_predictor_sigma_pi_parity_and_local_inverse_step():
    mlp = ActivationPredictor(width=8, hidden=16, use_sigma_pi=False)
    sp = ActivationPredictor(width=8, hidden=16, use_sigma_pi=True)

    keys = torch.randn(2, 12, 8)
    context = torch.randn(2, 3, 16)
    act = torch.rand(2, 12, 2)
    orders = torch.randint(0, 3, (12,))

    out_mlp = mlp(keys, context, activation=act, key_orders=orders)
    out_sp = sp(keys, context, activation=act, key_orders=orders)
    assert out_sp.shape == out_mlp.shape == (2, 12, 2)
    assert torch.isfinite(out_sp).all()
    out_sp.square().mean().backward()
    assert any(p.grad is not None and torch.isfinite(p.grad).all() for p in sp.parameters())

    # Local zero-autograd inverse-remainder training lowers reconstruction error on context.
    ctx_in = torch.rand(16, 32)
    target = torch.tanh(torch.randn(16, 16)) * 0.4
    with torch.no_grad():
        err0 = (sp._run_context(ctx_in) - target).square().mean().item()
        stats = None
        for _ in range(25):
            stats = sp.local_inverse_step(ctx_in, target, lr=0.05)
        err1 = (sp._run_context(ctx_in) - target).square().mean().item()
    assert stats is not None and err1 < err0


def test_basic_model_viterbi_and_sigmapi_xml_roundtrip(tmp_path):
    from Assessment import begin_echo_lesson
    from Models import BaseModel
    from data import Data

    base_xml = (Path(__file__).resolve().parents[1] / 'data' / 'MM_early.xml').read_text()
    cfg_path = tmp_path / 'mm_viterbi_sigmapi.xml'
    cfg_path.write_text(
        base_xml
        .replace('<batchSize>1</batchSize>', '<batchSize>2</batchSize>')
        .replace('<attentionBudget>6</attentionBudget>', '<attentionBudget>8</attentionBudget>')
        .replace(
            '<conceptLayers>3</conceptLayers>',
            '<viterbiCredit>true</viterbiCredit><sigmaPiPredictors>true</sigmaPiPredictors><conceptLayers>3</conceptLayers>',
        )
    )

    model, _ = BaseModel.from_config(str(cfg_path), data=Data())
    assert model.attention_network is not None
    assert model.attention_network.viterbi_credit is True
    assert model.attention_network.value_head is not None
    assert any(isinstance(m, ActivationPredictor) and m.use_sigma_pi for m in model.modules())

    try:
        begin_echo_lesson(model, include_act=True)
        model.train()
        model._fixed_round_schedule = True
        model.inputSpace.data.train_input = ['a', 'b', 'c', 'd']
        model.inputSpace.data.train_output = None
        opt = model.getOptimizer()
        owners = model.objective_parameter_groups(opt)
        assert 'chooser' in owners and any(
            p is model.attention_network.value_head.weight for p in owners['chooser']
        )
        model.runEpoch(optimizer=opt, batchSize=2, split='train', max_batches=1)
        assert torch.isfinite(model.attention_network.value_head.weight).all()
        assert torch.isfinite(model.attention_network.value_head.bias).all()
    finally:
        model.End()


def test_occurrence_credit_local_mode_cuts_graph_and_preserves_look_gradients(tmp_path):
    from types import SimpleNamespace
    from Assessment import begin_echo_lesson
    from LookForecast import OccurrenceCredit
    from Models import BaseModel
    from data import Data
    from test_open_attend import _cs, _mint_row, wire_percepts

    def _node_count(tensor):
        if not torch.is_tensor(tensor) or not tensor.requires_grad:
            return 0
        seen, stack = set(), [tensor.grad_fn]
        while stack:
            fn = stack.pop()
            if fn is None or fn in seen:
                continue
            seen.add(fn)
            for nxt, _ in fn.next_functions:
                if nxt is not None:
                    stack.append(nxt)
        return len(seen)

    # 1. Verify OccurrenceCredit.forecast(..., local_credit=True) eliminates
    # multi-order Salience.imagine autograd while retaining spatial credit + zero host reads.
    cs = _cs(nS=64, order=2)
    field = torch.zeros(cs.nVectors, 1, 1, 2)
    for percept in (0, 1):
        row = _mint_row(cs, 0, 9001 + percept)
        sigma = wire_percepts(cs, row, percept)
        sigma.set_w(sigma.find(row, percept), 1.)
        field[row, 0, 0, 0] = 0.25
    forecast = OccurrenceCredit.__new__(OccurrenceCredit)
    forecast.owner = cs
    forecast.choose_extent = True
    forecast.bank = SimpleNamespace(
        rows=(0, 1),
        row_ids=torch.arange(2),
        span=torch.zeros(1, 1, 2),
        registry=None,
        place_axes=None,
    )
    req_base = torch.ones(cs.nVectors, 1, 2, requires_grad=True)
    req_local = torch.ones(cs.nVectors, 1, 2, requires_grad=True)
    active = torch.tensor([[0, -1]])

    # Warm one-time layout cache on cold synthetic ConceptualSpace before census.
    with torch.no_grad():
        forecast.forecast(req_local, field, attended=active, local_credit=True)

    with accelerator_rules():
        out_base = forecast.forecast(req_base, field, attended=active, local_credit=False)

    with accelerator_rules(), HostReads() as census_local:
        out_local = forecast.forecast(req_local, field, attended=active, local_credit=True)
    census_local.assert_boundary()

    assert _node_count(out_base) > 0
    assert _node_count(out_local) < _node_count(out_base)

    # 2. End-to-end MM_early.xml with viterbiCredit=true + local_credit runs cleanly with zero forecast host reads.
    base_xml = (Path(__file__).resolve().parents[1] / 'data' / 'MM_early.xml').read_text()
    cfg_path = tmp_path / 'mm_local.xml'
    cfg_path.write_text(
        base_xml
        .replace('<batchSize>1</batchSize>', '<batchSize>2</batchSize>')
        .replace('<attentionBudget>6</attentionBudget>', '<attentionBudget>8</attentionBudget>')
        .replace(
            '<conceptLayers>3</conceptLayers>',
            '<viterbiCredit>true</viterbiCredit><conceptLayers>3</conceptLayers>',
        )
    )
    model, _ = BaseModel.from_config(str(cfg_path), data=Data())
    try:
        begin_echo_lesson(model, include_act=True)
        model.train()
        model._fixed_round_schedule = True
        model.inputSpace.data.train_input = ['a', 'b', 'c', 'd']
        model.inputSpace.data.train_output = None
        opt = model.getOptimizer()
        orig_forecast = OccurrenceCredit.forecast
        forecast_census = HostReads()

        def spy_forecast(self_oc, *a, **kw):
            with accelerator_rules(), forecast_census:
                return orig_forecast(self_oc, *a, **kw)

        OccurrenceCredit.forecast = spy_forecast
        try:
            model.runEpoch(optimizer=opt, batchSize=2, split='train', max_batches=1)
        finally:
            OccurrenceCredit.forecast = orig_forecast
        forecast_census.assert_boundary()
        assert torch.isfinite(model.attention_network.value_head.weight).all()
    finally:
        model.End()
