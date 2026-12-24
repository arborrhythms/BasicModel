"""Tests for scalar Bellman/Viterbi credit backup and SigmaPi predictors."""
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
    assert model.attention.network is not None
    assert model.attention.network.viterbi_credit is True
    # The Sigma/Pi cost critic scores the operators.
    assert model.attention.network.sigma_pi_critic and model.attention.network.critic is not None
    assert any(isinstance(m, ActivationPredictor) and m.use_sigma_pi for m in model.modules())

    try:
        begin_echo_lesson(model, include_act=True)
        model.train()
        model._fixed_round_schedule = True
        model.inputSpace.data.train_input = ['a', 'b', 'c', 'd']
        model.inputSpace.data.train_output = None
        opt = model.getOptimizer()
        owners = model.objective_parameter_groups(opt)
        critic = model.attention.network.critic
        vh_params = (critic.cost_pi, critic.cost_sigma, critic.bias)
        # The critic learns locally from the cost tape: no
        # optimizer group holds it, and the epoch still teaches it.
        assert 'chooser' in owners and not any(
            p is vp for group in owners.values() for p in group for vp in vh_params)
        assert not any(p is vp for group in opt.param_groups for p in group['params'] for vp in vh_params)
        before = [p.detach().clone() for p in vh_params]
        coverage = critic.coverage.clone()
        model.runEpoch(optimizer=opt, batchSize=2, split='train', max_batches=1)
        assert all(torch.isfinite(p).all() for p in vh_params)
        assert any(not torch.equal(p.detach(), q) for p, q in zip(vh_params, before))
        assert float((critic.coverage - coverage).sum()) > 0
    finally:
        from util import TheXMLConfig
        TheXMLConfig.set('architecture.viterbiCredit', True)
        TheXMLConfig.set('architecture.sigmaPiPredictors', True)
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
        critic = model.attention.network.critic
        head = (critic.cost_pi, critic.cost_sigma, critic.bias)
        assert head and all(torch.isfinite(p).all() for p in head)
    finally:
        from util import TheXMLConfig
        TheXMLConfig.set('architecture.viterbiCredit', True)
        model.End()


def test_predictors_sigma_pi_stack_shapes_and_reload():
    from types import SimpleNamespace
    from AttentionNetwork import AttentionNetwork
    from LookNetwork import Encoded, LookNetwork, SharedEncoding
    from SigmaPi4 import SigmaPi4Stack

    # Both predictors read exactly the same graph.
    enc = SharedEncoding(8, stack=(4, 6), concept_dim=6, sigma_pi=True)
    enc_default = SharedEncoding(8, stack=(4, 6), concept_dim=6, sigma_pi=False)
    from Memory import STMChunks
    assert not tuple(enc.parameters()) and not tuple(enc_default.parameters())
    tree = STMChunks.empty(3, 4, 6)
    like = torch.zeros(3, 8)
    assert torch.equal(enc.stm(tree, like), enc_default.stm(tree, like))

    # LookNetwork with concept_dim == 0 and concept_dim > 0
    for cdim in (0, 6):
        sub_enc = SharedEncoding(8, stack=(4, 6), concept_dim=cdim, sigma_pi=True)
        look = LookNetwork(8, 16, stack=(4, 6), concept_dim=cdim, encoding=sub_enc, sigma_pi=True)
        assert isinstance(look.encoder, SigmaPi4Stack)
        assert isinstance(look.ask, SigmaPi4Stack)
        assert isinstance(look.ask_against, SigmaPi4Stack)
        with torch.no_grad():
            look.set_ask_start(-1.5)
        assert torch.allclose(look.ask_bias, torch.full_like(look.ask_bias, -1.5))

        enc_in = Encoded(
            fields=torch.randn(3, sub_enc.fields_width),
            tail=torch.randn(3, 8),
            proprio=torch.rand(3, sub_enc.proprio_width),
            percepts=torch.rand(3, sub_enc.percept_width),
            stm=torch.randn(3, sub_enc.stm_width) if sub_enc.stm_width else torch.zeros(3, 0),
        )
        rows = torch.tensor([True, False, True])
        u = look.units(enc_in, rows=rows)
        assert u.shape == (3, 16) and (u[1] == 0).all()
        if cdim == 0:
            req = look.forward(u, rows=rows)
            assert req.shape == (8, 3, 2) and torch.isfinite(req).all()
            assert (req[:, 1] == 0).all()
            req.sum().backward()
            assert any(p.grad is not None for p in look.parameters())
        # state_dict migration tolerance (dropping retired linear keys)
        sd = look.state_dict()
        sd['first.weight'] = torch.zeros(16, sub_enc.fields_width)
        look.load_state_dict(sd, strict=True)

    # AttentionNetwork under sigma_pi=True
    class _Holder:
        def __init__(self, **kw):
            self.__dict__.update(kw)

    dummy_op = _Holder(
        _menu_rows=torch.arange(5),
        _menu_seats=torch.zeros(5, 0),
        _rule_owner=_Holder(sensory_field_enabled=False),
    )
    att = AttentionNetwork(enc, dummy_op, width=16, sigma_pi=True)
    assert isinstance(att.encoder, SigmaPi4Stack)
    assert isinstance(att.op_head, SigmaPi4Stack)
    enc_att = Encoded(
        fields=torch.randn(2, enc.fields_width),
        tail=torch.randn(2, 8),
        proprio=torch.rand(2, enc.proprio_width),
        percepts=torch.rand(2, enc.percept_width),
        stm=torch.randn(2, enc.stm_width) if enc.stm_width else torch.zeros(2, 0),
    )
    h = att.units(enc_att)
    assert h.shape == (2, 16) and torch.isfinite(h).all()
    att_sd = att.state_dict()
    att_sd['first.weight'] = torch.zeros(16, enc.fields_width)
    att.load_state_dict(att_sd, strict=True)


def test_local_bridge_cached_y_and_local_session_with_sigmapi_predictors(tmp_path):
    from Assessment import begin_echo_lesson
    from InverseLearning import _LocalBridge
    from Models import BaseModel
    from SigmaPi4 import SigmaPi4Layer
    from data import Data

    # 1. Verify _LocalBridge works cleanly with cached y across float32 and bfloat16 inputs.
    layer = SigmaPi4Layer(6, 8, 4, mode='householder', n_reflections=4, reduce_output=True)
    receipt = layer.pi.raw.new_zeros(2 * layer.pi.nInput + layer.sigma.nOutput + 1, requires_grad=True)
    x = torch.rand(4, 2, 6, requires_grad=True)
    y_direct = layer._direct(x)
    with torch.autocast('cpu', dtype=torch.bfloat16):
        y_bridge = _LocalBridge.apply(x, receipt, layer)
    assert torch.isfinite(y_bridge).all()
    assert torch.allclose(y_bridge.float(), y_direct, atol=5e-2, rtol=5e-2)
    y_bridge.float().square().sum().backward()
    assert receipt.grad is not None and receipt.grad.dtype == receipt.dtype
    assert receipt.grad[-1].item() == 4.0 and torch.isfinite(receipt.grad).all()
    assert x.grad is not None and torch.isfinite(x.grad).all()

    # 2. End-to-end MM_early.xml with viterbiCredit + sigmaPiPredictors.
    base_xml = (Path(__file__).resolve().parents[1] / 'data' / 'MM_early.xml').read_text()
    cfg_path = tmp_path / 'mm_all_local.xml'
    cfg_path.write_text(
        base_xml
        .replace('<batchSize>1</batchSize>', '<batchSize>2</batchSize>')
        .replace('<attentionBudget>6</attentionBudget>', '<attentionBudget>8</attentionBudget>')
        .replace(
            '<conceptLayers>3</conceptLayers>',
            '<viterbiCredit>true</viterbiCredit><sigmaPiPredictors>true</sigmaPiPredictors>'
            '<conceptLayers>3</conceptLayers>',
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
        session = getattr(model, '_inverse_session', None)
        assert session is opt and len(session.predictors) > 0
        # All SigmaPi4Layer params in LookNetwork / AttentionNetwork are owned
        # by the local session, not an optimizer: its Sigma is one of the
        # session's dense learners.
        for mod in (model.inputSpace.look_network, model.attention.network):
            for layer_m in mod.modules():
                if isinstance(layer_m, SigmaPi4Layer):
                    assert all(not p.requires_grad for p in layer_m.parameters())
                    assert session.predictors.get(layer_m.sigma.weight) is layer_m.sigma
        from GradientProjection import receipt as projection_receipt
        # The operator critic learns in the same local session; over sparse
        # ports (c0875b13ed) its weights are the ports' and not dense learners.
        learners = [*session.predictors, *model.attention.network.critic.parameters()]
        before_weights = [p.detach().clone() for p in learners]
        model.runEpoch(optimizer=opt, batchSize=2, split='train', max_batches=1)
        proj = projection_receipt(model)
        assert isinstance(proj, dict)
        # Zero-autograd SigmaPi4Layer weights must not be Adam-owned projection targets.
        dense_ids = {id(p) for p in session.predictors}
        assert all(id(p) not in dense_ids for p in opt.param_groups[0]['params'])
        after_weights = [p.detach() for p in learners]
        assert all(torch.isfinite(a).all() for a in after_weights)
        assert any(not torch.equal(b, a) for b, a in zip(before_weights, after_weights))
        for layer_m in model.modules():
            if isinstance(layer_m, SigmaPi4Layer):
                assert all(torch.isfinite(p).all() for p in layer_m.parameters())
    finally:
        from util import TheXMLConfig
        TheXMLConfig.set('architecture.viterbiCredit', True)
        TheXMLConfig.set('architecture.sigmaPiPredictors', True)
        model.End()


def _motor_viterbi_fixture(monkeypatch, *, stages=None):
    from types import SimpleNamespace
    import Output
    from SentenceAttends import Attends
    from Understanding import MotorCortex
    from What import WhatAnswer, What

    def render(model, derivation, field):
        return Output.AnswerConstruction(actual=None, derivation=derivation)

    def score(rendered, values):
        strokes = int(rendered.answer_field.motor_activity.sum())
        return torch.tensor([4., .25, .5])[strokes:strokes + 1]

    monkeypatch.setattr(Output, 'single_output', render)
    language = SimpleNamespace(
        TREE_OPERATORS=('act',),
        not_trying_cost=2.,
        learned_legality=True,
        illegal_operator_cost=1.5,
    )
    data = SimpleNamespace(what=lambda q: WhatAnswer(q, 'a'))
    model = SimpleNamespace(
        attention=SimpleNamespace(control=language),
        inputSpace=SimpleNamespace(data=data),
        _sentence_answer_questions=(What.supervised(0),),
        _output_target_cost=score,
    )
    chooser = SimpleNamespace(fragment_kinds=(), _tree_menu_columns=torch.tensor([2]))
    path = Attends(model, SimpleNamespace(chooser=chooser), 0, torch.tensor([True]))
    path._motor_output = True
    path._round_count = 3
    path._painted = (None, None, None, torch.tensor([2]))
    history = SimpleNamespace(
        action=torch.tensor([[2], [2], [1]]),
        failed=torch.zeros(3, 1, dtype=torch.bool),
        eligible=torch.ones(3, 1, dtype=torch.bool),
        proposal=torch.full((3, 1), 3.),
    )
    path._compose_rounds = SimpleNamespace(history=history, stages=stages)
    activity = torch.ones(1, 1, 2)
    field = MotorCortex(
        torch.tensor([0]), torch.ones(1, 1, 2, 2), torch.zeros(1, 2, 2),
        torch.zeros(1, 2, 2), None, motor_activity=activity,
    )
    # Verify _answer_construction is captured before _clause_returns pops it.
    path._answer_construction = Output.AnswerConstruction(
        actual=None, derivation=None, answer_field=field, byte_amounts=torch.zeros(1, 2, 256),
    )
    path._answer_charge = torch.tensor([1.])
    path._viterbi_values = torch.zeros(4, 1, requires_grad=True)
    path._viterbi_step_costs = torch.zeros(4, 1)
    return path, history


def test_viterbi_motor_credit_preserves_answer_returns_and_fallback(monkeypatch):
    from SentenceCredit import segment_score_function

    path, history = _motor_viterbi_fixture(monkeypatch)
    difference, mask = path.clause_credit(0.)
    assert not hasattr(path, '_answer_construction')
    # The answer's error is found once, for both strokes together (Alec,
    # 2026-12-22): 1 against the untouched canvas's 8. The second stroke is
    # not graded apart, though by itself it made the answer worse.
    torch.testing.assert_close(difference, torch.tensor([[-7., -7., 0.]]))
    assert path._viterbi_critic_loss is not None and torch.isfinite(path._viterbi_critic_loss).all()

    logits = torch.zeros(3, 3, requires_grad=True)
    probabilities = logits.softmax(-1).gather(1, history.action).T
    policy, _ = segment_score_function(probabilities, history.proposal.T, mask, difference)
    (policy.sum() + path._viterbi_critic_loss.sum()).backward()
    assert logits.grad[0, 2] < 0 and logits.grad[1, 2] < 0
    assert not logits.grad[2].any()
    assert path._viterbi_values.grad is not None and torch.isfinite(path._viterbi_values.grad).all()


def test_viterbi_staged_motor_credit_routes_answer_and_stage_failures(monkeypatch):
    from types import SimpleNamespace

    logits = torch.zeros(3, 1, 3, 2)
    actions = torch.tensor([
        [[0, 0, 2]],
        [[0, 0, 2]],
        [[1, 1, 1]],
    ])
    proposal = torch.full((3, 1, 3), 3.)
    failed = torch.tensor([
        [[True, False, False]],
        [[False, False, False]],
        [[False, False, True]],
    ])
    stages = SimpleNamespace(logits=logits, actions=actions, proposal=proposal, failed=failed)
    path, _ = _motor_viterbi_fixture(monkeypatch, stages=stages)
    delta, mask = path.clause_credit(0.)
    assert delta.shape == (1, 9) and mask.shape == (1, 9)
    reshaped = delta.view(1, 3, 3)
    # Stages 0 and 1 keep Bellman advantages without motor ans_delta, plus stage-specific failure penalty.
    torch.testing.assert_close(reshaped[0, :, 0], torch.tensor([1.5, 0.0, 0.0]))
    torch.testing.assert_close(reshaped[0, :, 1], torch.tensor([0.0, 0.0, 0.0]))
    # Stage 2 (motor) receives ans_delta (-7.0, -7.0, 0.0) plus only stage-2 failure penalty (+1.5 at round 2).
    torch.testing.assert_close(reshaped[0, :, 2], torch.tensor([-7.0, -7.0, 1.5]))



def test_batched_backup_with_gaps_repeated_segments_and_discount():
    costs = torch.rand(3, 17)
    terminal = torch.rand_like(costs)
    values = torch.rand_like(costs, requires_grad=True)
    taken = torch.rand_like(costs) > .3
    taken[0] = False
    taken[1, ::2] = True
    taken[1, 1::2] = False
    segments = (torch.arange(17)[None].expand_as(taken) // 4) % 2
    for gamma, lam in ((1., 1.), (.9, .45)):
        expected = torch.zeros_like(costs)
        for b, row in enumerate(taken):
            following = None
            for t in reversed(row.nonzero().flatten().tolist()):
                future = terminal[b, t]
                if following is not None and segments[b, t] == segments[b, following]:
                    future = (1-lam)*values.detach()[b, following] + lam*expected[b, following]
                expected[b, t] = costs[b, t] + gamma*future
                following = t
        with accelerator_rules(), HostReads() as census:
            _, actual, loss = bellman_trace_backup(costs, terminal, taken, gamma=gamma,
                values=values, td_lambda=lam, segment_ids=segments)
        census.assert_boundary()
        torch.testing.assert_close(actual, expected)
        loss.sum().backward()
        assert not values.grad[~taken].any()
