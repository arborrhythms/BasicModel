"""Tests for Step 4 Sigma-Pi tail conversions (MLPTransformChooser, OperationSelectionLayer, MotorNetwork)."""
from pathlib import Path
import tempfile

import torch

from LookNetwork import Encoded, SharedEncoding
from MotorCortex import MotorNetwork
from SigmaPi4 import SigmaPi4Stack


def test_mlp_transform_chooser_sigmapi_paths_and_reload():
    from Language import MLPTransformChooser

    d_model = 12
    ch_sp = MLPTransformChooser(
        d_model=d_model, n_copy=1, n_op=4,
        hidden=16, ordered_binary=True, binding_choices=True, sigma_pi=True,
    )
    ch_mlp = MLPTransformChooser(
        d_model=d_model, n_copy=1, n_op=4,
        hidden=16, ordered_binary=True, binding_choices=True, sigma_pi=False,
    )
    assert ch_sp.mlp is None and isinstance(ch_sp.sp_trunk, SigmaPi4Stack)
    assert isinstance(ch_sp.sp_head, SigmaPi4Stack)
    assert isinstance(ch_mlp.mlp, torch.nn.Sequential)

    ch_sp.extend(3, 2)
    ch_sp.extend_seats(4)

    B, N = 2, 3
    x = torch.randn(B, N, d_model)
    applied = torch.randn(B, N, 2, d_model)
    what_ctx = torch.randn(B, ch_sp.WHAT_CONTEXT_DIM)
    budget = torch.rand(B, 4)
    copy_s, apply_s = ch_sp.score_unary(
        x, applied, what_ctx=what_ctx, op_indices=torch.tensor([0, 1]), budget=budget,
    )
    assert copy_s.shape == (B, N, 1) and apply_s.shape == (B, N, 2)
    assert torch.isfinite(copy_s).all() and torch.isfinite(apply_s).all()

    reduced = torch.randn(B, N - 1, 2, d_model)
    ref_ctx = torch.randn(B, N - 1, 2, 2 * d_model)
    c2, r2 = ch_sp.score_binary(
        x, reduced, what_ctx=what_ctx, op_indices=torch.tensor([2, 3]),
        reference_ctx=ref_ctx, budget=budget,
    )
    assert c2.shape == (B, N, 1) and r2.shape == (B, N - 1, 2)
    assert torch.isfinite(c2).all() and torch.isfinite(r2).all()

    # score_menu with features and extra
    read = torch.randn(B, d_model)
    menu_rows = torch.arange(5)
    feats = torch.randn(B, 5, 8)
    extra = torch.randn(B, 5, 16)
    menu_scores = ch_sp.score_menu(read, menu_rows, extra=extra, features=feats)
    assert menu_scores.shape == (B, 5) and torch.isfinite(menu_scores).all()

    # score_prefix via TreeRead._pooled
    prefix_rows = {
        'is': torch.rand(B, 3, 4),
        'flags': torch.rand(B, 3, 8),
        'valid': torch.tensor([[True, True, False], [True, False, False]]),
    }
    queries = torch.rand(5, 4)
    pref = ch_sp.score_prefix(prefix_rows, queries)
    assert pref.shape == (B, 5) and torch.isfinite(pref).all()

    loss = apply_s.sum() + r2.sum() + menu_scores.sum() + pref.sum()
    loss.backward()
    assert any(p.grad is not None and torch.isfinite(p.grad).all() for p in ch_sp.parameters())

    # State dict reload tolerating retired MLP keys
    sd = ch_sp.state_dict()
    sd['mlp.0.weight'] = torch.zeros(16, 2 * d_model + 16)
    ch_sp.load_state_dict(sd, strict=True)


def test_operation_selection_layer_sigmapi_and_reload():
    from Language import OperationSelectionLayer
    from Memory import ShortTermMemory

    op_layer = OperationSelectionLayer(d_model=12, sigma_pi=True)
    assert isinstance(op_layer.symbol_projection, SigmaPi4Stack)
    assert isinstance(op_layer.state_proj, SigmaPi4Stack)

    stm = ShortTermMemory(batch=2, capacity=4, concept_dim=12).state
    syms = (torch.randn(2, 3, 12), torch.rand(2, 3, 2))
    tr = op_layer.tree_read(stm, syms)
    assert tr.shape == (2, 12) and torch.isfinite(tr).all()

    op_default = OperationSelectionLayer(d_model=12, sigma_pi=False)
    assert isinstance(op_default.symbol_projection, torch.nn.Linear)

    sd = op_layer.state_dict()
    sd['state_proj.weight'] = torch.zeros(12, 6)
    op_layer.load_state_dict(sd, strict=True)


def test_motor_network_sigmapi_band_heads_and_coverage():
    from CognitiveState import CognitiveState

    class _Book:
        def __init__(self, w):
            self.W = w

    V, D, C = 8, 6, 4
    book = _Book(torch.randn(V, D))
    enc = SharedEncoding(V, stack=(C, D), concept_dim=D, codebook=book, sigma_pi=True)
    motor = MotorNetwork(V, 16, encoding=enc, concept_dim=D, codebook=book, sigma_pi=True)
    assert isinstance(motor.pressure_sp, SigmaPi4Stack)
    assert isinstance(motor.previous_band_sp, SigmaPi4Stack)
    assert isinstance(motor.current_band_sp, SigmaPi4Stack)

    motor_def = MotorNetwork(V, 16, encoding=enc, concept_dim=D, sigma_pi=False)
    assert hasattr(motor_def, 'pressure') and isinstance(motor_def.pressure, torch.nn.Parameter)

    state = CognitiveState.from_open(torch.rand(2, V, 2), primed=torch.rand(2, V, 2))
    state = state._replace(previous=torch.rand(2, V, 2))
    enc_in = Encoded(
        fields=torch.randn(2, enc.fields_width),
        tail=torch.randn(2, 8),
        proprio=torch.rand(2, enc.proprio_width),
        percepts=torch.rand(2, enc.percept_width),
        stm=torch.randn(2, enc.stm_width) if enc.stm_width else torch.zeros(2, 0),
    )
    concepts, where, pressure = motor.project_concepts(state, encoded=enc_in, return_pressure=True)
    assert concepts.shape == (2, V, 2) and where.shape[0] == 2 and pressure.shape == (2, 1)
    assert torch.isfinite(concepts).all() and torch.isfinite(where).all() and torch.isfinite(pressure).all()
    (concepts.sum() + where.sum() + pressure.sum()).backward()
    assert any(p.grad is not None and torch.isfinite(p.grad).all() for p in motor.parameters())


def test_basic_model_dev4096_pi_sigma_coverage_above_93_percent():
    from InverseLearning import audit_pi_sigma_coverage
    from Models import BaseModel
    from data import Data
    from util import TheXMLConfig

    base = Path(__file__).resolve().parents[1] / 'data' / 'BasicModel_dev4096.xml'
    xml = base.read_text().replace(
        '<conceptLayers>',
        '<sigmaPiPredictors>true</sigmaPiPredictors><viterbiCredit>true</viterbiCredit><conceptLayers>',
    )
    with tempfile.NamedTemporaryFile('w', suffix='.xml') as f:
        f.write(xml)
        f.flush()
        model, _ = BaseModel.from_config(f.name, data=Data())
        try:
            audit = audit_pi_sigma_coverage(model)
            assert audit['sigma_pi_fraction'] > 0.93, audit
            assert 'MotorNetwork' not in audit['non_sigma_pi_by_subsystem'] or (
                audit['non_sigma_pi_by_subsystem']['MotorNetwork (non-SigmaPi4 band/selection/scale heads)']['numel'] < 25000
            )
        finally:
            TheXMLConfig.set('architecture.sigmaPiPredictors', False)
            TheXMLConfig.set('architecture.viterbiCredit', False)
            model.End()
