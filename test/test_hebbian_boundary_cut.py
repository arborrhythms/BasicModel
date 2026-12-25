"""Tests for local Hebbian boundary cuts (`localBoundaryCut`) on InverseSigmaPi."""
from pathlib import Path

import pytest
import torch
from torch import nn

from InverseLearning import InverseSession, _LocalBridge
from SigmaPi4 import SigmaPi4Layer, SigmaPi4Stack
from Assessment import begin_echo_lesson


class _ProjectionAndStack(nn.Module):
    """A reader: a projection of its own below a Sigma/Pi stack."""

    _cut_observation = False

    def __init__(self):
        super().__init__()
        self.upstream = nn.Linear(6, 6, bias=False)
        self.stack = SigmaPi4Stack(6, 4, hidden=8, pairs=2, mode='householder', n_reflections=4, reduce_output=True)

    def forward(self, x):
        if self._cut_observation:
            x = x.detach()
        return self.stack(self.upstream(x).abs())


@pytest.mark.parametrize('cut', (True, False), ids=('cut', 'uncut'))
def test_inverse_credit_crosses_every_boundary_and_ends_at_what_a_reader_observes(cut):
    """Each stage hands the inverse of its own map back, so the projection
    below the stack learns with the cut or without it. The cut is only
    where the reader observes."""
    reader = _ProjectionAndStack()
    session = InverseSession(reader, lr=0.05, cut_upstream=cut)
    assert reader._cut_observation is cut
    before = [p.detach().clone() for t in session.dense for p in t.stack.parameters()]
    x = torch.rand(4, 2, 6, requires_grad=True)
    for step in range(2):
        x.grad = reader.upstream.weight.grad = None
        (reader(x) - 0.25).square().sum().backward()
        assert (x.grad is None) is cut
        credit = reader.upstream.weight.grad
        assert credit is not None and torch.isfinite(credit).all()
        for stage in reader.stack.stages[-1:] if step == 0 else reader.stack.stages:
            receipt = stage._inverse_receipt.grad
            assert torch.isfinite(receipt).all() and receipt[-1].item() > 0
        session.commit()
    # The first step moves the stages off their silent start.
    assert float(credit.abs().sum()) > 0
    after = [p.detach() for t in session.dense for p in t.stack.parameters()]
    assert all(torch.isfinite(a).all() for a in after)
    assert any(not torch.equal(b, a) for b, a in zip(before, after))


def test_a_boundary_hands_back_its_inverse_credit_without_a_gradient_through_the_map():
    """What crosses is ``reverse_change`` itself: no weight of the stage has
    a gradient, and the input has exactly the inverse's change."""
    layer = SigmaPi4Layer(6, 8, 4, mode='householder', n_reflections=4, reduce_output=True).requires_grad_(False)
    receipt = layer.pi.raw.new_zeros(2 * layer.pi.nInput + layer.sigma.nOutput + 1, requires_grad=True)
    with torch.no_grad():
        layer.sigma.weight.uniform_(-.5, .5)
    x = torch.rand(4, 2, 6, requires_grad=True)
    y = _LocalBridge.apply(x, receipt, layer)
    error = torch.full_like(y, .1)
    y.backward(error)
    with torch.no_grad():
        torch.testing.assert_close(x.grad, layer.reverse_change(x, y, error))
    assert float(x.grad.abs().sum()) > 0
    assert all(p.grad is None for p in layer.parameters())


def test_mm_early_end_to_end_local_boundary_cut_zero_retained_graphs(tmp_path):
    from Models import BaseModel
    from data import Data
    from util import TheXMLConfig

    base_xml = (Path(__file__).resolve().parents[1] / 'data' / 'MM_early.xml').read_text()
    cfg_path = tmp_path / 'mm_local_cut.xml'
    cfg_path.write_text(
        base_xml
        .replace('<batchSize>1</batchSize>', '<batchSize>2</batchSize>')
        .replace('<attentionBudget>6</attentionBudget>', '<attentionBudget>8</attentionBudget>')
    )
    model, _ = BaseModel.from_config(str(cfg_path), data=Data())
    try:
        # The training choices are inherited from the canonical model.
        assert model.local_boundary_cut
        assert model.attention.network.viterbi_credit and model.attention.network.use_sigma_pi
        begin_echo_lesson(model, include_act=True)
        model.train()
        model._fixed_round_schedule = True
        model.inputSpace.data.train_input = ['a', 'b', 'c', 'd']
        model.inputSpace.data.train_output = None
        opt = model.getOptimizer()
        session = getattr(model, '_inverse_session', None)
        assert session is not None and session.cut_upstream is True
        assert session is opt
        # Attention reads through the Summit cortex (fourCortices): its weights are the ones credited.
        learned = list(model.attention.network.cortex.parameters())
        before_weights = [p.detach().clone() for p in learned]
        model.runEpoch(optimizer=opt, batchSize=2, split='train', max_batches=1)
        after_weights = [p.detach() for p in learned]
        assert all(torch.isfinite(a).all() for a in after_weights)
        assert any(not torch.equal(b, a) for b, a in zip(before_weights, after_weights))
        assert model.held_graphs() == []
    finally:
        TheXMLConfig.set('architecture.viterbiCredit', True)
        TheXMLConfig.set('architecture.sigmaPiPredictors', True)
        TheXMLConfig.set('architecture.training.localBoundaryCut', True)
        model.End()
