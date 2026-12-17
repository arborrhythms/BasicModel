"""Tests for local Hebbian boundary cuts (`localBoundaryCut`) on InverseSigmaPi."""
from pathlib import Path

import torch
from torch import nn

from InverseLearning import InverseSession, _LocalBridge
from SigmaPi4 import SigmaPi4Layer, SigmaPi4Stack
from Assessment import begin_echo_lesson


def test_local_boundary_cut_severs_upstream_gradient_while_training_all_stack_stages():
    class _UpstreamPlusStack(nn.Module):
        def __init__(self):
            super().__init__()
            self.upstream = nn.Linear(6, 6, bias=False)
            self.stack = SigmaPi4Stack(6, 4, hidden=8, pairs=2, mode='householder', n_reflections=4, reduce_output=True)

        def forward(self, x):
            return self.stack(self.upstream(x))

    # 1. With cut_upstream=True, entry stage severs upstream autograd while all stages update locally.
    cut_mod = _UpstreamPlusStack()
    cut_session = InverseSession(cut_mod, lr=0.05, cut_upstream=True)
    assert cut_mod.stack.stages[0]._cut_upstream is True
    assert cut_mod.stack.stages[1]._cut_upstream is False
    before = [p.detach().clone() for t in cut_session.dense for p in t.stack.parameters()]

    x = torch.rand(4, 2, 6, requires_grad=True)
    for _step in range(2):
        y = cut_mod(x)
        # An upstream edge that only returns None still makes the engine
        # visit its ancestors (and recompute checkpointed activations).
        from GradientProjection import _disjoint_writers
        owners = _disjoint_writers((x, cut_mod.upstream.weight), y.sum(), x.sum())
        assert owners == {id(x): 'A'}
        loss = (y - 0.25).square().sum()
        loss.backward()
        assert x.grad is None
        assert cut_mod.upstream.weight.grad is None
        assert cut_mod.stack.stages[-1]._inverse_receipt.grad is not None
        assert cut_mod.stack.stages[-1]._inverse_receipt.grad[-1].item() > 0
        if _step == 1:
            for stage in cut_mod.stack.stages:
                assert stage._inverse_receipt.grad is not None
                assert stage._inverse_receipt.grad[-1].item() > 0
                assert torch.isfinite(stage._inverse_receipt.grad).all()
        cut_session.commit()
    after = [p.detach() for t in cut_session.dense for p in t.stack.parameters()]
    assert all(torch.isfinite(a).all() for a in after)
    assert any(not torch.equal(b, a) for b, a in zip(before, after))

    # 2. With cut_upstream=False, _LocalBridge still propagates upstream gradient dx.
    open_mod = _UpstreamPlusStack()
    _open_session = InverseSession(open_mod, lr=0.05, cut_upstream=False)
    assert all(not s._cut_upstream for s in open_mod.stack.stages)
    x2 = torch.rand(4, 2, 6, requires_grad=True)
    y2 = open_mod(x2)
    y2.square().sum().backward()
    assert x2.grad is not None and torch.isfinite(x2.grad).all()
    assert open_mod.upstream.weight.grad is not None and torch.isfinite(open_mod.upstream.weight.grad).all()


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
        # All four training choices are inherited from the canonical model.
        assert model.inverse_sigma_pi and model.local_boundary_cut
        assert model.attention_network.viterbi_credit and model.attention_network.use_sigma_pi
        begin_echo_lesson(model, include_act=True)
        model.train()
        model._fixed_round_schedule = True
        model.inputSpace.data.train_input = ['a', 'b', 'c', 'd']
        model.inputSpace.data.train_output = None
        opt = model.getOptimizer()
        session = getattr(model, '_inverse_session', None)
        assert session is not None and session.cut_upstream is True
        before_weights = [p.detach().clone() for t in session.dense for p in t.stack.parameters()]
        model.runEpoch(optimizer=opt, batchSize=2, split='train', max_batches=1)
        after_weights = [p.detach() for t in session.dense for p in t.stack.parameters()]
        assert all(torch.isfinite(a).all() for a in after_weights)
        assert any(not torch.equal(b, a) for b, a in zip(before_weights, after_weights))
        assert model.held_graphs() == []
    finally:
        TheXMLConfig.set('architecture.viterbiCredit', True)
        TheXMLConfig.set('architecture.sigmaPiPredictors', True)
        TheXMLConfig.set('architecture.training.inverseSigmaPi', True)
        TheXMLConfig.set('architecture.training.localBoundaryCut', True)
        model.End()
