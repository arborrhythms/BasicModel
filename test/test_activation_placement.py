"""Activation-gated concept placement in the normalized, sparse single pump."""
from types import SimpleNamespace
from xml.etree import ElementTree as ET

import pytest
import torch

from ConceptPlacement import PumpPlacement, _motion, preserve_inclusions
from HostReads import HostReads, accelerator_rules


def test_shared_membership_requires_an_active_parent_and_concurrent_children():
    q = torch.eye(2)
    membership = torch.tensor([[.5, .5]])
    same = torch.ones(2, 1)
    both = torch.ones(1, 2)

    def move(a, live, pi=same):
        return _motion(q, a, membership, pi, parent_activity=live)

    full = move(both, torch.ones(1, 1))
    torch.testing.assert_close(full, torch.tensor([[-.25, .25], [.25, -.25]]))
    torch.testing.assert_close(move(both * .5, torch.full((1, 1), .5)), full / 8)
    assert not move(torch.eye(2), torch.ones(2, 1)).any()
    assert not move(both, torch.zeros(1, 1)).any()
    assert move(both, torch.zeros(1, 1), torch.eye(2))[0, 1] < 0
    assert move(both, torch.ones(1, 1), torch.eye(2))[0, 1] < 0


def test_midpoint_bounds_preserve_native_inclusions_even_with_a_frozen_endpoint():
    x = torch.rand(5, 6).sort(0).values
    edges = torch.eye(5, dtype=torch.bool).roll(1, 0)
    edges[0] = False
    proposed = preserve_inclusions(x, x.flip(0), edges)
    proposed[2] = x[2]
    assert (proposed[1:] >= proposed[:-1]).all()


def test_overlapping_kinds_can_both_receive_full_evidence():
    from SigmaPi4 import SparseSigma4
    from SparseGraph import Sigma
    from SigmaPiOperator import paired, partition
    layer = SparseSigma4(4, 3, 2)
    layer.negation.scale = 0.
    layer.normalized = True
    layer._bias_column = 3
    layer.enable_four_route(init_existing=False)
    for row in range(3):
        k = layer.add_read(row, 0)
        with torch.no_grad():
            layer.four_routes[k].copy_(torch.eye(2) if row < 2 else torch.eye(2).flip(0))
    ordinary = Sigma(layer).op
    independent = Sigma(layer, independent=True).op
    assert ordinary.weight[:, 0].abs().sum() == 1
    assert torch.equal(independent.weight[:, 0], torch.tensor([1., 1., -1.]))
    x = torch.zeros(3, 1, 1, 2)
    x[0] = 1.
    result = paired(independent.weight[:, :3], partition(x, (0, -1)))
    assert (result > 0).all() and (result.sum(-1) <= 1).all()
    assert torch.equal(Sigma(layer).op.weight, ordinary.weight)


def test_pump_stages_only_observed_movable_heads():
    table = torch.tensor([[.9, .1], [.4, .5], [.1, .2]])
    parent = SimpleNamespace(op=SimpleNamespace(rows=torch.tensor([0]), weight=torch.ones(1, 2)))
    store = SimpleNamespace(_tensor_row_keys=range(3),
                            order_sigma=lambda k: SimpleNamespace(_graph_matrix=parent) if k == 1 else None)
    owner = SimpleNamespace(similarity_codebook=SimpleNamespace(W=table), _frozen_rows=lambda: {1},
                            _concept_allocator=SimpleNamespace(layer=lambda _: store),
                            nVectors=3, _order_caps=lambda: [2, 1], order_slice=lambda i: [(0, 2), (2, 3)][i])
    old = table.clone()
    placement = PumpPlacement(owner, 2, 2)
    proposals = {}
    with accelerator_rules(), HostReads() as census:
        placement.observe(torch.ones(2, 3, 2), torch.tensor([True, False]))
        placement.stage(proposals)
    census.assert_boundary()
    assert torch.equal(table, old)
    assert not torch.equal(proposals[table][0], old[0])
    assert torch.equal(proposals[table][1:], old[1:])


def test_real_pump_commits_placement_and_rejects_an_unsound_brick(tmp_path, monkeypatch):
    from test_no_backprop_everywhere import config, forbid
    from test_item10_sentence_bricks import _install_space_cut
    from Models import BaseModel
    from data import Data
    from Meaning import require_sentence_tensor
    forbid(monkeypatch)
    data = Data()
    data.load('math_chain')
    data.refresh_math_chain(answer_line=False)
    path = config(tmp_path, 'BasicModel_dev4096.xml', critic=True)
    xml = ET.parse(path)
    arch = xml.find('architecture')
    for key in ('singlePump', 'sparseGraph', 'activationPlacement', 'columnNormalizedSigmaPi'):
        if arch.find(key) is None:
            ET.SubElement(arch, key)
        arch.find(key).text = 'true'
    xml.write(path)
    model, _ = BaseModel.from_config(path, data=data)
    try:
        model._batch_size_calibrated = True
        model._install_unit_span_fn()
        _install_space_cut(monkeypatch, model)
        opt = model.getOptimizer()
        seen = []
        stage = PumpPlacement.stage
        def trace(self, updates):
            from ConceptPlacement import positions
            table = positions(self.owner)
            stage(self, updates)
            seen.append((self.turn, table, table.clone(), updates[table].clone()))
        monkeypatch.setattr(PumpPlacement, 'stage', trace)
        with accelerator_rules(), torch.no_grad():
            model.runEpoch(optimizer=opt, batchSize=2, max_batches=1)
        assert seen
        turns, table, before, after = seen[-1]
        assert turns > 0 and not torch.equal(before, after)
        assert torch.equal(table, after)
        original = model._commit_sentence
        def reject(*args, **kwargs):
            require_sentence_tensor(torch.tensor([True, False]), 'injected', streams=True)
            return original(*args, **kwargs)
        monkeypatch.setattr(model, '_commit_sentence', reject)
        with pytest.raises(ValueError, match='injected'), accelerator_rules(), torch.no_grad():
            model.runEpoch(optimizer=opt, batchSize=2, max_batches=1)
        assert torch.equal(table, after)
    finally:
        model.End()
