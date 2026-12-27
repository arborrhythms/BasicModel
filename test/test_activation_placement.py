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
    torch.testing.assert_close(full, torch.tensor([[-.125, .125], [.125, -.125]]))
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
    assert ((proposed[1:] > proposed[:-1]) | (x[1:] == x[:-1])).all()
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
        activity = torch.ones(2, 3, 2)
        activity[:, 2] = .5  # Full parent activity exactly balances disjoint parts.
        placement.observe(activity, torch.tensor([True, False]))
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
    for key in ('singlePump', 'activationPlacement', 'columnNormalizedSigmaPi'):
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


def test_overlapping_parents_leave_each_candidate_one_incoming_budget():
    from SparseGraph import _bank
    layer = torch.nn.Module()
    layer.normalized, layer.training, layer._bias_column = True, False, 3
    layer.nInput = 4
    fixed = torch.tensor([[1., 0., 0., 1.], [1., 0., 0., 0.]])
    pool = torch.tensor([[2., -1., 1., .2], [0., .1, -.25, .4]])
    op = _bank(layer, torch.arange(4), fixed, pool, None, independent=True)
    torch.testing.assert_close(op.weight[:2], fixed)
    torch.testing.assert_close(op.weight[2], torch.tensor([.5, -.25, .25, 0.]))
    torch.testing.assert_close(op.weight[3], torch.tensor([0., .1, -.25, 0.]))


def test_inverted_edges_converge_without_crossing_feasible_neighbours():
    edges = torch.zeros(4, 4, dtype=torch.bool)
    edges[1, 0] = edges[2, 1] = edges[3, 2] = True
    x = torch.tensor([[.8], [.5], [.2], [.3]])
    for _ in range(5):
        y = preserve_inclusions(x, torch.ones_like(x), edges)
        assert y[0] < x[0] and y[2] > x[2]
        assert y[2] <= (x[2]+x[3])/2 <= y[3]
        assert (y[0] - y[2]).abs() < (x[0] - x[2]).abs()
        x = y


def test_full_brick_motion_agrees_with_factored_reference():
    q = torch.rand(24, 16)
    a = torch.rand(48 * 160, 24)
    s = torch.nn.functional.normalize(torch.rand(24, 32), dim=1)
    p = torch.nn.functional.normalize(torch.rand(25, 24), dim=0)
    live = torch.rand(len(a), len(p))
    # A zero overlap forces the general factored implementation.
    expected = _motion(q, a, p, s, overlap=lambda x: torch.zeros_like(x), parent_activity=live)
    torch.testing.assert_close(_motion(q, a, p, s, parent_activity=live), expected)


def test_terminal_order_keeps_pi_contrast_without_parent_samples():
    q = torch.eye(3)
    a = torch.rand(64, 3)
    p = a.new_empty(0, 3)
    expected = _motion(q, a, p, q)
    torch.testing.assert_close(_motion(q, a, p, q, parent_activity=a[:, :0]), expected)


def test_program_replay_writes_distinct_samples_across_grouped_pages():
    import ContinuousBrick
    from BreakPacket import BreakPacket
    store = SimpleNamespace(_tensor_row_keys=range(2), orders=[], field_pi=[])
    owner = SimpleNamespace(order_zero=None, similarity_codebook=SimpleNamespace(W=torch.eye(2)),
                            _concept_allocator=SimpleNamespace(layer=lambda _: store))
    session = SimpleNamespace(model=SimpleNamespace(_concept_owner=lambda: owner), strokes=None)
    packet = BreakPacket()
    placement = PumpPlacement(owner, 2, 5)
    def step(state):
        value, mask = state
        placement.observe(value, mask)
        return value + 1, mask.clone()
    with packet.training_brick(2, 'cpu', queued=True):
        with accelerator_rules(), HostReads() as census:
            ContinuousBrick.run(step, (torch.ones(2, 2, 2), torch.tensor([True, False])), 5)
            placement.begin_page(1, 3)
            ContinuousBrick.run(step, (torch.full((1, 2, 2), 6.), torch.tensor([True])), 3)
        census.assert_boundary()
        packet.before_step()
    assert placement.observations()[:, 0].tolist() == [1, 0, 2, 0, 3, 0, 4, 0, 5, 0, 6, 7, 8]


def test_placement_dependency_matrix():
    from Models import validate_activation_placement
    flags = dict(singlePump=True, columnNormalizedSigmaPi=True, noBackprop=True)
    validate_activation_placement(True, **flags)
    for key in flags:
        missing = {**flags, key: False}
        validate_activation_placement(False, **missing)
        with pytest.raises(ValueError, match=key):
            validate_activation_placement(True, **missing)
