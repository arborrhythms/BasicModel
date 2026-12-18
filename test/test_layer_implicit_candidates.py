"""Tests verifying Layer-resident implicit Pi/Sigma candidates without MTM CandidateGrowth coupling."""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("BASICMODEL_DEVICE", "cpu")

import pytest
import torch

_ROOT = Path(__file__).resolve().parent.parent
_BIN = _ROOT / "bin"
if str(_BIN) not in sys.path:
    sys.path.insert(0, str(_BIN))

from Layers import Layer, SelectedSigma, SparsePiLDU, SparsePositiveSVDLayer  # noqa: E402
from SigmaPi4 import SparsePi4, SparseSigma4  # noqa: E402
from reading_fixtures import use_eager_reading  # noqa: E402
from test_compiled_word_chunk import _tiny_canonical_model  # noqa: E402


def test_layer_candidate_methods_inherited_uniformly():
    for cls in (SparsePi4, SparsePiLDU):
        layer = cls(8, 8, 32)
        if layer.n_candidates == 0:
            layer.enable_candidates(2)
        assert type(layer).enable_candidates is Layer.enable_candidates
        assert type(layer).forward_candidates is Layer.forward_candidates
        assert type(layer).promote_candidates is Layer.promote_candidates

        x = torch.rand(3, 8)
        out = layer.forward_candidates(x, competitive=True)
        assert out.shape == (3, 2)
        assert torch.all((out != 0).sum(dim=-1) <= 1)
        (out.sum() + 0.1 * layer.candidate_l1_penalty()).backward()
        assert layer.candidate_weight.grad is not None and float(layer.candidate_weight.grad.abs().sum()) > 0
        with torch.no_grad():
            layer.candidate_weight.zero_()
            layer.candidate_weight[0, 1] = 0.75
            layer.candidate_weight[0, 3] = 0.50
        promoted = layer.promote_candidates([2], min_concentration=0.5, min_weight=0.1)
        assert len(promoted) == 1 and promoted[0][0] == 2
        assert layer.find(2, 1) is not None and layer.find(2, 3) is not None

    for cls in (SparseSigma4, SelectedSigma):
        layer = cls(8, 4, 4, symbols=None)
        if layer.n_candidates == 0:
            layer.enable_candidates(2)
        assert type(layer).enable_candidates is Layer.enable_candidates
        assert type(layer).forward_candidates is Layer.forward_candidates
        assert type(layer).promote_candidates is Layer.promote_candidates
        with torch.no_grad():
            layer.candidate_weight.zero_()
            layer.candidate_weight[1, 2] = 0.8
        promoted = layer.promote_candidates([1], min_concentration=0.5, min_weight=0.1)
        assert len(promoted) == 1 and promoted[0][0] == 1 and 2 in layer.reads(1)

    svd = SparsePositiveSVDLayer(8, 4, n_candidates=2)
    assert type(svd).enable_candidates is Layer.enable_candidates
    with torch.no_grad():
        svd.candidate_weight.zero_()
        svd.candidate_weight[0, 4] = 0.7
    res = svd.promote_candidates([0], min_concentration=0.5, min_weight=0.1)
    assert len(res) == 1 and len(res[0]) == 3 and res[0][0] == 0 and res[0][1] == 0


@pytest.mark.parametrize("inverse", [False, True], ids=["optimizer", "inverse"])
def test_runtime_retires_mtm_candidate_growth_and_trains_layer_candidates(tmp_path, monkeypatch, inverse):
    import ConceptSpread

    use_eager_reading(monkeypatch)
    model = _tiny_canonical_model(
        tmp_path,
        monkeypatch,
        batch_size=1,
        concept_rows=64,
        dimension=16,
        ltm_capacity=32,
    )
    try:
        # These presentations supply only input. Their reconstruction loss
        # owns the candidate parameters and must produce the observed step.
        monkeypatch.setattr(model.inputSpace.data, "has_supervised_outputs", False)
        owner = model._concept_owner()
        cand_layers = model._active_candidate_layers(owner)
        assert cand_layers

        model.inverse_sigma_pi = inverse
        opt = model.getOptimizer(lr=0.003)
        opt_ids = {id(p) for g in opt.param_groups for p in g["params"]}
        owners = model.objective_parameter_groups(opt)
        recon_ids = {id(p) for p in owners["reconstruction"]}
        for cl in cand_layers:
            if inverse:
                # Learning locally, the candidates are no optimizer's and
                # out of autograd.
                assert id(cl.candidate_weight) not in opt_ids
                assert not cl.candidate_weight.requires_grad
            else:
                assert id(cl.candidate_weight) in opt_ids
                assert id(cl.candidate_weight) in recon_ids
            assert id(cl.candidate_weight) not in {id(p) for p in owners["attention"]}
            assert id(cl.candidate_weight) not in {id(p) for p in owners["output"]}
            assert id(cl.candidate_weight) not in {id(p) for p in owners["expectation"]}

        # ConceptSpread.structure() no longer appends ephemeral [V+T, ...] CandidateGrowth pair nodes.
        _, _, _ = owner._concept_allocator.layer(0), owner.mtm, ConceptSpread.structure(owner)
        assert owner.mtm.__dict__.get("_candidate_pairs") is None
        assert owner.mtm.__dict__.get("_candidate_relations") is None

        # Zero static CandidateGrowth imports remain in live runtime modules.
        for rel in ("bin/Models.py", "bin/SentenceAttends.py", "bin/ConceptSpread.py", "bin/LookForecast.py"):
            src = (_ROOT / rel).read_text(encoding="utf-8")
            assert "CandidateGrowth" not in src, rel

        # Verify training step keeps MTM candidate pools unallocated while computing finite candidate grads
        # and concentrated rows retain their physical identity.
        before_grads = []
        orig_step = opt.step

        def capture_step(*args, **kwargs):
            before_grads.extend(
                float(cl.candidate_weight.grad.abs().sum())
                for cl in cand_layers
                if cl.candidate_weight.grad is not None
            )
            return orig_step(*args, **kwargs)

        monkeypatch.setattr(opt, "step", capture_step)
        starts = [cl.candidate_weight.detach().clone() for cl in cand_layers]
        # Check candidate gradients during repeated ordinary training.
        for _ in range(8):
            source = model.inputSpace.prepInput(["alpha beta"])
            model.runBatch(train=True, optimizer=opt, batchSize=1,
                           batch_override=(source, torch.empty(1, 0)))
            model.End()
        if inverse:
            # The local learner moves them, with no gradient.
            assert not before_grads
            assert any(not torch.equal(cl.candidate_weight, start) for cl, start in zip(cand_layers, starts))
        else:
            assert any(g > 0.0 for g in before_grads)
        assert owner.mtm.__dict__.get("_candidate_pairs") is None
        assert owner.mtm.__dict__.get("_candidate_relations") is None

        store = owner.concept_parts_layer
        sym_pi = store.field_pi[0]
        before_nnz = (sym_pi.coordinates >= 0).sum()
        with torch.no_grad():
            sym_pi.candidate_weight.zero_()
            sym_pi.candidate_weight[0, 1] = 0.9
            sym_pi.candidate_weight[0, 2] = 0.6
        seats = sym_pi.candidate_seats.clone()
        keys = dict(store._tensor_row_keys)
        source = model.inputSpace.prepInput(["alpha beta"])
        model.runBatch(train=True, optimizer=opt, batchSize=1,
                       batch_override=(source, torch.empty(1, 0)))
        assert not hasattr(model, '_promote_layer_candidates')
        assert torch.equal(sym_pi.candidate_seats, seats)
        assert store._tensor_row_keys == keys
        assert (sym_pi.coordinates >= 0).sum() == before_nnz
    finally:
        model.End()


def test_delayed_candidate_learns_predecessor_and_survives_promotion(tmp_path):
    from Layers import ConceptStore

    store = ConceptStore.square(2, delayed=True)
    delayed_a, delayed_b = store.delayed_column(0), store.delayed_column(1)

    def learn(first, second):
        pi = SparsePi4(2, 2, 8, n_candidates=2)
        sigma = SparseSigma4(store.nInput, 2, 4, n_candidates=2)
        upper = SparsePi4(2, 2, 8, n_candidates=2)
        with torch.no_grad():
            sigma.candidate_weight.zero_()
            pi.candidate_weight.copy_(torch.eye(2))
            upper.candidate_weight.copy_(torch.eye(2))
        optimizer = torch.optim.SGD([sigma.candidate_weight, pi.candidate_weight], lr=.1)
        observations = torch.eye(2)
        for _ in range(6):
            optimizer.zero_grad()
            symbols = pi(observations[second, :, None], [0, 1], (), include_candidates=True)
            inputs = torch.cat((symbols, torch.ones(1, 1), observations[first, :, None]))
            activation = sigma(inputs, torch.arange(store.nInput), torch.tensor([1]), include_candidates=True)
            prediction = upper(activation[-2:], [0, 1], (), include_candidates=True)
            # The upper layer predicts the arriving symbol in both directions.
            loss = (prediction[:, 0] - observations[second]).square().sum()
            loss.backward()
            optimizer.step()
        assert pi.candidate_weight.grad.abs().sum() > 0
        assert sigma.candidate_weight.grad[second, store.delayed_column(first)].abs() > 0
        assert sigma.promote_candidates([second])
        return sigma

    sigma = learn(0, 1)
    assert delayed_a in sigma.reads(1) and delayed_b not in sigma.reads(1)
    reverse = learn(1, 0)
    assert delayed_b in reverse.reads(0) and delayed_a not in reverse.reads(1)
    checkpoint = tmp_path / 'sigma.pt'
    torch.save(sigma.state_dict(), checkpoint)
    loaded = SparseSigma4(store.nInput, 2, 4, n_candidates=2)
    loaded.load_state_dict(torch.load(checkpoint, weights_only=True))
    assert loaded.reads(1) == sigma.reads(1)
    torch.testing.assert_close(loaded.weights(), sigma.weights())
    torch.testing.assert_close(loaded.candidate_weight, sigma.candidate_weight)


def test_symbol_candidate_checkpoint_before_principal_is_seated():
    from Symbols import SymbolTable
    table = SymbolTable(8)
    table.principal(0, 11)
    with torch.no_grad():
        table.pi.candidate_weight.zero_()
        table.pi.candidate_weight[0, 0] = 1.
    assert table.pi.promote_candidates([2])
    restored = SymbolTable(8)
    restored.pi.load_state_dict(table.pi.state_dict())
    restored.restore(table.state(), {0: 11})
    assert restored.pi.find(2, 0) is not None
    torch.testing.assert_close(restored.pi.candidate_weight, table.pi.candidate_weight)
