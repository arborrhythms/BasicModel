"""Stage 2 tests: lazy WordConceptPool seeding and SparsePi4/SparseSigma4 scout neurons."""
import sys
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "bin") not in sys.path:
    sys.path.insert(0, str(ROOT / "bin"))


def test_word_concept_pool_lazy_seeding_bit_exact():
    from WordConceptPool import WordConceptPool
    from ConceptPlacement import reserved_seeds
    symbols = torch.arange(100, 100 + 600, dtype=torch.long)
    pool = WordConceptPool(64, symbols)
    proto = torch.zeros(16, dtype=torch.float32)

    pool.ensure_initial_places(1, proto)
    assert len(pool.initial_places) == pool.INITIAL_PLACE_CHUNK == 256

    pool.ensure_initial_places(257, proto)
    assert len(pool.initial_places) == 512

    pool.ensure_initial_places(550, proto)
    assert len(pool.initial_places) == len(symbols) == 600

    eager = reserved_seeds(symbols.tolist(), proto)
    for idx in (0, 1, 255, 256, 513, 599):
        assert torch.equal(pool.initial_places[idx], eager[idx])


def test_sparse_pi4_scouts_promote_demote_and_load_checkpoint():
    from SigmaPi4 import SparsePi4
    from Memory import MediumTermMemory
    layer = SparsePi4(nInput=16, nOutput=8, entries=32, n_scouts=2)
    other = SparsePi4(nInput=16, nOutput=8, entries=32, n_scouts=2)
    assert tuple(layer.scout_weight.shape) == (2, 16)
    assert not torch.equal(layer.scout_weight, other.scout_weight)

    # Checkpoint without scout_weight loads cleanly under strict=True.
    legacy = {k: v.clone() for k, v in layer.state_dict().items() if k != "scout_weight"}
    layer.load_state_dict(legacy, strict=True)

    # Train scout 0 onto a coherent sparse pair (inputs 2 and 5).
    x = torch.randn(4, 16)
    pred = layer.forward_scouts(x)
    assert pred.shape == (4, 2)
    pred.sum().backward()
    assert layer.scout_weight.grad is not None and float(layer.scout_weight.grad.abs().sum()) > 0
    layer.zero_grad(set_to_none=True)

    with torch.no_grad():
        layer.scout_weight.zero_()
        layer.scout_weight[0, 2] = 0.8
        layer.scout_weight[0, 5] = 0.7
    promoted = layer.check_promote(target_rows=[0, 1], top_k=4, min_concentration=0.5, min_weight=0.1)
    assert len(promoted) == 1
    assert promoted[0][0] == 0
    assert {inp for inp, _ in promoted[0][1]} == {2, 5}
    assert layer.find(0, 2) is not None and layer.find(0, 5) is not None
    reset_0 = layer.scout_weight[0].detach().clone()
    assert float(reset_0.abs().max()) < 0.5

    # Negative scout weights are never promoted onto SparsePiLDU (negated=False).
    with torch.no_grad():
        layer.scout_weight.zero_()
        layer.scout_weight[0, 3] = -0.9
    assert layer.check_promote(target_rows=[1], top_k=4, min_concentration=0.5, min_weight=0.1) == []
    assert layer.find(1, 3) is None

    # A second scout promotion resets to distinct random weights, not identical ones.
    with torch.no_grad():
        layer.scout_weight.zero_()
        layer.scout_weight[0, 1] = 0.8
    layer.check_promote(target_rows=[1], top_k=4, min_concentration=0.5, min_weight=0.1)
    assert not torch.equal(layer.scout_weight[0].detach(), reset_0)

    # MTM.demote_check removes dormant non-diagonal sparse entries whose weight drops below min_abs_weight.
    layer.add(1, 3, weight=1.0)  # isolated diagonal
    layer.add(1, 4, weight=1e-4)  # off-diagonal dormant entry
    assert layer.find(1, 4) is not None
    mtm = MediumTermMemory(capacity=8, n_vectors=16)
    removed = mtm.demote_check([layer], min_abs_weight=1e-3)
    assert removed[0] >= 1
    assert layer.find(1, 4) is None


def test_sparse_sigma4_scouts_promote_demote_and_load_checkpoint():
    from SigmaPi4 import SparseSigma4
    from Memory import MediumTermMemory
    layer = SparseSigma4(nInput=16, nOutput=8, inputs=4, symbols=None, n_scouts=2)
    other = SparseSigma4(nInput=16, nOutput=8, inputs=4, symbols=None, n_scouts=2)
    assert tuple(layer.scout_weight.shape) == (2, 16)
    assert not torch.equal(layer.scout_weight, other.scout_weight)

    legacy = {k: v.clone() for k, v in layer.state_dict().items() if k != "scout_weight"}
    layer.load_state_dict(legacy, strict=True)

    x = torch.randn(3, 16)
    out = layer.forward_scouts(x)
    assert out.shape == (3, 2)
    out.sum().backward()
    assert layer.scout_weight.grad is not None
    layer.zero_grad(set_to_none=True)

    with torch.no_grad():
        layer.scout_weight.zero_()
        layer.scout_weight[1, 1] = 0.6
        layer.scout_weight[1, 3] = -0.5  # promoted onto not-value (3 + nSymbols)
    promoted = layer.check_promote(target_rows=[2, 3], top_k=4, min_concentration=0.5, min_weight=0.1)
    assert len(promoted) == 1
    assert promoted[0][0] == 2
    assert set(layer.reads(2)) >= {1, 3 + layer.nSymbols}

    # Make an entry dormant and verify MTM.demote_check cleans it up.
    place = layer.add_read(4, 6)
    layer.set_w(place, 1e-4)
    mtm = MediumTermMemory(capacity=8, n_vectors=16)
    removed = mtm.demote_check([layer], min_abs_weight=1e-3)
    assert removed[0] >= 1
    assert 6 not in layer.reads(4)
