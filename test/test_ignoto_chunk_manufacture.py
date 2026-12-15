"""Unit and integration checks for ignoto residuals and demand-driven chunk manufacture."""
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from Ignoto import ChunkDemandQueue, ignoto_residual, part_cover_ignoto, surface_ignoto
from Models import BaseModel
from data import Data


def _early_student():
    config = Path(__file__).resolve().parents[1] / 'data' / 'MM_early.xml'
    model, _ = BaseModel.from_config(str(config), data=Data())
    model._tensor_peer_while_eager = True
    return model


@pytest.mark.parametrize('backend', ['aot_eager', 'inductor'])
def test_ignoto_residual_and_surface_adapter_fullgraph(backend):
    observed = torch.rand(2, 4, 2, requires_grad=True)
    explained = torch.rand(2, 4, 2, requires_grad=True)
    covered = torch.tensor([[True, True, False, True], [False, True, True, False]])

    def run(obs, exp, mask):
        reading = ignoto_residual(obs, exp, covered=mask, threshold=0.1)
        return reading.residual, reading.magnitude, reading.active

    expected = run(observed, explained, covered)
    compiled = torch.compile(run, fullgraph=True, backend=backend)
    actual = compiled(observed, explained, covered)
    for lhs, rhs in zip(actual, expected, strict=True):
        torch.testing.assert_close(lhs, rhs)

    # Uncovered positions carry zero residual and zero gradient.
    g_obs, g_exp = torch.autograd.grad(expected[0].sum(), (observed, explained))
    assert not g_obs[~covered].any() and not g_exp[~covered].any()
    positive = (observed.detach() > explained.detach()) & covered[..., None]
    if positive.any():
        assert (g_obs[positive] > 0).all()
        assert (g_exp[positive] < 0).all()

    readout = SimpleNamespace(observed=observed.detach(), imagined=explained.detach())
    adapted = surface_ignoto(readout, covered=covered, threshold=0.1)
    torch.testing.assert_close(adapted.residual, expected[0].detach())
    torch.testing.assert_close(adapted.magnitude, expected[1].detach())
    assert torch.equal(adapted.active, expected[2])


def test_part_cover_ignoto_detects_too_small_parts_and_truncation():
    counts = torch.tensor([[1, 2, 4, 10], [1, 3, 2, 0]])
    active = torch.tensor([[True, True, True, True], [False, True, False, True]])

    def run(tile_counts, mask):
        return part_cover_ignoto(tile_counts, mask, max_parts=8)

    residual, fragmented = run(counts, active)
    c_res, c_frag = torch.compile(run, fullgraph=True, backend='aot_eager')(counts, active)
    torch.testing.assert_close(c_res, residual)
    assert torch.equal(c_frag, fragmented)

    assert residual[0, 0].item() == 0.0 and not fragmented[0, 0]
    torch.testing.assert_close(residual[0, 1], torch.tensor(0.5))
    torch.testing.assert_close(residual[0, 2], torch.tensor(0.75))
    assert residual[0, 3].item() == 1.0 and fragmented[0, 3]
    assert not residual[1, 0].item() and not residual[1, 2].item() and not residual[1, 3].item()


def test_demand_gated_intersentence_manufacture_ignores_passive_frequency(monkeypatch):
    model = _early_student()
    try:
        ps = model.perceptualSpace
        identity = ps.percept_store.identity
        ps.chunk_demand.enabled = True
        threshold = int(ps.form_links.threshold)
        assert threshold >= 2
        delim_mask = torch.zeros(256, dtype=torch.bool)
        delim_mask[ord(' ')] = True
        monkeypatch.setattr(model.wholeSpace, 'delimiter_values', lambda device='cpu': delim_mask.to(device))

        needed = b'qux'
        passive = b'zep'
        below = b'low'
        delimited = b'q z'

        ps.percept_store.form_hits[needed] = threshold
        ps.percept_store.form_hits[passive] = threshold
        ps.percept_store.form_hits[below] = threshold
        ps.percept_store.form_hits[delimited] = threshold

        for _ in range(threshold):
            assert ps.record_chunk_need(needed, 0.6)
            assert not ps.record_chunk_need(below, 0.05)
            assert ps.record_chunk_need(delimited, 0.8)

        # Mid-sentence flush must manufacture nothing.
        model._open_sentence_slot = 0
        mid = ps.flush_pending_promotions()
        assert needed not in identity.word_rows
        assert passive not in identity.word_rows
        assert below not in identity.word_rows
        assert mid['inserted'] == 0 or not (set(identity.word_rows) & {needed, passive, below})

        # At intersentence boundary, only repeatedly needed valid runs manufacture chunks;
        # delimiter-crossing demand retires cleanly and passive runs keep no ephemeral seat.
        model._open_sentence_slot = None
        ps.flush_pending_promotions()
        assert needed in identity.word_rows
        assert not ps.chunk_demand.has_need(needed)
        assert passive not in identity.word_rows
        assert passive not in identity.basic._ephemeral_runs
        assert below not in identity.word_rows
        assert below not in identity.basic._ephemeral_runs
        assert delimited not in identity.word_rows
        assert not ps.chunk_demand.has_need(delimited)
    finally:
        model.End()


def test_default_mode_preserves_existing_passive_promotion():
    model = _early_student()
    try:
        ps = model.perceptualSpace
        identity = ps.percept_store.identity
        assert not ps.chunk_demand.enabled
        threshold = int(ps.form_links.threshold)
        run = b'vum'
        ps.percept_store.form_hits[run] = threshold
        model._open_sentence_slot = None
        ps.flush_pending_promotions()
        assert run in identity.word_rows
    finally:
        model.End()


def test_chunk_demand_queue_state_dict_roundtrip():
    queue = ChunkDemandQueue(threshold=4, min_ignoto=0.3, enabled=True)
    queue.record_spans((b'ab', b'cd', b'x'), (0.5, 0.1, 0.9))
    queue.record_need(b'ab', 0.7)
    restored = ChunkDemandQueue()
    restored.load_state_dict(queue.state_dict())
    assert restored.enabled is True
    assert restored.threshold == 4
    assert restored.min_ignoto == pytest.approx(0.3)
    assert restored.need_count(b'ab') == 2
    assert not restored.has_need(b'cd')
    assert not restored.has_need(b'x')
