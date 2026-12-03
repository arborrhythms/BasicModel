"""Real phase boundaries for numeric configurations."""
from pathlib import Path
import pytest
import torch


def test_numeric_understanding_owns_evidence_across_next_forward():
    from recon_bench import _build_model
    model, *_ = _build_model('data/MM_xor.xml')
    values = torch.tensor([[0.,0.],[0.,1.],[1.,0.],[1.,1.]]).unsqueeze(-1)
    # An input is put back once its places are known: it is presented as
    # often as nominates a place's row.
    for _ in range(model._concept_owner().concept_mint_count):
        model.forward(values)
    first = model.understand(values)
    # Within its sentence the understanding puts its input back (a put-back,
    # to within four float steps).
    restored, _ = model.reverseReconstruct(first)
    torch.testing.assert_close(restored, values, rtol=4 * torch.finfo(values.dtype).eps, atol=0)
    # It owns its evidence: the field it holds is its own, so the next
    # forward, which reads another input and may admit percepts and entries,
    # leaves every tensor of it as it was. (Its reconstruction after that
    # forward goes through the weights as they then are, and is not certified
    # to be the same: after the sentence, what later sentences admit may
    # reconstruct it otherwise.)
    from dataclasses import fields
    field = first.reconstruction_carriers['field']
    held = {f.name: getattr(field, f.name) for f in fields(field) if torch.is_tensor(getattr(field, f.name))}
    kept = {name: value.detach().clone() for name, value in held.items()}
    assert {'concept_ids', 'evidence', 'percepts'} <= kept.keys()
    model.forward(values * .5)
    assert first.reconstruction_carriers['field'] is field
    for name, value in kept.items():
        assert torch.equal(getattr(field, name).detach(), value), name
    again, _ = model.reverseReconstruct(first)
    assert again.shape == values.shape and torch.isfinite(again).all()
