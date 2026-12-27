from types import SimpleNamespace
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "bin") not in sys.path:
    sys.path.insert(0, str(ROOT / "bin"))

import Extension
from Models import BaseModel
from PartsOfSpeech import PartsOfSpeech
from Understanding import ConceptualField


def _stub_arguments():
    owner = SimpleNamespace(
        _concept_row_of=lambda cid: {10: 0, 11: 1, 12: 2}[cid],
        _observed_knowing=torch.zeros(2, 4, 2),
    )
    return SimpleNamespace(
        concepts={"noun_argin1": 11, "verb_argin1": 12},
        owner=owner,
    )


def test_occupied_field_does_not_accumulate_vacant_seats_when_resident(monkeypatch):
    monkeypatch.setattr(Extension, "_resident", lambda: True)
    arguments = _stub_arguments()

    concept_ids = torch.tensor([-1, -1, 10], dtype=torch.long)
    evidence = torch.zeros(3, 2, 1, 2)
    evidence[2, 0, 0] = torch.tensor([0.8, 0.2])
    where = torch.zeros(2, 1, 2)
    when = torch.zeros(2, 1, 2)
    field = ConceptualField(concept_ids, evidence, where, when, None)

    program = SimpleNamespace(
        word_extents=torch.tensor([[1.0, 2.0]]),
        symbol_when=None,
        leaf_evidence=torch.tensor([[0.6, 0.4]]),
    )
    occupied = {0: ("noun_argin1",)}

    for _ in range(20):
        field = PartsOfSpeech._occupied_field(
            arguments, field, program, [10], occupied, stream=0, preview=True
        )
        assert (field.concept_ids >= 0).all()
        assert len(field.concept_ids) <= 3
        assert torch.equal(field.concept_ids, torch.tensor([10, 11, 12]))

    # Existing live evidence at concept 10 and written evidence at concept 11 are kept.
    assert torch.allclose(field.evidence[0, 0, 0], torch.tensor([0.8, 0.2]))
    assert torch.allclose(field.evidence[1, 0, 1], torch.tensor([0.6, 0.4]))
    assert torch.allclose(field.evidence[2], torch.zeros_like(field.evidence[2]))


def test_collect_structural_extras_compacts_negative_knowing_seats():
    evidence = torch.zeros(5, 2, 1, 2)
    evidence[3, 0, 0] = torch.tensor([0.9, 0.1])
    evidence[4, 1, 0] = torch.tensor([0.3, 0.7])
    carrier = SimpleNamespace(
        _concept_activations=evidence,
        _concept_ids=torch.tensor([-1, -1, -1, 10, 12], dtype=torch.long),
        _concept_inventory_rows=torch.tensor([-1, -1, -1, 0, 2], dtype=torch.long),
        _concept_code_owner=0,
    )
    cs = SimpleNamespace(subspace=carrier)
    fake_model = SimpleNamespace(conceptualSpaces=[cs])

    extras = BaseModel._collect_structural_extras(fake_model)
    knowing = extras["conceptual_spaces"][0]["knowing"]

    assert torch.equal(knowing["ids"], torch.tensor([10, 12], dtype=torch.long))
    assert torch.equal(knowing["inventory_rows"], torch.tensor([0, 2], dtype=torch.long))
    assert knowing["evidence"].shape == (2, 2, 1, 2)
    assert torch.allclose(knowing["evidence"][0, 0, 0], torch.tensor([0.9, 0.1]))
    assert torch.allclose(knowing["evidence"][1, 1, 0], torch.tensor([0.3, 0.7]))
