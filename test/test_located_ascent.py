"""Spatial selection must preserve repeated occurrences inside one extent."""
import torch
from types import SimpleNamespace as NS

from Spaces import ConceptualSpace


def test_where_changes_the_winning_occurrence_without_changing_what():
    from BasicPercepts import occurrence_gate
    e = torch.ones(1, 1, 2, 2)
    field = NS(values=e, events=e)
    expected = torch.ones(1, 1, 2)
    rows = torch.tensor([2])
    live = torch.ones(1, 2, dtype=torch.bool)
    for i in (0, 1):
        location = torch.zeros(1, 2, 2)
        location[:, i] = 1
        evidence = occurrence_gate(field.values, expected, location, 1.)
        peak = ConceptualSpace.strongest_concept(evidence, rows, rows, live, 3)
        assert peak.place.item() == i and peak.row.item() == 2
        assert torch.equal(peak.evidence[0], torch.ones(2))


def test_consuming_a_part_preserves_adjacent_occurrences_and_blocks_overlap():
    from BasicPercepts import consume
    spans = torch.tensor([[[0, 1], [1, 2], [2, 3], [3, 4], [4, 5], [0, 5], [2, 4]]])
    bank = NS(span=spans, token=torch.zeros(1, 7, dtype=torch.long))
    own = torch.ones(1, 7)
    on = torch.tensor([True])
    next_own, complete = consume(bank, own, torch.tensor([3]), on)
    assert not complete.item()
    assert next_own.tolist() == [[1, 1, 1, 0, 1, 0, 0]]
    assert torch.equal(consume(bank, own, torch.tensor([-1]), ~on)[0], own)
    assert consume(bank, own, torch.tensor([5]), on)[1].item()


def test_concept_and_span_stay_together_when_grammar_has_only_one_slot():
    from BasicPercepts import occurrence_gate
    live = torch.tensor([[True]])
    parent = torch.tensor([[0, 0, 0]])
    spans = torch.tensor([[[0, 1], [1, 2], [0, 2]]])
    wires = torch.tensor([[[1., 0.], [0., 1.], [1., 0.]]])
    # Both concepts occur inside one reading. The final extent carries
    # activity from the parts but lacks a witness for that whole.
    raw = torch.tensor([[[[1., 0.], [0., 0.], [1., 0.]]],
                        [[[0., 0.], [0., 1.], [0., 1.]]]])
    rows = torch.tensor([3, 5])
    cs = NS(strongest_concept=ConceptualSpace.strongest_concept, nVectors=6)
    for index in (0, 1):
        what = torch.eye(2)[index, :, None, None].expand(2, 1, 2)
        evidence = occurrence_gate(raw, what, torch.ones(1, 3, 2), 1.)
        events = evidence.clone()
        events[:, :, 2] = 0
        sensory = NS(reading=parent, values=evidence, events=events)
        field = NS(evidence=evidence, concept_ids=rows + 10, where=spans, wires=wires)
        peak = ConceptualSpace.select_concept(cs, field, rows, sensory, live, located=True)
        assert peak.place.item() == 0 and peak.occurrence.item() == index
        assert peak.identity.item() == rows[index].item() + 10
        assert torch.equal(peak.where, wires[:, index])
        assert torch.equal(peak.span, spans[:, index])
