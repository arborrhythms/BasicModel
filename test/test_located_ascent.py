"""Spatial selection must preserve repeated occurrences inside one extent."""
import torch
from types import SimpleNamespace as NS

from Spaces import ConceptualSpace


def test_where_changes_the_winning_occurrence_without_changing_what():
    from OrderZero import PerceptPi
    e = torch.ones(1, 1, 2, 2)
    field = NS(values=e, events=e)
    expected = torch.ones(1, 1, 2)
    rows = torch.tensor([2])
    live = torch.ones(1, 2, dtype=torch.bool)
    for i in (0, 1):
        location = torch.zeros(1, 2, 2)
        location[:, i] = 1
        pi = PerceptPi(torch.eye(1), torch.eye(2))
        focus = pi.reverse(expected, location.transpose(0, 1))
        evidence = pi(field.values, torch.eye(2)[None], focus, 1.)
        peak = ConceptualSpace.strongest_concept(evidence, rows, rows, live, 3)
        assert peak.place.item() == i and peak.row.item() == 2
        assert torch.equal(peak.evidence[0], torch.ones(2))


def test_consuming_a_part_preserves_adjacent_occurrences_and_blocks_overlap():
    from BasicPercepts import release
    spans = torch.tensor([[[0, 1], [1, 2], [2, 3], [3, 4], [4, 5], [0, 5], [2, 4]]])
    bank = NS(span=spans, surface_width=5, token=torch.zeros(1, 7, dtype=torch.long))
    own = torch.ones(1, 7)
    on = torch.tensor([True])
    next_own, complete = release(bank, own, torch.tensor([3]), on)
    assert not complete.item()
    assert next_own.tolist() == [[1, 1, 1, 0, 1, 0, 0]]
    assert torch.equal(release(bank, own, torch.tensor([-1]), ~on)[0], own)
    assert release(bank, own, torch.tensor([5]), on)[1].item()


def test_concept_and_span_stay_together_when_grammar_has_only_one_slot():
    from OrderZero import PerceptPi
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
        pi = PerceptPi(torch.eye(2), torch.eye(3))
        focus = pi.reverse(what, torch.ones(3, 1, 2))
        evidence = pi(raw, torch.eye(3)[None], focus, 1.)
        events = evidence.clone()
        events[:, :, 2] = 0
        sensory = NS(reading=parent, values=evidence, events=events)
        field = NS(evidence=evidence, concept_ids=rows + 10, where=spans, wires=wires)
        peak = ConceptualSpace.select_concept(cs, field, rows, sensory, live, located=True)
        assert peak.place.item() == 0 and peak.occurrence.item() == index
        assert peak.identity.item() == rows[index].item() + 10
        assert torch.equal(peak.where, wires[:, index])
        assert torch.equal(peak.span, spans[:, index])


def test_inverse_pi_recovers_factors_before_joint_sensory_product():
    from OrderZero import PerceptPi
    # y0 = x0*x1, y1 = x1. The way back has to divide, not transpose.
    pi = PerceptPi(torch.tensor([[1., 1.], [0., 1.]]), torch.eye(2))
    what = torch.tensor([.125, .5])[:, None, None].expand(-1, 1, 2)
    where = torch.tensor([.2, .8])[:, None, None].expand_as(what)
    focus = pi.reverse(what, where)
    torch.testing.assert_close(focus[0][:, 0, 0], torch.tensor([.25, .5]))
    raw = torch.ones(2, 1, 2, 2)
    joint = pi(raw, torch.eye(2)[None], focus, 1.)
    torch.testing.assert_close(joint, what[:, :, None] * where.transpose(0, 1)[None])
    assert torch.equal(pi(raw, torch.eye(2)[None], focus, 0.), raw)


def test_place_only_request_leaves_content_open_and_converse():
    from OrderZero import PerceptPi
    content = torch.tensor([[1., 0.], [0., 1.], [0., 0.], [0., 0.]])
    places = content.roll(2, 0)
    graph = PerceptPi(content, places)
    raw = torch.ones(4, 1, 2, 2)
    for column in (0, 2):
        request = torch.eye(4)[column, :, None, None].expand(4, 1, 2)
        focus = graph.reverse(request, request)
        result = graph(raw, torch.eye(2)[None], focus, 1.)[:2, 0]
        wanted = torch.zeros_like(result)
        if column == 0:
            wanted[0] = 1
        else:
            wanted[:, 0] = 1
        torch.testing.assert_close(result, wanted)


def test_whole_preserves_all_its_parts_in_the_muxed_content():
    from PerceptField import PerceptField
    spans = torch.tensor([[[0, 1], [1, 2], [0, 2], [2, 4]]])
    events = torch.tensor([[1., 0., 1., 0.], [0., 1., 1., 0.],
                           [0., 0., 1., 1.]])[:, None, :, None].expand(-1, 1, -1, 2)
    field = PerceptField((), events, events, spans, spans, spans, codes=torch.eye(3))
    assert torch.equal(field.active_what()[0], events[:, 0, :, 0].T)
    assert torch.equal(field.active_what()[0, 2], torch.ones(3))
