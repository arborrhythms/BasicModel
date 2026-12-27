"""One OA/FA contract at every sensory, cognitive and memory boundary."""
from dataclasses import replace

import pytest
import torch

from architecture import STATE_WIRES, WHEN_WIRES, WHERE_WIRES
from BasicPercepts import PerceptBank, PlaceEntries, stamp_bank_state, state_of
from CognitiveState import CognitiveState
from Extension import ConceptSet, Node
from GraphPump import gate
from Memory import STMChunks as C
from PerceptField import PerceptField
from SensoryField import SensoryField, combine_top_down, truth_lane_errors
from Understanding import ConceptualField


def bank():
    span = torch.tensor([[[0, 1]]])
    return PerceptBank((0,), torch.ones(1, 2), span, torch.zeros(1, 1, dtype=torch.long),
                       torch.zeros(1, 1), torch.zeros(1, 1, 2 + 2*(WHERE_WIRES+WHEN_WIRES)),
                       torch.tensor([[.75]]), span, span, width=2)


def carriers(oa):
    span = torch.tensor([[[0, 1]]])
    raw = stamp_bank_state(bank(), torch.tensor([[.4, .9]]))
    field = oa.unsqueeze(0)
    percept = PerceptField((0,), field, field, span, span, span)
    sensory = SensoryField(oa, torch.ones(1, 1), oa, torch.ones(1, 1))
    cognitive = CognitiveState.from_open(oa)
    concept = ConceptualField(torch.tensor([0]), field, span, span, None)
    live = torch.tensor([True])
    tree, index = C.deposit(C.empty(1, 2, 3), torch.ones(1, 3), live,
                            perception=oa[:, 0], truth=oa[:, 0].flip(-1))
    node = Node(ConceptSet(torch.tensor([0]), oa[0]))
    return {
        "bank": lambda f: stamp_bank_state(raw, f).state,
        "percept": lambda f: gate(percept, f, .5).state,
        "sensory": lambda f: sensory._replace(img_mean=f).state,
        "cognitive": lambda f: cognitive.with_symbols(f).state,
        "concept": lambda f: concept.with_changes(attention=f.unsqueeze(0)).state,
        "stm": lambda f: C.set_attention(tree, index, f[:, 0], live)[C.STATE][:, :1],
        "extension": lambda f: replace(node, attention=f[0]).state,
    }


@pytest.mark.parametrize("name", ["bank", "percept", "sensory", "cognitive", "concept", "stm", "extension"])
def test_independent_sources_and_derived_readings(name):
    oa = torch.tensor([[[.75, 0.]]])
    read = carriers(oa)[name]
    for fa in (torch.ones_like(oa), oa.flip(-1), oa):
        state = read(fa)
        assert state.shape[-1] == STATE_WIRES == 4
        observed, attention = state.reshape(1, 1, 4).split(2, -1)
        assert torch.equal(observed, oa) and torch.equal(attention, fa)
        errors = truth_lane_errors(observed, attention)
        if fa.eq(1).all():
            assert torch.equal(combine_top_down(observed, attention), oa)
        elif torch.equal(oa, fa):
            assert not errors.reconstruction_error.any() and not errors.luminosity_error.any()
            assert torch.equal(errors.luminosity, oa)
        else:
            assert errors.reconstruction_error.any() and errors.luminosity_error.any()


def test_repeated_stamps_retain_both_observed_poles_and_mask_padding():
    raw = stamp_bank_state(bank(), torch.ones(1, 2))
    wires = state_of(raw.table, raw.width)
    wires[..., 1, :] = torch.tensor([.625, .375])
    after = stamp_bank_state(raw, torch.tensor([[.25, .5]]))
    assert torch.equal(after.state, torch.tensor([[[.75, .625, .25, .5]]]))
    assert torch.equal(state_of(after.table, 2)[..., :2, :], wires[..., :2, :])
    empty = replace(bank(), span=torch.zeros(1, 1, 2, dtype=torch.long))
    assert not stamp_bank_state(empty, torch.ones(1, 2)).state.any()


def test_strict_salience_migration_preserves_both_parameter_lanes_and_origin():
    old = PlaceEntries(3, state_wires=2)
    current = PlaceEntries(3, state_wires=4)
    snapshot = old.state_dict()
    for key in ("state_entries", "state_begun"):
        snapshot[key].copy_(torch.arange(12).reshape(3, 4)/12)
    current.load_state_dict(snapshot, strict=True)
    for key in ("state_entries", "state_begun"):
        grouped = getattr(current, key).reshape(3, 2, 4)
        assert not grouped[..., :2].any()
        assert torch.equal(grouped[..., 2:].flatten(1), snapshot[key])
    snapshot["state_entries"] = torch.zeros(3, 6)
    with pytest.raises(RuntimeError, match="size mismatch"):
        current.load_state_dict(snapshot, strict=True)


def test_relational_truth_does_not_supply_perception():
    tree, _ = C.deposit(C.empty(1, 2, 3), torch.zeros(1, 3), torch.tensor([True]),
                        truth=torch.tensor([[1., 1.]]))
    assert tree[C.TRUTH][0, 0].eq(1).all()
    assert not tree[C.STATE][0, 0, :2].any()


def test_focus_keeps_the_original_observation_across_multiple_updates():
    oa = torch.tensor([[[[.875, .125], [.625, .375]]]])
    span = torch.tensor([[[0, 1], [1, 2]]])
    concept = ConceptualField(torch.tensor([0]), oa, span, span, None)
    dimmed = concept.scaled_at_locations(torch.tensor([[.5, .25]]))
    again = dimmed.scaled_at_locations(torch.tensor([[.25, .5]])).detached()
    assert torch.equal(again.state[..., :2], oa)
    assert torch.equal(again.state[..., 2:], oa * .125)
    percept = PerceptField((0,), oa, oa, span, span, span, reading=torch.tensor([[0, 1]]))
    dimmed = gate(percept, torch.tensor([[[.25, .75]]]), .5)
    again = gate(dimmed, torch.tensor([[[.75, .25]]]), .5).clone().select(0, 1)
    assert torch.equal(again.state[..., :2], oa[:, :, 1:])
    assert torch.equal(again.state[..., 2:], torch.tensor([[[[.75, .25]]]]))
