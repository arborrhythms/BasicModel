"""Retained content selection, bilateral folds and unknown phase answers."""
import torch

from typing import NamedTuple
from Language import ModifierLayer


class Projection(NamedTuple):
    """Fixture for testing a head over supplied coordinates without a case bank."""
    codes: torch.Tensor
    weights: torch.Tensor
    test: torch.Tensor
    selected: torch.Tensor
    reference: torch.Tensor | None = None

    def select(self, test):
        return self._replace(test=torch.minimum(self.test, test), selected=torch.ones_like(self.selected))

    def fold(self, *, meaning_start):
        return ModifierLayer.restrict_members(self.codes[..., meaning_start:], self.weights,
                                              self.test[..., meaning_start:])

    def coverage(self, request, *, meaning_start):
        from IdentityRows import meet_ratios
        value = self.fold(meaning_start=meaning_start).unflatten(-1, (2, -1))
        _, fraction = meet_ratios(request[..., meaning_start:].unflatten(-1, (2, -1)), value)
        return torch.where(self.selected[..., None], fraction, 0.)


def view():
    # Three observed cases; each has its own positive and negative evidence.
    codes = torch.tensor([[[.2, .8, .1, .7],
                           [.6, .4, .5, .3],
                           [.9, .1, .8, .2]]], dtype=torch.float64)
    weights = torch.tensor([[[1., 0.], [1., .5], [1., 1.]]], dtype=torch.float64)
    return Projection(codes, weights, torch.ones(1, 4, dtype=torch.float64),
                    torch.zeros(1, dtype=torch.bool))


def test_repeated_content_selection_is_idempotent_and_stacks():
    cases = view()
    first = torch.tensor([[.5, .8, .4, .9]], dtype=torch.float64)
    second = torch.tensor([[.7, .3, .9, .1]], dtype=torch.float64)
    selected = cases.select(first)
    torch.testing.assert_close(selected.select(first).fold(meaning_start=0),
                               selected.fold(meaning_start=0), rtol=0, atol=0)
    torch.testing.assert_close(selected.select(second).fold(meaning_start=0),
                               cases.select(torch.minimum(first, second)).fold(meaning_start=0),
                               rtol=0, atol=0)
    torch.testing.assert_close(cases.test, torch.ones_like(cases.test), rtol=0, atol=0)


def test_fold_keeps_bilateral_evidence_and_retained_value_gradients():
    cases = view()
    cases.codes.requires_grad_()
    # With no positive evidence, negative evidence remains negative content;
    # it cannot become a signed vector or positive support.
    weights = cases.weights.clone()
    weights[..., 0] = 0.
    cases = cases._replace(weights=weights)
    result = cases.fold(meaning_start=0)
    torch.testing.assert_close(result[..., :2], torch.zeros_like(result[..., :2]), rtol=0, atol=0)
    torch.testing.assert_close(result[..., 2:], torch.tensor([[.7, 7/30]], dtype=torch.float64))
    result.sum().backward()
    assert cases.codes.grad[..., :2].count_nonzero() == 0
    assert cases.codes.grad[0, 1:, 2:].abs().sum() > 0


def test_no_selection_is_unknown_and_partial_content_cannot_certify_completion():
    cases = view()
    request = cases.fold(meaning_start=0)
    assert cases.coverage(request, meaning_start=0).count_nonzero() == 0
    selected = cases.select(torch.tensor([[.2, .2, .1, .1]], dtype=torch.float64))
    assert (selected.coverage(request, meaning_start=0) < 1.).all()
    torch.testing.assert_close(cases.select(cases.test).coverage(request, meaning_start=0),
                               torch.ones(1, 2, dtype=torch.float64))


def test_case_view_compiles_without_a_memory_reader():
    cases = view()
    def select(test):
        selected = cases.select(test)
        return selected.fold(meaning_start=0), selected.coverage(cases.fold(meaning_start=0), meaning_start=0)
    test = torch.tensor([[.5, .8, .4, .9]], dtype=torch.float64, requires_grad=True)
    actual = torch.compile(select, backend='aot_eager', fullgraph=True)(test)
    expected = select(test)
    for observed, wanted in zip(actual, expected):
        torch.testing.assert_close(observed, wanted, rtol=0, atol=0)
    actual[0].sum().backward()
    assert test.grad is not None and test.grad.abs().sum() > 0


def test_phase_question_uses_selected_content_and_never_the_event_clock(monkeypatch):
    import pytest
    from dataclasses import replace
    from test_modal_timelines import fixture, recording, close
    from Meaning import ConceptualMeaning
    from Queries import ThoughtLTMCapability
    from QueryWork import QueryWorkBudget
    f, action, modifier = fixture(monkeypatch)
    _, frame, row, _ = close(f, recording(f, ('change', ('lower_unary', 'subject'), 'move')),
        actions=(action, modifier), evidence=(.8, .2))
    token, entry = next(iter(f.cs.mtm.entries.items()))
    event = entry.events[0]
    # Two evidence lanes of half the concept's width (_D: 8 -> 16): the
    # first two wires of each lane, and the first wire of each.
    lane = f.cs.nDim // 2
    wanted = torch.zeros(2, lane); wanted[:, :2] = 1.; wanted = wanted.flatten()
    partial = torch.zeros(2, lane); partial[:, 0] = 1.; partial = partial.flatten()
    reader = ThoughtLTMCapability(store=lambda: f.store, equal=lambda a,b: 1., tau_id=.9)
    query_value = f.cs.mtm.value_of(token)
    def ask(content):
        from TimelineRead import phase_request
        question = replace(ConceptualMeaning.from_description(query_value), bindings={
            '_query_event': (token, event.verb, 0)})
        question = phase_request(question, content)
        return reader.truth_evidence(question, max_records=16, work=QueryWorkBudget(32))
    assert ask(wanted)['support_true'] == ask(wanted)['support_false'] == 0
    for witness in entry.events:
        f.cs.mtm.event(token, witness.occurrence, verb=witness.verb, role=0, when=2, case_value=partial)
    assert ask(wanted)['support_true'] == ask(wanted)['support_false'] == 0
    first = ask(partial)
    assert first['support_true'] == pytest.approx(.8) and first['support_false'] == pytest.approx(.2)
    for witness in entry.events:
        f.cs.mtm.event(token, witness.occurrence, verb=witness.verb, role=0, when=20000, case_value=partial)
    second = ask(partial)
    assert second['support_true'] == first['support_true'] and second['support_false'] == first['support_false']
    f.cs.mtm.forget(token)
    expired = ask(partial)
    assert expired['support_true'] == 0 and expired['incomplete'] == ('phase_history_expired',)


def test_phase_content_checkpoint_copies_and_rejects_invalid_values():
    from copy import deepcopy
    import pytest
    from test_modal_timelines import pool, address, same
    from Memory import MediumTermMemory
    p = pool()
    value = torch.full((8,), .3)
    p.event(address(1), address(2), verb=12, role=0, when=2, before=value, case_value=value)
    saved = p.state()
    restored = MediumTermMemory()
    restored.restore(saved)
    same(restored.state(), saved)
    value.zero_()
    assert restored.entries[address(1)].events[0].case_value.sum() > 0
    for bad_value in (torch.ones(7), torch.full((8,), 1.1), torch.full((8,), float('nan'))):
        invalid = deepcopy(saved)
        event = invalid['entries'][0]['timelines'][0][0]
        invalid['entries'][0]['timelines'] = (((*event[:-2], bad_value, event[-1]),),)
        before = restored.state()
        with pytest.raises(ValueError):
            restored.restore(invalid)
        same(restored.state(), before)
    for version in (5, 6):
        legacy = deepcopy(saved)
        legacy['version'] = version
        with pytest.raises(ValueError, match='transient pool version'):
            restored.restore(legacy)
        same(restored.state(), before)
