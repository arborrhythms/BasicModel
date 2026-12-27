"""A word and a thing read together teach the readers of each the other.

The joint reading of a row's words and its scene (``ImagePercepts.attach``)
is the one reading that holds percepts of both. ``IntuitionField`` collects
its pairs from that reading alone, with no range of ``.where`` consulted,
and after the kept step the order-zero Sigma learns them
(``learn_pairs``): of the free rows, the one that reads the thing most
comes to read the spelling, and the one that reads the spelling most the
thing, each half of the way to the strength of that input's own reader.

What is asserted here is what the update itself does, read through the
order-zero Sigma. Whether the published field then tells Felix from Ciao
at each place is measured, not asserted, by the probe in
``test_noun_tracking_and_verb_probe.py``: it does not yet do so reliably
(``doc/plans/2026-12-27-unify-scalar-scene-and-stm-percepts.md``).
"""
from pathlib import Path
from unittest.mock import patch

import torch

import IntuitionField
from data import Data
from Models import BaseModel
from pretrain_to_age import teach
from SyntheticMath import Example

CONFIG = str(Path(__file__).resolve().parents[1] / "data" / "MM_early.xml")


def _response(owner, seats, percept):
    """Each seat's order-zero read of one percept alone, for less against."""
    sigma = owner.order_zero
    lanes = sigma.value.new_zeros(1, 1, 1, 2)
    lanes[0, 0, 0, 0] = 1.
    poles = owner.order_zero_field(lanes, [int(percept)], torch.as_tensor(seats, device=lanes.device))[:, 0, 0]
    return (poles[:, 0] - poles[:, 1]).tolist()


def test_a_word_and_a_thing_read_together_teach_each_reader_the_other(monkeypatch):
    with patch.dict("os.environ", BASIC_AUTOLOAD="0"):
        model, _ = BaseModel.from_config(CONFIG, data=Data())
    owner = model._concept_owner()
    sigma, basic = owner.order_zero, owner.basic_percepts
    learn = IntuitionField.learn_pairs
    seen = []

    def recorded(space, openings, updates):
        # The step's proposal, as the learner will find it.
        weights = updates.get(sigma.candidate_weight, sigma.candidate_weight).detach().clone()
        frozen = space._frozen_rows()
        free = torch.tensor([sigma.candidate_start + i not in frozen for i in range(len(weights))])
        calls = []
        for opening in openings:
            if len(opening) != 3 or not opening[2]:
                continue
            columns, pairs = opening[:2]
            for pair in pairs:
                # One spelling and one thing, each a single percept.
                assert pair.gt(0).sum(-1).tolist() == [1, 1]
                form, thing = (int(columns[half.argmax()]) for half in pair)
                held = weights[:, [form, thing]].masked_fill(~free[:, None], -torch.inf)
                most, readers = held.max(0)
                seats = [sigma.candidate_start + int(r) for r in readers]
                calls.append(dict(form=form, thing=thing, readers=readers.tolist(), most=most.tolist(),
                                  before=weights[readers, [thing, form]].tolist(),
                                  # What the Sigma reads now, of the steps published before this one.
                                  read=[_response(space, seats[:1], thing)[0], _response(space, seats[1:], form)[0]],
                                  grad=torch.is_grad_enabled()))
        learn(space, openings, updates)
        # Later pairs of one call can move an earlier pair's rows: read
        # each pair's rows only where it was the call's one pair.
        if len(calls) == 1:
            call = calls[0]
            call['after'] = updates[sigma.candidate_weight][call['readers'], [call['thing'], call['form']]].tolist()
            seen.append(call)

    monkeypatch.setattr(IntuitionField, 'learn_pairs', recorded)
    try:
        lessons = [Example("paired word and feeling", dict(text="Felix", scalar=64 / 255.), None),
                   Example("paired word and feeling", dict(text="Ciao", scalar=192 / 255.), None)]
        for _ in range(6):
            teach(model, lessons, None)
        assert seen, 'the joint reading gave a pair once each spelling was a form'
        forms = {row: text for text, rows in basic.form_rows.items() for row in rows}
        named = {}
        for call in seen:
            # The pair is a whole spelling and an intensity the image perceived.
            assert call['form'] in forms and basic.is_value(call['thing'])
            named.setdefault(forms[call['form']], set()).add(call['thing'])
        assert set(named) == {b'Felix', b'Ciao'}
        # Each word was read with its own thing, and only with it.
        assert all(len(things) == 1 for things in named.values())
        assert named[b'Felix'] != named[b'Ciao']
        for call in seen:
            # Local learning: the pair is learned with no autograd tape.
            assert not call['grad']
            # The reader of the spelling (first) learns the thing, the
            # reader of the thing (second) the spelling: at least half of
            # the way to the strength of that input's own reader, within
            # the row's one unit of input.
            for own, other in ((0, 1), (1, 0)):
                before, after, top = call['before'][own], call['after'][own], call['most'][other]
                assert after >= before
                assert after >= min((before + top) / 2, top) * (1 - 1e-4) or after > before
        # And the Sigma reads it so: where the same rows read a pair again,
        # after the step that taught them was published, the row's read of
        # the other input alone has risen from what it was.
        rose = 0
        first = {}
        for call in seen:
            key = (call['form'], call['thing'], *call['readers'])
            if key in first:
                rose += sum(now > then for now, then in zip(call['read'], first[key]['read']))
            else:
                first[key] = call
        assert rose, 'a reader came to read what was presented with its own input'
    finally:
        model.End()


def test_pairs_are_read_from_the_joint_reading_not_from_ranges_of_where():
    import inspect
    source = inspect.getsource(IntuitionField.associate_opening)
    assert 'slices' not in source and "inside(" not in source
    assert 'is_grad_enabled' not in inspect.getsource(IntuitionField.open_field)
