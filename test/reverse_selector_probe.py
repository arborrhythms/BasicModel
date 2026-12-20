"""CPU mechanism experiment for item 1.25. From basicmodel, use PYTHONPATH=bin:test:.. ."""
from unittest.mock import patch

import torch
from pytest import MonkeyPatch

import Salience
from FieldProjection import close
from symbol_fixtures import only_stated, readable, weigh
from test_cs_sparse_weights import _cs, _mint_row
from test_item14_unit_delay import _keyed
from test_open_attend import _order_zero


@torch.no_grad()
def run():
    owner = _cs(nS=64, order=2)
    store = owner._concept_allocator.layer(0)
    # Percept seats 0..3 stand for two nouns and two verbs. Order-one seats
    # receive the current noun and the delayed verb in separate coordinates.
    basic = [_mint_row(owner, 0, 9001 + i) for i in range(4)]
    upper = [_mint_row(owner, 1, 9101 + i) for i in range(4)]
    readable(owner, *basic)
    _order_zero(owner, *((row, i, 1.) for i, row in enumerate(basic)))
    for i, row in enumerate(upper):
        add = owner.add_concept_edge if i < 2 else owner.link_delayed_concept
        weigh(owner, add(row, basic[i]), 1.)
    only_stated(store, *upper)
    owner.prepare_delay(1, torch.device('cpu'))
    labels = ('Alec', 'Bea', 'exercises', 'rests')
    events = {}
    for noun in range(2):
        for verb in (2, 3):
            owner._concept_delay_previous.zero_()
            owner._concept_delay_previous[basic[verb], 0, 0] = .8
            given = torch.zeros(8, 1, 1, 2)
            given[noun, 0, 0, 0] = .8
            high = close(owner, basic + upper, given)[4:]
            assert high[noun].max() > 0 and high[verb].max() > 0
            assert torch.count_nonzero(high) == 2
            event = torch.zeros(owner.nVectors, 1, 1, 2)
            event[upper] = high
            events[noun, verb] = event
    owner._concept_delay_previous.zero_()
    # Capture the inverse Sigma's proposed change on delayed columns before
    # Salience.descend_orders filters them from the current-time Pi projection.
    sigma = store.sigma_of(upper[0])[1]
    method = 'back_sparse' if sigma.negation.scale else 'back_lanes'
    inverse = getattr(sigma, method)
    reconstructed, traces = {}, {}
    for key, event in events.items():
        trace = torch.zeros_like(event)

        def capture(*args):
            columns, values = inverse(*args)
            for column, value in zip(columns.tolist(), values):
                source = store.delayed_of_column(column)
                if source is not None:
                    if sigma.negation.scale:
                        value = torch.stack((value.clamp_min(0), (-value).clamp_min(0)), -1)
                    trace[source] += value
            return columns, values

        with patch.object(sigma, method, capture):
            reconstructed[key] = Salience.reverse(owner, event, list(range(4)), charted=True).flatten()
        traces[key] = trace

    def winner(scores, offset):
        if scores.max() <= 0 or scores.eq(scores.max()).sum() != 1:
            return 'undetermined'
        return labels[offset + int(scores.argmax())]

    for (noun, verb), first in reconstructed.items():
        key = noun, verb
        other = noun, 5 - verb
        print(labels[noun], labels[verb], 'first', first.tolist())
        for arm, trace in (('intact', traces[key]), ('cleared', torch.zeros_like(traces[key])),
                           ('exchanged', traces[other])):
            scores = Salience.reverse(owner, trace, list(range(4)), charted=True).flatten()
            print(arm, winner(first[:2], 0), winner(scores[2:], 2), scores[2:].tolist())

    # Two surface descriptions deliberately denote exactly the same event.
    # Give each the same prior and withhold the surface form from generation.
    forms = ('Alec exercises', 'Alec works out')
    alternatives = [events[0, 2].clone() for _ in forms]
    replay_cost = torch.stack([(candidate - events[0, 2]).square().mean()
                               for candidate in alternatives])
    print('wording control', dict(zip(forms, replay_cost.tolist())),
          'minimizers', int((replay_cost == replay_cost.min()).sum()))


@torch.no_grad()
def wording_probe():
    """Voice is the only retained surface cue. Decode both participants from the event."""
    from ExtendPrototype import RoleSubspaces, TransitiveVerbOp

    names = ('Alec', 'Bea')
    # Distinct two-lane intensions; the same lexicon is used for both roles.
    lexicon = torch.tensor([[[.8, .2], [.2, .8]], [[.2, .8], [.8, .2]]])
    helps = TransitiveVerbOp(2, RoleSubspaces(2))

    def parse(text):
        words = text.split()
        if len(words) == 3 and words[1] == 'helps':
            agent, patient, passive = words[0], words[2], False
        elif len(words) == 5 and words[1:4] == ['is', 'helped', 'by']:
            patient, agent, passive = words[0], words[4], True
        else:
            raise ValueError(text)
        return helps.compose(lexicon[names.index(agent)], lexicon[names.index(patient)]), passive

    def name_of(point):
        distance = (lexicon - point).square().mean((1, 2))
        return names[int(distance.argmin())]

    def render(event, passive):
        agent, patient = map(name_of, helps.generate(event))
        return f'{patient} is helped by {agent}' if passive else f'{agent} helps {patient}'

    inputs = ('Alec helps Bea', 'Bea is helped by Alec', 'Bea helps Alec')
    events = [parse(text)[0] for text in inputs]
    # Replay error is directional: swapping the participants changes the event.
    reversal_error = (events[0] - events[2]).square().mean().item()
    torch.testing.assert_close(events[0], events[1], rtol=0, atol=0)
    assert reversal_error > 0
    print('role reversal event MSE', reversal_error)
    for retain_voice in (False, True):
        exact = 0
        for text in inputs:
            event, passive = parse(text)
            generated = render(event, retain_voice and passive)
            replay, _ = parse(generated)
            error = (replay - event).square().mean().item()
            print(dict(input=text, retain_voice=retain_voice, generated=generated,
                       event_replay_mse=error, exact=generated == text))
            assert error == 0.
            exact += generated == text
        assert exact == (3 if retain_voice else 2)


def learned_probe():
    """Read a held-out participant and a change from the prototype's learned descent."""
    from ExtendPrototype import (
        ConceptualWorld, INTRANSITIVE_VERBS, train_hierarchy,
        train_intransitive_verbs, train_temporal_verb_extension,
    )

    world = ConceptualWorld()
    verbs = INTRANSITIVE_VERBS
    hierarchy, data = train_hierarchy(world, held_out_noun='unicorn', held_out_verbs=verbs)
    actions = train_intransitive_verbs(hierarchy, world, data)
    temporal = train_temporal_verb_extension(hierarchy, data)
    with torch.no_grad():
        # All candidate noun baselines have the same initial posture. Decode the
        # participant from the complete descent; no identity slice or parse is given.
        baseline = torch.stack([world.basic_state(n, 'rest_before') for n in world.noun_names])
        before, _ = hierarchy.encode(baseline)
        target = world.noun_names.index('unicorn')
        mapped = torch.stack([actions[v].compose(before[target]) for v in verbs])
        observed, _ = hierarchy.encode(torch.stack([world.basic_state('unicorn', v) for v in verbs]))
        for source, events in [('mapped', mapped), ('observed', observed)]:
            decoded = hierarchy.extend(events).basic
            nouns = torch.cdist(decoded.flatten(1), baseline.flatten(1)).argmin(1)
            # Experimental trace: what the first descent reconstructed beyond
            # the recovered participant's baseline. This is an inferred change,
            # distinct from an activation saved by the recurrent selector.
            delta = decoded - baseline[nouns]
            labels = torch.arange(len(verbs))
            other = labels.roll(1)
            for arm, change, expected in [('intact', delta, labels),
                                          ('cleared', torch.zeros_like(delta), labels),
                                          ('exchanged', delta[other], other)]:
                reconstructed, _ = hierarchy.encode((baseline[nouns] + change).clamp(0, 1))
                predictions = temporal(before[nouns], reconstructed).argmax(-1)
                replay = torch.stack([actions[verbs[v]].compose(before[n])
                                      for n, v in zip(nouns.tolist(), predictions.tolist())])
                # Compare to the event this wordline now describes.
                replay_error = (replay - events[expected]).square().mean().item()
                print(source, arm, 'nouns', int((nouns == target).sum()), 'verbs',
                      [verbs[v] for v in predictions.tolist()], 'correct',
                      int((predictions == expected).sum()), 'replay_mse', replay_error)


if __name__ == '__main__':
    with MonkeyPatch.context() as monkeypatch:
        _keyed(monkeypatch)
        run()
    wording_probe()
    torch.set_num_threads(1)
    for trial in range(3):
        print('learned probe trial', trial, flush=True)
        learned_probe()
