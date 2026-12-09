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
    # Salience.above filters them from the current-time Pi projection.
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
    torch.set_num_threads(1)
    for seed in range(3):
        torch.manual_seed(seed)
        print('learned probe seed', seed, flush=True)
        learned_probe()
