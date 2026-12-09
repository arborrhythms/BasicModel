"""Parthood answered true or false with and without ``imagine`` (item 1.4;
Alec, 2026-12-07: "Can the network figure that out even without that, if we
asked it to output a true or false? Could it figure it out afterward? good
tests."; "the model should be able to learn parthood without a boolean by
having that projection at input. But again, test even without it").

The harness (:mod:`parthood_fixtures`): the lesson model reads eight words
until each is a basic percept of its own; a concept is a set of one to four
of them, held as an STM entry holds a look's percepts; the production
``imagine`` (:meth:`SentenceLooks.Looks._imagine`) lights the attended field
of each entry. The answer is a small readout the test defines, trained by
the answer's loss alone, never handed ``Ops.part`` or the sets. Each entry
is given a learned code of its own (what a network holds of an entry when it
does not read its percepts); ``imagine`` adds the two attended fields.

Arms, each over :data:`RUNS` independent runs with no fixed seed:
1. without ``imagine``: the codes alone;
2. with ``imagine`` from the start: the codes and the fields (and, to see
   what the projection carries on its own, the fields alone);
3. trained as arm 1, then given ``imagine`` and trained on.
A run's questions are balanced: every true pair (A a proper part of B) and
as many false ones, a third each reversed (B part of A), partly overlapping
and disjoint, so chance is one half. A quarter of the pairs of each kind is
held out; no held-out pair is asked in training.

Every threshold below is set from 40 runs of the same arms (two batches of
20, 2026-12-07): chance is 0.5, and each bound sits below the worst run seen
(or above the best) by the margin stated beside it.
"""
import statistics

import pytest
import torch

import parthood_fixtures as P

#: Independent runs of each arm in a test.
RUNS = 5
#: Steps of the answer's training in each phase.
STEPS = 600


@pytest.fixture(scope='module')
def world(tmp_path_factory):
    with pytest.MonkeyPatch.context() as monkeypatch:
        model, rows, _ = P.world_model(tmp_path_factory.mktemp('parthood'), monkeypatch)
        try:
            yield P.World(model, rows), model
        finally:
            model.End()


def readout(world, *, coded=True, imagining=False):
    result = P.Readout(len(world.concepts), world.fields.shape[1], coded=coded)
    result.imagining = imagining
    return result


def held_out(world, *, coded=True, imagining=False, split='split'):
    """Each run's ``(accuracy, graded error)`` on held-out questions of a
    readout trained :data:`STEPS` steps."""
    results = []
    for _ in range(RUNS):
        train, test = getattr(world, split)()
        answer = readout(world, coded=coded, imagining=imagining)
        P.train(answer, world, train, STEPS)
        results.append(P.measured(answer, world, test))
    return results


def accuracies(results):
    return [accuracy for accuracy, _ in results]


def test_imagine_lights_each_entry_at_its_own_words(world):
    """What ``imagine`` makes of an entry that holds word percepts is those
    percepts again: the attended field holds exactly the entry's words, at
    full activity, so ``Ops.part`` of two fields is the share of A's words
    in B. Where a readout can read an entry's own percepts, ``imagine``
    gives it nothing more; the arms below differ because the code a network
    holds of an entry is not its percepts. (The world's words are those
    whose entries ``imagine`` lights; see :func:`parthood_fixtures.world_model`
    for the word now and then left dark.)"""
    from Layers import Ops
    world, _ = world
    rows = world.rows
    for concept, field in zip(world.concepts, world.fields):
        held = torch.zeros_like(field, dtype=torch.bool)
        held[[rows[w] for w in concept]] = True
        assert torch.equal(field > .5, held), concept
        torch.testing.assert_close(field[held], torch.ones(len(concept)), atol=.02, rtol=0)
    pairs = world.kinds['partial'][:50] + world.kinds['true'][:50] + world.kinds['reverse'][:50]
    a, b = map(torch.tensor, zip(*pairs))
    shares = torch.tensor([len(set(world.concepts[i]) & set(world.concepts[j])) / len(world.concepts[i])
                           for i, j in pairs])
    torch.testing.assert_close(Ops.part(world.fields[a], world.fields[b], scalar=True), shares, atol=.02, rtol=0)


def test_the_harness_imagines_as_the_loop_does(world, monkeypatch):
    """The field the harness reads is the one the sentence loop lights: an
    ``imagine`` a round takes, recomputed from the same entry outside the
    loop, gives the same attended rows and activity."""
    from SentenceLooks import Looks
    from test_item14_tree_operators import supplied, buffers
    from test_item18_expect import read
    world, model = world
    original, seen = Looks._imagine, []

    def imagining(self, readings):
        result = original(self, readings)
        seen.append((tuple(r.clone() for r in readings), tuple(r.clone() for r in result)))
        return result
    monkeypatch.setattr(Looks, '_imagine', imagining)
    supplied(model, monkeypatch, ['imagine'])
    try:
        with torch.no_grad():
            read(model, ' '.join(P.WORDS[:3]))
    finally:
        model.End()
    (readings, (rows, activity)), = seen
    assert torch.equal(buffers[-1].percepts, rows)
    with torch.no_grad():
        again_rows, again_activity = Looks._imagine(P.looks_of(model), readings)
    assert torch.equal(again_rows, rows)
    torch.testing.assert_close(again_activity, activity)


def test_without_imagine_the_codes_answer_held_out_pairs_above_chance_but_not_all(world):
    """Arm 1. Learned from the answers alone, the codes carry enough of the
    order (a code's size, what it is part of) to answer held-out pairs well
    above chance, but not all of them. Seen over 40 runs: 0.75 to 0.83.
    Bounds: every run above 0.70 (chance 0.5; 0.045 under the worst run);
    the mean under 0.88 (0.05 over the best run)."""
    world, _ = world
    seen = accuracies(held_out(world))
    assert min(seen) > .70, seen
    assert statistics.mean(seen) < .88, seen


def test_without_imagine_a_concept_never_asked_about_is_near_chance(world):
    """Arm 1 on concepts no training question held: the codes of such a
    concept are untrained, and what is left is the other concept's code.
    Seen over 40 runs: 0.57 to 0.70, not reliably above chance. Bound:
    every run under 0.76 (0.065 over the best run)."""
    world, _ = world
    seen = accuracies(held_out(world, split='unseen_split'))
    assert max(seen) < .76, seen


def test_with_imagine_from_the_start_the_fields_alone_answer_held_out_pairs(world):
    """Arm 2, the attended fields alone: held-out pairs, and pairs of
    concepts no training question held, are answered nearly all right, and
    the answer's probability is nearer ``Ops.part`` than arm 1's. Seen over
    40 runs: 0.87 to 1.00 on held-out pairs, 0.85 to 1.00 on unseen
    concepts (a run now and then settles with partial and disjoint pairs
    half learned); graded error 0.15 to 0.32, mean 0.17, against arm 1's
    0.29 to 0.36.
    Bounds: every run above 0.80 (0.05 under the worst), the mean above
    0.90, and the mean graded error under 0.25, which no run of arm 1
    reached."""
    world, _ = world
    for split in ('split', 'unseen_split'):
        results = held_out(world, coded=False, imagining=True, split=split)
        seen = accuracies(results)
        assert min(seen) > .80 and statistics.mean(seen) > .90, (split, seen)
        assert statistics.mean(error for _, error in results) < .25, (split, results)


def test_with_imagine_beside_the_codes_the_answer_leans_on_the_codes(world):
    """Arm 2 as the network would hold it, codes and fields together, against
    arm 1 and the fields alone on the same split: it answers held-out pairs
    better than the codes alone, but far below the fields alone. The codes
    fit every training question first, and the field is learned only as far
    as the remaining loss asks. Seen over 40 paired runs: at least 0.013
    over arm 1 (means 0.034 and 0.044), and at least 0.054 under the fields
    alone (means 0.14 and 0.16). Bounds: the mean gain over arm 1 above 0.01; the mean shortfall
    from the fields alone above 0.05."""
    world, _ = world
    gains, shortfalls = [], []
    for _ in range(RUNS):
        train, test = world.split()
        answers = {}
        for name, coded, imagining in (('codes', True, False), ('both', True, True), ('fields', False, True)):
            answer = readout(world, coded=coded, imagining=imagining)
            P.train(answer, world, train, STEPS)
            answers[name] = P.measured(answer, world, test)[0]
        gains.append(answers['both'] - answers['codes'])
        shortfalls.append(answers['fields'] - answers['both'])
    assert statistics.mean(gains) > .01, gains
    assert statistics.mean(shortfalls) > .05, shortfalls


def test_given_imagine_after_training_without_it_the_answer_improves_slowly(world):
    """Arm 3. Trained as arm 1, then given the fields and trained on: every
    run's held-out accuracy rises, but slowly, since the training questions
    are already answered and little loss is left to teach the field. Seen
    over 40 runs: a rise of at least 0.010 over :data:`STEPS` steps
    (means 0.026 and 0.032); after 50 steps with the fields it stood behind
    arm 2's first 50 steps on the same split in every run (by 0.0015 to
    0.073, mean 0.028). Bounds: a rise in every run; behind arm 2 at 50 steps on the
    mean. Where it ends against arm 2 after :data:`STEPS` steps varied
    either way (-0.023 to 0.053) and is not asserted."""
    world, _ = world
    before, early, after, first = [], [], [], []
    for _ in range(RUNS):
        train, test = world.split()
        fresh = readout(world, imagining=True)
        P.train(fresh, world, train, 50)
        first.append(P.measured(fresh, world, test)[0])
        answer = readout(world)
        optimizer = P.train(answer, world, train, STEPS)
        before.append(P.measured(answer, world, test)[0])
        answer.imagining = True
        P.train(answer, world, train, 50, optimizer)
        early.append(P.measured(answer, world, test)[0])
        P.train(answer, world, train, STEPS - 50, optimizer)
        after.append(P.measured(answer, world, test)[0])
    assert all(b > a for a, b in zip(before, after)), (before, after)
    assert statistics.mean(f - e for f, e in zip(first, early)) > 0, (first, early)


@pytest.mark.parametrize('arm', ['withheld', 'from start', 'introduced later'])
def test_ordinary_chooser_answers_held_out_parthood_through_act(tmp_path, monkeypatch, arm):
    from Assessment import assess_math_examples
    from SentenceLooks import Looks
    from SyntheticMath import Example
    from pretrain_to_age import teach
    from taught_cut import install, taught_cut
    from test_item17_places import nominate
    from test_item18_expect import lesson

    rules = 'attend done enqueue next act dequeue think conceptualize visualize parts wholes cognize intersection union part'
    if arm == 'from start':
        rules += ' imagine'
    model = install(lesson(tmp_path, monkeypatch, rules), taught_cut())
    try:
        nominate(model, ('ab', 'cd', 'ef', 'part', 'yes', 'no'))
        def question(part, whole):
            return Example('parthood', f"{' '.join(part)} part {' '.join(whole)}",
                           'yes' if set(part) < set(whole) else 'no')

        train = [question(['ab'], ['ab', 'cd']), question(['ab', 'cd'], ['ab']),
                 question(['cd'], ['cd', 'ef']), question(['cd', 'ef'], ['cd'])]
        held = [question(['ef'], ['ab', 'ef']), question(['ab', 'ef'], ['ef'])]
        optimizer = model.getOptimizer(lr=.003)
        for epoch in range(4):
            if epoch == 2 and arm == 'introduced later':
                model.languageSpace.make_available('imagine')
            assert ('imagine' in model.languageSpace.enabled_tree_operators()) == (
                arm == 'from start' or arm == 'introduced later' and epoch >= 2)
            teach(model, train, optimizer)

        act = Looks._act
        painted = []
        def record_act(self, stm, acting, before):
            after = act(self, stm, acting, before)
            painted.append(int((after[-1] - before[-1]).sum()))
            return after
        monkeypatch.setattr(Looks, '_act', record_act)
        observations = []
        for case in held:
            painted.clear()
            record, = assess_math_examples(model, [case])
            observations.append((case.text, case.answer, record.get('returned'), sum(painted)))
        print(arm, observations)
        assert all(answer == expected and count > 0 for _, expected, answer, count in observations), observations
    finally:
        model.End()
