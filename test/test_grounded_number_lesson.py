"""Explicit naming supplies premises at close. The exam supplies only a cue."""
from types import SimpleNamespace

import pytest
import torch

from verify_number_naming import clean_controls


def test_the_attended_thing_is_the_one_at_the_place_attention_took():
    # The things of an opening differ in where they are. An observed zero is
    # a pixel seen dark, with a native row like any other. Among several the
    # one attended is the one at the place attention took; with no place
    # taken, or no thing, there is none.
    from PerceptCollections import attended, hold, things
    model = SimpleNamespace()
    hold(model, {0: ({'percept': 2, 'where': 5},), 1: ({'percept': 4, 'where': 5},),
                 2: ({'percept': 1, 'where': 5}, {'percept': 3, 'where': 9})},
         attended={0: 5, 2: 9})
    assert [len(things(model, i)) for i in range(4)] == [1, 1, 2, 0]
    assert [None if (thing := attended(model, i)) is None else thing['percept']
            for i in range(4)] == [2, None, 3, None]
    hold(model)
    assert things(model, 0) == () and attended(model, 0) is None


def test_novel_admission_during_assessment_fails_the_control():
    control = {'feeling to word': {'passed': 0}, 'word to feeling': {'passed': 0},
               'admitted': [], 'admitted_after': []}
    assert clean_controls(control)
    control['admitted_after'].append('unheard')
    assert not clean_controls(control)


def test_explicit_grounding_survives_sleep_and_reload(tmp_path):
    from probe_concept_movement import student
    from SyntheticMath import Example
    from pretrain_to_age import teach, save_checkpoint
    from PerceptCollections import members
    cases = [Example('paired word and feeling', dict(text=name, scalar=value), None)
             for name, value in [('oak', 0.), ('elm', .5)]]
    config = 'data/MM_early.xml'
    model = student(config, None)
    path = tmp_path / 'grounded.ckpt'

    def check():
        owner = model._concept_owner()
        rows = []
        for case in cases:
            word = owner.interpret.word_for_form(case.text['text'])
            obj, = owner.definitions.objects(word)
            assert owner.definitions.words(obj) == (word,)
            # The feeling the object was witnessed as: sleep grounds a name
            # in an existing symbol and its MTM binding (449bc241eb), and
            # brings no new concept for it.
            row, = members(owner, obj)
            rows.append(row)
        # Zero is the first level of the alphabet, a value's row like the
        # other; each is given back as the level it fell to.
        basic = owner.basic_percepts
        assert all(basic.is_value(row) for row in rows)
        torch.testing.assert_close(basic.felt(rows[::-1]).float().cpu(), torch.tensor([.5, 0.]), atol=.5 / 255, rtol=0)
        torch.testing.assert_close(basic.felt(rows).float().cpu(), torch.tensor([0., .5]), atol=.5 / 255, rtol=0)
        assert owner.interpret.word_for_form('ash') is None
        return rows

    try:
        # A word is a unit of the stem once its form has recurred as often
        # as the stem asks of any form (``chunkPromotionThreshold``); sleep
        # names the feeling it was witnessed with only then.
        for _ in range(model.perceptualSpace.chunk_promotion_threshold):
            teach(model, cases, None)
        expected = check()
        save_checkpoint(model, path)
    finally:
        model.End()
    model = student(config, path)
    try:
        assert check() == expected
    finally:
        model.End()


@pytest.mark.parametrize('sigma_pi', (False, True), ids=('linear', 'sigma_pi'))
def test_review_migrates_the_legacy_aperture_once_without_tying_parameters(sigma_pi):
    from LookNetwork import LookNetwork
    from chooser_fixtures import module_weights
    from pretrain_to_age import begin_review
    reader = LookNetwork(rows=4, width=4, concept_dim=0, stack=(0, 0), sigma_pi=sigma_pi)

    def top(head):
        # The linear head's weight, or the Sigma weight of the Sigma/Pi
        # head's zero-start last stage.
        return head.stages[-1].sigma.weight if sigma_pi else head.weight

    model = SimpleNamespace(inputSpace=SimpleNamespace(look_network=reader), _legacy_state_gate=True)
    opt = torch.optim.Adam(reader.parameters())
    with torch.no_grad():
        top(reader.ask).fill_(.5)
    for weight in module_weights(reader.ask_against):
        opt.state[weight]['step'] = torch.tensor(1.)
    begin_review(model, opt)
    assert not model._legacy_state_gate
    for against, sought in zip(module_weights(reader.ask_against), module_weights(reader.ask), strict=True):
        assert torch.equal(against, sought)
        assert against not in opt.state
    with torch.no_grad():
        top(reader.ask_against).zero_()
    begin_review(model, opt)
    assert not top(reader.ask_against).any() and top(reader.ask).all()


def test_lexical_review_preserves_the_reader_and_releases_its_scope():
    """Vocabulary review publishes local proposals for the motor's selection
    alone; the reader's proposals wait, and are published again afterwards."""
    from LocalLearning import LocalLearningSession
    from SyntheticMath import lexical_practice

    class Motor(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.selection = torch.nn.Parameter(torch.ones(2))

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.reader = torch.nn.Parameter(torch.ones(2))
            self.outputSpace = torch.nn.Module()
            self.outputSpace.motor_network = Motor()

    model = Model()
    reader, selection = model.reader, model.outputSpace.motor_network.selection
    session = LocalLearningSession(model, lr=.125)

    def step():
        session.clear()
        session.answer(reader, -torch.ones(2))
        session.answer(selection, -torch.ones(2))
        session.commit()

    step()
    assert torch.equal(reader, selection) and (reader < 1).all()
    before = reader.detach().clone()
    with lexical_practice(model, session):
        assert session.only is selection
        step()
        assert torch.equal(reader, before)
        assert (selection < reader).all()
    assert session.only is None
    step()
    assert (reader < before).all()
