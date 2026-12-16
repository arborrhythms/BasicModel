"""Explicit naming supplies premises at close. The exam supplies only a cue."""
from types import SimpleNamespace

import torch

from ScalarPercepts import observed_atom
from verify_number_naming import clean_controls


def test_observed_zero_has_a_place_and_an_absent_input_has_none():
    model = SimpleNamespace(_scalar_empty={0: 2}, _scalar_present={1: {'percept': 4}})
    assert [observed_atom(model, i) for i in range(3)] == [2, 4, None]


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
    from ScalarPercepts import motor_levels, place_row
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
            row, = owner.concept_percepts(owner.symbol_seat(obj))
            rows.append(row)
        assert rows[0] == place_row(owner)
        torch.testing.assert_close(motor_levels(owner, rows[::-1]).float(), torch.tensor([.5, 0.]))
        torch.testing.assert_close(motor_levels(owner, rows).float(), torch.tensor([0., .5]))
        assert owner.interpret.word_for_form('ash') is None
        return rows

    try:
        for _ in range(2):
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


def test_review_migrates_the_legacy_aperture_once_without_tying_parameters():
    from LookNetwork import LookNetwork
    from pretrain_to_age import begin_review
    reader = LookNetwork(rows=4, width=4, concept_dim=0, stack=(0, 0))
    model = SimpleNamespace(inputSpace=SimpleNamespace(look_network=reader), _legacy_state_gate=True)
    opt = torch.optim.Adam(reader.parameters())
    with torch.no_grad():
        reader.ask.weight.fill_(.5)
    opt.state[reader.ask_against.weight]['step'] = torch.tensor(1.)
    begin_review(model, opt)
    assert not model._legacy_state_gate
    assert torch.equal(reader.ask_against.weight, reader.ask.weight)
    assert reader.ask_against.weight not in opt.state
    with torch.no_grad():
        reader.ask_against.weight.zero_()
    begin_review(model, opt)
    assert not reader.ask_against.weight.any() and reader.ask.weight.all()


def test_lexical_review_preserves_reader_momentum_and_releases_hook():
    from Models import BaseModel
    from Optimizer import Optimizer
    from SyntheticMath import lexical_practice
    reader, selection = [torch.nn.Parameter(torch.ones(2)) for _ in range(2)]
    model = SimpleNamespace(outputSpace=SimpleNamespace(motor_network=SimpleNamespace(selection=selection)),
                            _optimizer_leaves=BaseModel._optimizer_leaves)
    opt = Optimizer(torch.optim.Adam([reader, selection]))

    def step():
        opt.zero_grad()
        (reader + selection).sum().backward()
        opt.step()

    step()
    before = reader.detach().clone()
    with lexical_practice(model, opt):
        step()
        assert torch.equal(reader, before)
        assert (selection < reader).all()
        assert opt.state[reader]['step'] == 1
    step()
    assert (reader < before).all()
