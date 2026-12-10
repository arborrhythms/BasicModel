"""Item 1.4: the loop of looks is one loop of rounds (plan §3.1).
``Attends.run`` is ``begin``, then the rounds of ``_run_compose_loop`` until
``done`` is taken in every row, then ``end``."""
import pytest
import torch


def actions_of(path):
    return [int(choice['action'][0]) for choice in path.rounds]


def rounds(monkeypatch):
    """Each path's ``Attends`` after it ran, in the order paths ran."""
    from SentenceAttends import Attends
    paths, run = [], Attends.run

    def recorded(self, stack=None):
        result = run(self, stack)
        paths.append(self)
        return result

    monkeypatch.setattr(Attends, 'run', recorded)
    return paths


@pytest.mark.usefixtures('taught_models')
def test_a_run_makes_its_looks_through_the_loop(tmp_path, monkeypatch):
    """Each look is a round of the one loop: the rounds recorded hold one
    attend for each look and end with done. A round between may push the
    unit the last look took or take a compose rule (step 4, iii): it makes
    no look, and its turn takes no word."""
    from test_item18_expect import READING, lesson, read
    model = lesson(tmp_path, monkeypatch, READING)
    # These rounds choose among the legal operators (the menu this test
    # reads): learned legality (item 1.2, on by default) is off here.
    monkeypatch.setattr(model.languageSpace, 'learned_legality', False)
    try:
        assert not bool(model.languageSpace.runs('done'))
        paths = rounds(monkeypatch)
        read(model, 'alpha gamma')
        assert paths
        for path in paths:
            actions = [int(choice['action'][0]) for choice in path.rounds]
            print('rounds', actions, 'decisions', len(path.decisions))
            assert len(actions) == len(path.decisions) + 1 and actions[-1] == 1
            for action, decision in zip(actions, path.decisions):
                assert action != 1
                if action != 0:
                    assert int(decision['index'][0]) == -1
                # A round pushes a unit or none: never the round of a look.
                assert bool(decision['pushed'][0]) == (int(decision['word'][0]) >= 0)
                assert not (action == 0 and bool(decision['pushed'][0]))
        assert any(actions_of(path).count(0) >= 2 for path in paths)
    finally:
        model.End()


@pytest.mark.usefixtures('taught_models')
def test_c_with_the_reading_operators_three_words_are_read_to_the_end_and_closed_by_done(
        tmp_path, monkeypatch):
    """With the reading operators (``test_item18_expect.READING``) running: the words are read to the end and the
    sentence is closed by done. A round takes attend while a word is left,
    the push of the unit a look took (supplied: an untaught chooser may
    never push), or a compose rule the grammar can take at that round (step 4,
    iii: the model chooses when to compose), and the last takes done."""
    from reading_fixtures import push_where_offered
    from test_item18_expect import READING, lesson, read
    model = lesson(tmp_path, monkeypatch, READING)
    push_where_offered(model, monkeypatch)
    try:
        language = model.languageSpace
        assert bool(language.runs('attend')) and bool(language.runs('interpret'))
        assert not bool(language.runs('done'))
        paths = rounds(monkeypatch)
        read(model, 'alpha gamma beta')
        assert paths
        for path in paths:
            actions = [int(choice['action'][0]) for choice in path.rounds]
            print('rounds', actions, 'looks', [int(d['index'][0]) for d in path.decisions])
            looks = 2 + len(path.walk.chooser.fragment_kinds)
            assert actions[-1] == 1 and all(a == 0 or a >= looks for a in actions[:-1])
            assert len(actions) == len(path.decisions) + 1
            walk = path.walk
            live = walk.spans[..., 1] > walk.spans[..., 0]
            assert not bool((live & ~walk.accepted).any()), 'a word was left unread'
        assert any(len({int(d['index'][0]) for d in path.decisions} - {-1}) >= 3 for path in paths)
    finally:
        model.End()


def test_d_with_done_running_the_round_is_chosen_recorded_and_replayed(tmp_path, monkeypatch):
    """With done raised, the compose chooser chooses between attend and done
    at a round where both can be taken, no fragment running; the choice and
    its probability are recorded; a departure at that round takes the other
    operator, every round before it replayed."""
    import SentenceCredit
    from test_item18_expect import lesson, read
    model = lesson(tmp_path, monkeypatch)
    model.single_pass_explore = False
    # These rounds choose among the legal operators (the menu this test
    # reads): learned legality (item 1.2, on by default) is off here.
    monkeypatch.setattr(model.languageSpace, 'learned_legality', False)
    try:
        model.languageSpace.make_available('done')
        assert bool(model.languageSpace.runs('done'))
        original = SentenceCredit.departure
        drawn = []

        def at_round_zero(*args, **kwargs):
            draw = original(*args, **kwargs)
            none = torch.full_like(draw['walk'], -1)
            for name in SentenceCredit.WALKS:
                draw[name + '_round'] = none.clone()
            draw.update(walk=torch.ones_like(none),
                        close_round=torch.zeros_like(none), narrowing=torch.zeros_like(none, dtype=torch.bool))
            drawn.append(draw)
            return draw
        monkeypatch.setattr(SentenceCredit, 'departure', at_round_zero)
        paths = rounds(monkeypatch)
        read(model, 'alpha gamma', training=True)
        greedy = [path for path in paths if path.prior is None]
        explored = [path for path in paths if path.prior is not None]
        print('greedy', [[int(c['action'][0]) for c in p.rounds] for p in greedy],
              'explored', [[int(c['action'][0]) for c in p.rounds] for p in explored])
        assert greedy and explored and drawn
        first = greedy[0].rounds[0]
        assert bool(first['eligible'][0])
        assert torch.isfinite(first['logits'][0, :2]).all()
        assert not torch.isfinite(first['logits'][0, 2:]).any()
        assert 0. < float(first['probability'][0].detach()) <= 1.
        for path in explored:
            if path.prior is not greedy[0]:
                continue
            other = path.rounds[0]
            assert int(other['action'][0]) == 1 - int(first['action'][0])
            assert float(other['proposal'][0]) == 1.
    finally:
        model.End()


def test_e_a_flag_raised_by_make_available_is_saved_and_loaded(tmp_path, monkeypatch):
    from test_item18_expect import lesson
    (tmp_path / 'taught').mkdir()
    (tmp_path / 'fresh').mkdir()
    taught = lesson(tmp_path / 'taught', monkeypatch)
    try:
        taught.languageSpace.make_available('done')
        saved = {key: value.clone() for key, value in taught.state_dict().items()}
    finally:
        taught.End()
    fresh = lesson(tmp_path / 'fresh', monkeypatch)
    try:
        assert not bool(fresh.languageSpace.runs('done'))
        fresh.load_state_dict(saved)
        assert bool(fresh.languageSpace.runs('done'))
    finally:
        fresh.End()


def test_f_push_and_a_thought_operator_not_running_are_not_taken(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from test_compiled_word_chunk import _tiny_canonical_model
    from test_item18_expect import read
    import ThoughtStream
    import util
    monkeypatch.setattr(util, 'TheCompileBackend', 'none')
    model = _tiny_canonical_model(tmp_path, monkeypatch, word_buckets='8', input_width=32,
        concept_rows=32, training_overrides={'reconstructionPlacement': 'eager'},
        language_overrides={'rulesAvailable': '* -done -enqueue -act'})
    model._tensor_peer_while_eager = True
    model.inputSpace.data.has_supervised_outputs = False
    try:
        language = model.languageSpace
        assert not bool(language.runs('enqueue')) and not bool(language.runs('act'))
        paths = rounds(monkeypatch)
        read(model, 'alpha gamma')
        assert any(path.decisions for path in paths), 'the looks still run'
        for path in paths:
            for decision in path.decisions:
                assert not bool(decision['pushed'].any())
        offered = (SimpleNamespace(semantic_id='act'), SimpleNamespace(semantic_id='ask'))
        monkeypatch.setattr(ThoughtStream, '_candidates', lambda *args, **kwargs: offered)
        taken = ThoughtStream.candidates(model.grammatical_thoughts, None, None, None, (), stm=None)
        assert [request.semantic_id for request in taken] == ['ask']
    finally:
        model.End()
