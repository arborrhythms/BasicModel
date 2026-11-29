"""Item 1.4: the loop of looks is one step at a time (plan §9.10).
``Looks.run`` is ``begin``, then ``step`` once per look until it returns
False, then ``end``; driving those by hand reads as ``run`` does."""
import pytest
import torch


def counted(monkeypatch):
    """Each path's ``step`` results, in order, keyed by the path."""
    from SentenceLooks import Looks
    steps, step = {}, Looks.step

    def counting(self, arrive, stack=None):
        result = step(self, arrive, stack)
        steps.setdefault(id(self), (self, []))[1].append(result)
        return result

    monkeypatch.setattr(Looks, 'step', counting)
    return steps


def decisions(monkeypatch):
    """Each path's decided ``index`` per look, in the order paths ran."""
    from SentenceLooks import Looks
    paths, run = [], Looks.run

    def looked(self, arrive, stack=None):
        result = run(self, arrive, stack)
        paths.append([decision['index'].tolist() for decision in self.decisions])
        return result

    monkeypatch.setattr(Looks, 'run', looked)
    return paths


def by_hand(self, arrive, stack=None):
    """``run`` written out with ``begin`` / ``step`` / ``end``."""
    self.begin(stack)
    while self.step(arrive, stack):
        pass
    return self.end()


@pytest.mark.usefixtures('taught_models')
def test_a_run_makes_its_looks_through_step(tmp_path, monkeypatch):
    from test_item18_expect import lesson, read
    model = lesson(tmp_path, monkeypatch)
    try:
        assert not bool(model.languageSpace.runs('done'))
        steps = counted(monkeypatch)
        read(model, 'alpha gamma')
        assert steps
        for path, results in steps.values():
            print('steps', results, 'decisions', len(path.decisions))
            assert results.count(True) == len(path.decisions)
            assert results[-1] is False
            assert all(results[:-1])
        assert any(len(path.decisions) >= 2 for path, _ in steps.values())
    finally:
        model.End()


def test_b_begin_step_end_by_hand_decide_as_run_does(tmp_path, monkeypatch):
    from test_item18_expect import lesson, read
    from SentenceLooks import Looks
    taken = {}
    for way in ('run', 'by_hand'):
        with monkeypatch.context() as patch:
            torch.manual_seed(0)
            (tmp_path / way).mkdir()
            model = lesson(tmp_path / way, patch)
            try:
                if way == 'by_hand':
                    # Beneath the recorder, so it still sees each path.
                    patch.setattr(Looks, 'run', by_hand)
                paths = decisions(patch)
                torch.manual_seed(0)
                read(model, 'alpha gamma')
                taken[way] = paths
            finally:
                model.End()
    print(taken)
    assert taken['run'] and any(taken['run'])
    assert taken['run'] == taken['by_hand']


def rounds(monkeypatch):
    """Each path's ``Looks`` after it ran, in the order paths ran."""
    from SentenceLooks import Looks
    paths, run = [], Looks.run

    def recorded(self, arrive, stack=None):
        result = run(self, arrive, stack)
        paths.append(self)
        return result

    monkeypatch.setattr(Looks, 'run', recorded)
    return paths


@pytest.mark.usefixtures('taught_models')
def test_c_with_every_operator_but_done_three_words_are_read_to_the_end_and_closed_by_done(
        tmp_path, monkeypatch):
    """The default ``* -done``: at each round attend is taken while a word is
    left, then done; no round is a choice."""
    from test_item18_expect import lesson, read
    model = lesson(tmp_path, monkeypatch)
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
            assert actions[-1] == 1 and set(actions[:-1]) <= {0}
            assert actions.count(0) == len(path.decisions)
            assert not any(bool(choice['eligible'].any()) for choice in path.rounds)
            walk = path.walk
            live = walk.spans[..., 1] > walk.spans[..., 0]
            assert not bool((live & ~walk.accepted).any()), 'a word was left unread'
        assert any(len({int(d['index'][0]) for d in path.decisions}) >= 3 for path in paths)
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
            draw.update(walk=torch.ones_like(none), interpret_round=none.clone(),
                        close_round=torch.zeros_like(none), narrowing=torch.zeros_like(none, dtype=torch.bool))
            drawn.append(draw)
            return draw
        monkeypatch.setattr(SentenceCredit, 'departure', at_round_zero)
        paths = rounds(monkeypatch)
        read(model, 'alpha gamma', training=True)
        greedy = [path for path in paths if path.prior is None]
        explored = [path for path in paths if path.prior is not None and path.kept is None]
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


def test_f_interpret_and_a_thought_operator_not_running_are_not_taken(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from test_compiled_word_chunk import _tiny_canonical_model
    from test_item18_expect import read
    import ThoughtStream
    import util
    monkeypatch.setattr(util, 'TheCompileBackend', 'none')
    model = _tiny_canonical_model(tmp_path, monkeypatch, word_buckets='8', input_width=32,
        concept_rows=32, training_overrides={'reconstructionPlacement': 'eager'},
        language_overrides={'rulesAvailable': '* -done -interpret -output'})
    model._tensor_peer_while_eager = True
    model.inputSpace.data.has_supervised_outputs = False
    try:
        language = model.languageSpace
        assert not bool(language.runs('interpret')) and not bool(language.runs('output'))
        paths = rounds(monkeypatch)
        read(model, 'alpha gamma')
        assert any(path.decisions for path in paths), 'the looks still run'
        for path in paths:
            for decision in path.decisions:
                assert not bool(decision['interpreted'].any())
        offered = (SimpleNamespace(semantic_id='output'), SimpleNamespace(semantic_id='ask'))
        monkeypatch.setattr(ThoughtStream, '_candidates', lambda *args, **kwargs: offered)
        taken = ThoughtStream.candidates(model.grammatical_thoughts, None, None, None, (), stm=None)
        assert [request.semantic_id for request in taken] == ['ask']
    finally:
        model.End()
