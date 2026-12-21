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
        offered = tuple(SimpleNamespace(semantic_id=name, operation=SimpleNamespace(semantic_id=name),
                                        request=None, open_roles=())
                        for name in ('act', 'recall'))
        monkeypatch.setattr(ThoughtStream, '_candidates', lambda *args, **kwargs: offered)
        taken = ThoughtStream.candidates(model.grammatical_thoughts, None, None, None, (), stm=None)
        assert tuple(request.semantic_id for request in taken) == ('recall',)
    finally:
        model.End()
