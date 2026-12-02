"""Passing a stage raises only operators declared in that model's grammar."""
from Assessment import open_assessed_operators
from test_item14_single_output import running


def test_assessed_operators_open_at_their_earned_age(tmp_path, monkeypatch):
    model = running(tmp_path, monkeypatch, 'attend done')
    try:
        language = model.languageSpace
        assert 'output' in language.rule_names
        assert open_assessed_operators(language, .75) == ()
        expected = tuple(name for name in ('output', 'surface') if name in language.rule_names)
        assert open_assessed_operators(language, 1.) == expected
        assert open_assessed_operators(language, 1.) == ()
        assert not language.runs('interpret')
        assert open_assessed_operators(language, 1.5) == ('interpret', 'name')
    finally:
        model.End()
