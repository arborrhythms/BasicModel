"""Passing a stage raises only operators declared in that model's grammar."""
from Assessment import open_assessed_operators, operator_order
from test_item14_single_output import running


def test_assessed_operators_open_at_their_earned_age(tmp_path, monkeypatch):
    model = running(tmp_path, monkeypatch, 'attend done')
    try:
        language = model.languageSpace
        assert 'act' in language.rule_names
        assert open_assessed_operators(language, .75) == ()
        expected = tuple(name for name in ('enqueue', 'act', 'surface') if name in language.rule_names)
        assert open_assessed_operators(language, 1.) == expected
        assert open_assessed_operators(language, 1.) == ()
        assert not language.runs('interpret')
        assert open_assessed_operators(language, 1.5) == ('symbolize', 'interpret')
        # The order in which the operators are learned is the chart's: every
        # operator of the grammar is opened once, but for attend (which runs
        # from the start), done (the echo lesson raises it), the fragments
        # and the delimiters; negation and ask come after the first
        # sentences are read.
        order = operator_order()
        names = [name for _, name in order]
        assert [age for age, _ in order] == sorted(age for age, _ in order)
        assert len(names) == len(set(names))
        held = {name for name in language.rule_names
                if not name.endswith('Fragment') and not name.startswith('Delimiter')}
        assert held - set(names) == {'attend', 'done'}
        assert set(names) <= held
        opened = dict((name, age) for age, name in order)
        assert opened['not'] > opened['bind'] and opened['ask'] > opened['bind']
    finally:
        model.End()
