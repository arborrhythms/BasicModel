"""Passing a stage raises only operators declared in that model's grammar."""
from Assessment import open_assessed_operators, operator_order
from test_item14_single_output import running


def test_assessed_operators_open_at_their_earned_age(tmp_path, monkeypatch):
    model = running(tmp_path, monkeypatch, 'look done')
    try:
        language = model.attention.control
        assert 'act' in language.rule_names
        assert open_assessed_operators(language, .75) == ()
        expected = tuple(name for name in ('enqueue', 'act', 'surface') if name in language.rule_names)
        assert open_assessed_operators(language, 1.) == expected
        assert open_assessed_operators(language, 1.) == ()
        assert not language.runs('interpret')
        assert open_assessed_operators(language, 1.5) == ('symbolize', 'interpret')
        # The order in which the operators are learned is the chart's: every
        # operator of the grammar is opened once, but for look (which runs
        # from the start), done (the echo lesson raises it), project (which has
        # no chart age and runs only where it is named, 59a7b778b5) and the
        # fragments; negation comes after the first sentences are read.
        order = operator_order()
        names = [name for _, name in order]
        assert [age for age, _ in order] == sorted(age for age, _ in order)
        assert len(names) == len(set(names))
        held = {name for name in language.rule_names
                if not name.endswith('Fragment')}
        # Explicit graph readouts, like project, have no assessment age.
        readouts = {'is', 'is_not', 'measure_rel', 'measure_lp', 'collapse'}
        assert held - set(names) == {'look', 'done', 'project'} | readouts
        assert set(names) <= held
        opened = dict((name, age) for age, name in order)
        assert opened['not'] > opened['bind']
    finally:
        model.End()
