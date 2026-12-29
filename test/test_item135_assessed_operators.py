"""Passing a stage raises only operators declared in that model's grammar."""
from Assessment import ANIMAL_COGNITION_AGE, open_assessed_operators, operator_order
from test_item14_single_output import running


def test_assessed_operators_open_at_their_earned_age(tmp_path, monkeypatch):
    model = running(tmp_path, monkeypatch, 'look done')
    try:
        language = model.attention.control
        assert 'act' in language.rule_names
        assert open_assessed_operators(language, .49) == ()
        animal_opened = open_assessed_operators(language, 1.49)
        assert animal_opened
        assert open_assessed_operators(language, 1.49) == ()
        for name in ('store', 'remember', 'forget', 'cognize', 'imagine', 'sign', 'implies', 'act', 'noun', 'not'):
            if name in language.rule_names:
                assert language.runs(name), f'{name} should be open in animal cognition (< 1.50)'
        assert 'enqueue' not in language.rule_names
        for name in ('interpret', 'symbolize', 'verb', 'surface'):
            if name in language.rule_names:
                assert not language.runs(name), f'{name} should stay closed before human cognition (>= 1.50)'

        # Only the store/remember/forget stage shares an age.
        order = operator_order()
        ages = [age for age, _ in order]
        names = [name for _, name in order]
        assert len(order) == 55
        assert ages == sorted(ages)
        shared = {age: {name for at, name in order if at == age}
                  for age in ages if ages.count(age) > 1}
        assert shared == {.58: {'store', 'remember', 'forget'}}
        assert len(names) == len(set(names))

        held = {name for name in language.rule_names
                if not name.endswith('Fragment')}
        # Explicit graph readouts, like project, have no assessment age.
        readouts = {'is', 'is_not', 'measure_rel', 'measure_lp', 'collapse'}
        assert held - set(names) == {'look', 'done', 'project'} | readouts
        assert set(names) <= held

        by_name = {name: age for age, name in order}
        for name in ('activate', 'store', 'remember', 'forget', 'conceptualize', 'cognize',
                     'visualize', 'imagine', 'sign', 'implies', 'act', 'noun', 'not'):
            assert by_name[name] < ANIMAL_COGNITION_AGE
        for name in ('interpret', 'symbolize', 'define', 'verb', 'bind', 'pending',
                     'modifier', 'surface', 'swap', 'part', 'whole', 'lift', 'lower_unary', 'infer'):
            assert by_name[name] >= ANIMAL_COGNITION_AGE
        assert by_name['verb'] < by_name['surface']

        assert open_assessed_operators(language, 1.80)
        assert language.runs('verb')
        assert not language.runs('surface')
        assert open_assessed_operators(language, 2.05)
        assert language.runs('surface')
    finally:
        model.End()
