import pytest
import torch

from test_item17_places import model_for


@pytest.mark.parametrize('name', ['Basis', 'Erasmus', 'Animus', 'Basho'])
def test_personality_configures_the_constructed_model(name, tmp_path, monkeypatch):
    from pathlib import Path
    from util import XMLConfig
    profile = XMLConfig(path=Path(__file__).resolve().parents[1] / 'data' / f'{name}.xml')
    model = model_for(tmp_path, monkeypatch, architecture_overrides={
        key: profile.data['architecture'][key] for key in ('collapseEveryOrder', 'eventLevelSpeech', 'conceptLayers')
        if key in profile.data['architecture']})
    try:
        assert model.event_level_speech == (name == 'Basho')
        owner = model._concept_owner()
        registry = model.where_registry
        index = torch.tensor([0, owner.nVectors - 1])
        positions = registry.place(registry.intervals('symbols', index)[:, 0])
        assert not positions[:, :2].any()
        assert (positions[:, 2] > 0).all()
        assert positions[1, 2] - positions[0, 2] == owner.nVectors - 1
        owner.install_order_zero()
        assert owner.order_zero.negation.scale == int(name in ('Basis', 'Basho'))
        assert (len(owner._order_caps()) == 1) == (name == 'Animus')
    finally:
        model.End()


def test_modal_lesson_holds_out_predicates_and_preserves_scope():
    from educate import modal_questions
    groups = modal_questions()
    assert {q.text for q in groups['train']}.isdisjoint(q.text for q in groups['test'])
    test = groups['test']
    context = ('There is evidence for this: the bird sings.',
               'There is evidence against this: the bird sings.')
    assert {q.text for q in test if q.context == context and q.answer == 'yes'} == {
        'Is it possible that the bird sings?', 'Is it unknown that the leaf falls?'}
    assert sum(q.answer == 'yes' for q in test) * 4 == len(test)


def test_free_personality_observation_restores_model_and_records_available_costs(tmp_path, monkeypatch):
    from educate import ComparisonQuestion, personality_observations
    model = model_for(tmp_path, monkeypatch)
    model._tensor_peer_while_eager = True
    try:
        store = model.symbolSpace.ltm_store
        count = len(store)
        groups = personality_observations(model, {'speech': [ComparisonQuestion('Hi', None, probes=('unseen',))]})
        result, = groups['speech']
        assert isinstance(result['returned'], str) and 'expected' not in result
        assert result['concept_evidence'] == {'unseen': {}}
        assert 'clause_evidence' in result and len(store) == count
    finally:
        model.End()


@pytest.mark.usefixtures('property_wholes')
def test_character_property_admission_starts_from_ignoto_and_retains_other_bytes(tmp_path, monkeypatch):
    model = model_for(tmp_path, monkeypatch, architecture_overrides={'perceptsFromIgnoto': True})
    try:
        whole = model.wholeSpace
        basis = whole.subspace.what.primitive_properties
        assert not basis.observed.any()
        whole.stage_analysis_spans(torch.tensor([[65, 90, 65, 0]]))
        assert basis.observed.nonzero().tolist() == [[0, 65], [0, 90]]
        assert whole.member_cut.admitted.nonzero().flatten().tolist() == [65, 90]
        assert not basis.observed[1:].any()
    finally:
        model.End()


def test_matched_math_hypotheses_keep_probes_and_expected_answers_separate():
    from educate import personality_questions
    groups = personality_questions()
    assert all(case.probes for cases in groups.values() for case in cases)
    contradiction = groups['reasoning from contradiction']
    assert len({q.text for q in contradiction}) == 1
    assert {q.answer for q in contradiction} == {'two', 'three'}
    felt = groups['negative balance and positive feeling']
    assert {q.answer for q in felt if 'balance' in q.text} == {'negative two'}
    assert {q.answer for q in felt if 'worry' in q.text} == {'strong', 'mild'}


def test_basho_returns_an_order_zero_field_from_public_answer(tmp_path, monkeypatch, eager_reading):
    from SentenceField import inventory
    from What import What
    model = model_for(tmp_path, monkeypatch, architecture_overrides={'eventLevelSpeech': True})
    try:
        model._tensor_peer_while_eager = True
        understood = model.understand(model.inputSpace.prepInput(['Hi']))
        answer = model.resolveAnswer(understood, What.inference(0))
        result = model.reverseOutput(understood, answer)
        assert any(step.get('operation') == 'output:single' for step in result.trace)
        field = result.answer_field
        owner = model._concept_owner()
        rows = inventory(owner, field)
        higher = rows >= owner._order_caps()[0]
        if rows.ndim == 1:
            higher = higher[:, None].expand(-1, field.evidence.shape[1])
        assert not field.evidence[higher].any()
    finally:
        model.End()


def test_optional_collapse_changes_both_piles_at_the_next_read(tmp_path, monkeypatch):
    model = model_for(tmp_path, monkeypatch, architecture_overrides={'collapseEveryOrder': 'optional'})
    try:
        owner = model._concept_owner()
        owner.install_order_zero()
        chart = owner.order_zero.negation
        sums = torch.ones(1, 2)
        for enabled in (False, True, False):
            model.set_optional_collapse(enabled)
            expected = torch.zeros_like(sums) if enabled else sums
            torch.testing.assert_close(chart.from_sums(sums), expected)
    finally:
        model.End()


def test_named_education_models_differ_only_in_the_declared_constraints():
    from pathlib import Path
    from util import XMLConfig
    directory = Path(__file__).resolve().parents[1] / 'data'
    def common(name):
        config = XMLConfig(directory / f'{name}.xml', directory / 'model.xml').data
        for key in ('collapseEveryOrder', 'conceptLayers', 'eventLevelSpeech'):
            config['architecture'].pop(key)
        # Erasmus's grammar is the complete grammar without ``not``.
        grammar = config['SymbolSpace']['language'].pop('grammar')
        assert grammar == ('erasmus.grammar' if name == 'Erasmus' else 'complete.grammar')
        return config
    for name in ('Basis', 'Erasmus', 'Animus', 'Basho'):
        assert common(name) == common('MM_education')


def test_erasmus_grammar_is_the_complete_grammar_without_not(tmp_path, monkeypatch):
    import xml.etree.ElementTree as ET
    from pathlib import Path
    from util import XMLConfig
    data = Path(__file__).resolve().parents[1] / 'data'

    def rules(name):
        return [(rule.attrib.get('orders'), rule.text) for rule in ET.parse(data / name).iter('rule')]

    complete, erasmus = rules('complete.grammar'), rules('erasmus.grammar')
    assert erasmus == [rule for rule in complete if 'not(' not in rule[1]]
    assert len(complete) - len(erasmus) == 3
    assert any('non(' in text for _, text in erasmus)
    profile = XMLConfig(path=data / 'Erasmus.xml')
    assert profile.data['SymbolSpace']['language']['grammar'] == 'erasmus.grammar'
    model = model_for(tmp_path, monkeypatch, grammar='erasmus.grammar',
                      architecture_overrides={'collapseEveryOrder': 'no'})
    try:
        language = model.attention.control
        assert 'non' in language.rule_names and 'not' not in language.rule_names
    finally:
        model.End()
    model = model_for(tmp_path, monkeypatch, grammar='complete.grammar')
    try:
        assert 'not' in model.attention.control.rule_names
    finally:
        model.End()
