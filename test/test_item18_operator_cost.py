"""C(O) gated by ``minimalWFF`` (Alec, 2026-12-07): "Please gate operator
cost with minimalWFF. It should probably be an increasing cost, so a dozen
words for an answer costs nothing, but longer answers are increasingly
penalized. Maybe cost is exponentially increasing from 0..1 according to
MinimalWFF parameter over the length of the sentence output buffer."

``minimalWFF`` is k >= 0. A path pays, for an answer of n units out of its
output buffer's N, ``operatorCost * (exp(k n/N) - 1) / (exp(k) - 1)``, and
nothing at k = 0 (``Language.answer_length_cost``, the path's term
``operator.answer_length``). No choice and no operator is charged for being
taken; an illegal operator keeps its own charge."""
import math
from types import SimpleNamespace as NS

import pytest
import torch


@pytest.fixture
def config(monkeypatch):
    """The architecture's keys as the test sets them, else as configured."""
    from util import TheXMLConfig
    values = {'architecture.operatorCost': .75}
    get = TheXMLConfig.get
    monkeypatch.setattr(TheXMLConfig, 'get', lambda key, *a, **k:
                        values[key] if key in values else get(key, *a, **k))
    return values


def ruled(n, N, k, cost):
    """The ruling's formula, in float64 from the standard library."""
    return 0. if k == 0 else cost * math.expm1(k * n / N) / math.expm1(k)


def test_k_zero_charges_nothing_whatever_the_length(config):
    from Language import answer_length_cost
    config['architecture.minimalWFF'] = 0
    lengths = torch.arange(65, dtype=torch.float64)
    assert answer_length_cost(lengths, 64).tolist() == [0.] * 65


def test_the_default_is_zero():
    import util
    from pathlib import Path
    from Language import configured_minimal_wff
    defaults = Path(__file__).resolve().parents[1] / 'data' / 'model.xml'
    assert '<minimalWFF>0</minimalWFF>' in defaults.read_text()
    util.init_config(path=None, defaults_path=str(defaults))
    assert configured_minimal_wff() == 0.


@pytest.mark.parametrize('k', [.25, 1., 8., 40., 1000.])
def test_an_empty_answer_is_free_and_a_full_buffer_costs_operator_cost(config, k):
    from Language import answer_length_cost
    config['architecture.minimalWFF'] = k
    value = answer_length_cost(torch.tensor([0., 64.], dtype=torch.float64), 64)
    assert value[0] == 0.
    # (exp(k) - 1) / (exp(k) - 1) is one; the computed ratio to one ulp.
    torch.testing.assert_close(value[1], torch.tensor(.75, dtype=torch.float64), rtol=2 ** -52, atol=0)


@pytest.mark.parametrize('k', [.25, 1., 8., 40.])
def test_the_charge_is_increasing_and_convex_in_the_length(config, k):
    from Language import answer_length_cost
    config['architecture.minimalWFF'] = k
    value = answer_length_cost(torch.arange(65, dtype=torch.float64), 64)
    step = value.diff()
    assert bool((step > 0).all())
    assert bool((step.diff() > 0).all())


def test_the_worked_values(config):
    """N = 64, k = 8, operatorCost 1: a dozen words about 0.001, 48 words
    about 0.13 (the ruling's figures, each the value cut at its last digit:
    0.00117 and 0.13505); and each value the formula's to float64
    rounding."""
    from Language import answer_length_cost
    config['architecture.minimalWFF'] = 8
    config['architecture.operatorCost'] = 1.
    dozen, most = answer_length_cost(torch.tensor([12., 48.], dtype=torch.float64), 64).tolist()
    assert .001 <= dozen < .002 and .13 <= most < .14
    torch.testing.assert_close(torch.tensor([dozen, most], dtype=torch.float64),
        torch.tensor([ruled(12, 64, 8, 1.), ruled(48, 64, 8, 1.)], dtype=torch.float64), rtol=1e-14, atol=0)
    # Scaled by operatorCost.
    config['architecture.operatorCost'] = .75
    torch.testing.assert_close(answer_length_cost(torch.tensor([48.], dtype=torch.float64), 64),
        torch.tensor([.75 * ruled(48, 64, 8, 1.)], dtype=torch.float64), rtol=1e-14, atol=0)


@pytest.mark.parametrize('k', [-1, -1e-9, math.inf, math.nan, True, False, 'true', 'false'])
def test_minimal_wff_is_a_finite_number_not_below_zero(config, k):
    from Language import configured_minimal_wff, answer_length_cost
    config['architecture.minimalWFF'] = k
    with pytest.raises(ValueError, match='minimalWFF'):
        configured_minimal_wff()
    with pytest.raises(ValueError, match='minimalWFF'):
        answer_length_cost(torch.zeros(1), 64)


def test_the_schema_takes_a_number_and_refuses_a_boolean(tmp_path):
    import xml.etree.ElementTree as ET
    from pathlib import Path
    import util
    data = Path(__file__).resolve().parents[1] / 'data'
    try:
        for value, accepted in (('0', True), ('8', True), ('2.5', True), ('true', False), ('-1', False)):
            root = ET.fromstring((data / 'model.xml').read_text())
            root.find('architecture').find('minimalWFF').text = value
            path = tmp_path / f'model-{value}.xml'
            ET.ElementTree(root).write(path, encoding='utf-8', xml_declaration=True)
            if accepted:
                util.init_config(path=str(path), defaults_path=str(data / 'model.xml'))
                assert util.TheXMLConfig.get('architecture.minimalWFF') == float(value)
            else:
                with pytest.raises(ValueError, match='schema validation failed'):
                    util.init_config(path=str(path), defaults_path=str(data / 'model.xml'))
    finally:
        util.init_config(path=None, defaults_path=str(data / 'model.xml'))


def test_the_illegal_charge_is_its_own(config):
    from Language import illegal_operator_cost
    for k in (0, 8):
        config['architecture.minimalWFF'] = k
        assert illegal_operator_cost() == .25 * .75


def test_no_choice_is_charged_for_its_operator(config):
    """The flat charge at each application's choice is gone: a repeated
    unary scores what the chooser gives it, at k = 0 and k > 0."""
    import UnaryHistory
    from Language import OperationSelectionLayer, SumLayer
    from test_item20_round5_unary import Half
    for k in (0, 8):
        config['architecture.minimalWFF'] = k
        layer = OperationSelectionLayer(d_model=2, ops=[SumLayer()], unary_ops=[Half()])
        layer.chooser.score_binary = lambda x, candidates, *a, **kw: (
            x.new_full((*x.shape[:2], 1), -2.), x.new_zeros(x.shape[0], x.shape[1]-1, 1))
        layer.chooser.score_unary = lambda x, candidates, *a, **kw: (
            x.new_zeros(*x.shape[:2], 1), x.new_full((*x.shape[:2], 1), 4.))
        history = torch.full((1, 1), -1, dtype=torch.long)
        value = torch.tensor([[[.8, .4]]])
        for _ in range(3):
            _, _, route = layer(value, slots=1, previous_unary=history)
            assert route['kind'].item() == 2
            assert route['logits'][0].tolist() == [4., -2.]
            history = UnaryHistory.applied(history, 0)


def test_generate_choice_is_the_policy_argmax(config):
    from Language import OperatorControl, SumLayer
    from test_item20_round5_unary import Half
    config['architecture.minimalWFF'] = 8
    language = NS(_generate_binary_ops=(SumLayer(),), _generate_unary_ops=(Half(),))
    scores = torch.tensor([[.5, .7, 0.]])
    choice, logits = OperatorControl.choose_generate(language, scores, return_logits=True)
    assert choice.tolist() == [1] and torch.equal(logits, scores)


def _paths(monkeypatch, observations, construction):
    """Each observation finished as the stub path's reading, with a stubbed
    thought and output."""
    import SentencePath
    import SentenceField
    import ThoughtStream
    from contextlib import nullcontext
    from Layers import Error
    active = torch.tensor([True])
    model = NS(_what_memory=lambda: None, when_time=torch.tensor(7), when_encoding=NS(t=7),
        present=lambda: 7, _sentence_fields={}, _sentence_answer_predictions=None,
        inputSpace=NS(data=NS(has_supervised_outputs=True)),
        _sentence_expectation_comparison=torch.zeros(1),
        _sentence_closing_images=lambda observation, active: {}, _stm_reducer=lambda: None,
        _committed_thought_scope=lambda sid, ready: nullcontext(),
        attention=NS(control=NS(not_trying_cost=8., _generate_binary_ops=(None,), _generate_unary_ops=(None,))))
    __import__('clock_fixtures').install(model, 7)
    # The load left is costed apart (test_reduction_pressure); at zero this
    # isolates the answer's length.
    monkeypatch.setattr(SentencePath, 'load_cost', lambda model, observation, like: like.new_zeros(len(like)))
    monkeypatch.setattr(SentencePath, 'output', lambda *a, **k:
        (torch.tensor([0.]), construction, (torch.tensor([[1, 2, -1]]),)))
    # No thought: the path has no field to close.
    monkeypatch.setattr(SentencePath, 'fields', lambda *a, **k: [None])
    monkeypatch.setattr(ThoughtStream, 'resolve_fields', lambda *a, **k: ())
    monkeypatch.setattr(SentenceField, 'publish', lambda *a, **k: None)
    paths = []
    for observation in observations:
        errors = Error(row_mask=active)
        errors.add('reconstruction', torch.tensor([2.]), objective='reconstruction')
        model._sentence_cost_registry = errors
        model._sentence_operators = observation.get('operators')
        reading = dict(observation, entries=observation.get('entries', ()),
                       record=NS(root=torch.ones(1, 2), understanding_field=None))
        model._sentence_path_cost = lambda state, sid, active, *, incoming_trust, reading=reading: (None, (), reading)
        paths.append(SentencePath.finish(model, (), 0, active, trust=1.))
    return paths


def _term(path):
    return float(sum(path.registry._terms['operator.answer_length']['values'])[0])


def test_a_path_pays_for_its_walked_answer_length_and_not_for_its_operators(config, monkeypatch):
    """The generate walk's answer: n of its words out of N. A path that took
    one more operator pays the same."""
    from Language import answer_length_cost
    config['architecture.minimalWFF'] = 8
    actions = [[0, -1, 0], [1, 0, 0], [2, 0, 0], [3, 0, 0]]
    observations = [dict(entries=(NS(actions=torch.tensor(taken + [[-1, -1, -1]])),))
                    for taken in (actions, actions + [[2, 0, 0]])]
    answer = NS(length=(torch.tensor([48]), 64))
    first, second = _paths(monkeypatch, observations, answer)
    charge = float(answer_length_cost(torch.tensor([48.]), 64)[0])
    assert charge > 0
    assert _term(first) == _term(second) == charge
    assert float(first.parts[0, 0]) == pytest.approx(2. + charge, rel=1e-6, abs=0)
    assert torch.equal(first.parts, second.parts)


def test_a_path_pays_for_its_painted_answer_length(config, monkeypatch):
    """The compose loop's painted answer, where no walk made it: n of the
    columns its output is read from out of N."""
    from Language import answer_length_cost
    from SentenceAttends import LoopOperators
    config['architecture.minimalWFF'] = 8
    lengths = (0, 12, 48, 64)
    observations = [dict(operators=LoopOperators(torch.tensor([3]), torch.tensor([1]), torch.zeros(1),
                                                 answer=(torch.tensor([n]), 64)))
                    for n in lengths]
    paths = _paths(monkeypatch, observations, None)
    charges = [_term(path) for path in paths]
    assert charges == [float(answer_length_cost(torch.tensor([float(n)]), 64)[0]) for n in lengths]
    assert charges[0] == 0. and charges[-1] == .75
    config['architecture.minimalWFF'] = 0
    assert [_term(path) for path in _paths(monkeypatch, observations, None)] == [0.] * len(lengths)


def test_a_path_with_no_answer_pays_nothing_for_its_length(config, monkeypatch):
    config['architecture.minimalWFF'] = 8
    (path,) = _paths(monkeypatch, [dict(entries=())], None)
    assert _term(path) == 0.
