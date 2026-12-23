"""A construction budget limits free generation, never the recorded input."""
from types import SimpleNamespace

import pytest
import torch

from Models import BasicModel


@pytest.mark.parametrize('text', ['0', '-1', '1.5', 'true', 'nan', 'inf', ''])
def test_generate_budget_rejects_invalid_xml(tmp_path, text):
    from util import XMLConfig
    source = tmp_path / 'budget.xml'
    source.write_text('<model><architecture><generateBudget>' + text
                      + '</generateBudget></architecture></model>')
    with pytest.raises(ValueError, match='generateBudget'):
        XMLConfig._parse_xml(str(source))


@pytest.mark.parametrize('value', [0, -1, 1.5, True, float('nan'), '32'])
def test_generate_budget_rejects_invalid_construction_values(value):
    with pytest.raises(ValueError, match='generateBudget.*positive integer'):
        BasicModel()._configure_generate_budget(value)


def test_generate_budget_defaults_and_construction_overlay(tmp_path, monkeypatch):
    from test_meronomy_ladder import _build_ladder_variant
    from util import XMLConfig
    import util
    defaults = XMLConfig(defaults_path='data/model.xml')
    assert defaults.get('architecture.generateBudget') == 32
    assert BasicModel()._walk_budget() == 32
    monkeypatch.setattr(util, 'TheCompileBackend', 'none')
    model = _build_ladder_variant(tmp_path, 'generation_budget', [
        ('<architecture>', '<architecture><generateBudget>5</generateBudget>')])
    try:
        assert model.generate_budget == model._walk_budget() == 5
        assert model._derivation_trace_capacity() > 5
        with pytest.raises(AttributeError):
            model.generate_budget = 9
        with pytest.raises(ValueError, match='fixed at model construction'):
            model._configure_generate_budget(9)
        assert model._walk_budget() == 5
    finally:
        model.End()
        model.symbolSpace.soft_reset()


def _chain(monkeypatch, budget):
    """An explicit menu oracle isolates the shared native walk's trip limit."""
    import Generative
    import util
    from generation_fixtures import exact_menu
    monkeypatch.setattr(util, 'TheCompileBackend', 'none')
    language = SimpleNamespace(_generate_binary_ops=(),
        _generate_unary_ops=(SimpleNamespace(meaning_layout=(1, 1, 1)),) * 3,
        _concept_width=3)
    language.inverse_scores = lambda top, features=None: top.new_zeros(len(top), 4)
    from generation_fixtures import undeclared_arguments
    undeclared_arguments(language)
    calls = []

    def menu(_language, parent, live, **options):
        calls.append(parent.detach().clone())
        left = parent[:, None].expand(-1, 4, -1).clone()
        left[:, :3] += 1
        legal = torch.stack(tuple(live & (parent[:, 0] == step + 1)
                                  for step in range(4)), -1)
        result = exact_menu(left, left.clone(), legal)
        form = left.new_full(legal.shape, .1)
        meaning = left.new_tensor([.2, .3]).expand(*legal.shape, 2).clone()
        form[:, -1] = 0
        meaning[:, -1] = 0
        return result._replace(form_residual=form, meaning_residual=meaning)

    monkeypatch.setattr(Generative, 'inverse_menu', menu)
    model = BasicModel()
    model._configure_generate_budget(budget)
    model.attention = SimpleNamespace(control=language)
    model.conceptualSpace = SimpleNamespace(stm=SimpleNamespace(capacity=3))
    return model, calls


@pytest.mark.parametrize('numeric', [False, True])
def test_free_walk_cap_retains_each_lane_and_fixed_arrays(monkeypatch, numeric):
    model, calls = _chain(monkeypatch, 2)
    event = torch.tensor([[[1., 2., 3.], [0., 0., 0.], [0., 0., 0.]]])
    with torch.no_grad():
        result = model._output_generate_walk(event, model._walk_budget(),
            require_symbols=not numeric, return_candidates=True)
    assert len(calls) == 2
    assert result[1].tolist() == [0] and result[2].tolist() == [True]
    assert result[4].tolist() == [[0, 1]]
    assert result[0].shape == (1, 2, 3)
    assert result[-4].shape == (1, 2, 3)  # chosen residuals
    assert result[-2].shape == (1, 2, 4, 9)  # detached menu features
    assert result[-1].shape == (1, 2, 3)  # detached parent tops
    frontier = torch.tensor([[3., 4., 5.]])
    if numeric:
        frontier = frontier.asinh()
    torch.testing.assert_close(result[3], frontier.square() + torch.tensor([[.2, .4, .6]]))
    assert model._walk_budget() == 2


def test_explicit_walk_budget_and_sentence_decoder_share_the_cap(monkeypatch):
    model, calls = _chain(monkeypatch, 2)
    event = torch.tensor([[[1., 2., 3.], [0., 0., 0.], [0., 0., 0.]]])
    with torch.no_grad():
        completed = model._output_generate_walk(event, 4, return_candidates=True)
        assert len(calls) == 4 and completed[4].tolist() == [[0, 1, 2, 3]]
        assert completed[1].tolist() == [1] and completed[2].tolist() == [False]
        torch.testing.assert_close(completed[3], torch.tensor([[.3, .6, .9]]))
        calls.clear()
        decoded = model._decode_conceptual_sentence(event[:, 0], event,
            torch.tensor([1]), event[:, :1], torch.ones(1, 1, dtype=torch.bool),
            torch.ones(1, 1), return_candidates=True)
    assert len(calls) == 2 and decoded[4].tolist() == [[0, 1]]
    assert decoded[2].tolist() == [True]
    assert decoded[0].shape == (1, 2, 3)
    assert model._walk_budget() == 2  # explicit low-level calls cannot resize the model

