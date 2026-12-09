"""Retired operators stay retired under every syntax (catalogue §3.4).

Mean composition belongs to SumLayer; quantize remains retired.
"""
import pytest
import torch


@pytest.mark.parametrize('name', ['what', 'true', 'lookup'])
def test_a_category_rule_does_not_restore_retired_operators(name):
    from Language import Grammar
    with pytest.raises(ValueError, match='retired'):
        Grammar().configure({'Symbolic': {'compose': {'rule': f'S = {name}(S)'}}})


@pytest.mark.parametrize('name', ['quantize', 'arma'])
def test_a_category_rule_does_not_restore_thought_only_compose(name):
    from Language import Grammar
    with pytest.raises(ValueError, match='retired'):
        Grammar().configure({'Symbolic': {'compose': {'rule': f'S = {name}(S)'}}})


def test_implementation_alias_cannot_restore_retired_carrier():
    from Language import Grammar
    with pytest.raises(ValueError, match='retired'):
        Grammar().configure({'Symbolic': {'compose': {'rule': {
            '_': 'O1 = r(I1, I2)', 'implementation': 'chunk'}}}})


def test_quantization_is_removed_from_declared_thought_capabilities():
    from Language import Grammar,GRAMMAR_LAYER_CLASSES
    from Queries import THOUGHT_EXECUTORS
    with pytest.raises(ValueError,match='retired'):
        Grammar().configure({'Symbolic': {'thought': {'rule': 'O1 = quantize(I1)'}}})
    assert 'quantize' not in THOUGHT_EXECUTORS and 'quantize' not in GRAMMAR_LAYER_CLASSES


def test_mean_composition_is_owned_by_sum_and_keeps_operand_gradients():
    from Language import SumLayer
    layer=SumLayer()
    left=torch.tensor([[.2, -.8]], requires_grad=True)
    right=torch.tensor([[.6, .4]], requires_grad=True)
    parent=layer.compose(left, right)
    torch.testing.assert_close(parent, torch.tensor([[.4, -.2]]))
    parent.sum().backward()
    torch.testing.assert_close(left.grad, torch.full_like(left, .5))
    torch.testing.assert_close(right.grad, torch.full_like(right, .5))
    a,b=layer.generate(parent)
    torch.testing.assert_close(layer.compose(a,b), parent)
    assert not list(layer.parameters())

@pytest.mark.parametrize('name, class_name', [('queryPart','QueryPartLayer'),('queryEqual','QueryEqualLayer')])
def test_scalar_query_experiments_are_retired(name, class_name):
    import Language
    import Layers
    assert not hasattr(Language, class_name)
    assert not hasattr(Layers, class_name)
    assert name not in Language.GRAMMAR_LAYER_CLASSES
    with pytest.raises(ValueError, match='retired'):
        Language.Grammar().configure({'Symbolic': {'compose': {'rule': f'S = {name}(S)'}}})
