"""The fixed operand lists in complete.grammar, in execution order."""
import inspect
from collections import Counter
from xml.etree import ElementTree
from pathlib import Path

import pytest
import torch

from Language import Grammar, GRAMMAR_LAYER_CLASSES, SwapLayer, invoke_structural_face
from Layers import BinaryOperation, OperationSignature, PairOperation, UnaryOperation
from Queries import ConceptualSpaceCapability, StructuralGrammarContext


def complete():
    grammar = Grammar()
    grammar.load_from_grammar_file('complete.grammar')
    return grammar


def test_every_grammar_declaration_has_a_directional_signature():
    grammar = complete()
    document = ElementTree.parse(Path(__file__).resolve().parents[1] / 'data/complete.grammar')
    expected = []
    for section in ('Synthesize', 'Analyze', 'compose', 'thought', 'generate'):
        for node in document.find('.//' + section):
            if node.tag == 'operator':
                expected.append((section, node.text, (0, 0)))
            elif node.tag == 'retired':
                # Retired names keep their positional rows and declare no operation.
                continue
            else:
                outputs, call = node.text.split('=')
                name, arguments = call.split('(')
                expected.append((section, name.strip(), (arguments.count(',') + 1, outputs.count(',') + 1)))
    signatures = list(grammar.operation_signatures())
    assert Counter(signatures) == Counter(expected)
    assert {sig for _, _, sig in signatures} == {(0, 0), (1, 1), (2, 1), (1, 2), (2, 2)}
    by_face = {(section, name): sig for section, name, sig in signatures}
    assert by_face['compose', 'bind'] == (2, 1)
    assert by_face['thought', 'bind'] == (1, 1)
    assert by_face['compose', 'act'] == by_face['generate', 'act'] == (0, 0)
    assert by_face['thought', 'act'] == (1, 1)
    for section, name, signature in signatures:
        if section == 'generate' and signature.inputs:
            assert signature == by_face['compose', name].reverse()


def test_compose_classes_fix_their_positional_operands():
    grammar = complete()
    families = {(1, 1): UnaryOperation, (2, 1): BinaryOperation, (2, 2): PairOperation}
    for rule in grammar.rules_upward:
        if not rule.method_name:
            continue
        implementation = GRAMMAR_LAYER_CLASSES[rule.method_name]
        signature = OperationSignature(rule.arity, len(rule.lhs.split(',')))
        assert issubclass(implementation, families[signature]), rule.method_name
        assert implementation.signature == signature
        parameters = inspect.signature(implementation.compose)
        args = [object()] * (1 + signature.inputs)  # self and the operands
        parameters.bind(*args)
        with pytest.raises(TypeError):
            parameters.bind(*args[:-1])
        with pytest.raises(TypeError):
            parameters.bind(*args, object())


def test_pair_generation_reads_both_results_in_order():
    def context(phase):
        return StructuralGrammarContext(word_stream=(), conceptual_space=ConceptualSpaceCapability(4),
                                        primed_symbols=None, phase=phase)

    layer = SwapLayer()
    left, right = torch.zeros(4), torch.ones(4)
    results = invoke_structural_face(layer, (left, right), context=context('compose'))
    assert results[0] is right and results[1] is left
    original = invoke_structural_face(layer, results, context=context('generate'))
    assert original[0] is left and original[1] is right
    with pytest.raises(ValueError, match='two result concepts'):
        invoke_structural_face(layer, (right,), context=context('generate'))
