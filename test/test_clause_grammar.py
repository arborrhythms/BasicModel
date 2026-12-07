"""Clause structure belongs to grammar roles, never to lexical token tests."""
import torch

from Language import Grammar


def test_complete_grammar_declares_sentence_predicate_lowering_and_implication():
    grammar = Grammar()
    grammar.load_from_grammar_file('complete.grammar')
    rules = {rule.method_name: rule for rule in grammar.rules_upward}
    assert rules['pending'].arity == 1 and rules['compound'].arity == 2
    assert {'change', 'verb'}.isdisjoint(rules)
    assert 'exist' not in rules
    assert grammar.ws_absolute_starts == frozenset({'S'})
    assert 'generic' not in rules
    assert rules['lower_unary'].head_role == 1 and rules['lower_unary'].order_delta == -1
    assert rules['implies'].clause_form == 'implies'
    assert 'operator_argout1' not in grammar.ws_relative_starts
    assert 'implies_argout1' in grammar.ws_relative_starts


def test_clause_facets_preserve_operator_input_roles():
    grammar = Grammar()
    grammar.configure({'compose': {'rule': [
        {'_': 'change_argout1 = change.forward(change_argin1, change_argin2)', 'clause': 'S'},
        {'_': 'verb_argout1 = verb.forward(verb_argin1, verb_argin2)', 'clause': 'VP'},
        {'_': 'lower_argout1 = lower.forward(lower_argin1, lower_argin2)', 'head': 'argin2',
         'reference': 'argin2'}]}})
    rules = {rule.method_name: rule for rule in grammar.rules_upward}
    assert rules['change'].arity == rules['verb'].arity == 2
    assert rules['change'].clause_form == 'S' and rules['verb'].clause_form == 'VP'
    assert rules['lower'].head_role == 2
