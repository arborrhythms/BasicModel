"""Clause structure belongs to grammar roles, never to lexical token tests."""
import torch

from Language import Grammar


def test_complete_grammar_declares_sentence_predicate_lowering_and_implication():
    grammar = Grammar()
    grammar.load_from_grammar_file('complete.grammar')
    rules = {rule.method_name: rule for rule in grammar.rules_upward}
    assert rules['pending'].arity == 1 and rules['modifier'].arity == 2
    assert {'change', 'verb'}.isdisjoint(rules)
    assert 'exist' not in rules
    assert grammar.ws_absolute_starts == frozenset({'IDEA'})
    assert 'generic' not in rules
    assert rules['lower_unary'].head_role == 1 and rules['lower_unary'].order_delta == -1
    assert rules['implies'].clause_form == 'implies'
    assert 'operator_argout1' not in grammar.ws_relative_starts
    assert grammar.ws_relative_starts == {'REL'}


def test_clause_facets_preserve_operator_input_roles():
    grammar = Grammar()
    grammar.configure({'Symbolic': {'compose': {'rule': [
        {'_': 'O1 = change(I1, I2)', 'clause': 'S'},
        {'_': 'O1 = verb(I1, I2)', 'clause': 'VP'},
        {'_': 'O1 = lower(I1, I2)', 'head': 'I2',
         'reference': 'I2'}]}}})
    rules = {rule.method_name: rule for rule in grammar.rules_upward}
    assert rules['change'].arity == rules['verb'].arity == 2
    assert rules['change'].clause_form == 'S' and rules['verb'].clause_form == 'VP'
    assert rules['lower'].head_role == 2


def test_sentence_categories_are_independent_of_order_and_checked_after_selection():
    from collections import namedtuple
    from ClauseScope import ClauseScope
    g = Grammar()
    g.load_from_grammar_file('complete.grammar')
    rules = {r.method_name: r for r in g.rules_upward if r.method_name}
    assert rules['lift'].order_delta == 1 and rules['lower_unary'].order_delta == -1
    assert rules['part'].sentence == ('NODE', 'NODE', 'REL')
    assert rules['implies'].sentence == ('REL', 'REL', 'REL')
    binary = ['part', 'conjunction', 'add', 'implies']
    unary = ['not', 'non', 'lift', 'lower_unary']
    scope = ClauseScope([rules[n] for n in binary], [rules[n] for n in unary])
    Choice = namedtuple('Choice', 'applied valid kind local_op position stack_arity')
    def run(state, name, accepted=True):
        pair = name in binary
        index = (binary if pair else unary).index(name)
        choice = Choice(*(torch.tensor([v]) for v in
                          (True, True, 1 if pair else 2, index, 0, 2 if pair else 1)))
        selected = scope.check_sentence(state, choice)
        assert selected.valid.item() and selected.applied.item() == accepted
        result, _ = scope.apply(state, selected, 0)
        if not accepted:
            assert torch.equal(state, result)
        return result

    ideas = scope.empty(torch.zeros(1, 3))
    run(ideas, 'not', False)
    run(ideas, 'conjunction', False)
    run(run(ideas, 'non'), 'add')
    relation = run(run(ideas, 'lift'), 'part')
    run(relation, 'add', False)
    run(relation, 'conjunction', False)
    run(relation, 'lift', False)
    run(relation, 'lower_unary', False)
    run(run(ideas, 'lift'), 'lower_unary')
    run(relation, 'not')
    run(relation, 'implies', False)
    pair = torch.cat((relation[:, :1], relation[:, :1]), dim=1)
    nested = run(pair, 'implies')
    both = torch.cat((nested[:, :1], relation[:, :1]), dim=1)
    run(run(both, 'conjunction'), 'not')
