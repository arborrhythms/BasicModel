"""Repeated lexical occurrences flow through direct operands and end at a clause."""
from collections import Counter
from argument_fixtures import argument_inventory, view_counts
from types import SimpleNamespace

import pytest
import torch

from PartsOfSpeech import PartsOfSpeech, formal_arguments, flow_mask, operation_name, update_flow


@pytest.mark.parametrize('compiled', (False, True))
def test_repeated_occurrences_keep_direct_counts_through_unary_and_clause(compiled):
    from Language import Grammar
    grammar = Grammar()
    grammar.load_from_grammar_file('complete.grammar')
    rules = {operation_name(rule): rule for rule in grammar.rules_upward if operation_name(rule)}
    # The clause is implies: complete.grammar retired change (28e060c45e).
    binary = tuple(rules[name] for name in ('intersection', 'compound', 'implies'))
    unary = (rules['marker'],)
    _, parts, ids = argument_inventory(formal_arguments((*binary, *unary)), count=3)
    # Arbitrary, distinct prior geometric scores expose a wrong occurrence gather.
    # The same word occurs twice; its second occurrence is not another word type.
    for word, argument in zip(ids, parts.arguments):
        parts.add(word, argument, parts.order_of(word))
    initial = view_counts(parts)
    word_ids = torch.tensor([ids[0], ids[1], ids[1], ids[2]])
    actions = ((0, -1, 0), (0, -1, 1), (0, -1, 2),
               (1, 0, 0), (1, 1, 0), (2, 0, 0),
               (0, -1, 3), (1, 2, 0), (2, 0, 0))
    program = SimpleNamespace(word_ids=word_ids, actions=torch.tensor(actions))
    probabilities = parts.argument_scores(word_ids, torch.zeros(1))
    binary_flow, unary_flow = tuple(map(flow_mask, binary)), tuple(map(flow_mask, unary))

    choices = tuple(None if kind == 0 else SimpleNamespace(
        applied=torch.tensor([True]), kind=torch.tensor([kind]),
        local_op=torch.tensor([local]), position=torch.tensor([position]), stack_arity=None)
        for kind, local, position in actions)

    def carry(probabilities):
        slab = probabilities.new_zeros(1, 5, probabilities.shape[-1])
        history = []
        for (kind, local, position), choice in zip(actions, choices):
            if kind == 0:
                slab = torch.cat((probabilities[position][None, None], slab[:, :-1]), 1)
            else:
                slab = update_flow(slab, choice, binary_flow, unary_flow)
            history.append(slab)
        return torch.stack(history)

    run = torch.compile(carry, backend='aot_eager', fullgraph=True) if compiled else carry
    observed = run(probabilities)
    a, b, _, c = probabilities
    # Independently stated word-occurrence carriers after each grammar step.
    expected_words = ((a,), (b, a), (b, b, a), (2*b, a), (2*b,),
                      (2*b,), (c, 2*b), (), ())
    expected = torch.zeros_like(observed)
    for index, words in enumerate(expected_words):
        if words:
            expected[index, 0, :len(words)] = torch.stack(words)
    torch.testing.assert_close(observed, expected, rtol=0, atol=0)
    assert view_counts(parts) == initial

    events = []
    add = parts.add
    def observed_add(word, argument, order=None):
        events.append((int(word), argument))
        add(word, argument, order)
    parts.add = observed_add
    parts.observe_kept(program, binary, unary)
    delta = {word: Counter(arg for member, arg in events if member == word) for word in ids}
    assert delta[ids[0]] == Counter({'compound_argin1':1})
    assert delta[ids[1]] == Counter({'intersection_argin1':1, 'intersection_argin2':1, 'intersection_argout1':2, 'compound_argin2':2, 'compound_argout1':2, 'marker_argin1':2, 'marker_argout1':2, 'implies_argin1':2})
    assert delta[ids[2]] == Counter({'implies_argin2':1})
    increments = Counter(arg for _, arg in events)
    assert view_counts(parts) == {arg: initial[arg] + increments[arg] for arg in parts.arguments}
    # Clause completion clears both occurrences before the final unary call.
    assert observed[-2:].count_nonzero() == 0
