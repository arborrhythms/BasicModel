"""Learn a pending application from demonstrations, then run fresh utterances."""
from contextlib import contextmanager

import pytest
import torch

from nomination_fixtures import recurrent_interpretation
from reading_fixtures import SourceOrder, push_action, pushing
from taught_cut import install, taught_cut
from test_compiled_word_chunk import _tiny_canonical_model
from test_item18_expect import read


def can_demonstrate(options, column, arity):
    rules = options.get('rules')
    if rules is None:
        return False
    ready = rules[:, column]
    context = options.get('loop_context')
    if context is not None:
        # The learned menu offers the rule even before STM has operands.
        ready = ready & (context[:, 3 if arity == 1 else 4] > 0)
    return bool(ready.all())


@contextmanager
def grammar_lesson(chooser, pending_column, monkeypatch):
    """Demonstrate retain/operator/operand choices; collect the real chooser inputs."""
    examples = []
    opened = set()
    ordinary = chooser.choose_look

    def demonstrate(key, can_attend, **options):
        if options.get('replay_action') is not None:
            return ordinary(key, can_attend, **options)
        retain = pushing(chooser, options, can_attend)
        action = torch.where(can_attend, 0, 1)
        rules = options.get('rules')
        if not opened and can_demonstrate(options, pending_column, 1) and not retain.any():
            action = torch.full_like(action, 2 + len(chooser.fragment_kinds) + pending_column)
            opened.add('operator')
        options['replay_action'] = torch.where(retain, push_action(chooser, options), action)
        choice = ordinary(key, can_attend, **options)
        if rules is not None and choice['eligible'].any():
            columns = torch.cat((chooser._look_menu_columns, chooser._rule_menu_columns,
                                 chooser._push_menu_column, chooser._tree_menu_columns))
            delimiter = options.get('delimiter_context')
            key = key if delimiter is None else key + delimiter
            examples.append((key.detach(), options['loop_context'].detach(), options['prefix'],
                             columns, choice['logits'].isfinite(), choice['action']))
        return choice

    with monkeypatch.context() as patch:
        patch.setattr(chooser, 'choose_look', demonstrate)
        yield opened.clear

    keys, contexts, prefixes, columns, legal, actions = zip(*examples)
    keys, legal, actions = map(torch.cat, (keys, legal, actions))
    prefix = {name: torch.cat([row[name] for row in prefixes]) for name in prefixes[0]}
    contexts = torch.cat(contexts).to(keys)
    opt = torch.optim.Adam([*chooser.chooser.parameters(), *chooser.loop_context_proj.parameters()], lr=.005)
    for _ in range(300):
        logits = chooser.menu_scores(
            keys, prefix, hidden_bias=chooser.loop_context_proj(contexts)
        ).index_select(-1, columns[0])
        loss = torch.nn.functional.cross_entropy(logits.masked_fill(~legal, -torch.inf), actions)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if loss.item() < .01:
            break


def test_complete_grammar_plain_mlp_expectation_runs_end_to_end(tmp_path, monkeypatch, eager_reading):
    """Reading complete-grammar utterances runs plain-MLP SymbolField expectation without process gating."""
    torch.manual_seed(19)
    model = _tiny_canonical_model(tmp_path, monkeypatch, batch_size=1, input_width=32,
        word_buckets='8', concept_rows=128, concept_meaning_width=4, grammar='complete.grammar',
        language_overrides={'rulesAvailable': '*'},
        training_overrides={'reconstructionPlacement': 'eager'})
    model._tensor_peer_while_eager = True
    install(model, taught_cut())
    model.eval()
    model._attention_supplied_reading = SourceOrder()
    owner = model._concept_owner()
    for name in ('brighten', 'dim', 'lamp', 'lantern'):
        recurrent_interpretation(owner, model.perceptualSpace.percept_store.spell_out(name.encode()),
                                 model.wholeSpace.property_rows_for_bytes(name), key=name)
    chooser = model._stm_reducer()
    language = model.languageSpace
    assert {'change', 'verb'}.isdisjoint(language.parts_of_speech.operations)
    binary = {rule.method_name for rule in language._compose_binary_rules}
    assert {'conjunction', 'disjunction', 'part', 'whole',
            'overlap', 'underlap', 'complement', 'connected'} <= binary
    assert {'union', 'intersection'}.isdisjoint(binary)
    column = chooser.r_reduce + [r.method_name for r in language._compose_unary_rules].index('pending')
    expectation = model.symbolSpace.expectation
    predictor = expectation.word_predictor
    captured = []

    def record_forecast(module, args, kwargs, output):
        captured.append(output.detach().clone())

    try:
        with predictor.register_forward_hook(record_forecast, with_kwargs=True):
            with grammar_lesson(chooser, column, monkeypatch) as begin:
                for text in ('brighten lamp', 'dim lamp', 'brighten lantern'):
                    model.dispatch_per_row_reset([True])
                    begin()
                    with torch.no_grad():
                        read(model, text)
        assert captured
        assert all(torch.isfinite(item).all() for item in captured)
    finally:
        model.End()
