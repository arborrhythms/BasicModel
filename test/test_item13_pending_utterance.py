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
    return bool(ready.all())


@contextmanager
def grammar_lesson(chooser, pending_column, monkeypatch):
    """Demonstrate retain/operator/operand choices."""
    opened = set()
    ordinary = chooser.choose_look

    def demonstrate(key, can_look, **options):
        if options.get('replay_action') is not None:
            return ordinary(key, can_look, **options)
        retain = pushing(chooser, options, can_look)
        action = torch.where(can_look, 0, 1)
        rules = options.get('rules')
        if not opened and can_demonstrate(options, pending_column, 1) and not retain.any():
            action = torch.full_like(action, 2 + len(chooser.fragment_kinds) + pending_column)
            opened.add('operator')
        options['replay_action'] = torch.where(retain, push_action(chooser, options), action)
        return ordinary(key, can_look, **options)

    with monkeypatch.context() as patch:
        patch.setattr(chooser, 'choose_look', demonstrate)
        yield opened.clear


@pytest.mark.usefixtures('serial_loop')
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
