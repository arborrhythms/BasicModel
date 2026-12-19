"""Every serial binding deposits each unit's code, the words and the delimiter, before comprehension."""
from pathlib import Path

import pytest
import torch


@pytest.mark.usefixtures('taught_models')
@pytest.mark.parametrize('configuration', ['XOR_grammar.xml', 'MM_grammar.xml', 'aligned'])
@pytest.mark.usefixtures('serial_loop')
def test_grammar_deposits_each_word_with_its_own_code(tmp_path, monkeypatch, configuration):
    import util
    from Memory import ShortTermMemory
    from PrependedSymbols import word_view
    monkeypatch.setattr(util, 'TheCompileBackend', 'none')
    if configuration == 'aligned':
        from test_compiled_word_chunk import _tiny_canonical_model
        # Repeated bind and non exhausted the budget after the first word.
        model = _tiny_canonical_model(tmp_path, monkeypatch, word_buckets='8', batch_size=4,
            language_overrides={'rulesAvailable': 'look enqueue symbolize interpret'})
        model.reconstruct_in_loop = False
        model._tensor_peer_while_eager = True
        model._chart_compose_per_word = lambda: None
    else:
        from test_mm_xor import _fresh_model
        import Models
        model, _, _ = _fresh_model(str(Path(Models.__file__).resolve().parents[1] / 'data' / configuration))
        if configuration == 'MM_grammar.xml':
            # A sign/Part can define an unknown label after the read.
            # Keep an absolute composition for this lexical read-back.
            from reading_fixtures import force_absolute_reading
            force_absolute_reading(model)
    # Every unit is read: the looks are supplied in source order,
    # look while a word is left (an untaught chooser need not read on), the
    # enqueue after each look (the loop forces none, item 1.4), then done.
    from reading_fixtures import WordsThenSpaces, take_no_rule
    monkeypatch.setattr(model, '_attention_supplied_reading', WordsThenSpaces(), raising=False)
    take_no_rule(model, monkeypatch)
    model.eval()
    texts = ['hello world', 'hello there', 'loving world', 'loving there']
    from nomination_fixtures import nominated_forms
    nominated_forms(model, texts)
    seen = []
    push = ShortTermMemory.functional_push_step_masked
    def observed(state, idea, gate, order, grammar_order, row, activation):
        import inspect
        caller = inspect.currentframe().f_back
        # A word's leaf is deposited by the round's lexical_leaf (45ba7fd9b8).
        if caller.f_code.co_name == 'lexical_leaf' and bool(gate.any()):
            local = caller.f_locals
            # Each row is at its own word: one index for each row.
            streams = torch.arange(len(idea), device=idea.device)
            index = torch.as_tensor(local['index'], device=idea.device).reshape(-1).expand(len(idea))
            own_rows = word_view(model.inputSpace, 'concept_rows')[streams, index]
            own_orders = word_view(model.inputSpace, 'concept_orders')[streams, index]
            atoms = model.inputSpace._ar_word_concept_atoms[streams, index]
            expected = model._concept_owner().interpret.activate(atoms, activation.reshape(-1),
                evidence=local['leaf_evidence'])
            start = model.symbolSpace.ltm_store.when_start
            if start is not None:
                # The word keeps the event's .where and .when bands.
                from architecture import WHERE_WIRES
                band = max(0, start - WHERE_WIRES)
                expected[:, band:start+4] = local['symbolic_event'][:, 0, band:start+4]
            live = gate.reshape(-1)
            # A unit with no word row (the delimiter) is deposited as the
            # attended order-zero concept (4dc9af0b6a); a word as itself.
            word = live & (own_rows >= 0)
            torch.testing.assert_close(idea[word], expected[word], rtol=0, atol=0)
            torch.testing.assert_close(row.reshape(-1)[word], own_rows[word], rtol=0, atol=0)
            torch.testing.assert_close(order.reshape(-1)[word], own_orders[word], rtol=0, atol=0)
            other = live & (own_rows < 0)
            if bool(other.any()):
                attended_row = local['attended_concept'][0].reshape(-1).to(row)
                torch.testing.assert_close(row.reshape(-1)[other], attended_row[other], rtol=0, atol=0)
                assert not bool(order.reshape(-1)[other].any())
            seen.extend(zip(index[live].tolist(), own_rows[live].tolist()))
        return push(state, idea, gate, order, grammar_order, row, activation)
    monkeypatch.setattr(ShortTermMemory, 'functional_push_step_masked', staticmethod(observed))
    try:
        inputs = model.inputSpace.prepInput(texts)
        with torch.no_grad():
            model(inputs)
        # Each text is a word, the space and a word. The space is a unit as
        # any other: it is perceived and deposited as a leaf, after the words.
        delimiter = [unit == 1 for unit, _ in seen]
        words = [row for unit, row in seen if unit != 1]
        assert len(words) == 8, f'every real word must be deposited once; observed {len(words)} word leaves'
        assert sum(delimiter) == 4, f'each sentence deposits its delimiter once; observed {sum(delimiter)}'
        assert delimiter == [False] * 8 + [True] * 4, 'the delimiter is read once no word is left'
        owner = model._concept_owner()
        expected_rows = {owner._concept_row_of(owner.interpret.word_for_form(word))
                         for word in ('hello', 'loving', 'world', 'there')}
        assert len(expected_rows) == 4
        assert set(words) == expected_rows
    finally:
        model.End()
        model.symbolSpace.soft_reset()
        torch._dynamo.reset()
