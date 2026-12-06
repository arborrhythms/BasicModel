"""One generate output action emits one pending word."""
import torch

from test_item14_single_output import running


def test_a_walk_can_choose_output_twice_after_assessment_opens_it(tmp_path, monkeypatch):
    model = running(tmp_path, monkeypatch, 'attend done')
    try:
        language = model.languageSpace
        assert 'act' in language.generate_operators
        width = language._generate_policy_width
        event = torch.rand(1, 2, width)
        ids = torch.tensor([[1, 2]])
        def walk():
            with torch.no_grad():
                return model._output_generate_walk(event, 3, basis=event,
                    basis_valid=torch.ones(1, 2, dtype=torch.bool), initial_depth=torch.tensor([2]),
                    initial_references=ids, return_references=True, return_trace=True)
        (unused, count, pending, *_), refs = walk()
        assert count.item() == 0 and pending.item() and not refs.any()
        language.make_available('act')
        (words, count, pending, _, actions, *_), refs = walk()
        assert count.item() == 2 and not pending.item()
        assert torch.equal(refs[:, :2], ids)
        assert torch.equal(words[:, :2], event)
        output = len(language._generate_binary_ops) + len(language._generate_unary_ops)
        assert actions.tolist() == [[output, output, -1]]
    finally:
        model.End()


def test_symbolize_then_interpret_change_an_object_reference_before_each_output(tmp_path, monkeypatch):
    from OutputOccurrences import symbol_references
    from test_definition_rows import admit

    model = running(tmp_path, monkeypatch, 'attend done act')
    try:
        language = model.languageSpace
        pairs = [admit(model, word) for word in ('cat', 'dog')]
        references = [None, *(('sym', obj) for word, obj in pairs)]
        ids = torch.tensor([[1, 2]])
        symbols, words = symbol_references(model._concept_owner(), references, ids)
        # An object's symbol is a second address of its reference, and the
        # symbol's other concept is the object's word.
        assert [references[i] for i in symbols[1:3]] == [('sym', obj) for word, obj in pairs]
        assert [references[i] for i in words[symbols[1:3]]] == [('sym', word) for word, obj in pairs]
        names = torch.stack((symbols, words))
        event = torch.rand(1, 2, language._generate_policy_width)
        def walk():
            with torch.no_grad():
                return model._output_generate_walk(event, 6, basis=event,
                    basis_valid=torch.ones(1, 2, dtype=torch.bool), initial_depth=torch.tensor([2]),
                    initial_references=ids, reference_names=names, return_references=True, return_trace=True)
        (_, count, pending, *_), _ = walk()
        assert count.item() == 0 and pending.item()
        # ``interpret`` is above a ``symbolize`` only: alone, it names nothing.
        language.make_available('interpret')
        (_, count, pending, *_), _ = walk()
        assert count.item() == 0 and pending.item()
        language.make_available('symbolize')
        (words, count, pending, _, actions, *_), refs = walk()
        assert count.item() == 2 and not pending.item()
        output = len(language._generate_binary_ops) + len(language._generate_unary_ops)
        assert actions.tolist() == [[language.symbolize_action, language.name_action, output] * 2]
        assert torch.equal(words[:, :2], event)
        assert [references[i] for i in refs[0, :2]] == [('sym', word) for word, obj in pairs]
        from Generative import walk_bank
        from Output import PreparedGeneration
        with torch.no_grad():
            bank = walk_bank(model, event, None)
            prepared = PreparedGeneration((), event, bank, None, False)
            generated = model.generate(event, structure=None, occupied=torch.ones_like(ids, dtype=torch.bool),
                infix_rows=None, walk_options=None, prepared=prepared,
                references=(tuple(('sym', obj) for word, obj in pairs),))
        assert generated.counts.item() == 2
        identities = [ref[1] for ref in generated.references[0][:2]]
        assert set(identities) == {word for word, obj in pairs}
        from OutputOccurrences import realize
        with torch.no_grad():
            spoken, = generated.texts(realize(model, generated).materialize())
        assert spoken == ''.join(model._concept_owner().interpret.lexical_form(word) for word in identities)
    finally:
        model.End()
