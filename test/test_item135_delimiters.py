"""Grammar roles for delimiters are learned independently of the byte cut."""
import torch

from test_item14_single_output import running


def test_sixteen_unbound_delimiters_receive_grammar_credit(tmp_path, monkeypatch):
    model = running(tmp_path, monkeypatch, 'attend done Delimiter1 Delimiter16')
    try:
        language = model.languageSpace
        assert language.delimiter_names == tuple(f'Delimiter{i}' for i in range(1, 17))
        previous = torch.rand(3, language.delimiter_effect.shape[1])
        with torch.no_grad():
            language.delimiter_effect[0].fill_(1)
            language.delimiter_effect[-1].fill_(-1)
        seen = torch.tensor([True, False, True])
        byte = torch.tensor([41, 65, 63])
        after = language.read_delimiter(previous, byte, seen)
        assert torch.equal(after[1], previous[1])
        chooser = model._stm_reducer()
        choice = chooser.choose_look(torch.zeros_like(previous), torch.ones_like(seen),
                                     delimiter_context=after)
        choice['scores'].sum().backward()
        for role, enabled in enumerate((True,) + (False,) * 14 + (True,)):
            assert bool(language.delimiter_effect.grad[role].abs().sum()) == enabled
        grad = language.delimiter_binding.weight.grad
        assert grad[41].abs().sum() > 0 and grad[63].abs().sum() > 0
        assert grad[65].eq(0).all()
    finally:
        model.End()


def test_positional_checkpoints_restore_the_flags_of_the_named_operators(tmp_path, monkeypatch):
    model = running(tmp_path, monkeypatch, 'attend Delimiter2')
    try:
        language = model.languageSpace
        fragment_names = tuple(n for n, _ in language._fragment_kinds)
        assert tuple(n for n in language.rule_names if n in fragment_names) == fragment_names
        for names, has_delimiters in ((language._pre_delimiter_rules, False),
                                       (language._post_delimiter_rules, True)):
            saved = language.state_dict()
            del saved['_extra_state']
            if not has_delimiters:
                del saved['delimiter_binding.weight'], saved['delimiter_effect']
            chosen = {'done', 'lowerFragment', 'Delimiter3', 'name'}
            saved['rule_available'] = torch.tensor([n in chosen for n in names])
            before = dict(zip(language.rule_names, language.rule_available.tolist()))
            language.load_state_dict(saved)
            for name in language.rule_names:
                assert bool(language.runs(name)) == (name in chosen if name in names else before[name])
    finally:
        model.End()


def test_each_delimiter_can_supply_its_own_context():
    from types import SimpleNamespace
    from Language import LanguageSpace
    count = 16
    state = SimpleNamespace(delimiter_binding=torch.nn.Embedding(256, count),
                            delimiter_effect=torch.eye(count),
                            _delimiter_indices=torch.arange(count),
                            rule_available=torch.zeros(count, dtype=torch.bool))
    previous = torch.full((2, count), -1.)
    for index in range(count):
        state.rule_available.zero_()
        state.rule_available[index] = True
        result = LanguageSpace.read_delimiter(state, previous, torch.tensor([65, 66]),
                                              torch.tensor([True, False]))
        torch.testing.assert_close(result[0], state.delimiter_effect[index])
        torch.testing.assert_close(result[1], previous[1])

def test_old_tree_flags_and_chooser_embeddings_keep_their_places(tmp_path, monkeypatch):
    model = running(tmp_path, monkeypatch, 'attend dequeue remember')
    try:
        language = model.languageSpace
        chooser = language.language_layer.operation_layer.chooser
        state = language.state_dict()
        state['tree_available'] = torch.tensor([False, True, False, True])
        expected = language.tree_available.clone()
        expected[:4] = state['tree_available']
        language.load_state_dict(state)
        # The shared chooser is owned outside LanguageSpace.
        weights = chooser.state_dict()
        weights['menu_embedding'] = torch.full_like(chooser.menu_embedding[:-chooser.field_menu_rows], .375)
        chooser.load_state_dict(weights)
        torch.testing.assert_close(language.tree_available, expected)
        assert (chooser.menu_embedding[:-chooser.field_menu_rows] == .375).all()
    finally:
        model.End()
