"""The delimiters are operators of the one menu, each with its own flag."""
import torch

from test_item14_single_output import running


def test_positional_checkpoints_restore_the_flags_of_the_named_operators(tmp_path, monkeypatch):
    model = running(tmp_path, monkeypatch, 'look Delimiter2')
    try:
        language = model.attention.control
        fragment_names = tuple(n for n, _ in language._fragment_kinds)
        assert tuple(n for n in language.rule_names if n in fragment_names) == fragment_names
        for names in (language._post_delimiter_rules,):
            saved = language.state_dict()
            del saved['_extra_state']
            chosen = {'done', 'lowerFragment', 'Delimiter3', 'name'}
            saved['rule_available'] = torch.tensor([n in chosen for n in names])
            before = dict(zip(language.rule_names, language.rule_available.tolist()))
            language.load_state_dict(saved)
            for name in language.rule_names:
                assert bool(language.runs(name)) == (name in chosen if name in names else before[name])
    finally:
        model.End()


def test_old_tree_flags_and_chooser_embeddings_keep_their_places(tmp_path, monkeypatch):
    model = running(tmp_path, monkeypatch, 'look dequeue remember')
    try:
        language = model.attention.control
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
