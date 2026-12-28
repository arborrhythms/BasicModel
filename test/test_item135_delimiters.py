"""The retired delimiters run nothing and still hold their checkpoint places."""
import torch

from test_item14_single_output import running


def test_positional_checkpoints_restore_the_flags_of_the_named_operators(tmp_path, monkeypatch):
    model = running(tmp_path, monkeypatch, 'look')
    try:
        language = model.attention.control
        fragment_names = tuple(n for n, _ in language._fragment_kinds)
        assert tuple(n for n in language.rule_names if n in fragment_names) == fragment_names
        for names in (language._post_delimiter_rules,):
            saved = language.state_dict()
            del saved['_extra_state']
            assert sum(name.startswith('Delimiter') for name in names) == 16
            chosen = {'done', 'lowerFragment', 'Delimiter3', 'name'}
            saved['rule_available'] = torch.tensor([n in chosen for n in names])
            before = dict(zip(language.rule_names, language.rule_available.tolist()))
            language.load_state_dict(saved)
            for name in language.rule_names:
                assert bool(language.runs(name)) == (name in chosen if name in names else before[name])
    finally:
        model.End()


def test_a_checkpoint_that_names_the_delimiters_loads_by_name_and_moves_no_row(tmp_path, monkeypatch):
    from IndependentComponents import _pack_state
    model = running(tmp_path, monkeypatch, 'look')
    try:
        language = model.attention.control
        operations = language.language_layer.operation_layer
        places = language._operator_places
        retired = [name for name in places if name not in language.rule_names]
        assert retired == ['enqueue'] + [f'Delimiter{i}' for i in range(1, 17)]
        assert tuple(name for name in places if name not in retired) == language.rule_names
        # An operator placed after the retired block keeps the row it had beyond them.
        rows = dict(zip(language.rule_names, operations._menu_rows.tolist()))
        act, project = rows['act'], min(rows[name] for name in language.FIELD_OPERATORS)
        assert project - act >= 17
        assert len(set(rows.values())) <= len(operations.chooser.table()) - 17
        saved = language.state_dict()
        saved['_extra_state'] = _pack_state(places)
        chosen = {'done', 'Delimiter3', 'enqueue', places[-1]}
        saved['rule_available'] = torch.tensor([name in chosen for name in places])
        language.load_state_dict(saved)
        assert {name for name in language.rule_names if language.runs(name)} == chosen - {'Delimiter3', 'enqueue'}
    finally:
        model.End()


def test_a_retired_name_cannot_be_declared_or_run(tmp_path, monkeypatch):
    import pytest
    from Language import Grammar
    with pytest.raises(ValueError, match='retired'):
        Grammar()._read_retired_operators({'retired': 'Old1 Old1'})
    with pytest.raises(ValueError, match='does not have'):
        running(tmp_path, monkeypatch, 'look Delimiter2')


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
        # The shared chooser is owned outside OperatorControl.
        weights = chooser.state_dict()
        weights['menu_embedding'] = torch.full_like(chooser.menu_embedding[:-chooser.field_menu_rows], .375)
        chooser.load_state_dict(weights)
        torch.testing.assert_close(language.tree_available, expected)
        assert (chooser.menu_embedding[:-chooser.field_menu_rows] == .375).all()
    finally:
        model.End()
