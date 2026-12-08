"""A rule of the grammar is available once it is taught (sigma-pi §19.135,
6; round 6d of item 1.7, eighteenth pass, item 1). Each rule has one
availability, by its name, held on the language space and saved with the
model; the key ``SymbolSpace.language.rulesAvailable`` names the rules
available at the start (the default ``* -done``: every operator but the
compose loop's ``done`` and its fragments). A rule not available
is on neither the compose chooser's menu nor the walk's. Measured input to
output on the lesson's model as it runs."""
import os

import pytest
import torch

from test_item17_places import minimal, model_for, nominate


def _start():
    start = int.from_bytes(os.urandom(6), 'little')
    torch.manual_seed(start)
    print('start', start)


def test_the_default_is_every_rule_and_the_values_are_saved(tmp_path, monkeypatch):
    model = model_for(tmp_path, monkeypatch)
    try:
        language = model.languageSpace
        fragments = [name for name, _ in language._fragment_kinds]
        assert fragments
        assert [n for n, a in zip(language.rule_names, language.rule_available.tolist()) if not a] == ['done', *fragments]
        keys = [key for key in model.state_dict() if key.endswith('languageSpace.rule_available')]
        assert keys, 'the availabilities are in the model state'
        saved = model.state_dict()
        saved[keys[0]] = torch.tensor([name == 'surface' for name in language.rule_names])
        model.load_state_dict(saved)
        assert [n for n, a in zip(language.rule_names, language.rule_available.tolist()) if a] == ['surface']
        language.make_available('part')
        assert [n for n, a in zip(language.rule_names, language.rule_available.tolist()) if a] == [
            'part', 'surface']
    finally:
        model.End()


def _record_taken_rules(monkeypatch, language, taken):
    """Each compose rule the loop's round takes in the first row, by name.
    The rounds of the loop choose the rules (``ComposeRounds.choose``); the
    per-word rounds outside it (``choose_operation``) were removed
    (325ed0c971). A round's rule is a column of the binary rules and then
    the unary ones (``configure_menu``)."""
    from Attention import ComposeRounds
    choose = ComposeRounds.choose
    names = tuple(rule.method_name for rule in (*language._compose_binary_rules,
                                                *language._compose_unary_rules))

    def chosen(self, *args, **kwargs):
        result = choose(self, *args, **kwargs)
        rule = int(result[3][0])
        if rule >= 0:
            taken.append(names[rule])
        return result
    monkeypatch.setattr(ComposeRounds, 'choose', chosen)


def test_with_no_rule_open_reconstruction_still_puts_back_the_words(tmp_path, monkeypatch):
    """The opening inverse precedes a grammar with no available compose rule."""
    import SentenceField
    from reading_fixtures import use_eager_reading
    from test_item18_expect import read
    _start()
    model = model_for(tmp_path, monkeypatch, rules='')
    use_eager_reading(monkeypatch)
    # Each word is read and enqueued in source order: the loop forces no
    # enqueue (572b84e38b) and an untaught chooser need not take the word.
    from reading_fixtures import read_in_source_order
    read_in_source_order(model, monkeypatch)
    # Learned legality (item 1.2) leaves the untaught chooser free to take an
    # operator that cannot run, round after round, and never look: the
    # supplied reading names only the look and the enqueue after it.
    monkeypatch.setattr(model.languageSpace, 'learned_legality', False)
    try:
        language = model.languageSpace
        groups = (language._compose_binary_rules, language._compose_unary_rules,
                  language._generate_binary_rules, language._generate_unary_rules)
        grammar = {rule.method_name for group in groups for rule in group}
        # The reference pair, interpret(symbolize(X)) taken at the looks
        # (f6afb29dac), are the only rules that run.
        assert [n for n, a in zip(language.rule_names, language.rule_available.tolist())
                if a and n in grammar] == ['symbolize', 'interpret']
        one, _, _ = minimal()
        nominate(model, one)
        language, held = model.languageSpace, dict(rules=[], errors=[], surfaces=[])
        charge, reconstruct = SentenceField.charge, SentenceField.reconstruct
        _record_taken_rules(monkeypatch, language, held['rules'])

        def charged(model_, errors, name, carrier, field, active, **kw):
            wanted = charge(model_, errors, name, carrier, field, active, **kw)
            value = errors._value(errors._terms[name + '.pyramid'])
            held['errors'].append((name, round(float(value.detach().sum()), 4)))
            return wanted

        def reconstructed(model_, record, errors, active, **kw):
            result = reconstruct(model_, record, errors, active, **kw)
            held['surfaces'].append(bytes(kw['second'].materialize().flatten().tolist()).rstrip(b'\0'))
            return result
        monkeypatch.setattr(SentenceField, 'charge', charged)
        monkeypatch.setattr(SentenceField, 'reconstruct', reconstructed)
        for word in one[:4]:
            with torch.no_grad():
                read(model, word)
                model.End()
        print('rules applied', held['rules'], '| surfaces', held['surfaces'],
              '| reconstruction errors', held['errors'])
        assert held['rules'] == []
        assert held['surfaces'] == [word.encode() for word in one[:4]]
    finally:
        model.End()


@pytest.mark.usefixtures('taught_models')
def test_one_rule_available_is_the_only_rule_on_either_menu(tmp_path, monkeypatch):
    """With one rule available, the compose chooser applies only it, and the
    walk's menu at the root admits no other rule."""
    import Generative
    from reading_fixtures import use_eager_reading
    from test_item18_expect import read
    _start()
    model = model_for(tmp_path, monkeypatch, rules='surface')
    use_eager_reading(monkeypatch)
    # The reading is supplied in source order with the first rule a round
    # is offered taken there: the loop's rounds choose among every
    # operator, unmasked by legality (572b84e38b), so an untaught chooser
    # need take no rule. What is offered is the model's own.
    from reading_fixtures import SourceOrder, take_offered_rules
    monkeypatch.setattr(model, '_attention_supplied_reading', SourceOrder(), raising=False)
    take_offered_rules(model, monkeypatch)
    try:
        # Rows of two words, which the taught cut divides at the space; a
        # word and its mark are one unit until a cut is learned there.
        _, two, _ = minimal()
        nominate(model, two)
        language = model.languageSpace
        names = (*language._generate_binary_names, *language._generate_unary_names, 'STOP')
        applied, admitted = [], set()
        menu = Generative.inverse_menu
        _record_taken_rules(monkeypatch, language, applied)

        def menus(*args, **kw):
            result = menu(*args, **kw)
            admitted.update(names[i] for i in result.admissible.any(0).nonzero().flatten().tolist())
            return result
        monkeypatch.setattr(Generative, 'inverse_menu', menus)
        for text in two[:4]:
            with torch.no_grad():
                read(model, text)
                model.End()
        print('applied', applied, '| admitted on the walk\'s menus', sorted(admitted))
        assert applied and set(applied) == {'surface'}
        assert admitted <= {'surface', 'STOP'}
    finally:
        model.End()


def test_legacy_push_name_is_rejected_in_rules_available(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match='rulesAvailable names operators the model does not have'):
        model_for(tmp_path, monkeypatch, rules='attend push')
