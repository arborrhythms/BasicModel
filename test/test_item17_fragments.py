"""Certificate 50 (plan §9.17.5.14): fragments by part of speech. One
operator of the compose loop for each composing operation with a result,
taken by the round's chooser once it runs (``rulesAvailable`` names it or
``*Fragment``; ``*`` names none); taking it reads what the look returned as
one idea, which stands in the syntax as that operation's result, with its
seat ``<op>_argout1``; System 2 teaches it whether or not it runs."""
import pytest
import torch

import FragmentRead
from test_item18_expect import lesson, read

DETERMINED = ('the cat', 'a dog', 'the ball', 'a man')


def closes(monkeypatch):
    """Each close's kept program, its leaves' word slots, and its path's looks."""
    from Models import BasicModel
    seen = []
    latest_looks = [()]
    leaf_positions = FragmentRead.leaf_positions
    commit_sentence = BasicModel._commit_sentence

    def capture_leaves(host, looks, batch):
        latest_looks[0] = looks
        return leaf_positions(host, looks, batch)

    def capture_commit(host, state, sid, active, observation):
        out = commit_sentence(host, state, sid, active, observation)
        seen.append(dict(program=observation['entries'][0], slots=list(host._sentence_read_order[0]),
                         looks=latest_looks[0]))
        return out

    monkeypatch.setattr(FragmentRead, 'leaf_positions', capture_leaves)
    monkeypatch.setattr(BasicModel, '_commit_sentence', capture_commit)
    return seen


def root_seat(model, entry):
    program = entry['program']
    nodes = FragmentRead.taken(entry['looks'], 0)
    index = program.action_index
    return [FragmentRead.seat(model.languageSpace, program, at, entry['slots'], nodes) for at in index.roots]


def raise_fragments(model):
    """Every fragment operator raised, as a curriculum raises an operator."""
    for name, _ in model._stm_reducer().fragment_kinds:
        model.languageSpace.make_available(name)


def taught_lower(tmp_path, monkeypatch, passes=4):
    """A model of the grammar with ``lower`` (a determiner and a noun) as its
    one composing rule, taught on sentences of a determiner and a noun while
    its fragments do not run, then with every fragment raised. Returns the
    model and the closes of the taught sentences read once more, step by
    step: a training close keeps no reading (9c9ec6de75), so the parse the
    teaching composes is read where a sentence keeps its close."""
    from taught_cut import taught
    from test_item17_places import model_for
    from reading_fixtures import use_eager_reading
    from nomination_fixtures import nominated_sentences
    use_eager_reading(monkeypatch)
    # Read whole: once the reconstruction is right, omission would hide a
    # word, and a sentence of one word is no determiner and noun.
    model = taught(lambda: model_for(tmp_path, monkeypatch, rules='lower', grammar='default.grammar',
                                     architecture_overrides={'omissionTarget': 1}))
    # Taught before its fragments run: none runs under the default flags.
    assert not model.languageSpace.fragments_run()
    nominated_sentences(model, list(DETERMINED))
    # The lesson's sentences are read whole, their words in their order (a
    # supplied reading): a reading the model samples may take ``done`` after
    # one word, and one word is no determiner and noun.
    from reading_fixtures import SourceOrder
    model._attention_supplied_reading = SourceOrder()
    # The push of each word is supplied in the test only: the loop forces none.
    from reading_fixtures import take_binary_rules
    take_binary_rules(model, monkeypatch, operation='lower')
    try:
        for _ in range(passes):
            for text in DETERMINED:
                read(model, text, training=True)
                model.End()
        seen = closes(monkeypatch)
        for text in DETERMINED:
            with torch.no_grad():
                read(model, text)
                model.End()
    finally:
        model._attention_supplied_reading = None
    model.languageSpace.make_available('lowerFragment')
    return model, list(seen)


def take_fragment(model, monkeypatch, name='lowerFragment'):
    from reading_fixtures import UnitOrder, pushing
    model._attention_supplied_reading = UnitOrder()
    layer = model._stm_reducer()
    kind = [n for n, _ in layer.fragment_kinds].index(name)
    original = layer.choose_look

    def choose(key, can_look, **options):
        if options.get('replay_action') is None:
            push = pushing(layer, options, can_look)
            take = can_look & ~push
            if bool(take.any()):
                options['replay_action'] = torch.where(take, 2 + kind, -1)
        return original(key, can_look, **options)

    monkeypatch.setattr(layer, 'choose_look', choose)


def test_50a_each_kind_is_an_operator_derived_from_the_grammar(tmp_path, monkeypatch):
    model = lesson(tmp_path, monkeypatch)
    try:
        from PartsOfSpeech import operation_name
        language, layer = model.languageSpace, model._stm_reducer()
        kinds = dict(layer.fragment_kinds)
        print('fragment kinds', kinds)
        rules = (*language._compose_binary_rules, *language._compose_unary_rules)
        composing = {operation_name(rule) for rule in rules}
        assert kinds['lowerFragment'] == 'lower_argout1'
        # 28e060c45e retired the compose rules change and verb from the
        # complete grammar (a clause is a pending application): no fragment
        # derives from them.
        assert 'changeFragment' not in kinds and 'verbFragment' not in kinds
        for name, seat in kinds.items():
            op = FragmentRead.operation(name)
            assert name == op + 'Fragment' and seat == op + '_argout1' and op in composing
            assert seat in language.parts_of_speech.index
        # A word's reading, an operation of two results, the field's rules and
        # the operations of thought have none.
        for op in ('symbolize', 'interpret', 'sign', 'swap', 'intersection', 'union', 'recall', 'isTrue', 'act'):
            assert op + 'Fragment' not in kinds
        # Each is an operator of the model with its running flag, last; under
        # the default flags (``* -done``) none runs.
        names = language.rule_names
        assert names[-len(kinds):] == tuple(kinds)
        assert not bool(language.available_fragments().any())
        rows = layer.r_reduce + layer.r_apply + 6 + len(kinds)
        assert layer.chooser.tool_embedding.shape[0] == layer.chooser.n_copy + rows
        assert layer._look_operator_rows.tolist() == list(range(rows - len(kinds) - 2, rows))
    finally:
        model.End(); model.symbolSpace.soft_reset()


def test_50b_an_untaught_chooser_gives_no_fragment_more_than_another_operator(tmp_path, monkeypatch):
    model = lesson(tmp_path, monkeypatch)
    try:
        layer = model._stm_reducer()
        K = len(layer.fragment_kinds)
        keys = torch.randn(256, layer.d_model)
        can = torch.ones(len(keys), dtype=torch.bool)
        # With the default flags no fragment runs, and done does not: the
        # untaught model takes look at every state.
        with torch.no_grad():
            choice = layer.choose_look(keys, can)
        legal = torch.isfinite(choice['logits']).all(0)
        assert legal.tolist() == [True, False] + [False] * K
        assert bool(choice['action'].eq(0).all()) and bool((choice['fragment'] < 0).all())
        # With every fragment raised (``*Fragment``) each legal operator is
        # equally likely to the untaught chooser.
        raise_fragments(model)
        with torch.no_grad():
            choice = layer.choose_look(keys, can)
        probability = torch.softmax(choice['logits'], -1)
        legal = torch.isfinite(choice['logits']).all(0)
        assert legal.tolist() == [True, False] + [True] * K
        mean = probability.mean(0)[legal]
        taken = torch.bincount(choice['action'], minlength=2 + K)
        print('mean probability, look then each fragment:', [round(float(p), 4) for p in mean])
        print('times taken over 256 states, look then each fragment:', taken[legal].tolist())
        uniform = 1. / int(legal.sum())
        assert bool((mean <= 2 * uniform).all()) and bool((mean >= uniform / 2).all())
        assert bool((mean[1:] <= 2 * mean[0]).all())
    finally:
        model.End(); model.symbolSpace.soft_reset()


@pytest.mark.usefixtures('serial_loop')
def test_50c_after_teaching_lowerFragment_is_taken_on_a_determiner_and_noun(tmp_path, monkeypatch):
    assert not hasattr(FragmentRead, 'complete')
    model, taught = taught_lower(tmp_path, monkeypatch)
    try:
        seats = model.languageSpace.parts_of_speech.index
        # The teacher composes each sentence as lower(determiner, noun).
        composed = [entry for entry in taught if not FragmentRead.taken(entry['looks'], 0)]
        assert composed and all(
            [name for _, _, name in FragmentRead.constituents(model.languageSpace, e['program'], e['slots'])] == ['lower']
            for e in composed)
        nodes = []
        # The loop hands the grammar the fragment's value and its row of the
        # parts of speech (FragmentRead.node_input), written to no table.
        node_input = FragmentRead.node_input

        def capture(host, payload, index, rows, held):
            value, entry = node_input(host, payload, index, rows, held)
            if held is not None and entry is not None and bool((rows & held['taking'] & (held['index'] == index)).any()):
                nodes.append(dict(table=entry[1][0].detach().clone(),
                                  value=value[0][0, 0].detach().clone(), idea=held['idea'][0].detach().clone()))
            return value, entry
        monkeypatch.setattr(FragmentRead, 'node_input', capture)
        take_fragment(model, monkeypatch, 'lowerFragment')
        seen = closes(monkeypatch)
        for text in DETERMINED:
            with torch.no_grad():
                read(model, text)
                model.End()
        lower = [n for n, _ in model._stm_reducer().fragment_kinds].index('lowerFragment')
        for text, entry in zip(DETERMINED, seen):
            fragments = FragmentRead.taken(entry['looks'], 0)
            print(f'{text!r}: fragments taken {fragments}, leaves {len(entry["program"].leaves)}')
        spans = [words for entry in seen for kind, words in FragmentRead.taken(entry['looks'], 0).values()
                 if kind == lower]
        # Taken over the determiner and the noun; the delimiter between them
        # is a unit of its own, taken at its own look.
        assert (0, 2) in spans and all(words in ((0, 2), (1,)) for words in spans)
        assert nodes
        for node in nodes:
            assert float(node['table'][seats['lower_argout1']]) == 1.
            torch.testing.assert_close(node['value'], node['idea'].to(node['value']))
    finally:
        model.End(); model.symbolSpace.soft_reset()


@pytest.mark.usefixtures('serial_loop')
def test_50d_the_parse_with_the_fragment_has_the_root_seat_of_the_parse_composed(tmp_path, monkeypatch):
    model, taught = taught_lower(tmp_path, monkeypatch)
    try:
        composed = [root_seat(model, e) for e in taught if not FragmentRead.taken(e['looks'], 0)]
        take_fragment(model, monkeypatch, 'lowerFragment')
        seen = closes(monkeypatch)
        for text in DETERMINED:
            with torch.no_grad():
                read(model, text)
                model.End()
        whole = [root_seat(model, e) for e in seen if FragmentRead.taken(e['looks'], 0)]
        print('root seats composed step by step', composed)
        print('root seats with the fragment', whole)
        assert composed and whole
        assert all(seats == ['lower_argout1'] for seats in composed + whole)
        # The fragment's parse has one node in place of two words and an
        # operation, and one for the delimiter where it is taken as well.
        taken = [(len(e['program'].leaves), FragmentRead.taken(e['looks'], 0)) for e in seen]
        lower = [name for name, _ in model._stm_reducer().fragment_kinds].index('lowerFragment')
        assert all(leaves == len(fragments) and (lower, (0, 2)) in fragments.values()
                   for leaves, fragments in taken if fragments), taken
    finally:
        model.End(); model.symbolSpace.soft_reset()


@pytest.mark.usefixtures('serial_loop')
def test_50e_no_form_row_or_symbol_is_made_for_a_fragment(tmp_path, monkeypatch):
    model, _ = taught_lower(tmp_path, monkeypatch)
    try:
        from Spaces import _concept_alloc_of
        alloc = _concept_alloc_of(model._concept_owner())

        def state():
            return (alloc.next_id, len(alloc.concepts), frozenset(alloc.word_forms))
        calls = []
        for name in ('take', 'node_input'):
            original = getattr(FragmentRead, name)

            def wrapped(*args, _original=original, _name=name, **kwargs):
                before = state()
                value = _original(*args, **kwargs)
                calls.append((_name, before == state()))
                return value
            monkeypatch.setattr(FragmentRead, name, wrapped)
        seen = closes(monkeypatch)
        # A fragment is taken where its look is pushed; the push is supplied
        # in the test only (the loop forces none). The look is the chooser's.
        from reading_fixtures import push_where_offered; push_where_offered(model, monkeypatch)
        take_fragment(model, monkeypatch)
        for _ in range(2):
            for text in DETERMINED:
                read(model, text, training=True)
                model.End()
        taken = [FragmentRead.taken(entry['looks'], 0) for entry in seen]
        print('fragments taken', taken)
        assert any(taken)
        assert {'take', 'node_input'} <= {name for name, _ in calls} and all(same for _, same in calls)
        # No form spans two words (the space itself is a unit, and has its own).
        assert not any(len(str(form).split()) > 1 for form in alloc.word_forms)
    finally:
        model.End(); model.symbolSpace.soft_reset()


def test_50f_a_saved_model_with_the_old_flags_loads(tmp_path, monkeypatch):
    model = lesson(tmp_path, monkeypatch)
    try:
        language, layer = model.languageSpace, model._stm_reducer()
        K = len(layer.fragment_kinds)
        saved = {key: value.clone() if torch.is_tensor(value) else value
                 for key, value in model.state_dict().items()}
        old = {}
        for key, value in saved.items():
            if key.endswith('languageSpace.rule_available'):
                # The flags saved before the fragments: every one but the last
                # K, with done raised and surface lowered to tell them from
                # the start's.
                value = value[:-K].clone()
                value[language.rule_names.index('done')] = True
                value[language.rule_names.index('surface')] = False
            elif key.endswith('operation_layer.chooser.tool_embedding') or key.endswith(
                    'operation_layer.chooser.what_projection.weight'):
                value = value[:-K].clone()
            old[key] = value
        with torch.no_grad():
            layer.chooser.tool_embedding.add_(1.)
        model.load_state_dict(old)
        names = language.rule_names
        running = [n for n, a in zip(names, language.rule_available.tolist()) if a]
        assert 'done' in running and 'surface' not in running
        # Each fragment runs as the model held it at the load: as
        # rulesAvailable names it, under the default not at all.
        assert not any(name in running for name, _ in layer.fragment_kinds)
        table = layer.chooser.tool_embedding.detach()
        rows = len(table) - K
        key = next(k for k in old if k.endswith('operation_layer.chooser.tool_embedding'))
        torch.testing.assert_close(table[:rows], old[key])
        # The fragments' rows are those the model held at the load.
        torch.testing.assert_close(table[rows:], saved[key][rows:] + 1.)
    finally:
        model.End(); model.symbolSpace.soft_reset()


def test_50g_the_tokens_of_rulesAvailable_raise_the_fragments(tmp_path, monkeypatch):
    """``*`` names every operator that is not a fragment, ``*Fragment``
    every fragment and ``lowerFragment`` that one; ``-`` leaves out what it
    names, whatever else names it."""
    from test_compiled_word_chunk import _tiny_canonical_model
    import util
    monkeypatch.setattr(util, 'TheCompileBackend', 'none')
    found = {}
    for k, rules in enumerate(('* -done', '* *Fragment -lowerFragment', '* lowerFragment', '* *Fragment -*Fragment')):
        (tmp_path / str(k)).mkdir()
        model = _tiny_canonical_model(tmp_path / str(k), monkeypatch, word_buckets='8', input_width=32,
                                      concept_rows=32, training_overrides={'reconstructionPlacement': 'eager'},
                                      language_overrides={'rulesAvailable': rules})
        try:
            language = model.languageSpace
            kinds = [name for name, _ in language._fragment_kinds]
            found[rules] = {name for name, on in zip(kinds, language.available_fragments().tolist()) if on}
            assert bool(language.runs('look')) and bool(language.runs('interpret'))
            assert language.fragments_run() == bool(found[rules])
        finally:
            model.End(); model.symbolSpace.soft_reset()
    print({rules: sorted(on) for rules, on in found.items()})
    assert found['* -done'] == set() and found['* *Fragment -*Fragment'] == set()
    assert found['* lowerFragment'] == {'lowerFragment'}
    assert found['* *Fragment -lowerFragment'] == set(kinds) - {'lowerFragment'} and len(kinds) > 1
