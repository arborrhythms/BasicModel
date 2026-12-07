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
        logits = chooser.menu_scores(keys + chooser.loop_context_proj(contexts), prefix).index_select(-1, columns[0])
        loss = torch.nn.functional.cross_entropy(logits.masked_fill(~legal, -torch.inf), actions)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if loss.item() < .01:
            break


def present_noun(owner, units, point, lanes, identity=None):
    """One basic-level noun round. Its only recurrent input is the process field."""
    from Expectation import symbol_activations
    keys = owner._bank_keys.to(point)[None].expand(len(point), -1, -1)
    active = torch.ones(len(point), 1, dtype=torch.bool, device=point.device)
    # A token may carry its own lexical identity. Only the process units
    # cross the round boundary. The symbol field determines the active seats.
    activation = symbol_activations(keys, point[:, None], active, lanes[:, None],
        identities=identity, bank_ids=owner._bank_addresses, key_orders=owner._bank_orders,
        value_orders=torch.zeros_like(active, dtype=torch.long))
    context = point.new_zeros(len(point), owner._bank_order_count, 2 * point.shape[-1])
    context[:, 0, point.shape[-1]:] = point
    inputs = owner._prediction_inputs((keys, context, activation))
    return owner.word_predictor(*inputs, illumination=units, bound=active[:, 0],
                                addressed=active[:, 0]).sigmoid()


def test_complete_grammar_forecasts_lamps_from_written_commands(tmp_path, monkeypatch, eager_reading):
    torch.manual_seed(19)
    # This lesson supplies successive looks in text order, the taught word
    # cut, and three demonstrations. All grammar operations compete at evaluation.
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
    addresses = [owner._concept_row_of(owner.interpret.word_for_form(name))
                 for name in ('lamp', 'lantern')]
    chooser = model._stm_reducer()
    language = model.languageSpace
    assert {'change', 'verb'}.isdisjoint(language.parts_of_speech.operations)
    assert {'union', 'intersection', 'part', 'whole',
            'overlap', 'underlap', 'complement', 'connected'} <= {
        rule.method_name for rule in language._compose_binary_rules}
    column = chooser.r_reduce + [r.method_name for r in language._compose_unary_rules].index('pending')
    expectation = model.symbolSpace.expectation
    predictor = expectation.word_predictor
    captures, cues = [], []
    illuminate = predictor.illuminate

    def record_cue(value):
        units = illuminate(value)
        cues.append((value.detach().clone(), units.detach().clone()))
        return units

    def record_forecast(module, args, kwargs, output):
        if kwargs.get('addressed') is None or not kwargs['addressed'].all():
            return
        if not kwargs['bound'].all():
            return
        gate = kwargs['illumination']
        cue = next(value for value, units in reversed(cues) if torch.equal(units, gate))
        seats = torch.stack([(expectation._bank_addresses == address).nonzero().flatten()[0]
                             for address in addresses])
        inputs = tuple(x.detach().clone() if torch.is_tensor(x) else x for x in args)
        captures.append((cue, inputs, seats, output[:, seats].detach().sigmoid()))

    def utter(text):
        model.dispatch_per_row_reset([True])
        captures.clear()
        cues.clear()
        with torch.no_grad():
            read(model, text)
        assert captures, f'No pending application processed the operand in {text!r}'
        return captures[-1]

    commands = ('brighten lamp', 'dim lamp', 'brighten lantern', 'dim lantern')
    expected = torch.tensor([[[.75, .25], [.5, .5]], [[.25, .75], [.5, .5]],
                             [[.5, .5], [.75, .25]], [[.5, .5], [.25, .75]]])
    try:
        with monkeypatch.context() as patch, predictor.register_forward_hook(record_forecast, with_kwargs=True):
            patch.setattr(predictor, 'illuminate', record_cue)
            with grammar_lesson(chooser, column, monkeypatch) as begin:
                train = []
                for order in ((0, 1, 2), (2, 1, 0), (1, 2, 0), (0, 2, 1), (1, 0, 2)):
                    examples = {}
                    for index in order:
                        begin()
                        examples[index] = utter(commands[index])
                    train.append([examples[i] for i in range(3)])

        opt = torch.optim.Adam(predictor.parameters(), lr=.01)
        bound = torch.tensor([True])
        for step in range(800):
            logits = [predictor(*inputs, illumination=illuminate(cue), bound=bound, addressed=bound)[:, seats]
                      for cue, inputs, seats, _ in train[step % len(train)]]
            loss = (torch.cat(logits).sigmoid() - expected[:3]).square().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()

        with monkeypatch.context() as patch, predictor.register_forward_hook(record_forecast, with_kwargs=True):
            patch.setattr(predictor, 'illuminate', record_cue)
            from Memory import STMChunks as Tree
            from SymbolField import SymbolField
            supplied, results, open_units = [], [], []
            anticipate = SymbolField.anticipate

            original_focus = SymbolField.focus_process
            def record_open(field, state, language, **options):
                focus = original_focus(field, state, language, **options)
                if focus and focus.addressed.all() and not focus.bound.any():
                    open_units.append(focus.units.detach().clone())
                return focus

            patch.setattr(SymbolField, 'focus_process', record_open)

            def capture_tree(field, state, **options):
                previous_count = len(captures)
                anticipate(field, state, **options)
                if len(captures) > previous_count:
                    supplied.append((tuple(t.detach().clone() for t in state),
                                     None if field.source_lanes is None else field.source_lanes.clone()))

            patch.setattr(SymbolField, 'anticipate', capture_tree)
            for command_index, command in enumerate(commands):
                supplied.clear()
                open_units.clear()
                _, _, seats, result = utter(command)
                tree, lanes = supplied[-1]
                probe = SymbolField(expectation, strength=0., epsilon=1e-6, saturation='clip')
                probe.source_lanes = lanes
                focus = probe.focus_process(tree, language)
                assert focus.bound.all() and focus.addressed.all()
                with torch.no_grad():
                    anticipate(probe, tree, language=language, application=focus)
                torch.testing.assert_close(probe.pending[1][:, seats].sigmoid(), result, atol=.065, rtol=0)
                # Clear the actual STM node tensors, then offer the old focus.
                # Its numerical address alone cannot sustain the application.
                empty = Tree.clear(tree, torch.ones_like(tree[Tree.STACK], dtype=torch.bool))
                cleared = probe.focus_process(empty, language, previous=focus)
                assert (cleared.units == 1).all()
                assert not cleared.bound.any() and (cleared.root < 0).all()
                anticipate(probe, empty, language=language, application=cleared)
                assert not probe.read().observed.any()
                assert open_units, 'the verb must select its units before the noun arrives'
                units = open_units[-1]
                torch.testing.assert_close(units, focus.units)
                # Keep the verb round fixed and independently present either noun,
                # even the one absent from this utterance. The cleared tree is unused.
                from TreeRead import application_prefix
                prefix = application_prefix(language, tree)[0]
                leaves = [slot for slot in prefix.tolist() if slot >= 0 and
                          (tree[Tree.CHILDREN][0, slot] < 0).all()]
                slot = leaves[-1]
                token = tree[Tree.BUFFER][:, slot]
                identity = tree[Tree.ROWS][:, slot:slot + 1]
                noun_index = command_index // 2
                assert identity.item() == addresses[noun_index]
                evidence = token.new_tensor([[1., 0.]]) if lanes is None else lanes[:, slot]
                with torch.no_grad():
                    replay = present_noun(expectation, units, token, evidence, identity)
                torch.testing.assert_close(replay[:, seats], result, atol=.065, rtol=0)
                verb_index = command_index % 2
                for noun_index, seat in enumerate(seats):
                    point = expectation._bank_keys[seat:seat + 1]
                    with torch.no_grad():
                        forecast = present_noun(expectation, units, point, point.new_tensor([[1., 0.]]))
                    torch.testing.assert_close(forecast[:, seats], expected[2 * noun_index + verb_index][None],
                                               atol=.065, rtol=0)
                results.append(result)
            result = torch.cat(results)
            print('Fresh utterance, two lanes for lamp and lantern:', result.tolist())
            torch.testing.assert_close(result, expected, atol=.065, rtol=0)
            for forced in (0., 1.):
                def fixed(value):
                    units = torch.full_like(illuminate(value), forced)
                    cues.append((value, units))
                    return units
                patch.setattr(predictor, 'illuminate', fixed)
                bright, dim = [utter(command)[3] for command in commands[:2]]
                torch.testing.assert_close(bright, dim, atol=.065, rtol=0)
    finally:
        model.End()


@contextmanager
def written_command_model(monkeypatch, tmp_path, words):
    model = _tiny_canonical_model(tmp_path, monkeypatch, batch_size=1, input_width=32,
        word_buckets='8', concept_rows=128, concept_meaning_width=4, grammar='complete.grammar',
        language_overrides={'rulesAvailable': '*'}, training_overrides={'reconstructionPlacement': 'eager'})
    try:
        model._tensor_peer_while_eager = True
        install(model, taught_cut())
        model.eval()
        model._attention_supplied_reading = SourceOrder()
        space = model._concept_owner()
        for name in words:
            recurrent_interpretation(space, model.perceptualSpace.percept_store.spell_out(name.encode()),
                                     model.wholeSpace.property_rows_for_bytes(name), key=name)
        yield model
    finally:
        model.End()


def test_written_command_can_bind_a_demonstrated_union(monkeypatch, tmp_path, eager_reading):
    import SymbolField
    words = ('brighten', 'lamp', 'lantern')
    with written_command_model(monkeypatch, tmp_path, words) as model:
        space = model._concept_owner()
        chooser, language = model._stm_reducer(), model.languageSpace
        choose = chooser.choose_look
        pending = chooser.r_reduce + [r.method_name for r in language._compose_unary_rules].index('pending')
        union = [r.method_name for r in language._compose_binary_rules].index('union')
        scheduled = []
        def demonstrate(key, can_attend, **options):
            if options.get('replay_action') is None:
                retain = pushing(chooser, options, can_attend)
                action = torch.where(can_attend, 0, 1)
                rules = options.get('rules')
                if rules is not None and not retain.any():
                    target = pending if not scheduled else union
                    if (not scheduled or (len(scheduled) == 1 and not can_attend.any())) and can_demonstrate(options, target, 1 if not scheduled else 2):
                        action = torch.full_like(action, 2 + len(chooser.fragment_kinds) + target)
                        scheduled.append(target)
                options['replay_action'] = torch.where(retain, push_action(chooser, options), action)
            return choose(key, can_attend, **options)

        seen = []
        reduce_operand = SymbolField.reduced_operand
        def observe(owner, *args):
            result = reduce_operand(owner, *args)
            if result is not None:
                members = [space.interpret.word_for_form(word) for word in words]
                seen.append(torch.stack([result[1][0, owner._bank_ids == cid].amax(0) for cid in members]))
            return result
        monkeypatch.setattr(chooser, 'choose_look', demonstrate)
        monkeypatch.setattr(SymbolField, 'reduced_operand', observe)
        with torch.no_grad():
            read(model, 'brighten lamp lantern')
        assert scheduled == [pending, union]
        assert seen and not seen[-1][0].any() and (seen[-1][1:, 0] > 0).all(), seen


def demonstrate_curried_syntax(chooser, language, monkeypatch):
    binary = [rule.method_name for rule in language._compose_binary_rules]
    unary = [rule.method_name for rule in language._compose_unary_rules]
    pending = chooser.r_reduce + unary.index('pending')
    compound = binary.index('compound')
    schedule = [pending, compound, pending]
    taken = []
    choose = chooser.choose_look
    def demonstrate(key, can_attend, **options):
        if options.get('replay_action') is None:
            retain = pushing(chooser, options, can_attend)
            rules = options.get('rules')
            action = torch.where(can_attend, 0, 1)
            if len(taken) < len(schedule) and rules is not None and not retain.any():
                target = schedule[len(taken)]
                if can_demonstrate(options, target, 2 if target == compound else 1):
                    action = torch.full_like(action, 2 + len(chooser.fragment_kinds) + target)
                    taken.append(target)
            options['replay_action'] = torch.where(retain, push_action(chooser, options), action)
        return choose(key, can_attend, **options)

    monkeypatch.setattr(chooser, 'choose_look', demonstrate)
    return schedule, taken


def test_written_modifier_returns_a_process_for_the_final_noun(monkeypatch, tmp_path, eager_reading):
    from Memory import STMChunks as Tree
    from SymbolField import SymbolField
    words = ('slowly', 'brighten', 'lamp')
    with written_command_model(monkeypatch, tmp_path, words) as model:
        chooser, language = model._stm_reducer(), model.languageSpace
        schedule, taken = demonstrate_curried_syntax(chooser, language, monkeypatch)
        seen = []
        focus = SymbolField.focus_process
        def observe(field, tree, language, **kwargs):
            result = focus(field, tree, language, **kwargs)
            if result and bool(result.bound[0]):
                node = int(result.verb[0])
                left, right = tree[Tree.CHILDREN][0, node].tolist()
                if min(left, right) >= 0:
                    adv = int(tree[Tree.CHILDREN][0, left, 0])
                    if adv >= 0:
                        slots = [adv, right, int(result.subject[0])]
                        seen.append(tree[Tree.ROWS][0, slots].tolist())
            return result
        monkeypatch.setattr(SymbolField, 'focus_process', observe)
        with torch.no_grad():
            read(model, ' '.join(words))
        space = model._concept_owner()
        expected = [space._concept_row_of(space.interpret.word_for_form(word)) for word in words]
        assert taken == schedule
        assert expected in seen


@pytest.mark.parametrize("seed", [19, 23, 41])
def test_transitive_forecast_follows_written_participant_order(monkeypatch, tmp_path, eager_reading, seed):
    # Prefix presentation: touch, object, subject. Teach object-dependent
    # evidence changes on the subject and hold out both swapped test clauses.
    torch.manual_seed(seed)
    names = ('lamp', 'lantern', 'torch')
    with written_command_model(monkeypatch, tmp_path, ('touch', *names)) as model:
        chooser = model._stm_reducer()
        schedule, taken = demonstrate_curried_syntax(chooser, model.languageSpace, monkeypatch)
        owner = model.symbolSpace.expectation
        predictor = owner.word_predictor
        space = model._concept_owner()
        addresses = [space._concept_row_of(space.interpret.word_for_form(name)) for name in names]
        samples, cues, refinements = [], [], []
        illuminate, refine = predictor.illuminate, predictor.refine_process

        def capture_cue(point):
            units = illuminate(point)
            cues.append((point.detach(), units.detach()))
            return units

        def capture_refinement(point, units):
            base = next(p for p, u in reversed(cues) if torch.equal(units, u))
            result = refine(point, units)
            refinements.append((base, point.detach(), result.detach()))
            return result

        monkeypatch.setattr(predictor, 'illuminate', capture_cue)
        monkeypatch.setattr(predictor, 'refine_process', capture_refinement)

        def observe(module, args, kwargs, logits):
            if kwargs.get('addressed') is None or not (kwargs['addressed'] & kwargs['bound']).all():
                return
            seats = torch.stack([(owner._bank_addresses == a).nonzero().flatten()[0] for a in addresses])
            samples.append((args, kwargs.copy(), seats, logits[:, seats].detach().sigmoid()))

        def read_pair(obj, subject):
            model.dispatch_per_row_reset([True])
            taken.clear()
            samples.clear()
            cues.clear()
            refinements.clear()
            with torch.no_grad(), predictor.register_forward_hook(observe, with_kwargs=True):
                read(model, f'touch {names[obj]} {names[subject]}')
            assert taken == schedule and samples
            args, kwargs, seats, result = samples[-1]
            assert kwargs['participant_seats'][0, seats].tolist() == [i == subject for i in range(3)]
            base, point = next((v, p) for v, p, u in reversed(refinements)
                               if torch.equal(u, kwargs['illumination']))
            return base, point, args, kwargs, seats, result

        def target(obj, subject):
            result = torch.full((1, 3, 2), .5)
            result[0, subject] = torch.tensor((.75, .25) if obj == 0 else (.25, .75))
            return result

        # Each object occurs with two subjects. Neither test clause is trained.
        training = [(read_pair(o, s), target(o, s)) for o, s in ((0, 0), (0, 2), (1, 1), (1, 2))]
        # Replay the learner's own verb and object inputs, so the loss can
        # train the conditioning step as well as the final subject readout.
        optimizer = torch.optim.Adam(predictor.parameters(), lr=.005)
        with monkeypatch.context() as training_patch:
            training_patch.setattr(predictor, 'illuminate', illuminate)
            training_patch.setattr(predictor, 'refine_process', refine)
            for _ in range(650):
                predictions = []
                for (verb, obj, args, kwargs, seats, _), _target in training:
                    units = refine(obj, illuminate(verb))
                    predictions.append(predictor(*args, **dict(kwargs, illumination=units))[:, seats].sigmoid())
                loss = (torch.cat(predictions) - torch.cat([t for _, t in training])).square().mean()
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
        for obj, subject in ((0, 1), (1, 0)):
            *_, result = read_pair(obj, subject)
            torch.testing.assert_close(result, target(obj, subject), rtol=0, atol=.065)
