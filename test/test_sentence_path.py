"""The whole derivation owns its keep, exposure, and single departure credit."""
import pytest
import torch
from nomination_fixtures import recurrent_word


@pytest.mark.parametrize("decoded_length", [0, 3, 5, 8])
def test_omission_compares_only_complete_observed_byte_spans(decoded_length):
    from Omission import correct_spans
    raw = torch.tensor([[0, 1, 2, 3, 4], [9, 8, 7, 6, 5]])
    decoded = torch.nn.functional.pad(raw, (0, 3))[:, :decoded_length].clone()
    if decoded_length > 1:
        decoded[1, 1] = 0
    spans = torch.tensor([[[0, 0], [0, 2], [1, 2]], [[0, 5], [4, 7], [6, 6]]]).expand(2, -1, -1, -1)
    expected = torch.tensor([[[hi <= decoded_length and torch.equal(raw[b, lo:hi], decoded[b, lo:hi])
                               for lo, hi in word] for word in spans[b].tolist()] for b in range(2)])
    assert torch.equal(correct_spans(raw, decoded, spans), expected)


def test_thought_content_growth_preserves_structure_and_trial_rollback():
    from dataclasses import replace
    from Meaning import ConceptualMeaning
    from ThoughtStrata import construct, bound_to_sentence, write, snapshot, restore
    stores = construct(1, 2, 4, episodic_concepts=0)
    bound_to_sentence(stores, words=3, operators=3)
    store = stores[0][0]
    def nested(count):
        value = ConceptualMeaning.from_description(torch.ones(4))
        for _ in range(count - 1):
            value = replace(value, role_refs=(('constituent', 0), None, None),
                            constituents=(value,))
        return value
    first = write(store, nested(1), key=(2, 2, 2, 2))
    saved = snapshot(stores)
    rng = torch.random.get_rng_state().clone()
    second = write(store, nested(12), key=(3, 2, 2, 2))
    assert store.capacity == store.parts.capacity == 12
    assert len(store) == 12 and len(store.parts) == 11
    assert store._thought_capacity_bound == 4 * (3 + 3)
    assert torch.equal(torch.random.get_rng_state(), rng)
    value, count = second.read(), 1
    while value.constituents:
        value, count = value.constituents[0], count + 1
    assert count == 12
    with pytest.raises(ValueError, match='expired'):
        first.read()
    restore(stores, saved)
    assert store.capacity == 8 and len(store) == 1
    torch.testing.assert_close(first.read().roles, nested(1).roles)
    with pytest.raises(OverflowError, match='declared sentence bound'):
        write(store, nested(25), key=(4, 2, 2, 2))
    torch.testing.assert_close(first.read().roles, nested(1).roles)


def test_native_thought_bound_uses_the_declared_sentence_structure(tmp_path, monkeypatch):
    from test_compiled_word_chunk import _tiny_canonical_model
    model = _tiny_canonical_model(tmp_path, monkeypatch, word_buckets='8', input_width=32,
                                   concept_rows=32)
    try:
        stm = model.conceptualSpace.stm
        bound = 4 * (stm.strata.words + stm.strata.operators)
        assert all(store._thought_capacity_bound == bound
                   for row in stm._thought_stores for store in row)
        assert all(store.capacity == 4 * stm.capacity
                   for row in stm._thought_stores for store in row)
        assert bound > 4 * stm.capacity
    finally:
        model.End()
        model.symbolSpace.soft_reset()


def test_retained_named_transient_captures_its_concept_not_its_mtm_address():
    from types import SimpleNamespace
    from Models import BasicModel
    from SentenceStrata import SentenceStrata
    token = SimpleNamespace(order=1, pending=False, transient=91)
    pool = SimpleNamespace(entries={'retained': token}, reading_of=lambda key: 17)
    strata = SentenceStrata(1, 1, 2, 4)
    model = SimpleNamespace(_reconstruction_stack=lambda: SimpleNamespace(),
        _concept_owner=lambda: SimpleNamespace(mtm=pool,
            _concept_row_of=lambda cid: 0 if cid == 17 else None),
        inputSpace=SimpleNamespace(_ar_word_concept_ids=torch.tensor([[17]])),
        symbolSpace=SimpleNamespace(ltm_store=SimpleNamespace(names_issued=torch.tensor(7))), languageSpace=SimpleNamespace(),
        conceptualSpace=SimpleNamespace(stm=SimpleNamespace(strata=strata)))
    positions = torch.tensor([[0]])
    values = torch.ones(1, 1, 4)
    program = (positions, torch.tensor([[[0, -1, 0]]]), values, torch.tensor([[-1]]))
    entry, = BasicModel._program_entries(model, program, values, positions, positions,
        values, values, concept_ids=torch.tensor([[91]]))
    assert entry.concept_ids.tolist() == [17]
    assert entry.word_ids.tolist() == [17]
    torch.testing.assert_close(entry.leaves, values[0])
    assert pool.entries['retained'] is token and token.transient == 91


def test_omission_protects_a_whole_word_and_never_draws_padding():
    from Omission import Omission
    policy = Omission(.9, 1., 1024)
    policy.rates.fill_(1.)
    valid = torch.tensor([[[1, 1, 0], [1, 1, 1], [0, 0, 0]]], dtype=torch.bool).expand(32, -1, -1)
    draw = policy.draw(valid, training=True)
    assert not bool((draw.forms & ~valid).any())
    assert not bool(draw.forms[torch.arange(len(valid)), draw.protected].any())
    assert draw.words.sum(-1).tolist() == [1] * len(valid)
    assert draw.drawn
    assert not bool(policy.draw(valid, training=False).forms.any())
    assert not policy.draw(valid, training=False).drawn


def test_omission_rates_checkpoint_and_disabled_rng_identity():
    from Omission import Omission
    visible, omitted = torch.tensor([.8, 1., .95]), torch.tensor([0., 0., .91])
    torch.testing.assert_close(Omission.rate(visible, omitted, .9, .5), torch.tensor([0., .1, .5]))
    policy = Omission(1., .5, 1024)
    policy.rates.fill_(.5)
    policy.accuracies.copy_(torch.tensor([[.95, .2], [.97, .4]]))
    policy.observations.fill_(10)
    before = torch.random.get_rng_state().clone()
    draw = policy.draw(torch.ones(2, 3, 4, dtype=torch.bool), training=True)
    assert not bool(draw.forms.any()) and not draw.drawn
    assert torch.equal(torch.random.get_rng_state(), before)
    restored = Omission(1., .5, 1024)
    restored.load_state_dict(policy.state_dict())
    assert restored.report() == policy.report()


@pytest.mark.usefixtures('taught_models')
def test_native_omission_keeps_targets_off_the_reading_path(tmp_path, monkeypatch):
    from Omission import Draw
    from test_compiled_word_chunk import _tiny_canonical_model
    import util
    monkeypatch.setattr(util, 'TheCompileBackend', 'none')
    model = _tiny_canonical_model(tmp_path, monkeypatch, word_buckets='8', input_width=32,
        concept_rows=32, training_overrides={'reconstructionPlacement': 'eager'})
    model._tensor_peer_while_eager = True
    model.inputSpace.data.has_supervised_outputs = False
    def hide_last(valid, *, training):
        index = torch.arange(valid.shape[1], device=valid.device)
        last = torch.where(valid.any(-1), index, -1).amax(-1)
        omitted = valid & (index == last[:, None])[..., None] & training
        return Draw(omitted.any(-1), omitted, torch.zeros(len(valid), dtype=torch.long))
    monkeypatch.setattr(model.omission, 'draw', hide_last)
    captured = []
    score = model._sentence_path_cost
    def inspect(*args, **kwargs):
        targets = model._omission_targets
        words = targets['draw'].words
        assert bool(words.any())
        ids = model.inputSpace._ar_word_part_ids[words]
        assert bool((ids == -1).any())
        assert bool(((ids == -1) | ~model.inputSpace._ar_word_part_mask[words]).all())
        assert bool((model.inputSpace._ar_word_concept_ids[:, :words.shape[1]][words] == -1).all())
        hidden = targets['bytes']
        assert not bool(model._staged_concepts_in[:, 0][hidden].any())
        assert bool(targets['raw'][:, 0][hidden].any())
        value = score(*args, **kwargs)
        # Ported (fifteenth pass): the input's .what that reconstruction
        # is asked for holds the hidden bytes as targets (they are off the
        # reading path only).
        original = value[2]['target']
        width = original.shape[1]
        hidden = torch.nn.functional.pad(targets['bytes'][:, :width],
            (0, max(0, width - targets['bytes'].shape[1])))
        assert bool(original[hidden].any())
        assert bool(original[~hidden].any())
        captured.append(value)
        return value
    monkeypatch.setattr(model, '_sentence_path_cost', inspect)
    try:
        from nomination_fixtures import nominated_sentences
        nominated_sentences(model, ['alpha gamma'])
        source = model.inputSpace.prepInput(['alpha gamma'])
        model.runBatch(train=True, optimizer=model.getOptimizer(lr=.003), batchSize=1,
                       batch_override=(source, torch.empty(1, 0)))
        assert captured
    finally:
        model.End()
        model.symbolSpace.soft_reset()


@pytest.mark.usefixtures('taught_models')
def test_hidden_word_changes_only_loss_targets_through_the_close(tmp_path, monkeypatch):
    from test_compiled_word_chunk import _tiny_canonical_model
    from Omission import Draw
    import util
    monkeypatch.setattr(util, 'TheCompileBackend', 'none')
    initial = torch.random.get_rng_state().clone()
    captures = []
    from dataclasses import fields, is_dataclass
    from collections.abc import Mapping
    def snapshot(value):
        if torch.is_tensor(value):
            return value.detach().clone()
        if is_dataclass(value):
            return {field.name: snapshot(getattr(value, field.name)) for field in fields(value)}
        if isinstance(value, Mapping):
            return {key: snapshot(item) for key, item in value.items()}
        if isinstance(value, (tuple, list)):
            return tuple(snapshot(item) for item in value)
        return value
    def identical(first, second, label):
        if torch.is_tensor(first):
            torch.testing.assert_close(first, second, rtol=0, atol=0, msg=label)
        elif isinstance(first, Mapping):
            assert first.keys() == second.keys(), label
            for key in first:
                identical(first[key], second[key], label)
        elif isinstance(first, (tuple, list)):
            assert len(first) == len(second), label
            for a, b in zip(first, second, strict=True):
                identical(a, b, label)
        else:
            assert first == second, label
    # The hidden words spell the same bytes. Every delivered byte is
    # seated, a hidden one too, and the newly delivered bytes take their
    # rows in byte order, so a hidden word with other letters would
    # renumber the visible letters' rows.
    for text in ('alpha gamma', 'alpha magma'):
        torch.random.set_rng_state(initial)
        model = _tiny_canonical_model(tmp_path, monkeypatch, word_buckets='8', input_width=32,
            concept_rows=32, training_overrides={'reconstructionPlacement': 'eager'},
            )
        model._tensor_peer_while_eager = True
        model.inputSpace.data.has_supervised_outputs = False
        def hide(valid, *, training):
            # The second word, unit 2 after the delimiter under the taught cut.
            forms = torch.zeros_like(valid)
            forms[:, 2] = valid[:, 2]
            return Draw(forms.any(-1), forms, torch.zeros(len(valid), dtype=torch.long))
        monkeypatch.setattr(model.omission, 'draw', hide)
        # Both runs follow one supplied reading, each unit in its place and
        # no rule. Seating the delivered bytes draws each new percept row
        # from the default generator (``RadixLayer.insert``), a hidden
        # word's bytes too, so the two texts leave that generator at
        # different states and sampled rounds would differ between the runs.
        from reading_fixtures import UnitOrder, take_no_rule
        monkeypatch.setattr(model, '_attention_supplied_reading', UnitOrder(), raising=False)
        take_no_rule(model, monkeypatch)
        # Compare the forward and its writes before learning from distinct targets.
        monkeypatch.setattr(model, '_sentence_train_step', lambda loss: None)
        record = {}
        import SentencePath
        finish = SentencePath.finish
        def observed(*args, **kwargs):
            path = finish(*args, **kwargs)
            record['root'] = path.observation['record'].root.detach().clone()
            record['reconstructed'] = path.observation['order_zero_reverse'].materialize().detach().clone()
            record['target'] = path.observation['target'].detach().clone()
            return path
        with monkeypatch.context() as patch:
            patch.setattr(SentencePath, 'finish', observed)
            model.runBatch(train=True, optimizer=model.getOptimizer(lr=.003), batchSize=1,
                batch_override=(model.inputSpace.prepInput([text]), torch.empty(1, 0)))
        store = model.symbolSpace.ltm_store
        record['writes'] = store.slots.detach().clone()
        native, ps = model.perceptualSpace.percept_store, model.perceptualSpace
        # Every delivered byte is seated before the sentence, a hidden one too;
        # compare the rest of the store by name.
        seated = set(ps.byte_store_rows.tolist()) | set(ps.form_part_rows[:256].tolist())
        record['percept_store'] = snapshot(dict(
            values={key: native._basis.W[row] for key, row in native.hash_map.items() if row not in seated},
            form_counts=ps.form_links.count, words=native.identity.words))
        record['occurrences'] = snapshot((model._sentence_sources, tuple(store.row_name(i) for i in range(len(store)))))
        record['word_values'] = model.inputSpace._ar_embedded_N.detach().clone()
        owner = model._concept_owner()
        record['expectation'] = snapshot(dict(
            knowing=owner._observed_knowing, expected=owner._expected_knowing,
            concept=model._concept_prediction,
            context=model.symbolSpace.expectation._inter_context))
        if captures:
            first = captures[0]['target']
            width = max(first.shape[1], record['target'].shape[1])
            pad = lambda t: torch.nn.functional.pad(t, (0, 0, 0, width - t.shape[1]))
            assert not torch.equal(pad(first), pad(record['target']))
        captures.append(record)
        model.End()
        model.symbolSpace.soft_reset()
    for key in ('percept_store', 'occurrences', 'root', 'reconstructed', 'writes', 'word_values', 'expectation'):
        identical(captures[0][key], captures[1][key], key)
    assert not torch.equal(captures[0]['target'], captures[1]['target'])


def test_omission_target_one_matches_removing_omission_from_the_native_path(tmp_path, monkeypatch):
    from test_compiled_word_chunk import _tiny_canonical_model
    import Omission
    import util
    monkeypatch.setattr(util, 'TheCompileBackend', 'none')
    initial = torch.random.get_rng_state().clone()
    cut_rng = None
    states = []
    for removed in (False, True):
        torch.random.set_rng_state(initial)
        model = _tiny_canonical_model(tmp_path, monkeypatch, word_buckets='8', input_width=32,
            concept_rows=32, training_overrides={'reconstructionPlacement': 'eager'},
            architecture_overrides={'omissionTarget': 1})
        model._tensor_peer_while_eager = True
        model.inputSpace.data.has_supervised_outputs = False
        # The cut draws independently of torch's default generator. Replay
        # its initial stream as well so only omission differs between runs.
        cut = model.wholeSpace.member_cut
        generator = cut._generator(cut.codes.device)
        if cut_rng is None:
            cut_rng = generator.get_state()
        else:
            generator.set_state(cut_rng)
        with monkeypatch.context() as patch:
            if removed:
                patch.setattr(Omission, 'stage', lambda owner: setattr(owner, '_omission_targets', None))
            else:
                stage = Omission.stage
                def check_opening(owner):
                    stage(owner)
                    source = owner.perceptualSpace._forward_input
                    targets = owner._omission_targets
                    if source.get('element_input'):
                        for key in ('native_indices', 'native_part_spans', 'sentence_bytes', 'unit_spans'):
                            assert torch._C._is_alias_of(targets['native'][key], source[key])
                    assert torch._C._is_alias_of(targets['word_values'], owner.inputSpace._ar_embedded_N)
                    assert not targets['word_values'].requires_grad
                patch.setattr(Omission, 'stage', check_opening)
            model.runBatch(train=True, optimizer=model.getOptimizer(lr=.003), batchSize=1,
                batch_override=(model.inputSpace.prepInput(['alpha gamma']), torch.empty(1, 0)))
        states.append(({name: value.detach().clone() for name, value in model.state_dict().items()
                        if not name.startswith('omission.')}, torch.random.get_rng_state().clone()))
        model.End()
        model.symbolSpace.soft_reset()
    assert torch.equal(states[0][1], states[1][1])
    assert states[0][0].keys() == states[1][0].keys()
    for name, value in states[0][0].items():
        torch.testing.assert_close(value, states[1][0][name], rtol=0, atol=0, msg=name)


def test_no_concluded_answer_has_no_occupied_role_or_surface(tmp_path, monkeypatch, eager_reading):
    from test_output_path_supervised import _native_answer_model
    from test_output_walk import _capture_program_probe, _stop
    from What import What
    model = _native_answer_model(tmp_path, False)
    model.eval()
    _stop(model)
    try:
        with torch.no_grad():
            understanding = _capture_program_probe(model, ['1', '2'])
            held = model._resolve_answer(understanding, (What.supervised(0), What.supervised(1)), selected_thoughts=())
            occupied = model._answer_occupancy(held, held.conceptual_answer)
            assert not occupied.any()
            quiet = model.reverseOutput(understanding, held)
            assert quiet.texts == ('', '')
            assert not quiet.actual.any() and not quiet.concepts.any()
            # Alec (2026-12-08): an unpainted MotorCortex scores uninitialized motor-cortex noise (> 0)
            # even when silence is wanted, rather than zero-cost silence (see test_item14_silence_cost.py).
            assert bool((model._output_target_cost(quiet, ['', '']) > 0).all())
    finally:
        model.End()
        model.symbolSpace.soft_reset()


def test_old_twin_checkpoint_keys_are_dropped_and_named(tmp_path, monkeypatch):
    from test_mm_xor import _fresh_model
    import Models
    model, _, _ = _fresh_model('data/XOR_grammar.xml')
    path = tmp_path / 'reader.ckpt'
    messages = []
    try:
        model.save_weights(str(path))
        saved = torch.load(path, weights_only=False)
        saved['state_dict']['comparison_reader.weights.0'] = torch.ones(1, 1)
        torch.save(saved, path)
        monkeypatch.setattr(Models, 'TheMessage', lambda value, *args, **kwargs: messages.append(str(value)))
        assert model.load_weights(str(path), strict=True, require_match=True)
        assert any('Dropped' in message and 'comparison_reader.weights.0' in message for message in messages)
        assert not hasattr(model, 'comparison_reader')
        assert not any('comparison_reader' in key for key in model.state_dict())
    finally:
        model.End()
        model.symbolSpace.soft_reset()


@pytest.mark.usefixtures('taught_models')
def test_kept_verbal_output_trains_the_motor_network_from_live_cognition(tmp_path, monkeypatch):
    import SentencePath
    from What import What, WhatAnswer
    from reading_fixtures import SourceOrder, push_action, pushing
    from test_motor_cortex import _small_model
    from test_item17_places import nominate

    model = _small_model(tmp_path, monkeypatch, rules="look done enqueue act")
    try:
        nominate(model, ("alpha", "beta"))
        # Start with a visible stroke so the supervised step exercises paint
        # and its derivative rather than the empty-canvas noise penalty.
        with torch.no_grad():
            model.outputSpace.motor_network.emit_bias.zero_()
        monkeypatch.setattr(model.inputSpace.data, 'has_supervised_outputs', True)
        monkeypatch.setattr(model.inputSpace.data, 'what', lambda question: WhatAnswer(question, "beta"))
        monkeypatch.setattr(model, '_attention_supplied_reading', SourceOrder(), raising=False)
        chooser = model._stm_reducer()
        choose = chooser.choose_look
        act = model.languageSpace.TREE_OPERATORS.index('act')
        strokes = []
        def read_and_speak(key, can_look, **options):
            push = pushing(chooser, options, can_look)
            action = torch.where(push, push_action(chooser, options), torch.where(can_look, 0, 1))
            if not strokes and not bool((can_look | push).any()):
                assert bool(options['tree_open'][:, act].all())
                action = torch.full_like(action, push_action(chooser, options) + 1 + act)
                strokes.append(True)
            options['replay_action'] = action
            return choose(key, can_look, **options)
        monkeypatch.setattr(chooser, 'choose_look', read_and_speak)

        # What the stroke reads of the field: the symbols it weighs and
        # the shared encoding's summaries of them.
        symbols = []
        project = model.outputSpace.motor_network.project_concepts
        def capture_symbols(cognitive_state, *, encoded, **given):
            symbols.extend((cognitive_state.symbols, encoded.fields))
            return project(cognitive_state, encoded=encoded, **given)
        monkeypatch.setattr(model.outputSpace.motor_network, 'project_concepts', capture_symbols)
        output = SentencePath.output
        weight = model.outputSpace.motor_network.stages[0].pi.raw
        gradients = []
        def capture_output(*args, **kwargs):
            cost, construction, trace = output(*args, **kwargs)
            assert construction.trace[-1]['operation'] == 'output:single'
            assert bool(construction.answer_field.motor_activity.any())
            back = torch.autograd.grad(cost.sum(), (*symbols, weight), retain_graph=True, allow_unused=True)
            live = [g for g in back[:-1] if g is not None]
            assert live and back[-1] is not None
            gradients.append((*live, back[-1]))
            return cost, construction, trace
        monkeypatch.setattr(SentencePath, 'output', capture_output)
        optimizer = model.getOptimizer(lr=.003)
        before = weight.detach().clone()
        model.runBatch(train=True, optimizer=optimizer, batchSize=1,
            questions=(What.supervised(0),),
            batch_override=(model.inputSpace.prepInput(['alpha']), torch.empty(1, 0)))
        assert strokes and gradients
        assert all(bool(g.isfinite().all() & g.ne(0).any()) for pair in gradients for g in pair)
        assert not torch.equal(before, weight)
    finally:
        model.End()
        model.symbolSpace.soft_reset()


def test_unsupervised_report_uses_the_kept_thought_and_stays_silent(tmp_path, monkeypatch):
    from test_compiled_word_chunk import _tiny_canonical_model
    from What import WhatAnswer
    import util
    monkeypatch.setattr(util, 'TheCompileBackend', 'none')
    model = _tiny_canonical_model(tmp_path, monkeypatch, word_buckets='8', input_width=32,
        concept_rows=32, training_overrides={'reconstructionPlacement': 'eager'},
        architecture_overrides={'answerSynthesis': True, 'omissionTarget': 1})
    model._tensor_peer_while_eager = True
    model.inputSpace.data.has_supervised_outputs = False
    monkeypatch.setattr(model.inputSpace.data, 'what', WhatAnswer.silence)
    from reading_fixtures import read_in_source_order
    read_in_source_order(model, monkeypatch)
    import ThoughtStream
    # Supply no concluded episode; arbitrary native chooser draws may
    # otherwise conclude an answer, which is a different reporting case.
    monkeypatch.setattr(ThoughtStream, 'resolve_fields', lambda *args, **kwargs: ())
    generate, commit = model.generate, model._commit_sentence
    reports, committed = [], []
    def generated(*args, **kwargs):
        if committed:
            reports.append(kwargs['occupied'].detach().clone())
        return generate(*args, **kwargs)
    def close(*args, **kwargs):
        result = commit(*args, **kwargs)
        committed.append(True)
        return result
    monkeypatch.setattr(model, 'generate', generated)
    monkeypatch.setattr(model, '_commit_sentence', close)
    def no_second_resolution(*args, **kwargs):
        raise AssertionError('the completed sentence opened a second answer resolution')
    monkeypatch.setattr(model, 'resolveAnswer', no_second_resolution)
    try:
        source = model.inputSpace.prepInput(['alpha gamma'])
        model.runBatch(train=True, optimizer=model.getOptimizer(lr=.003), batchSize=1,
            batch_override=(source, torch.empty(1, 0)))
        assert not model._last_closing_thoughts
        # No act was emitted, so the report is silence made with no walk:
        # spoken output requires an act emission (a6802ab33b; Alec,
        # 2026-12-07: "if act() is not voluntary chosen, no action happens").
        assert not reports
        assert model._last_answer_construction.trace[-1]['operation'] == 'output:single'
        assert model._last_answer_construction.texts == ('',)
    finally:
        model.End()
        model.symbolSpace.soft_reset()


def test_thought_preview_keeps_scored_reference_arrivals_unchanged():
    from types import SimpleNamespace as NS
    from test_reference_close import fixture
    from SentenceStrata import SentenceStrata
    from Understanding import Reading
    from ClauseRow import Clause, Composition
    from Meaning import ConceptualMeaning
    from chunk_fixtures import context
    from RowTime import encoder
    from SentencePath import fields
    resolver, store, atoms = fixture()
    owner, point = resolver.components.owner, atoms[0]
    word = recurrent_word(owner.interpret, [97], (), form='arrival-word')
    language = NS(_compose_binary_rules=(), _compose_unary_rules=(), parts_of_speech=NS(seats={}))
    entry = Reading(rows=torch.tensor([0]), word_rows=torch.tensor([0]), activations=torch.ones(1),
        leaves=point[None], actions=torch.tensor([[0, -1, 0]]), targets=torch.tensor([0]),
        end_state=point[None], concept_ids=torch.tensor([word]))
    strata = SentenceStrata(1, 1, 8, len(point))
    strata.capture(entry, language, 0)
    view = entry.tree.install_composition(Composition(point, reference=word, word_id=word,
        leaves=(0,), order=0), word=0)
    request = dict(mode='mint', leaves=(0,), cue=point, predicate=point, content=point, role=0)
    clause = Clause(ConceptualMeaning.from_description(point), point=point, order=1,
                    reference_request=request, composition=view)
    plan = resolver.preview(clause, context(resolver, ()), stream=0)
    model = NS(_concept_owner=lambda: owner, symbolSpace=NS(ltm_store=store),
        conceptualSpace=NS(_incoming_trust_multiplier=lambda: 1.), grammatical_thoughts=None,
        when_encoding=encoder(), _sentence_ticks={0: 1})
    observation = dict(clauses=(clause,), reference_plans=(plan,), entries=(entry,))
    assert plan['arrival_count'] == 0
    for _ in range(2):
        assert fields(model, observation, 0, trust=1.)[0] is not None
        assert view.reference == word
        assert len(resolver._arrival_constituents(clause)[1]) == plan['arrival_count']
        assert 'prepared_root' not in plan and 'written_node' not in plan['items'][0]
    committed = resolver.prepare(clause, plan)
    assert plan['prepared_root'] is committed and view.reference == -1


@pytest.mark.usefixtures('taught_models')
def test_numeric_grammar_replays_reverse_word_arrivals(monkeypatch):
    """The two operands reach grammar right to left through native decisions."""
    from pathlib import Path
    import Models
    import util
    from test_mm_xor import _fresh_model

    monkeypatch.setattr(util, 'TheCompileBackend', 'none')
    config = Path(Models.__file__).resolve().parents[1] / 'data/XOR_grammar.xml'
    model, _, data = _fresh_model(str(config))
    from reading_fixtures import UnitOrder, take_binary_rules
    class RightFirst(UnitOrder):
        def positions(self, forms, spans):
            units = super().positions(forms, spans)
            # Each validation pair has two outside operands. The middle
            # unit is their separator even before MTM names its surface.
            return [[row[-1], row[0], *row[1:-1]] if len(row) > 1 else row for row in units]
    # The words are read right first (a supplied reading): each is enqueued
    # at the round after its look and a binary rule taken where one is
    # offered. The loop's rounds choose the rules (572b84e38b), unmasked by
    # legality, so the rule scores of the operation layer no longer force it.
    monkeypatch.setattr(model, '_attention_supplied_reading', RightFirst(), raising=False)
    take_binary_rules(model, monkeypatch)

    captured = []
    program = model._parse_program
    def capture(*args, **kwargs):
        result = program(*args, **kwargs)
        if result is not None:
            captured.append((result[0].tolist(), result[1].tolist()))
        return result

    monkeypatch.setattr(model, '_parse_program', capture)
    try:
        inputs, targets, *_ = next(iter(data.data_loader(split='validation', num_streams=4)))
        model.runBatch(train=False, batchSize=4, split='validation',
            batch_override=(model.inputSpace.prepInput(inputs), model.outputSpace.prepOutput(targets)))
        assert captured
        for positions, actions in captured:
            for words, row in zip(positions, actions, strict=True):
                # The device event table retains its constructed word width.
                # The supplied delimiter arrives third as a leaf like
                # either word, and a second rule takes it.
                assert words[:3] == [2, 0, 1] and all(word == -1 for word in words[3:])
                assert [kind for kind, _, _ in row if kind >= 0] == [0, 0, 1, 0, 1]
    finally:
        model.End()
        model.symbolSpace.soft_reset()
