"""Ground four lexical VP cues using the two evidence lanes of their operand."""
from types import SimpleNamespace

import torch

from Layers import SymbolExpectation
from Memory import STMChunks as Tree
from OperatorStores import OperatorStores, UNARY
from SymbolField import SymbolField


def test_modal_vps_transfer_to_new_predicate_and_follow_its_evidence():
    from test_basicmodel import _populate_test_config
    _populate_test_config()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(38)
        owner = SymbolExpectation(8, 8, 8, hidden_dim=24)
    bank = torch.eye(8)
    owner.set_symbol_bank(bank)
    field = SymbolField(owner, strength=1., epsilon=1e-6, saturation='clip')
    language = SimpleNamespace(parts_of_speech=SimpleNamespace(
        operations=['pending', 'not', 'measure'], _operation_symbols=torch.tensor([10, 11, 12])))
    # All four cues occur equally often with each witness state. Only the
    # training outcome associates a word with its use.
    cues, states = torch.cartesian_prod(torch.arange(4), torch.arange(4)).T
    rows = torch.arange(len(states))
    active = torch.ones_like(states, dtype=torch.bool)
    bits = torch.stack(((states & 1) != 0, (states & 2) != 0), -1).float()
    targets = (cues == states)
    def example(predicate, strength, operation=None):
        tree = Tree.empty(len(rows), 6, 8, percepts=1)
        stores = OperatorStores()
        def unary(tree, mark):
            stores.open(tree)
            stores.write(torch.zeros(len(rows), 8), UNARY, present=active, operator=torch.full_like(rows, mark))
            return stores.close()
        tree, distractor = Tree.deposit(tree, bank[7].expand(len(rows), -1), active, order=0)
        tree, _ = Tree.deposit(tree, bank[cues], active, order=0)
        tree = unary(tree, 10)
        tree, operand = Tree.deposit(tree, bank[predicate].expand(len(rows), -1), active, order=0)
        lanes = torch.zeros_like(tree[Tree.TRUTH])
        lanes[rows, distractor] = 1 - bits
        lanes[rows, operand] = bits * strength
        if operation is not None:
            tree = unary(tree, operation)
        return tree, lanes, predicate

    def predict(batch):
        tree, field.source_lanes, predicate = batch
        field.anticipate(tree, language=language)
        return field.pending[1][:, predicate]

    train = [example(4, .75), example(5, 1.)]
    optimizer = torch.optim.Adam(owner.word_predictor.parameters(), lr=.025)
    desired = torch.stack((targets, ~targets), -1).float()
    for step in range(220):
        logits = predict(train[step % 2])
        optimizer.zero_grad()
        torch.nn.functional.binary_cross_entropy_with_logits(logits, desired).backward()
        optimizer.step()

    with torch.no_grad():
        def check(scores, expected):
            torch.testing.assert_close(scores > 0, torch.stack((expected, ~expected), -1))
        check(predict(example(6, .85)), targets)
        check(predict(example(6, .85, 11)), cues == ((states % 2) * 2 + states // 2))
        measured = predict(example(6, .85, 12))
        check(measured, cues == torch.where(states == 3, 0, states))
        torch.testing.assert_close(measured[states == 0], measured[states == 3])


@torch.random.fork_rng(devices=[])
def test_written_modal_cues_assess_evidence_at_the_addressed_predicate(monkeypatch, tmp_path, eager_reading):
    from test_item13_pending_utterance import grammar_lesson, written_command_model
    from test_item18_expect import read
    from Memory import STMChunks
    torch.manual_seed(38)
    words = ('unknown', 'necessary', 'impossible', 'possible')
    predicates = ('rings', 'sings')
    with written_command_model(monkeypatch, tmp_path, words + predicates) as model:
        chooser, language = model._stm_reducer(), model.languageSpace
        column = chooser.r_reduce + [rule.method_name for rule in language._compose_unary_rules].index('pending')
        owner = model.symbolSpace.expectation
        predictor = owner.word_predictor
        space = model._concept_owner()
        addresses = {word: space._concept_row_of(space.interpret.word_for_form(word))
                     for word in words + predicates}
        # Supply witnessed evidence at the addressed STM operand. The parser
        # still has to select that operand and the cue from the written text.
        evidence = torch.zeros(2, 2)
        captured = []

        illuminated = []
        illuminate = predictor.illuminate
        def keep(value):
            units = illuminate(value)
            illuminated.append((value.detach().clone(), units.detach()))
            return units
        monkeypatch.setattr(predictor, 'illuminate', keep)
        anticipate = SymbolField.anticipate
        def ground(field, tree, *, language=None, application=None):
            if field.owner is owner and language is not None:
                focus = field.focus_process(tree, language, previous=field.process_state)
                if focus is not None and focus.bound.all() and focus.addressed.all():
                    row = int(tree[STMChunks.ROWS][0, focus.subject[0]])
                    if row in [addresses[p] for p in predicates]:
                        event = next(i for i, p in enumerate(predicates) if addresses[p] == row)
                        lanes = tree[STMChunks.TRUTH] if field.source_lanes is None else field.source_lanes
                        field.source_lanes = lanes.clone()
                        field.source_lanes[0, focus.subject[0]] = evidence[event]
            return anticipate(field, tree, language=language, application=application)

        def record(net, args, kwargs, output):
            if len(args[0]) != 1 or kwargs.get('addressed') is None or not (kwargs['bound'] & kwargs['addressed']).all():
                return
            seats = kwargs['participant_seats'][0].nonzero().flatten()
            if len(seats) == 1:
                at = seats[0]
                # Keep the addressed row for calibration. The remaining
                # basic rows have zero input to this bound forecast.
                template = (args[0][:, at:at+1], args[1], args[3], args[4][at:at+1],
                            args[5][:, at:at+1] if args[5] is not None else None, args[6])
                captured.append((int(owner._bank_addresses[at]), next(value[0] for value, units in reversed(illuminated) if torch.equal(units, kwargs['illumination'])),
                                 args[2][0, at].clone(), output[0, at].clone(), template))

        def utter(word, event):
            model.dispatch_per_row_reset([True])
            captured.clear()
            illuminated.clear()
            with torch.no_grad():
                read(model, word + ' ' + event)
            relevant = [entry for entry in captured if entry[0] == addresses[event]]
            assert relevant, (word, event)
            return relevant[-1][1:]

        monkeypatch.setattr(SymbolField, 'anticipate', ground)
        with predictor.register_forward_hook(record, with_kwargs=True):
            with grammar_lesson(chooser, column, monkeypatch) as begin:
                cues = []
                for word in words:
                    begin()
                    cue, _, _, template = utter(word, predicates[0])
                    cues.append(cue)
            # Replay the written cue codes and the predicate row from these
            # readings, with each of the four witnessed evidence pairs.
            states = torch.tensor([[0., 0.], [1., 0.], [0., 1.], [1., 1.]])
            lexical = torch.stack(cues)
            target = torch.eye(4)
            desired = torch.stack((target, 1 - target), -1)
            keys, context, now, order, age, start = template
            def repeat(value):
                return None if value is None else value.expand(16, *value.shape[1:])
            present = torch.ones(16, dtype=torch.bool)
            opt = torch.optim.Adam([predictor.participant_update, predictor.participant_offset,
                                    *predictor.context[0].parameters()], lr=.015)
            for _ in range(1200):
                gates = illuminate(lexical).repeat_interleave(4, dim=0)
                logits = predictor(repeat(keys), repeat(context), states.repeat(4, 1)[:, None],
                                   repeat(now), order, repeat(age), start, bound=present,
                                   illumination=gates, addressed=present, participant_seats=present[:, None])
                loss = torch.nn.functional.binary_cross_entropy_with_logits(logits.reshape_as(desired), desired)
                opt.zero_grad()
                loss.backward()
                opt.step()
                if loss.item() < .005:
                    break
            for i, word in enumerate(words):
                for state, poles in enumerate(states):
                    evidence[0], evidence[1] = 1 - poles, poles
                    _, observed, forecast, _ = utter(word, predicates[1])
                    torch.testing.assert_close(observed, poles)
                    assert torch.equal(forecast > 0, desired[i, state].bool()), (word, state, forecast)
                # Same final testimony. Only the word naming the event changes.
                _, observed, forecast, _ = utter(word, predicates[0])
                torch.testing.assert_close(observed, states[0])
                assert torch.equal(forecast > 0, desired[i, 0].bool()), (word, forecast)


def test_older_expectation_keeps_existing_process_weights_with_zero_offset():
    from test_basicmodel import _populate_test_config
    _populate_test_config()
    owner = SymbolExpectation(4, 4, 4, hidden_dim=8)
    old = owner.state_dict()
    old.pop('_inter_predictor.participant_offset')
    old['_inter_predictor.participant_update'] = torch.arange(32.).reshape(8, 4)
    owner.load_state_dict(old, strict=True)
    torch.testing.assert_close(owner.word_predictor.participant_update, old['_inter_predictor.participant_update'])
    assert not owner.word_predictor.participant_offset.any()


def test_durable_clause_keeps_measured_claim_and_available_episode_poles(monkeypatch):
    from ClauseRow import attach_clause_index
    from EpisodicMemory import entry_set, select
    from Memory import LTM0
    from Understanding import ConceptualField
    from architecture import WHERE_WIRES, WHEN_WIRES
    from test_clause_acceptance import SentenceFixture

    fixture = SentenceFixture(monkeypatch, percept_width=WHERE_WIRES + WHEN_WIRES)
    store = LTM0(fixture.cs.nDim, capacity=8, percept_width=WHERE_WIRES + WHEN_WIRES, episodic_concepts=2)
    attach_clause_index(fixture.model, store, fixture.cs)
    clause = fixture.clause(('union', 'cat', 'mouse'))
    identity = torch.tensor([fixture.words['cat'][1]])
    coordinates = torch.zeros(1, 1, 2, dtype=torch.long)
    for poles in ((0., 0.), (.8, .8), (.8, .5)):
        field = ConceptualField(identity, torch.tensor(poles).reshape(1, 1, 1, 2), coordinates, coordinates, None)
        ids, values = select(field, store.episodic_capacity, torch.tensor([True]))
        store.write_clause(clause, evidence=poles, episode=(ids[0], values[0]))
    # Reload only durable tensors so the live tree and clause cannot supply
    # the answer. The referent is the cue for all three histories.
    restored = LTM0(fixture.cs.nDim, capacity=8, percept_width=WHERE_WIRES + WHEN_WIRES, episodic_concepts=2)
    restored.load_state_dict(store.state_dict())
    assert len(restored) == 3
    torch.testing.assert_close(restored.trust[:3], torch.tensor([0., 0., .5]))
    recovered = torch.cat([entry_set(restored, row).aligned(identity) for row in range(3)])
    torch.testing.assert_close(recovered, torch.tensor([[0., 0.], [.8, .8], [.8, .5]]))
