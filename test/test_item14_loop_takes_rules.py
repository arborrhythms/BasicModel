"""Item 1.4, step 4 (iii): the loop's round takes the compose rules from the
one menu. A round offers each rule the row's tree can take while the row has
a slot free; a rule taken makes no look and does not close the sentence, and
the grammar runs one round for that rule alone at the row's next slot. An
arrival deposits its word and takes no round, and the sentence's close runs
no closing round."""
import pytest
import torch

import Language
import Models


class Add(torch.nn.Module):
    def forward(self, left, right):
        return left + right


class Negate(torch.nn.Module):
    def forward(self, value):
        return -value


def layer(monkeypatch):
    from Language import OperationSelectionLayer
    grammar = Language.Grammar()
    grammar.configure({'Symbolic': {'compose': {'rule': ['F = sum(F, F)', 'F = not(F)']}}})
    monkeypatch.setattr(Language, 'TheGrammar', grammar)
    return OperationSelectionLayer(d_model=2, ops=[Add()], unary_ops=[Negate()])


def test_a_round_takes_an_offered_rule_and_no_other(monkeypatch):
    """Rule ``j`` is action ``2 + j`` (no fragment here), scored by its own
    column of the menu; a rule not offered is not taken; a rule taken is no
    look; with nothing that can be taken ``done`` is."""
    chooser = layer(monkeypatch)
    key = torch.randn(4, int(chooser._menu_rows.shape[0]))
    can_look = torch.tensor([True, True, False, False])
    # Rows: both rules offered; none; the unary rule alone; none.
    rules = torch.tensor([[True, True], [False, False], [False, True], [False, False]])
    choice = chooser.choose_look(key, can_look, rules=rules)
    assert choice['logits'].shape == (4, 4) and choice['scores'].shape == (4, 4)
    menu = key
    torch.testing.assert_close(choice['scores'][:, 2:], menu.index_select(-1, chooser._rule_menu_columns),
                               rtol=0, atol=0)
    open_ = torch.isfinite(choice['logits'])
    runs_done = chooser.operator_runs('done')
    done = True if runs_done is None else bool(runs_done)
    assert open_[0].tolist() == [True, done, True, True]
    assert open_[1].tolist() == [True, done, False, False]
    # No word is left to rows 2 and 3: row 2 can take its unary rule, and
    # row 3 nothing, so it takes done.
    assert open_[2, 0].item() is False and open_[2, 3].item() is True and open_[2, 2].item() is False
    assert int(choice['action'][3]) == 1 and int(choice['rule'][3]) == -1
    # A rule the replay names is taken where it is offered: no look, no done.
    taken = chooser.choose_look(key, can_look, rules=rules, replay_action=torch.tensor([2, -1, 3, -1]))
    assert taken['action'].tolist()[0] == 2 and taken['action'].tolist()[2] == 3
    assert taken['rule'].tolist()[0] == 0 and taken['rule'].tolist()[2] == 1
    assert taken['rule_kind'].tolist()[0] == 1 and taken['rule_local'].tolist()[0] == 0
    assert taken['rule_kind'].tolist()[2] == 2 and taken['rule_local'].tolist()[2] == 0
    assert not taken['looks'][0] and not taken['looks'][2] and not taken['look'][0]
    assert taken['fragment'].tolist()[0] == -1
    # Without the offer the round's choice is what it was: no rule's column.
    plain = chooser.choose_look(key, can_look)
    assert plain['logits'].shape == (4, 2) and plain['rule'].eq(-1).all()
    torch.testing.assert_close(plain['scores'], choice['scores'][:, :2], rtol=0, atol=0)


def test_a_row_that_took_a_rule_stays_open(monkeypatch):
    from Attention import ComposeRounds
    chooser = layer(monkeypatch)
    key = torch.randn(3, int(chooser._menu_rows.shape[0]))
    left = torch.tensor([True, False, False])
    rules = torch.tensor([[True, True], [False, True], [False, False]])
    rounds = ComposeRounds.empty(key, 4, 4)
    rounds, choice, rows, rule, push, _ = rounds.choose(chooser, key, left, rules=rules,
                                                     replay_action=torch.tensor([2, 3, -1]))
    # Row 0 took the binary rule, row 1 the unary one; row 2 had nothing.
    assert rule.tolist() == [0, 1, -1] and not rows.any() and not push.any()
    assert rounds.closed.tolist() == [False, False, True]
    assert rounds.history.rule[0].tolist() == [0, 1, -1]
    assert rounds.history.choice(0)['looks'].tolist() == [False, False, False]


def composing(monkeypatch, model):
    """Have each round take the first rule it is offered when the round
    before took none (``reading_fixtures.take_offered_rules``), and record
    every compose choice the grammar makes and every reading of what it
    could take."""
    from reading_fixtures import take_offered_rules
    take_offered_rules(model, monkeypatch)
    language = model.languageSpace
    choose = language.choose_operation
    choices, offers = [], []

    def chosen(state, row_gate, **options):
        result = choose(state, row_gate, **options)
        if options.get('legality'):
            # The round's reading of what the grammar could take: no choice.
            offers.append(result[:, :-1].clone())
            return result
        choice = result[0] if isinstance(result, tuple) else result
        choices.append(dict(rows=row_gate.reshape(-1).clone(), slot=torch.as_tensor(options['lesson_slot']).clone(),
                            only_rule=options.get('only_rule'), closing=bool(options.get('closing', False)),
                            kind=choice.kind.clone(), op=choice.local_op.clone(), applied=choice.applied.clone()))
        return result

    monkeypatch.setattr(language, 'choose_operation', chosen)
    return choices, offers


@pytest.mark.usefixtures('taught_models')
@pytest.mark.usefixtures('serial_loop')
def test_the_grammar_runs_one_round_for_each_rule_the_loop_took(tmp_path, monkeypatch):
    from SentenceAttends import Attends
    from reading_fixtures import SourceOrder
    from test_item18_expect import lesson, read
    model = lesson(tmp_path, monkeypatch)
    model._attention_supplied_reading = SourceOrder()
    model.eval()
    paths, run = [], Attends.run

    def recorded(self, stack=None):
        result = run(self, stack)
        paths.append(self)
        return result

    monkeypatch.setattr(Attends, 'run', recorded)
    choices, offers = composing(monkeypatch, model)
    try:
        with torch.no_grad():
            read(model, 'cat dog')
        path, = paths
        chooser = model._stm_reducer()
        looks = 2 + len(chooser.fragment_kinds)
        history = path._compose_rounds.history
        count = path._round_count
        actions = history.action[:count, 0].tolist()
        rules = history.rule[:count, 0].tolist()
        print('rounds', actions, 'rules', rules)
        # The last round is done, and a round that took a rule made no look
        # and no push: push is the action after the rules.
        assert actions[-1] == 1
        push = looks + path._rule_columns(chooser)
        assert [a - looks if looks <= a < push else -1 for a in actions] == rules
        assert actions.count(push) == sum(int(d['word'][0]) >= 0 for d in path.decisions)
        took = [r for r in rules if r >= 0]
        assert took, 'no round took a rule'
        assert actions.count(0) == sum(int(d['index'][0]) >= 0 for d in path.decisions)
        # Every compose choice with a row in it was one round for the one
        # rule a round of the loop took, in the order the loop took them.
        made = [c for c in choices if bool(c['rows'][0])]
        print('applied', [(int(c['slot'].reshape(-1)[0]), int(c['kind'][0]), int(c['op'][0]), bool(c['applied'][0]))
                          for c in made])
        assert all(c['only_rule'] is not None for c in choices)
        assert len(made) == len(took)
        order = iter(made)
        for turn, action in enumerate(actions):
            if rules[turn] < 0:
                continue
            choice = next(order)
            kind, local = choice['only_rule']
            rule = action - looks
            assert int(kind[0]) == (1 if rule < chooser.r_reduce else 2)
            assert int(local[0]) == (rule if rule < chooser.r_reduce else rule - chooser.r_reduce)
            # The round offered only what the grammar could take, so the
            # rule taken is applied.
            assert bool(choice['applied'][0])
            assert int(choice['kind'][0]) in ((1, 3) if int(kind[0]) == 1 else (2,))
            assert int(choice['op'][0]) == int(local[0])
            # The rule is written at the column of the round that took it.
            assert int(choice['slot'].reshape(-1)[0]) == turn
    finally:
        model.End()


def test_done_is_the_one_end_of_a_rows_rounds(monkeypatch):
    """Alec, 2026-12-04: when the thinking is through it calls ``done``, and
    that is forced at a sentence's last action. At a round where nothing else
    can be taken ``done`` is, whether or not it runs; with no word left it is
    one choice beside the rules where the close could stop; and a row closes
    by ``done`` whatever a replay named for it."""
    from Attention import ComposeRounds
    chooser = layer(monkeypatch)
    # ``done`` does not run, as under the default ``* -done``.
    monkeypatch.setattr(chooser, 'operator_runs',
                        lambda name: torch.tensor(name != 'done'))
    key = torch.randn(4, int(chooser._menu_rows.shape[0]))
    none = torch.zeros(4, dtype=torch.bool)
    no_rule = torch.zeros(4, 2, dtype=torch.bool)
    # The last action: no word left and no rule offered. Done alone.
    last = chooser.choose_look(key, none, rules=no_rule, done_open=none)
    assert last['action'].eq(1).all() and not last['eligible'].any()
    assert torch.isfinite(last['logits']).long().sum(-1).eq(1).all()
    # Before it, with no word left and a rule offered: where the close could
    # stop, done is a choice beside the rule; where it could not, the rule is
    # the one thing that can be taken.
    rules = torch.tensor([[False, True]] * 4)
    could_stop = torch.tensor([True, True, False, False])
    beside = chooser.choose_look(key, none, rules=rules, done_open=could_stop)
    open_ = torch.isfinite(beside['logits'])
    assert open_[:, 1].tolist() == could_stop.tolist() and open_[:, 3].all()
    assert beside['eligible'].tolist() == could_stop.tolist()
    assert beside['rule'][2:].eq(1).all()
    # A row closes by done: a replay that names a look where no word is
    # left, or a rule in a row with no turn left, is recorded as done.
    rounds = ComposeRounds.empty(key, 4, 4)
    turns_left = torch.tensor([True, False, True, False])
    rounds, choice, rows, rule, push, _ = rounds.choose(
        chooser, key, none, rules=rules, done_open=could_stop, open_rows=turns_left,
        replay_action=torch.tensor([0, 3, 3, 1]))
    assert not rows.any() and not push.any() and rule.tolist() == [-1, -1, 1, -1]
    assert rounds.history.action[0].tolist() == [1, 1, 3, 1]
    assert rounds.closed.tolist() == [True, True, False, True]
    assert choice['looks'].tolist() == [False] * 4 and choice['rule'].tolist() == [-1, -1, 1, -1]


def _read_through(tmp_path, monkeypatch, *, limit=None, every_rule=False):
    """Read ``cat dog`` through the loop; returns the path and its actions.
    ``limit``: the turns the row has. ``every_rule``: each round takes a
    rule whenever one is offered."""
    from SentenceAttends import Attends
    from reading_fixtures import SourceOrder, push_action, pushing
    from test_item18_expect import lesson, read
    model = lesson(tmp_path, monkeypatch)
    model._attention_supplied_reading = SourceOrder()
    model.eval()
    assert not bool(model.languageSpace.runs('done'))
    paths, begin, run = [], Attends.begin, Attends.run

    def begun(self, stack=None):
        if limit is not None:
            self.walk.limit = torch.full_like(self.walk.limit, limit)
        return begin(self, stack)

    def recorded(self, stack=None):
        result = run(self, stack)
        paths.append(self)
        return result

    monkeypatch.setattr(Attends, 'begin', begun)
    monkeypatch.setattr(Attends, 'run', recorded)
    chooser = model._stm_reducer()
    looks = 2 + len(chooser.fragment_kinds)
    if every_rule:
        monkeypatch.setattr(model.languageSpace, 'learned_legality', False)
        choose_look = chooser.choose_look

        def greedy(key, can_look, **options):
            rules = options.get('rules')
            if rules is not None and options.get('replay_action') is None:
                options['replay_action'] = torch.where(rules.any(-1), looks + rules.long().argmax(-1), -1)
                # A push is taken before a rule: the unit is on the tree first.
                options['replay_action'] = torch.where(pushing(chooser, options, can_look),
                                                       push_action(chooser, options), options['replay_action'])
            return choose_look(key, can_look, **options)

        monkeypatch.setattr(chooser, 'choose_look', greedy)
    try:
        with torch.no_grad():
            read(model, 'cat dog')
    finally:
        model.End()
    path, = paths
    history = path._compose_rounds.history
    return path, history.action[:path._round_count, 0].tolist(), looks


@pytest.mark.usefixtures('taught_models')
@pytest.mark.usefixtures('serial_loop')
def test_a_sentence_ends_by_done_though_done_does_not_run(tmp_path, monkeypatch):
    """Under the default ``* -done`` the row's last action is ``done`` and
    no round before it is: with every rule taken that is offered, the rules
    stop when none can be taken or the row's turns are spent, and ``done``
    is forced there."""
    path, actions, looks = _read_through(tmp_path, monkeypatch, every_rule=True)
    print('rounds', actions)
    assert actions[-1] == 1 and 1 not in actions[:-1]
    assert bool(path._compose_rounds.closed.all())
    rules = path._compose_rounds.history.rule[:path._round_count, 0].tolist()
    assert any(r >= 0 for r in rules)
    # Nothing but the row's turns bounds the rules it takes: done is the
    # round after the last of them at the latest.
    assert len(actions) <= int(path.walk.limit[0]) + 1


@pytest.mark.usefixtures('taught_models')
@pytest.mark.usefixtures('serial_loop')
def test_a_row_out_of_turns_ends_by_done(tmp_path, monkeypatch):
    """With two turns for three units the row's third action is ``done``,
    forced with a word still unread: the row does not leave the loop
    without it."""
    path, actions, looks = _read_through(tmp_path, monkeypatch, limit=2)
    print('rounds', actions)
    assert len(actions) == 3 and actions[-1] == 1 and 1 not in actions[:-1]
    walk = path.walk
    assert bool(((walk.spans[..., 1] > walk.spans[..., 0]) & ~walk.accepted).any())
    assert bool(path._compose_rounds.closed.all())


@pytest.mark.usefixtures('serial_loop')
def test_a_model_without_native_support_reads_through_the_one_loop(monkeypatch):
    """The loop of rounds is the one path of a sentence's looks, for a
    model without native support as for the canonical one: no arrival runs
    its word's three rounds (the round-by-round path, ``_advance_round``,
    is gone). Every call of the grammar's stage is an arrival or a close
    with no round, one round for a rule the loop took, or a reading of what
    a round could take."""
    from pathlib import Path
    import Models
    from SentenceAttends import Attends
    from util import init_config
    from data import TheData
    from taught_cut import taught_cut, install
    assert not hasattr(Attends, '_advance_round')
    cut = taught_cut()
    config = Path(__file__).resolve().parents[1] / 'data' / 'MM_ltm_consolidation_fixture.xml'
    init_config(path=str(config), defaults_path=str(config.parent / 'model.xml'))
    Language.TheGrammar._configured = False
    model, _ = Models.BasicModel.from_config(str(config))
    install(model, cut)
    TheData.load('xor')
    model.eval()
    native, calls, paths = [], [], []
    bricks = type(model)._run_sentence_word_bricks

    def wrapped(self, *args, **kwargs):
        args = list(args)
        native.append(bool(args[10]))
        stage = args[11]

        def watched(payload, index, live, lang, stm, **options):
            calls.append({key: options.get(key) for key in
                          ('at_close', 'round_column', 'only_rule', 'legal')})
            return stage(payload, index, live, lang, stm, **options)

        args[11] = watched
        return bricks(self, *args, **kwargs)

    run = Attends.run

    def recorded(self, stack=None):
        result = run(self, stack)
        paths.append(self)
        return result

    monkeypatch.setattr(type(model), '_run_sentence_word_bricks', wrapped)
    monkeypatch.setattr(Attends, 'run', recorded)
    try:
        with torch.no_grad():
            model.forward(model.inputSpace.prepInput(['alpha gamma']))
        assert native and not any(native), 'the model has native support: not the case this test is of'
        assert paths and calls
        for path in paths:
            actions = path._compose_rounds.history.action[:path._round_count, 0].tolist()
            print('rounds', actions)
            assert actions[-1] == 1 and actions.count(0) >= 2
        for call in calls:
            if call['legal'] or call['only_rule'] is not None:
                continue
            # An arrival or a close: it asks the stage for no round.
            assert call['at_close'] is not None
            assert call['round_column'] is None, call
    finally:
        model.End()


def test_outside_a_sentence_no_compose_rule_is_taken(tmp_path, monkeypatch):
    """The grammar's stage takes no rule outside a sentence. A forward with
    no sentence (the tensor body alone, the pipeline of
    ``run_cs_lanes_banked``) has no loop: the stage it is handed runs no
    round of a word's or of the closing's, and its trace holds no operation
    tried or applied. (In this forward no word is admitted to STM either,
    so the trace was empty before as well; what is new is that the stage
    cannot run a round there.) Nor is there any other composition there: the
    per-word rounds and the closing sweep that once ran outside a sentence
    are gone."""
    from test_compiled_word_chunk import _tiny_canonical_model, _stage_fullgraph_tensor_peer
    model = _tiny_canonical_model(tmp_path, monkeypatch)
    _stage_fullgraph_tensor_peer(model, ['alpha beta gamma delta', 'epsilon zeta'])
    banked = Models.TensorPeerWhilePipeline.run_cs_lanes_banked
    ran = []

    def watched(self, *args, **kwargs):
        result = banked(self, *args, **kwargs)
        ran.append((kwargs['stage_cs_lang'], result))
        return result

    monkeypatch.setattr(Models.TensorPeerWhilePipeline, 'run_cs_lanes_banked', watched)
    try:
        assert not getattr(model, '_sentence_ends', False)
        with torch.no_grad():
            model._forward_body(model._staged_in_sub, return_sentence_state=True)
        assert ran, 'the forward did not take the pipeline outside sentences'
        stage, result = ran[-1]
        lang = result[3]
        # No round was tried (the attempted slab) and no rule applied (the
        # trace's mask).
        assert not bool(lang[16].any()) and not bool(lang[3].any())
    finally:
        model.End()
        model.symbolSpace.soft_reset()
