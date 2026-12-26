"""Item 1.4: the cost of not trying (plan §9.17.5.18, "The cost of not
trying"). A path's error is its answer's error, C(O) on its answer's length
(``Language.answer_length_cost``: ``operatorCost`` at a full output buffer,
nothing at ``minimalWFF`` 0), a quarter of ``operatorCost`` for each illegal
operator, and, where it took no operator but ``done``
(``SentencePath.operator_count``: each round of the compose loop, a miss
among them, its ``done``; its compose and generated applications), MAX_N
(``OperatorControl.not_trying_cost``), the least power of two above MAX_O ×
C(O) (``Language.operator_ceiling``), which is above the most the rest can
be. The last is graded in the loop's choice: its gradient is that of MAX_N
× the probability the first round put on ``done``
(``SentencePath.not_trying``)."""
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
import torch


def test_a_not_trying_costs_more_than_every_operator_in_the_shipped_configurations():
    from util import init_config
    from Language import (TheGrammar, operator_ceiling, configured_operator_cost, configured_not_trying_cost,
                          illegal_operator_cost)
    from util import TheXMLConfig
    data = Path(__file__).resolve().parents[1] / 'data'
    defaults = data / 'model.xml'
    read, invalid = [], []
    for path in sorted(data.glob('*.xml')):
        TheGrammar._configured = False
        try:
            init_config(path=None if path == defaults else str(path), defaults_path=str(defaults))
        except ValueError as error:
            # A file the schema refuses builds no model; it is listed.
            assert 'schema validation failed' in str(error), path.name
            invalid.append(path.name)
            continue
        most, cost, none = operator_ceiling(), configured_operator_cost(), configured_not_trying_cost()
        print(path.name, 'MAX_O', most, 'C(O)', cost, 'MAX_N', none)
        assert none > most * cost, path.name
        # The most a path's operators can be charged at any ``minimalWFF``:
        # a full answer, ``operatorCost``, and an illegal operator at every
        # round.
        rounds = int(TheXMLConfig.get('architecture.attentionBudget', default=64) or 0)
        assert none > cost + rounds * illegal_operator_cost(), path.name
        assert none >= 1 and float(none).is_integer() and int(none) & (int(none) - 1) == 0, path.name
        read.append(path.name)
    print('refused by the schema:', invalid)
    assert 'model.xml' in read and len(read) > len(invalid)


def test_b_the_graded_term_and_its_gradient():
    """Value: MAX_N where no operator was taken, zero where one was. Gradient:
    MAX_N × the gradient of the first round's probability of ``done``,
    which a step against it lowers, on both kinds of path."""
    from SentenceAttends import LoopOperators
    from SentencePath import not_trying
    logits = torch.tensor([[0.3, 0.1], [0.2, 0.5]], requires_grad=True)
    first_done = logits.softmax(-1)[:, 1]
    language = NS(not_trying_cost=256.)
    observation = dict(operators=LoopOperators(torch.tensor([0, 2]), torch.tensor([1, 1]), first_done))
    count = torch.tensor([1., 4.])
    value = not_trying(language, observation, count, torch.zeros(2))
    assert value.detach().tolist() == [256., 0.]
    value.sum().backward()
    p = first_done.detach()
    expected = 256. * p * (1 - p)
    torch.testing.assert_close(logits.grad[:, 1], expected)
    torch.testing.assert_close(logits.grad[:, 0], -expected)
    stepped = (logits - 1e-3 * logits.grad).softmax(-1)[:, 1]
    assert (stepped < p).all()
    # Where done was not chosen against another operator, nothing is graded.
    flat = not_trying(language, dict(operators=LoopOperators(torch.tensor([0]), torch.zeros(1), torch.zeros(1))),
                      torch.tensor([0.]), torch.zeros(1))
    assert flat.tolist() == [256.] and not flat.requires_grad


def test_b2_a_right_answer_after_every_operator_costs_less_than_a_wrong_one_after_one(monkeypatch):
    """In a path's cost the answer's error stands times MAX_N, which is above
    the most its operators can cost: a path that filled its output buffer,
    took an illegal operator at every round and answered rightly costs less
    than one that said nothing, took no illegal operator and answered
    wrongly, at every ``minimalWFF``."""
    from Language import (operator_ceiling, configured_not_trying_cost, answer_length_cost,
                          illegal_operator_cost)
    from SentencePath import answer_part
    from util import TheXMLConfig
    values = {}
    get = TheXMLConfig.get
    monkeypatch.setattr(TheXMLConfig, 'get', lambda key, *a, **k:
                        values[key] if key in values else get(key, *a, **k))
    for k in (0, 1, 8, 40):
        values['architecture.minimalWFF'] = k
        language = NS(not_trying_cost=configured_not_trying_cost())
        most = answer_length_cost(torch.ones(1), 1)[0] + operator_ceiling() * illegal_operator_cost()
        right = most + answer_part(language, torch.zeros(()))
        wrong = answer_length_cost(torch.zeros(1), 1)[0] + answer_part(language, torch.ones(()))
        assert float(right) < float(wrong), k
    assert answer_part(language, None) is None


def test_c_rounds_done_and_words_count_as_operators():
    from SentenceAttends import LoopOperators
    from SentencePath import operator_count
    language = NS(_generate_binary_ops=(None,), _generate_unary_ops=(None,))
    like = torch.zeros(2)
    # A loop's path pays for each round and its done; the applications the
    # parse counts are among its rounds and are not counted again.
    loop = dict(application_count=torch.tensor([1, 0]),
                operators=LoopOperators(torch.tensor([3, 0]), torch.tensor([1, 0]), torch.zeros(2)),
                arrival_count=torch.tensor([1, 0]))
    assert operator_count(language, loop, None, like).tolist() == [4., 0.]
    words = dict(application_count=torch.tensor([1, 0]), arrival_count=torch.tensor([2, 1]))
    assert operator_count(language, words, None, like).tolist() == [3., 1.]
    trace = (torch.tensor([[0, 1, 2, -1], [2, -1, -1, -1]]),)
    assert operator_count(language, words, trace, like).tolist() == [5., 1.]


def test_c2_the_round_a_whole_rises_in_is_no_operator_and_offers_no_done():
    """The first round of a sentence has only idle (1faa01bbf2): it is not
    counted, and the first ``done`` is graded where one was first offered."""
    from SentenceAttends import Attends
    logits = torch.zeros(3, 2, 4)
    logits[1, 0, 1] = 1.
    # Idle is the column past the menu's. The second row took a look.
    history = NS(action=torch.tensor([[4, 4], [1, 0], [-1, 1]]), logits=logits,
                 eligible=torch.tensor([[False, False], [True, True], [False, True]]))
    path = NS(_compose_rounds=NS(history=history), present=torch.ones(2, dtype=torch.bool),
              completed_sentences=None, _painted=None)
    seen = Attends.operators(path)
    assert seen.rounds.tolist() == [0, 1] and seen.dones.tolist() == [1, 1]
    torch.testing.assert_close(seen.first_done, logits[1].softmax(-1)[:, 1])


def _finished(monkeypatch):
    import SentencePath
    finish, seen = SentencePath.finish, []

    def finished(*args, **kwargs):
        path = finish(*args, **kwargs)
        terms = path.registry._terms
        seen.append(dict(path=path, cost=float(path.parts[0, 0] + path.parts[0, 2]),
                         not_trying=sum(terms['compose.not_trying']['values']),
                         answer=path.observation['operators'].answer,
                         length=float(sum(terms['operator.answer_length']['values'])[0])))
        return path
    monkeypatch.setattr(SentencePath, 'finish', finished)
    return seen


def test_e_the_cost_reaches_the_compose_chooser_and_lowers_done(tmp_path, monkeypatch, eager_reading):
    """With ``look`` and ``done`` running, the cost of not trying proposes a
    higher price of ``done`` to the compose chooser's critic and to no other
    operator, and committing it lowers the probability the first round puts
    on ``done``.

    The critic learns prices, not gradients: any lesson moves the price of
    the operator taken from its first quote toward what it cost. What the
    term does is therefore read against the same lesson, from the same
    weights and by the same path, without the term."""
    from Assessment import begin_echo_lesson
    from What import What
    from test_item14_single_output import running
    from test_item17_places import nominate
    import SentencePath
    model = running(tmp_path, monkeypatch, 'look')
    try:
        begin_echo_lesson(model)
        nominate(model, ('This', 'is', 'Felix', 'Felix This is'))
        chooser, critic = model._stm_reducer(), model.attention.network.critic
        choose = chooser.choose_look

        def taking_nothing(key, can_look, **options):
            options['replay_action'] = torch.ones_like(can_look, dtype=torch.long)
            return choose(key, can_look, **options)
        monkeypatch.setattr(chooser, 'choose_look', taking_nothing)
        finish, seen = SentencePath.finish, []

        def finished(*args, **kwargs):
            path = finish(*args, **kwargs)
            seen.append((float(path.observation['operators'].first_done[0]),
                         float(sum(path.registry._terms['compose.not_trying']['values'])[0])))
            return path
        monkeypatch.setattr(SentencePath, 'finish', finished)
        optimizer = model.getOptimizer()
        resolve, proposed = optimizer.resolve, []

        def resolved(*args, **kwargs):
            change = optimizer.changes.get(critic.cost_sigma, {}).get('Q')
            if change is not None:
                proposed.append(change.detach().clone())
            return resolve(*args, **kwargs)
        monkeypatch.setattr(optimizer, 'resolve', resolved)

        def lesson():
            seen.clear()
            model.runBatch(train=True, optimizer=optimizer, batchSize=1, split='train',
                           questions=(What.supervised(0, split='train'),),
                           batch_override=(model.inputSpace.prepInput(['Felix This is']), torch.empty(1, 0)))
            model.End()
            return seen[0]

        graded = SentencePath.not_trying
        held = [p.detach().clone() for p in model.parameters()]

        def learned(term):
            """The first round's chance of ``done`` before and after one
            lesson, the term it was charged, and the critic's proposal."""
            monkeypatch.setattr(SentencePath, 'not_trying', term)
            proposed.clear()
            before, charge = lesson()
            assert proposed, 'the lesson proposed nothing to the critic'
            change = proposed[0]
            after, _ = lesson()
            with torch.no_grad():
                for p, value in zip(model.parameters(), held):
                    p.copy_(value)
            return before, after, charge, change

        before, charged, charge, with_term = learned(graded)
        same, free, none, without = learned(lambda *args: graded(*args) * 0)
        print('P(done first)', before, 'after the charge', charged, 'after no charge', free)
        assert 0 < before < 1 and same == before
        assert charge == model.attention.control.not_trying_cost and none == 0
        # Every product the critic bids with pays more for ``done``.
        raised = (with_term - without).flatten(1)
        done = critic.names.index('done')
        assert bool((raised[done] >= 0).all()) and float(raised[done].sum()) > 0
        raised[done] = 0
        assert not bool(raised.any())
        assert charged < free
    finally:
        model.End()
