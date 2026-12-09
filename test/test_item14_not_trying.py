"""Item 1.4: the cost of not trying (plan §9.17.5.18, "The cost of not
trying"). A path's error is its answer's error, C(O) on its answer's length
(``Language.answer_length_cost``: ``operatorCost`` at a full output buffer,
nothing at ``minimalWFF`` 0), a quarter of ``operatorCost`` for each illegal
operator, and, where it took no operator but ``done``
(``WholePaths.operator_count``: each round of the compose loop, a miss
among them, its ``done``; its compose and generated applications), MAX_N
(``LanguageSpace.not_trying_cost``), the least power of two above MAX_O ×
C(O) (``Language.operator_ceiling``), which is above the most the rest can
be. The last is graded in the loop's choice: its gradient is that of MAX_N
× the probability the first round put on ``done``
(``WholePaths.not_trying``)."""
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
    from WholePaths import not_trying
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
    from WholePaths import answer_part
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
    from WholePaths import operator_count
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


def _finished(monkeypatch):
    import WholePaths
    finish, seen = WholePaths.finish, []

    def finished(*args, **kwargs):
        path = finish(*args, **kwargs)
        terms = path.registry._terms
        seen.append(dict(path=path, cost=float(path.parts[0, 0] + path.parts[0, 2]),
                         not_trying=sum(terms['compose.not_trying']['values']),
                         answer=path.observation['operators'].answer,
                         length=float(sum(terms['operator.answer_length']['values'])[0])))
        return path
    monkeypatch.setattr(WholePaths, 'finish', finished)
    return seen


def test_d_a_walk_that_tries_and_misses_costs_less_than_one_that_takes_nothing(
        tmp_path, monkeypatch, eager_reading):
    """With ``attend`` and ``done`` running, a sentence read with no look
    and read with one look that finds nothing (both forced from outside, in
    the test only): the first takes ``done`` alone and pays MAX_N; the
    second does not, and costs less. Each pays C(O) on its answer's length
    alone, at ``minimalWFF`` 8, and nothing for its look or its ``done``."""
    import Attention
    from Assessment import begin_echo_lesson
    from Language import answer_length_cost
    from test_item14_single_output import running, forced_looks
    from test_item17_echo import echo
    from test_item17_places import nominate
    model = running(tmp_path, monkeypatch, 'attend', architecture={'minimalWFF': 8})
    try:
        begin_echo_lesson(model)
        nominate(model, ('This', 'is', 'Felix', 'Felix This is'))
        seen = _finished(monkeypatch)
        forcing = forced_looks(monkeypatch)
        select = Attention.select_occurrence

        def missed(probabilities, **kwargs):
            index, proposal = select(probabilities, **kwargs)
            return torch.full_like(index, -1), torch.zeros_like(proposal)
        monkeypatch.setattr(Attention, 'select_occurrence', missed)
        costs = {}
        for looks in (0, 1):
            forcing.clear(); forcing['looks'] = looks; seen.clear()
            with torch.no_grad():
                echo(model, 0, 'Felix This is', train=False, optimizer=None)
            model.End()
            (path,) = seen
            print('looks', looks, '| cost', path['cost'], '| not trying', float(path['not_trying'][0]),
                  '| answer', path['answer'], '| its charge', path['length'])
            costs[looks] = path
        none = model.languageSpace.not_trying_cost
        assert float(costs[0]['not_trying'][0]) == none
        assert float(costs[1]['not_trying'][0]) == 0.
        for path in costs.values():
            length, capacity = path['answer']
            assert capacity > 0
            assert path['length'] == float(answer_length_cost(length.float(), capacity)[0])
        assert costs[1]['cost'] < costs[0]['cost']
    finally:
        model.End()


def test_e_the_gradient_reaches_the_compose_chooser_and_lowers_done(tmp_path, monkeypatch, eager_reading):
    """With ``attend`` and ``done`` running, the cost of not trying on a
    sentence has a gradient on the compose chooser's weights, and a step
    against it lowers the probability the first round puts on ``done``."""
    from Assessment import begin_echo_lesson
    from What import What
    from test_item14_single_output import running
    from test_item17_places import nominate
    model = running(tmp_path, monkeypatch, 'attend')
    try:
        begin_echo_lesson(model)
        nominate(model, ('This', 'is', 'Felix', 'Felix This is'))
        import WholePaths
        chooser_mod = getattr(model, 'attention_network', None) or model._stm_reducer()
        weights = [p for p in chooser_mod.parameters() if p.requires_grad]
        finish, seen = WholePaths.finish, []

        def finished(*args, **kwargs):
            # The first path's term, differentiated where it is made.
            path = finish(*args, **kwargs)
            if not seen:
                term = sum(path.registry._terms['compose.not_trying']['values'])
                seen.append((path.observation['operators'].first_done.detach(),
                             torch.autograd.grad(term.sum(), weights, retain_graph=True, allow_unused=True)))
            return path
        monkeypatch.setattr(WholePaths, 'finish', finished)

        optimizer = model.getOptimizer()

        def first_done():
            seen.clear()
            # A training step, its weights put back after it: only the
            # step against the term's gradient below moves them.
            held = [p.detach().clone() for p in model.parameters()]
            with torch.enable_grad():
                model.runBatch(train=True, optimizer=optimizer, batchSize=1, split='train',
                               questions=(What.supervised(0, split='train'),),
                               batch_override=(model.inputSpace.prepInput(['Felix This is']), torch.empty(1, 0)))
            model.End()
            with torch.no_grad():
                for p, value in zip(model.parameters(), held):
                    p.copy_(value)
            return seen[0]

        before, grads = first_done()
        moved = [g for g in grads if g is not None and bool(g.abs().sum() > 0)]
        print('P(done first)', float(before[0]), '| weights with a gradient', len(moved), 'of', len(weights))
        assert 0 < float(before[0]) < 1 and moved
        with torch.no_grad():
            for weight, grad in zip(weights, grads):
                if grad is not None:
                    weight -= 1e-4 * grad
        after, _ = first_done()
        print('P(done first) after one step', float(after[0]))
        assert float(after[0]) < float(before[0])
    finally:
        model.End()
