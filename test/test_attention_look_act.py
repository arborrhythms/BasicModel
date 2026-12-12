"""Attention, ``look`` and ``act``: one chooser and two operator networks
(doc/plans/2026-12-10-attention-look-act.md, acceptance checks 1, 2, 5, 6,
8, 9, 10, 11 and 12)."""

from __future__ import annotations

import inspect
import math
import os
import sys
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("BASICMODEL_DEVICE", "cpu")

import torch

_ROOT = Path(__file__).resolve().parent.parent
_BIN = _ROOT / "bin"
if str(_BIN) not in sys.path:
    sys.path.insert(0, str(_BIN))

from Attention import ComposeRounds  # noqa: E402
from AttentionNetwork import AttentionNetwork  # noqa: E402
from CognitiveState import CognitiveState  # noqa: E402
from Memory import ModelState, STMChunks, ShortTermMemory  # noqa: E402
from MotorCortex import MotorNetwork, empty_canvas, last_stroke  # noqa: E402
from Proprioception import OWN, SEATS, last_round, rows as record_rows, seated  # noqa: E402
from RequestRead import RequestRead, SharedEncoding  # noqa: E402
from architecture import WHERE_WIRES  # noqa: E402
from reading_fixtures import use_eager_reading  # noqa: E402
from test_compiled_word_chunk import _tiny_canonical_model  # noqa: E402

B, V, D, CAPACITY, MENU = 2, 6, 5, 4, 7


class _Held:
    """A holder the networks can keep a weak reference to."""

    def __init__(self, **held):
        self.__dict__.update(held)


def _networks():
    """The three networks over one shared encoding, each off its silent
    start, with a menu of ``MENU`` operators and no grammar."""
    book = _Held(W=torch.randn(V, D))
    shape = dict(stack=(CAPACITY, D), concept_dim=D, codebook=book)
    shared = SharedEncoding(V, **shape)
    menu = _Held(_menu_rows=torch.arange(MENU), chooser=None, _rule_owner=None)
    attention = AttentionNetwork(shared, menu, width=8)
    look = RequestRead(V, 8, encoding=shared, **shape)
    act = MotorNetwork(V, 8, concept_dim=D, codebook=book, stm_width=shared.stm_width)
    with torch.no_grad():
        for weight in (attention.op_head, attention.op_bias, attention.stm_proj.weight, attention.proprio_proj.weight,
                       attention.write.weight, look.stm_proj.weight, look.proprio_proj.weight, look.where.weight,
                       look.ask.weight, act.stm_proj.weight, act.proprio_proj.weight, act.where_head.weight):
            weight.normal_()
        for module in (attention.first, look.first, act.first, act.second):
            module.bias.fill_(1.)          # keep the units off the rectifier's floor
    return SimpleNamespace(shared=shared, attention=attention, look=look, act=act, menu=menu, book=book)


def _state():
    return CognitiveState.from_open(torch.rand(B, V, 2), primed=torch.rand(B, V, 2))


def _tree(words=1):
    """An STM tree holding ``words`` leaves in every row."""
    state = ShortTermMemory(batch=B, capacity=CAPACITY, concept_dim=D).state
    for _ in range(words):
        state, _ = STMChunks.deposit(state, torch.randn(B, D), torch.ones(B, dtype=torch.bool),
                                     order=torch.zeros(B, dtype=torch.long))
    return state


def _record(rounds):
    """Proprioception's record as the round after ``rounds`` finds it."""
    return last_round(rounds, words_left=torch.tensor([True, False]), unit_pending=torch.tensor([False, True]),
                      motor_room=torch.ones(B, dtype=torch.bool), now=ModelState().when_code.cpu())


def _took(rounds, action):
    """The rounds after one more, in which every row drew ``action``."""
    drawn = {name: torch.zeros_like(column[0]) for name, column in zip(rounds.history._fields, rounds.history)}
    drawn.update(action=torch.full((B,), action), fragment=torch.full((B,), -1), rule=torch.full((B,), -1))
    return rounds._replace(turn=rounds.turn + 1, history=rounds.history.record(rounds.turn, drawn))


def _stroke(net, state, encoded, canvas):
    return net.act.project_concepts(state, encoded=encoded, last=last_stroke(canvas), count=canvas[3],
                                    capacity=canvas[0].shape[1])


def _canvas():
    return empty_canvas(B, 4, 3, device='cpu', dtype=torch.float32)


def _perturb(module):
    with torch.no_grad():
        for parameter in module.parameters():
            parameter.add_(torch.randn_like(parameter))


def test_1_attentions_forward_takes_the_cognitive_state_and_the_stm_state_and_nothing_else():
    assert list(inspect.signature(AttentionNetwork.forward).parameters) == ['self', 'cognitive_state', 'stm']
    net = _networks()
    state, tree = _state(), _tree()
    scores, percepts, encoded = net.attention(state, tree)
    assert scores.shape == (B, MENU) and percepts.shape == (B, OWN)
    # The scores are a function of the two alone: read again they are the
    # same, and they move with either.
    torch.testing.assert_close(net.attention(state, tree).scores, scores, rtol=0, atol=0)
    assert not torch.equal(net.attention(_state(), tree).scores, scores)
    assert not torch.equal(net.attention(state, _tree(2)).scores, scores)
    assert not torch.equal(net.attention(state, None).scores, scores)
    # What it read is the round's shared encoding of the two.
    for part, again in zip(encoded, net.shared(state, tree)):
        torch.testing.assert_close(part, again, rtol=0, atol=0)


def test_2_no_networks_parameters_reach_anothers_output():
    net = _networks()
    state, tree = _state(), _tree()
    canvas = _canvas()
    place = torch.rand(B, look_place := net.look.state_weight.shape[1])
    assert look_place > 0

    def outputs():
        scores, _, encoded = net.attention(state, tree)
        concepts, where = _stroke(net, state, encoded, canvas)
        return scores, net.look.look(encoded, place), concepts, where

    scores, request, concepts, where = outputs()
    for other in (net.look, net.act):
        _perturb(other)
        torch.testing.assert_close(outputs()[0], scores, rtol=0, atol=0)
    moved = outputs()
    assert not torch.equal(moved[1], request) and not torch.equal(moved[2], concepts)
    request, concepts, where = moved[1:]
    _perturb(net.attention)
    after = outputs()
    assert not torch.equal(after[0], scores)
    for held, now in zip((request, concepts, where), after[1:]):
        torch.testing.assert_close(now, held, rtol=0, atol=0)
    # The shared STM embedding is no network's own.
    owned = [{id(p) for p in module.parameters()} for module in (net.attention, net.look, net.act, net.shared)]
    for index, first in enumerate(owned):
        assert first and all(first.isdisjoint(second) for second in owned[index + 1:])


def test_5_two_rounds_of_act_in_a_row_give_attention_different_inputs_on_the_second():
    net = _networks()
    state, tree = _state(), _tree()
    act = 4                                   # act's place on the round's choice
    rounds = _took(ComposeRounds.empty(torch.zeros(B, D), 4, MENU), 0)       # a look, and then act twice
    place = record_rows(MENU)

    def inputs(found):
        return net.attention(state.with_proprioception(seated(_record(found))), tree)

    first = inputs(rounds)                    # the round that draws the first act
    second = inputs(_took(rounds, act))       # the round after it: nothing else has changed
    assert not torch.equal(second.encoded.proprio, first.encoded.proprio)
    assert second.encoded.proprio[:, place['operators']].argmax(-1).tolist() == [act] * B
    for name in ('fields', 'tail', 'percepts', 'stm'):
        assert torch.equal(getattr(second.encoded, name), getattr(first.encoded, name))
    assert not torch.equal(second.scores, first.scores)


def test_6_attentions_percepts_are_read_the_next_round_and_by_look_and_act_in_the_same(tmp_path, monkeypatch):
    """In a sentence's own loop: what Attention writes at a round is, to
    the value, what it finds on its rows at the next, and what the round's
    ``look`` reads; and Attention is called with the cognitive state and
    the STM state alone (check 1). The request is formed for the rows the
    round's choice gave to ``look`` (check 8)."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    use_eager_reading(monkeypatch)
    model = _tiny_canonical_model(tmp_path, monkeypatch, batch_size=1, concept_rows=64, dimension=16,
                                  ltm_capacity=32)
    try:
        attention, reader = model.attention_network, model.request_read
        with torch.no_grad():
            attention.write.weight.normal_()
            # Exercise the look path even if the untrained menu would spend
            # every round on tree operations. The chooser still gates look.
            attention.op_bias[model._stm_reducer()._look_menu_columns[0]] = 20.
        calls = []
        forward, look = attention.forward, reader.look

        def spied_forward(*args, **kwargs):
            out = forward(*args, **kwargs)
            calls.append(('attention', args, kwargs, out))
            return out

        def spied_look(encoded, state=None, rows=None):
            out = look(encoded, state, rows)
            calls.append(('look', encoded, rows, out))
            return out

        monkeypatch.setattr(attention, 'forward', spied_forward)
        monkeypatch.setattr(reader, 'look', spied_look)
        model.understand(model.inputSpace.prepInput(["alpha beta"]))
        operators = record_rows(int(model._stm_reducer()._menu_rows.shape[0]))['operators']
        written, followed, looks = None, 0, 0
        for call in calls:
            if call[0] == 'attention':
                _, args, kwargs, out = call
                assert not kwargs and len(args) == 2
                state, tree = args
                assert isinstance(state, CognitiveState) and (tree is None or isinstance(tree, tuple))
                found = state.proprio_slice[..., 0]
                if bool(found[:, :SEATS - OWN].any()) and written is not None and found.shape[1] == SEATS:
                    # A round after another of its path.
                    began = found[:, operators.start:operators.stop].any(-1)
                    assert torch.equal(found[began][:, SEATS - OWN:], written[began])
                    followed += int(began.sum())
                written = out.percepts
            else:
                _, encoded, rows, request = call
                assert torch.equal(encoded.proprio[:, SEATS - OWN:], written.to(encoded.proprio))
                assert rows is not None and rows.dtype == torch.bool
                assert not bool(request[:, ~rows].any())
                looks += 1
        assert followed > 0 and looks > 0
    finally:
        model.End()


def test_6_the_percepts_start_silent_and_change_no_score():
    from util import TheXMLConfig
    net = _networks()
    with torch.no_grad():
        torch.nn.init.zeros_(net.attention.write.weight)       # the write head as it starts
        torch.nn.init.zeros_(net.attention.proprio_proj.weight)
    start = float(TheXMLConfig.get('architecture.requestReadStart'))
    state, tree = _state(), _tree()
    record = _record(ComposeRounds.empty(torch.zeros(B, D), 4, MENU))
    first = net.attention(state.with_proprioception(seated(record, torch.zeros(B, OWN))), tree)
    torch.testing.assert_close(first.percepts, torch.full((B, OWN), 1 / (1 + math.exp(-start))))
    rows = seated(record, first.percepts)
    assert rows.shape == (B, SEATS, 2) and torch.equal(rows[:, SEATS - OWN:, 0], first.percepts)
    assert not bool(rows[..., 1].any())
    # The next round finds them on its rows, to the value; its scores are
    # those of a network that has none.
    second = net.attention(state.with_proprioception(rows), tree)
    assert torch.equal(second.encoded.proprio[:, SEATS - OWN:], first.percepts)
    without = net.attention(state, tree)
    torch.testing.assert_close(second.scores, without.scores, rtol=0, atol=0)
    # act reads the round's encoding as it is handed on: the same rows.
    canvas = _canvas()
    handed = first.encoded._replace(proprio=rows[..., 0])
    with torch.no_grad():
        net.act.proprio_proj.weight.fill_(1.)
    lit = _stroke(net, state, handed, canvas)[0]
    dark = _stroke(net, state, handed._replace(proprio=torch.zeros(B, SEATS)), canvas)[0]
    assert not torch.equal(lit, dark)


def test_8_the_request_is_formed_only_for_the_rows_that_look():
    net = _networks()
    tree = _tree()
    place = torch.rand(B, net.look.state_weight.shape[1])
    rows = torch.tensor([True, False])
    symbols = torch.rand(B, V, 2, requires_grad=True)
    primed = torch.rand(B, V, 2)
    encoded = net.shared(CognitiveState.from_open(symbols, primed=primed), tree)
    request = net.look.look(encoded, place, rows)
    everywhere = net.look.look(encoded, place)
    assert torch.equal(request[:, 0], everywhere[:, 0]) and bool(everywhere[:, 1].abs().gt(0).any())
    assert not bool(request[:, 1].any())
    # Nothing a row that does not look holds reaches the request, and
    # nothing of the request reaches it.
    request.sum().backward()
    assert bool(symbols.grad[0].abs().gt(0).any()) and not bool(symbols.grad[1].any())
    other = symbols.detach().clone()
    other[1] = torch.rand(V, 2)
    moved = net.shared(CognitiveState.from_open(other, primed=primed), _tree(2))
    assert not torch.equal(moved.fields[1], encoded.fields[1])
    again = net.look.look(moved._replace(stm=torch.cat((encoded.stm[:1], moved.stm[1:]))), place, rows)
    torch.testing.assert_close(again, request, rtol=0, atol=0)


def test_9_acts_stroke_reads_stm_once_its_projection_is_not_zero():
    net = _networks()
    state, canvas = _state(), _canvas()
    held = net.act.stm_proj.weight.detach().clone()
    one, two = (net.shared(state, tree) for tree in (_tree(1), _tree(2)))
    assert not torch.equal(one.stm, two.stm)
    with torch.no_grad():
        net.act.stm_proj.weight.zero_()                        # as it starts
    assert not bool(MotorNetwork(V, 8, concept_dim=D, codebook=net.book,
                                 stm_width=net.shared.stm_width).stm_proj.weight.any())
    for first, second in zip(_stroke(net, state, one, canvas), _stroke(net, state, two, canvas)):
        torch.testing.assert_close(first, second, rtol=0, atol=0)
    with torch.no_grad():
        net.act.stm_proj.weight.copy_(held)
    concepts, where = _stroke(net, state, one, canvas)
    moved_concepts, moved_where = _stroke(net, state, two, canvas)
    assert not torch.equal(concepts, moved_concepts) and not torch.equal(where, moved_where)


def test_10_acts_stroke_does_not_change_with_the_place_of_the_last_look(monkeypatch):
    """``act`` reads the place of its own last stroke, which motor cortex
    holds, and nothing of the place of the last look."""
    from SentenceAttends import Attends, LookInputs
    net = _networks()
    with torch.no_grad():
        net.act.stroke_proj.weight.normal_()
    assert 'where' not in inspect.signature(MotorNetwork.stroke).parameters
    assert 'where' not in inspect.signature(MotorNetwork.project_concepts).parameters
    current, memory = torch.rand(B, V, 2), torch.rand(B, V, 2)
    encoded = net.shared(CognitiveState.from_open(current, primed=memory), _tree())
    seen = []

    def stroke(owner, cognitive_state, *, acting, **given):
        # The way back to the percepts is the owner's; the stroke here is
        # the network's concepts, strongest first.
        seen.append(given)
        concepts, where = net.act.project_concepts(cognitive_state, **{k: v for k, v in given.items()
                                                                       if k != 'text_grid'})
        strength, percepts = concepts[..., 0].topk(3, -1)
        percepts = torch.where(acting[:, None], percepts, -1)
        return (percepts[:, None], torch.where(acting[:, None], strength, 0.)[:, None],
                torch.where(acting[:, None], where, 0.)[:, None])

    monkeypatch.setattr(net.act, 'stroke', stroke)
    walker = object.__new__(Attends)
    walker._walk_state = SimpleNamespace(owner=SimpleNamespace(nVectors=V), bind_slots=0, motor_network=net.act,
                                         motor_text_grid=None)
    acting = torch.tensor([True, False])

    def painted(where, canvas):
        inputs = LookInputs.of(None, memory, None, current, where, None, None, None)
        return Attends._act(walker, inputs, acting, canvas, encoded=encoded)

    here, there = torch.tensor([[[0, 3]], [[4, 9]]]), torch.tensor([[[5, 8]], [[1, 2]]])
    first = painted(here, _canvas())
    for one, other in zip(first, painted(there, _canvas())):
        assert torch.equal(one, other)
    assert seen[0]['encoded'] is encoded
    assert first[3].tolist() == [1, 0]
    # The stroke's own place is held with it, and the next stroke reads it.
    assert torch.equal(last_stroke(first)[0], first[2][0, 0]) and not bool(last_stroke(first)[1].any())
    assert last_stroke(first).shape == (B, WHERE_WIRES) and bool(last_stroke(first)[0].any())
    second = painted(here, first)
    assert torch.equal(seen[-1]['last'], last_stroke(first))
    assert not torch.equal(second[2][0, 1], first[2][0, 0])


def test_11_no_source_configuration_or_schema_names_what_was_removed():
    removed = ('separateChooser', 'tree_key', 'loop_context', 'place_state', 'delimiter_context', 'read_delimiter')
    files = [path for pattern in ('bin/**/*.py', 'data/*.xml', 'data/*.xsd', 'data/**/*.xml', 'data/**/*.xsd')
             for path in _ROOT.glob(pattern)]
    assert len(files) > 64
    named = sorted({(str(path.relative_to(_ROOT)), name) for path in files
                    for name in removed if name in path.read_text(errors='replace')})
    assert not named


def test_12_a_loss_on_the_scores_and_on_the_request_reaches_the_write_head():
    net = _networks()
    state, tree = _state(), _tree()
    record = _record(ComposeRounds.empty(torch.zeros(B, D), 4, MENU))
    write = net.attention.write.weight
    first = net.attention(state.with_proprioception(seated(record, torch.zeros(B, OWN))), tree)
    # The round after reads what this one wrote, with its gradient.
    second = net.attention(state.with_proprioception(seated(record, first.percepts)), tree)
    grad, = torch.autograd.grad(second.scores.sum(), write, retain_graph=True)
    assert bool(grad.abs().gt(0).any())
    # With the rows read detached nothing of the next round's scores reaches the head.
    cut = net.attention(state.with_proprioception(seated(record, first.percepts.detach())), tree)
    assert torch.autograd.grad(cut.scores.sum(), write, allow_unused=True, retain_graph=True)[0] is None
    # The round's own look reads them too.
    handed = first.encoded._replace(proprio=seated(record, first.percepts)[..., 0])
    request = net.look.look(handed, None, torch.ones(B, dtype=torch.bool))
    grad, = torch.autograd.grad(request.sum(), write)
    assert bool(grad.abs().gt(0).any())


def test_inference_tree_prefix_is_recomputed_without_version_counters(monkeypatch):
    import TreeRead
    net = _networks()
    net.menu._rule_owner = SimpleNamespace()
    net.menu._menu_seats = (0,)
    net.menu.chooser = SimpleNamespace(prefix_projection=torch.ones(1, 1))
    monkeypatch.setattr(TreeRead, 'node_rows', lambda language, stm: stm[STMChunks.DEPTH].clone())
    with torch.inference_mode():
        state = _tree()
        first = net.attention._pending(state)
        state[STMChunks.DEPTH].zero_()
        second = net.attention._pending(state)
    assert first.eq(1).all() and second.eq(0).all()
