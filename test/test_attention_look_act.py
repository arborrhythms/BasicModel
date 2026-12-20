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

import pytest
import torch

_ROOT = Path(__file__).resolve().parent.parent
_BIN = _ROOT / "bin"
if str(_BIN) not in sys.path:
    sys.path.insert(0, str(_BIN))

from Attention import ComposeRounds  # noqa: E402
from AttentionNetwork import AttentionNetwork  # noqa: E402
from CognitiveState import CognitiveState  # noqa: E402
from Environment import Clock
from Memory import ModelState, STMChunks, ShortTermMemory  # noqa: E402
from MotorCortex import MotorNetwork, empty_canvas  # noqa: E402
from Proprioception import (  # noqa: E402
    LOOK_ROWS, SEATS, adopt_checkpoint, adopt_inputs, last_round, last_stroke, looks, rows as record_rows, seated, where_code,
    width as record_width)
from LookNetwork import LookNetwork, SharedEncoding  # noqa: E402
from architecture import POINT_WIRES, WHERE_WIRES  # noqa: E402
from reading_fixtures import use_eager_reading  # noqa: E402
from test_compiled_word_chunk import _tiny_canonical_model  # noqa: E402

B, V, D, CAPACITY, MENU = 2, 6, 5, 4, 7

# The serial loop: a ``look`` and an ``act`` are choices of the menu, and
# the motor is the dense ``MotorNetwork`` with a weight on each part of the
# shared encoding. The single pump replaces all three, so a test of their
# own parts names the loop it is about.
SERIAL = {'singlePump': False, 'synchronousRounds': False, 'sparseGraph': False}


def _settings(monkeypatch, **held):
    """Give ``architecture`` these settings, whatever configuration is read."""
    from util import TheXMLConfig
    read = TheXMLConfig.get
    monkeypatch.setattr(TheXMLConfig, 'get', lambda key, *args, **kwargs: (
        held[key.partition('.')[2]] if key.startswith('architecture.') and key.partition('.')[2] in held
        else read(key, *args, **kwargs)))


class _Held:
    """A holder the networks can keep a weak reference to."""

    def __init__(self, **held):
        self.__dict__.update(held)


def _networks():
    """The three networks over one shared encoding, each off its silent
    start, with a menu of ``MENU`` operators and no grammar."""
    book = _Held(W=torch.randn(V, D))
    # These probes perturb individual dense heads and load their legacy keys.
    shape = dict(stack=(CAPACITY, D), concept_dim=D, codebook=book, sigma_pi=False)
    shared = SharedEncoding(V, **shape)
    menu = _Held(_menu_rows=torch.arange(MENU), chooser=None, _rule_owner=None)
    attention = AttentionNetwork(shared, menu, width=8, sigma_pi=False)
    look = LookNetwork(V, 8, encoding=shared, **shape)
    act = MotorNetwork(V, 8, encoding=shared, concept_dim=D, codebook=book, sigma_pi=False)
    with torch.no_grad():
        for weight in (attention.op_head, attention.op_bias, attention.stm_proj.weight, attention.proprio_proj.weight,
                       attention.write.weight, look.stm_proj.weight, look.proprio_proj.weight, look.ask_against.weight,
                       look.ask.weight, act.stm_scale, act.proprio_scale, act.where_scale):
            weight.normal_()
        for module in (attention.first, look.first):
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


def _record(rounds, **carried):
    """Proprioception's record as the round after ``rounds`` finds it,
    with what is ``carried`` of the place of the last look, the last
    stroke and the look history."""
    return last_round(rounds, words_left=torch.tensor([True, False]), unit_pending=torch.tensor([False, True]),
                      motor_room=torch.ones(B, dtype=torch.bool), now=ModelState(Clock()).when_code.cpu(), **carried)


def _silent(net):
    """Attention's own percepts before it has written any."""
    return torch.zeros(B, net.attention.own)


def _places(addresses=16):
    """A registry of places: a 1-place point code and 2-place span code for each address."""
    grid = torch.rand(addresses, POINT_WIRES)
    point = lambda at: torch.where((at >= 0)[..., None], grid[at.clamp_min(0)], 0.)
    def span_band(spans):
        start, stop = spans.unbind(-1)
        valid = (start >= 0) & (stop > start)
        lo = torch.where(valid, start, -1)
        hi = torch.where(valid, torch.maximum(start, stop - 1), -1)
        return torch.cat((point(lo), point(hi)), -1)
    return SimpleNamespace(band=point, point_band=point, span_band=span_band)


def _took(rounds, action):
    """The rounds after one more, in which every row drew ``action``."""
    drawn = {name: torch.zeros_like(column[0]) for name, column in zip(rounds.history._fields, rounds.history)}
    drawn.update(action=torch.full((B,), action), fragment=torch.full((B,), -1), rule=torch.full((B,), -1))
    return rounds._replace(turn=rounds.turn + 1, history=rounds.history.record(rounds.turn, drawn))


def _stroke(net, state, encoded, canvas):
    return net.act.project_concepts(state, encoded=encoded, count=canvas[3], capacity=canvas[0].shape[1])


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
    scores, percepts, encoded, *_ = net.attention(state, tree)
    assert scores.shape == (B, MENU) and percepts.shape == (B, net.attention.own)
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

    def outputs():
        scores, _, encoded, *_ = net.attention(state, tree)
        concepts, where = _stroke(net, state, encoded, canvas)
        return scores, net.look.look(encoded), concepts, where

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
    assert not tuple(net.shared.parameters())
    owned = [{id(p) for p in module.parameters()} for module in (net.attention, net.look, net.act)]
    for index, first in enumerate(owned):
        assert first and all(first.isdisjoint(second) for second in owned[index + 1:])


def test_5_two_rounds_of_act_in_a_row_give_attention_different_inputs_on_the_second():
    net = _networks()
    state, tree = _state(), _tree()
    act = 4                                   # act's place on the round's choice
    rounds = _took(ComposeRounds.empty(torch.zeros(B, D), 4, MENU), 0)       # a look, and then act twice
    place = record_rows(MENU)

    def inputs(found):
        return net.attention(state.with_proprioception(seated(_record(found), _silent(net))), tree)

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
                                  ltm_capacity=32, architecture_overrides={'sigmaPiPredictors': False, **SERIAL},
                                  training_overrides={'inverseSigmaPi': False})
    try:
        attention, reader = model.attention_network, model.inputSpace.look_network
        with torch.no_grad():
            attention.write.weight.normal_()
            # Exercise the look path even if the untrained menu would spend
            # every round on tree operations. The chooser still gates look.
            attention.op_bias[model._stm_reducer()._look_menu_columns[0]] = 20.
        calls, unit_inputs = [], []
        forward, units, look = attention.forward, attention.units, reader.look

        def spied_units(encoded):
            unit_inputs.append(encoded)
            return units(encoded)

        def spied_forward(*args, **kwargs):
            out = forward(*args, **kwargs)
            calls.append(('attention', args, kwargs, out))
            return out

        def spied_look(encoded, rows=None):
            out = look(encoded, rows)
            calls.append(('look', encoded, rows, out))
            return out

        monkeypatch.setattr(attention, 'forward', spied_forward)
        monkeypatch.setattr(attention, 'units', spied_units)
        monkeypatch.setattr(reader, 'look', spied_look)
        model.understand(model.inputSpace.prepInput(["alpha beta"]))
        rounds = [call[-1] for call in calls if call[0] == 'attention']
        assert len(unit_inputs) == len(rounds)
        assert all(encoded is result.encoded for encoded, result in zip(unit_inputs, rounds, strict=True))
        operators = record_rows(int(model._stm_reducer()._menu_rows.shape[0]))['operators']
        OWN = attention.own
        written, followed, looks = None, 0, 0
        for call in calls:
            if call[0] == 'attention':
                _, args, kwargs, out = call
                assert not kwargs and len(args) == 1
                state, = args
                assert isinstance(state, CognitiveState) and state.tree is not None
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
    OWN = net.attention.own
    first = net.attention(state.with_proprioception(seated(record, _silent(net))), tree)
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
        net.act.proprio_scale.fill_(1.)
    lit = _stroke(net, state, handed, canvas)[0]
    dark = _stroke(net, state, handed._replace(proprio=torch.zeros(B, SEATS)), canvas)[0]
    assert not torch.equal(lit, dark)


def test_8_the_request_is_formed_only_for_the_rows_that_look():
    net = _networks()
    tree = _tree()
    rows = torch.tensor([True, False])
    symbols = torch.rand(B, V, 2, requires_grad=True)
    primed = torch.rand(B, V, 2)
    encoded = net.shared(CognitiveState.from_open(symbols, primed=primed), tree)
    request = net.look.look(encoded, rows)
    everywhere = net.look.look(encoded)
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
    again = net.look.look(moved._replace(stm=torch.cat((encoded.stm[:1], moved.stm[1:]))), rows)
    torch.testing.assert_close(again, request, rtol=0, atol=0)


def test_9_acts_stroke_reads_stm_once_its_projection_is_not_zero(monkeypatch):
    _settings(monkeypatch, **SERIAL)
    net = _networks()
    state, canvas = _state(), _canvas()
    held = net.act.stm_scale.detach().clone()
    one, two = (net.shared(state, tree) for tree in (_tree(1), _tree(2)))
    assert not torch.equal(one.stm, two.stm)
    with torch.no_grad():
        net.act.stm_scale.zero_()                        # as it starts
    assert not bool(MotorNetwork(V, 8, encoding=net.shared, concept_dim=D,
                                 codebook=net.book).stm_scale.any())
    for first, second in zip(_stroke(net, state, one, canvas), _stroke(net, state, two, canvas)):
        torch.testing.assert_close(first, second, rtol=0, atol=0)
    with torch.no_grad():
        net.act.stm_scale.copy_(held)
    concepts, where = _stroke(net, state, one, canvas)
    moved_concepts, moved_where = _stroke(net, state, two, canvas)
    assert not torch.equal(concepts, moved_concepts) and not torch.equal(where, moved_where)


def test_10_acts_stroke_reads_the_last_place_only_on_proprioceptions_rows(monkeypatch):
    """``act`` reads the place of the last look, and the place of its own
    last stroke, on proprioception's rows and by no other way: equal
    records give equal strokes; a record that differs on the ``where``
    rows alone changes the stroke once ``act``'s projection of the rows is
    not zero, and cannot at its zero start."""
    from SentenceAttends import Attends, LookInputs
    _settings(monkeypatch, **SERIAL)
    net = _networks()
    for method in (MotorNetwork.stroke, MotorNetwork.project_concepts):
        assert not {'where', 'last'} & set(inspect.signature(method).parameters)
    # Each reads the shared encoding through these and nothing else: neither has an input of its own for a place.
    reads = lambda network: {name.split('.')[0] for name, _ in network.named_parameters() if name.endswith('_proj.weight')}
    assert not reads(net.act)
    assert net.act.stages[0].pi.raw.shape[1] == (
        net.shared.fields_width + 8 + net.shared.proprio_width + net.shared.stm_width)
    assert reads(net.look) == {'tail_proj', 'proprio_proj', 'stm_proj', 'percept_proj'}
    current, memory = torch.rand(B, V, 2), torch.rand(B, V, 2)
    state = CognitiveState.from_open(current, primed=memory)
    encoded = net.shared(state, _tree())
    rounds = ComposeRounds.empty(torch.zeros(B, D), 4, MENU)
    registry, place = _places(), record_rows(MENU)
    here, there = torch.tensor([[0, 3], [4, 9]]), torch.tensor([[5, 8], [1, 2]])

    def handed(**carried):
        record = _record(rounds, **carried)
        return record, encoded._replace(proprio=seated(record, _silent(net))[..., 0])

    (at_here, one), (at_there, other) = (handed(where=where_code(registry, where)) for where in (here, there))
    differs = (at_here != at_there).any(0)
    assert bool(differs[place['where']].any()) and not bool(differs[:place['where'].start].any())
    assert not bool(differs[place['where'].stop:].any())
    canvas = _canvas()
    # Equal records give equal strokes.
    for first, again in zip(_stroke(net, state, one, canvas),
                            _stroke(net, state, handed(where=where_code(registry, here))[1], canvas)):
        assert torch.equal(first, again)
    # The projection is off zero here: the place moves the stroke.
    assert bool(net.act.proprio_scale[place['where']].any())
    assert not torch.equal(_stroke(net, state, one, canvas)[0], _stroke(net, state, other, canvas)[0])
    # At its zero start it cannot.
    held = net.act.proprio_scale.detach().clone()
    with torch.no_grad():
        net.act.proprio_scale.zero_()
    assert not bool(MotorNetwork(V, 8, encoding=net.shared, concept_dim=D,
                                 codebook=net.book).proprio_scale.any())
    for first, second in zip(_stroke(net, state, one, canvas), _stroke(net, state, other, canvas)):
        assert torch.equal(first, second)
    with torch.no_grad():
        net.act.proprio_scale.copy_(held)

    # The loop's ``act`` hands the network the round's encoding and no
    # place beside it: with one encoding, the place the path carries
    # changes nothing.
    seen = []

    def stroke(owner, cognitive_state, *, acting, **given):
        # The way back to the percepts is the owner's; the stroke here is
        # the network's concepts, strongest first.
        seen.append(given)
        concepts, where = net.act.project_concepts(cognitive_state, **given)
        strength, percepts = concepts[..., 0].topk(3, -1)
        percepts = torch.where(acting[:, None], percepts, -1)
        return (percepts[:, None], torch.where(acting[:, None], strength, 0.)[:, None],
                torch.where(acting[:, None], where, 0.)[:, None])

    monkeypatch.setattr(net.act, 'stroke', stroke)
    # A stroke is painted at a place of text. Without the grid it would be
    # the bare learned offset, which the record (0 to 1) reads as no stroke
    # at all whenever no wire of it is above zero.
    at = torch.arange(16)
    grid = registry.span_band(torch.stack((at, at + 1), -1))
    walker = object.__new__(Attends)
    walker._walk_state = SimpleNamespace(owner=SimpleNamespace(nVectors=V), bind_slots=0, motor_network=net.act,
                                         motor_text_grid=grid)
    acting = torch.tensor([True, False])

    def painted(where, canvas, encoded):
        inputs = LookInputs.of(None, memory, None, current, where, None, None, None)
        return Attends._act(walker, inputs, acting, canvas, encoded=encoded)

    first = painted(here[:, None], _canvas(), one)
    for mine, yours in zip(first, painted(there[:, None], _canvas(), one)):
        assert torch.equal(mine, yours)
    assert seen[0]['encoded'] is one and set(seen[0]) <= {'encoded', 'count', 'capacity', 'text_grid'}
    assert first[3].tolist() == [1, 0]
    # The stroke's own place is held with it, and the next record gives it
    # on the ``stroke`` rows, where the next stroke reads it.
    assert torch.equal(last_stroke(first)[0], first[2][0, 0]) and not bool(last_stroke(first)[1].any())
    assert last_stroke(first).shape == (B, WHERE_WIRES) and bool(last_stroke(first)[0].any())
    after, next_round = handed(where=where_code(registry, here), stroke=last_stroke(first))
    torch.testing.assert_close(after[:, place['stroke']], last_stroke(first).clamp(0, 1))
    assert not bool((after != at_here)[:, :place['stroke'].start].any())
    # On one canvas, at one cursor, only the recorded stroke differs.
    second, unrecorded = (painted(here[:, None], first, encoded) for encoded in (next_round, one))
    assert second[3].tolist() == unrecorded[3].tolist() == [2, 0]
    assert not torch.equal(second[2][0, 1], unrecorded[2][0, 1])


def test_the_record_holds_the_carried_state_on_rows_of_its_own():
    """The place of the last look, the place of the last stroke and the
    look history are rows of the record after the now, detached and in 0
    to 1, and reach all three networks on ``Encoded.proprio``."""
    from Attention import LookHistory
    net = _networks()
    rounds = ComposeRounds.empty(torch.zeros(B, D), 4, MENU)
    place, registry = record_rows(MENU), _places()
    assert place['where'].start == place['now'].stop and place['stroke'].start == place['where'].stop
    assert place['where'].stop - place['where'].start == WHERE_WIRES
    assert place['stroke'].stop - place['stroke'].start == WHERE_WIRES
    assert [place[name] for name in LOOK_ROWS] == [place['stroke'].stop, place['stroke'].stop + 1]
    assert place['motor_fill'] == place[LOOK_ROWS[-1]] + 1
    assert record_width(MENU) == place['motor_fill'] + 1
    where = torch.tensor([[2, 5], [-1, -1]])
    code = where_code(registry, where)
    assert torch.equal(code[0], torch.cat((registry.band(torch.tensor(2)), registry.band(torch.tensor(4)))))
    assert not bool(code[1].any())                      # no place attended reads nothing
    stroke = (2 * torch.rand(B, WHERE_WIRES) - .5).requires_grad_()
    # Three looks of a budget of four: row 0 found one at the first and the last, row 1 at none.
    history = LookHistory(torch.tensor(3), torch.tensor([[1, -1, 0, -1], [-1, -1, -1, -1]]),
                          torch.zeros(B, 4, dtype=torch.long), torch.zeros(B, 4))
    looked = looks(history)
    assert looked.tolist() == [[1., .5], [0., 0.]]
    bare = _record(rounds)
    assert bare.shape == (B, record_width(MENU)) and not bool(bare[:, place['where'].start:].any())
    fill = torch.tensor([[0.], [.25]])
    record = _record(rounds, where=code, stroke=stroke, looked=looked, motor_fill=fill)
    assert torch.equal(record[:, place['motor_fill']], fill[:, 0])
    assert not record.requires_grad and float(record.min()) >= 0 and float(record.max()) <= 1
    assert torch.equal(record[:, :place['where'].start], bare[:, :place['where'].start])
    assert torch.equal(record[:, place['where']], code)
    assert torch.equal(record[:, place['stroke']], stroke.detach().clamp(0, 1))
    assert torch.equal(record[:, [place[name] for name in LOOK_ROWS]], looked)
    # Each network reads the rows through its own projection of the shared encoding.
    state, tree = _state(), _tree()
    rows = seated(record, _silent(net))
    dark = seated(bare, _silent(net))
    assert not torch.equal(net.attention(state.with_proprioception(rows), tree).scores,
                           net.attention(state.with_proprioception(dark), tree).scores)
    encoded = net.shared(state, tree)
    lit, unlit = (encoded._replace(proprio=seats[..., 0]) for seats in (rows, dark))
    assert not torch.equal(net.look.look(lit), net.look.look(unlit))
    assert not torch.equal(_stroke(net, state, lit, _canvas())[0], _stroke(net, state, unlit, _canvas())[0])
    # A record with no room on the seats is refused.
    try:
        seated(torch.zeros(B, SEATS - net.attention.own + 1), _silent(net))
    except ValueError as error:
        assert 'rows for its record' in str(error)
    else:
        raise AssertionError('a record past its seats was seated')


# Each loop sizes Attention's own percepts by a setting of its own.
OWN_PERCEPTS = pytest.mark.parametrize('setting, loop', [
    ('attentionPercepts', SERIAL), ('synchronousAttentionPercepts', {'singlePump': True})], ids=['serial', 'pump'])


@OWN_PERCEPTS
def test_attentions_own_percepts_are_counted_on_the_network_and_not_at_import(monkeypatch, setting, loop):
    """R1: the loop's count of own percepts, set after ``Proprioception``
    was imported sizes the write head, the seats' layout and a round."""
    import Proprioception
    assert not hasattr(Proprioception, 'OWN')
    _settings(monkeypatch, **loop, **{setting: 16})
    default = _networks().attention.own
    _settings(monkeypatch, **loop, **{setting: 8})
    net = _networks()
    own = net.attention.own
    assert own == 8 != default and net.attention.write.out_features == 8
    assert AttentionNetwork(net.shared, net.menu, width=8, own=4).own == 4
    state, tree = _state(), _tree()
    rounds = ComposeRounds.empty(torch.zeros(B, D), 4, MENU)
    assert rounds.seats.shape == (B, SEATS)
    record = _record(rounds)
    first = net.attention(state.with_proprioception(seated(record, rounds.seats[:, SEATS - own:])), tree)
    assert first.percepts.shape == (B, 8)
    seats = seated(record, first.percepts)
    assert seats.shape == (B, SEATS, 2)
    assert torch.equal(seats[:, SEATS - 8:, 0], first.percepts)
    assert torch.equal(seats[:, :record.shape[1], 0], record)
    assert not bool(seats[:, record.shape[1]:SEATS - 8].any())
    # The record has the room the own percepts leave: eight rows more than at sixteen.
    assert seated(torch.zeros(B, SEATS - 8), first.percepts).shape == (B, SEATS, 2)
    second = net.attention(state.with_proprioception(seats), tree)
    assert torch.equal(second.encoded.proprio[:, SEATS - 8:], first.percepts)
    request = net.look.look(second.encoded._replace(proprio=seats[..., 0]))
    grad, = torch.autograd.grad(request.sum(), net.attention.write.weight)
    assert grad.shape[0] == 8 and bool(grad.abs().gt(0).any())


@OWN_PERCEPTS
def test_a_model_built_with_eight_own_percepts_runs_its_rounds_on_them(tmp_path, monkeypatch, setting, loop):
    """R1 in a model: the loop's count of own percepts at 8, set after
    ``Proprioception`` was imported, gives a write head of eight, the last
    eight seats to Attention's percepts, and rounds that read them."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    use_eager_reading(monkeypatch)
    model = _tiny_canonical_model(tmp_path, monkeypatch, batch_size=1, concept_rows=64, dimension=16,
                                  ltm_capacity=32, architecture_overrides={setting: 8, 'sigmaPiPredictors': False, **loop})
    try:
        attention = model.attention_network
        assert attention.own == 8 and attention.write.weight.shape[0] == 8
        with torch.no_grad():
            attention.write.weight.normal_()
        menu = int(model._stm_reducer()._menu_rows.shape[0])
        place = record_rows(menu)
        assert record_width(menu) <= SEATS - 8
        calls, decide = [], attention.decide

        def spied(encoded, *args, **kwargs):
            # Both loops score the round's encoding here; the pump's never
            # goes through ``forward``.
            out = decide(encoded, *args, **kwargs)
            calls.append((encoded.proprio, out))
            return out

        monkeypatch.setattr(attention, 'decide', spied)
        model.understand(model.inputSpace.prepInput(["alpha beta"]))
        assert calls
        written, followed = None, 0
        for found, out in calls:
            assert found.shape[1] == SEATS and out.percepts.shape[1] == 8
            assert out.encoded.proprio.shape[1] == SEATS
            # Between the record and the own percepts the seats are silent.
            assert not bool(found[:, record_width(menu):SEATS - 8].any())
            began = found[:, place['operators']].any(-1)
            if written is not None and bool(began.any()):
                assert torch.equal(found[began][:, SEATS - 8:], written[began])
                followed += int(began.sum())
            written = out.percepts
        assert followed > 0
    finally:
        model.End()


def test_the_three_networks_read_one_encoding_and_look_alone_reads_the_percepts(monkeypatch):
    """R3: ``act`` has no encoder of its own; Attention and ``act`` read
    the fields, the binding seats, proprioception and STM; the percepts'
    rows move ``look`` alone; and a state with more occurrences than the
    encoding seats is refused, not cut short."""
    _settings(monkeypatch, **SERIAL)
    net = _networks()
    assert net.act.fields_width == net.shared.fields_width == net.look.first.in_features
    with torch.no_grad():
        for weight in (net.look.percept_proj.weight, net.act.tail_scale, net.attention.tail_proj.weight,
                       net.look.tail_proj.weight):
            weight.normal_()
    state, tree, canvas = _state(), _tree(), _canvas()
    encoded = net.shared(state, tree)

    def outputs(encoded):
        hidden = net.attention.units(encoded)
        return net.attention.scores(hidden), net.look.look(encoded), _stroke(net, state, encoded, canvas)[0]

    scores, request, stroke = outputs(encoded)
    for part in ('fields', 'tail', 'proprio', 'stm'):
        moved = outputs(encoded._replace(**{part: torch.rand_like(getattr(encoded, part)) + 1.}))
        for before, after in zip((scores, request, stroke), moved):
            assert not torch.equal(before, after), part
    moved = outputs(encoded._replace(percepts=torch.rand_like(encoded.percepts) + 1.))
    assert torch.equal(moved[0], scores) and torch.equal(moved[2], stroke)
    assert not torch.equal(moved[1], request)
    # The percepts have a fixed count of seats, and a state past it is refused.
    seats = net.shared.percept_seats
    assert encoded.percepts.shape == (B, 3 * seats) == (B, net.look.percept_proj.in_features)
    full = state.with_percepts(torch.rand(B, seats))
    assert net.shared(full, tree).percepts.shape == (B, 3 * seats)
    try:
        net.shared(state.with_percepts(torch.rand(B, seats + 1)), tree)
    except ValueError as error:
        assert 'percept_seats' in str(error) and str(seats + 1) in str(error)
    else:
        raise AssertionError('occurrences past the seats were dropped silently')


def _stm_gradients(net):
    """Probe each consumer's gradient to a differentiable tree readout."""
    state, tree = _state(), _tree(2)
    encoded = net.shared(state, tree)
    encoded.stm.requires_grad_()
    losses = dict(attention=net.attention.scores(net.attention.units(encoded)).sum(),
                  look=net.look.look(encoded).sum(),
                  act=sum(part.sum() for part in _stroke(net, state, encoded, _canvas())))
    weight = encoded.stm
    return {name: torch.autograd.grad(loss, weight, retain_graph=True, allow_unused=True)[0] is not None
            for name, loss in losses.items()}


def test_shared_encoding_gradient_controls_which_losses_reach_the_tree_readout(monkeypatch):
    """``architecture.sharedEncodingGradient``: true, Attention's loss,
    ``look``'s and ``act``'s all reach the tree readout; false,
    ``look`` and ``act`` read it detached and Attention's alone does."""
    _settings(monkeypatch, **SERIAL)
    assert _stm_gradients(_networks()) == dict(attention=True, look=True, act=True)
    _settings(monkeypatch, **SERIAL, sharedEncodingGradient=False)
    net = _networks()
    assert _stm_gradients(net) == dict(attention=True, look=False, act=False)
    # Each network's own layers are still moved by its own loss alone.
    state, tree = _state(), _tree(2)
    encoded = net.shared(state, tree)
    request = net.look.look(encoded).sum()
    own = {id(p) for p in net.look.parameters()}
    everything = [p for module in (net.attention, net.look, net.act, net.shared) for p in module.parameters()]
    moved = {id(p) for p, g in zip(everything, torch.autograd.grad(request, everything, allow_unused=True))
             if g is not None}
    assert moved and moved <= own


def test_each_network_steps_its_own_tree_weights(tmp_path, monkeypatch):
    tmp_path.mkdir(parents=True, exist_ok=True)
    model = _tiny_canonical_model(tmp_path, monkeypatch, batch_size=1, concept_rows=64, dimension=16,
                                  ltm_capacity=32, architecture_overrides={'sigmaPiPredictors': False, **SERIAL},
                                  training_overrides={'inverseSigmaPi': False})
    try:
        optimizer = model.getOptimizer()
        groups = model.objective_parameter_groups(optimizer)
        shared = list(model.shared_encoding.parameters())
        assert not shared
        held = {name: {id(p) for p in group} for name, group in groups.items()}
        assert {id(p) for p in model.attention_network.parameters()} <= held['compose_lesson']
        assert {id(p) for p in model.outputSpace.motor_network.parameters()} <= held['output']
        assert {id(p) for p in model.inputSpace.look_network.parameters()} <= held['attention']
        attention, look, act, encoding = (model.attention_network, model.inputSpace.look_network, model.outputSpace.motor_network,
                                          model.shared_encoding)
        assert look.shared_gradient and act.shared_gradient
        with torch.no_grad():
            for weight in (attention.stm_proj.weight, look.stm_proj.weight, act.stm_scale,
                           attention.op_head, look.ask.weight, act.where_scale):
                weight.normal_(std=.02)
            # Keep the request in the responsive range of its sigmoid.
            look.ask_bias.zero_()
            attention.first.bias.fill_(1.)
            look.first.bias.fill_(1.)
        owner, stm = model._concept_owner(), model.conceptualSpace.stm
        with torch.no_grad():
            owner.similarity_codebook.W[:4].normal_()
        look.clear_caches()
        encoding.clear_caches()
        rows = int(owner.nVectors)
        device = attention.stm_proj.weight.device
        state = CognitiveState.from_open(torch.rand(1, rows, 2, device=device),
                                         primed=torch.rand(1, rows, 2, device=device))
        tree = ShortTermMemory(batch=1, capacity=stm.capacity, concept_dim=stm.concept_dim).state
        tree, _ = STMChunks.deposit(tree, torch.randn(1, stm.concept_dim), torch.ones(1, dtype=torch.bool),
                                    order=torch.zeros(1, dtype=torch.long))
        tree = tuple(part.to(device) if torch.is_tensor(part) else part for part in tree)
        for weight, loss_of in (
                (attention.stm_proj.weight, lambda e: attention.scores(attention.units(e)).sum()),
                (look.stm_proj.weight, lambda e: look.look(e).sum()),
                (act.stm_scale, lambda e: act.project_concepts(state, encoded=e)[1].sum())):
            stepping = [inner for inner in optimizer.optimizers
                        if any(p is weight for group in inner.param_groups for p in group['params'])]
            assert len(stepping) == 1
            before = weight.detach().clone()
            optimizer.zero_grad()
            loss_of(encoding(state, tree)).backward()
            assert weight.grad is not None and weight.grad.isfinite().all() and weight.grad.any(), stepping[0].objective_owner
            optimizer.step()
            assert not torch.equal(weight.detach(), before)
    finally:
        model.End()


def test_a_checkpoint_from_before_the_fold_loads_onto_proprioceptions_rows(monkeypatch):
    """The place weights of ``look`` and ``act`` saved as inputs of their
    own become columns of their projections of proprioception's rows; a
    projection saved at 128 seats keeps its record columns and Attention's
    own. The motor network retires incompatible dense projections."""
    from architecture import WHEN_WIRES
    _settings(monkeypatch, **SERIAL)
    net = _networks()
    own, width, place = net.attention.own, net.look.width, record_rows(MENU)
    old_seats = 128
    saved = {'attention_network.proprio_proj.weight': torch.randn(8, old_seats),
             'inputSpace.look_network.proprio_proj.weight': torch.randn(width, old_seats),
             'inputSpace.look_network.state_weight': torch.randn(width, WHERE_WIRES + WHEN_WIRES),
             'outputSpace.motor_network.proprio_proj.weight': torch.randn(width, old_seats),
             'outputSpace.motor_network.stroke_proj.weight': torch.randn(width, WHERE_WIRES),
             'outputSpace.motor_network.first.weight': torch.randn(width, 2 * D + 2)}
    state = {key: value.clone() for key, value in saved.items()}
    retired = adopt_checkpoint(state, MENU, own)
    assert retired == ['inputSpace.look_network.state_weight', 'outputSpace.motor_network.stroke_proj.weight']
    assert not set(retired) & set(state)
    for name in ('attention_network', 'inputSpace.look_network', 'outputSpace.motor_network'):
        new, old = state[name + '.proprio_proj.weight'], saved[name + '.proprio_proj.weight']
        assert new.shape == (old.shape[0], SEATS)
        kept = place['now'].start if name == 'inputSpace.look_network' else place['now'].stop
        assert torch.equal(new[:, :kept], old[:, :kept]) and torch.equal(new[:, SEATS - own:],
                                                                         old[:, old_seats - own:])
    look = state['inputSpace.look_network.proprio_proj.weight']
    torch.testing.assert_close(look[:, place['where']], saved['inputSpace.look_network.state_weight'][:, :WHERE_WIRES])
    # The now was a column of the record already: the two weights on it add.
    torch.testing.assert_close(
        look[:, place['now']], saved['inputSpace.look_network.proprio_proj.weight'][:, place['now']]
        + saved['inputSpace.look_network.state_weight'][:, WHERE_WIRES:])
    torch.testing.assert_close(state['outputSpace.motor_network.proprio_proj.weight'][:, place['stroke']],
                               saved['outputSpace.motor_network.stroke_proj.weight'])
    # Conversion of the old record predates Sigma-Pi. The old trunk
    # has no equivalent memberships, so loading must leave those intact.
    first = net.act.stages[0].pi.raw.detach().clone()
    net.act.adopt_checkpoint(state, 'outputSpace.motor_network.')
    assert not any(key.startswith('outputSpace.motor_network.') for key in state)
    net.look.load_state_dict({key.split('.', 2)[2]: value for key, value in state.items()
                              if key.startswith('inputSpace.look_network.')}, strict=False)
    net.act.load_state_dict({key.split('.', 2)[2]: value for key, value in state.items()
                             if key.startswith('outputSpace.motor_network.')}, strict=False)
    assert torch.equal(net.look.proprio_proj.weight, look) and torch.equal(net.act.stages[0].pi.raw, first)
    # The order-zero Sigma has an input for each seat, after the percepts': one saved with 128 seats
    # keeps the record's inputs, moves Attention's own with the last seats, and a read of a not-value
    # (stored past the inputs' count) moves with its input.
    percepts, grown = 10, SEATS - old_seats
    was, now = percepts + old_seats, percepts + SEATS
    first_own = was - own
    sigma = {'s.candidate_weight': torch.randn(3, was),
             's.table': torch.tensor([[2, percepts + 5, first_own + 1, -1],
                                      [was + 2, was + percepts + 5, was + first_own + 1, was - 1]]),
             's.held': torch.tensor([first_own, -1])}
    kept = {key: value.clone() for key, value in sigma.items()}
    assert adopt_inputs(sigma, 's.', now, own) and not adopt_inputs(sigma, 's.', now, own)
    weight = sigma['s.candidate_weight']
    assert weight.shape == (3, now) and torch.equal(weight[:, :first_own], kept['s.candidate_weight'][:, :first_own])
    assert torch.equal(weight[:, now - own:], kept['s.candidate_weight'][:, first_own:])
    assert not bool(weight[:, first_own:now - own].any())
    assert sigma['s.table'].tolist() == [[2, percepts + 5, first_own + 1 + grown, -1],
                                         [now + 2, now + percepts + 5, now + first_own + 1 + grown, now - 1]]
    assert sigma['s.held'].tolist() == [first_own + grown, -1]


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
    first = net.attention(state.with_proprioception(seated(record, _silent(net))), tree)
    # The round after reads what this one wrote, with its gradient.
    second = net.attention(state.with_proprioception(seated(record, first.percepts)), tree)
    grad, = torch.autograd.grad(second.scores.sum(), write, retain_graph=True)
    assert bool(grad.abs().gt(0).any())
    # With the rows read detached nothing of the next round's scores reaches the head.
    cut = net.attention(state.with_proprioception(seated(record, first.percepts.detach())), tree)
    assert torch.autograd.grad(cut.scores.sum(), write, allow_unused=True, retain_graph=True)[0] is None
    # The round's own look reads them too.
    handed = first.encoded._replace(proprio=seated(record, first.percepts)[..., 0])
    request = net.look.look(handed, torch.ones(B, dtype=torch.bool))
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


def test_a_checkpoint_saved_under_request_read_keys_loads_strictly_onto_look_network(tmp_path, monkeypatch):
    """``look``'s network was saved as ``request_read`` before it was named
    ``LookNetwork``: a checkpoint whose keys carry the old prefix loads
    strictly, every tensor onto ``look_network``, and the loader says so."""
    import Models
    tmp_path.mkdir(parents=True, exist_ok=True)
    use_eager_reading(monkeypatch)
    # The tiny model is built with the loader stubbed, so that it starts fresh.
    load_weights = Models.BaseModel.load_weights
    model = _tiny_canonical_model(tmp_path, monkeypatch, batch_size=1, concept_rows=64, dimension=16,
                                  ltm_capacity=32, architecture_overrides={'sigmaPiPredictors': False},
                                  training_overrides={'inverseSigmaPi': False})
    try:
        reader = model.inputSpace.look_network
        assert isinstance(reader, LookNetwork) and not hasattr(model, 'request_read')
        with torch.no_grad():
            for parameter in reader.parameters():
                parameter.normal_()
        kept = {name: value.detach().clone() for name, value in reader.state_dict().items()}
        assert kept
        checkpoint = tmp_path / 'request_read.ckpt'
        model.save_weights(str(checkpoint))
        saved = torch.load(checkpoint, weights_only=False)
        state = saved['state_dict']
        present = [key for key in state if key.startswith('inputSpace.look_network.')]
        assert {key[len('inputSpace.look_network.'):] for key in present} == set(kept)
        for key in present:
            state['request_read.' + key[len('inputSpace.look_network.'):]] = state.pop(key)
        assert not any(key.startswith('inputSpace.look_network.') for key in state)
        manifest = saved.get(Models.OPTIMIZER_PARAM_NAMES_KEY)
        for leaf in (manifest or {}).get('leaves', ()):
            for group in leaf['param_groups']:
                for entry in group:
                    if entry['name'].startswith('inputSpace.look_network.'):
                        entry['name'] = 'request_read.' + entry['name'][len('inputSpace.look_network.'):]
        torch.save(saved, checkpoint)
        with torch.no_grad():
            for parameter in reader.parameters():
                parameter.zero_()
        messages = []
        monkeypatch.setattr(Models, 'TheMessage', lambda message, *args, **kwargs: messages.append(str(message)))
        assert load_weights(model, str(checkpoint), strict=True, require_match=True)
        assert model.inputSpace.look_network is reader
        for name, value in reader.state_dict().items():
            assert torch.equal(value, kept[name]), name
        assert any(f'Moved {len(present)} checkpoint keys to the spaces that own them' in message
                   for message in messages)
        assert not any(key.startswith('request_read.') for key in model.state_dict())
    finally:
        model.End()


def test_16_a_look_that_lands_on_a_delimiter_returns_its_percepts_and_changes_the_field(monkeypatch):
    """Check 16. In one batch the first look of two rows is placed on the
    delimiter between the words and that of two on a word; both are live
    occurrences of the look. The delimiter's look does what the word's
    does: it takes its unit, returns percepts with activity, leaves them
    and the unit in the sensory buffer the next round reads, and changes
    the field."""
    import Attention
    import Models
    from SentenceAttends import Attends
    from nomination_fixtures import nominated_forms
    from reading_fixtures import push_where_offered
    from taught_cut import install, taught_cut
    from test_mm_xor import _fresh_model
    use_eager_reading(monkeypatch)
    _settings(monkeypatch, **SERIAL)
    model, _, _ = _fresh_model(str(Path(Models.__file__).resolve().parents[1] / 'data/XOR_grammar.xml'))
    try:
        install(model, taught_cut())
        push_where_offered(model, monkeypatch)
        texts = ['hello world', 'hello there', 'loving world', 'loving there']
        wanted = torch.tensor([1, 1, 0, 0])            # the delimiter, the delimiter, a word, a word
        looks, buffers = [], []
        select = Attention.select_occurrence

        def placed(probabilities, *, sample, replay=None):
            if not looks:
                # The first look of the sentence: each row's occurrence is
                # one the look could take of itself.
                assert bool(probabilities.gather(1, wanted[:, None]).gt(0).all())
                replay = wanted
            return select(probabilities, sample=sample, replay=replay)

        read_round, enqueue = Attends._read_round, Attends._enqueue

        def observed_round(self, state, rounds, inputs, *args, **kwargs):
            out = read_round(self, state, rounds, inputs, *args, **kwargs)
            after, (_, _, _, unit, _, percepts, kept, rows, index, _) = out[1], out[2]
            looks.append(dict(delimiters=state.delimiters.clone(), rows=rows.clone(), index=index.clone(),
                              unit=unit.clone(), percepts=percepts.clone(), activity=kept.clone(),
                              before=inputs.current.detach().clone(), after=after.current.detach().clone()))
            return out

        def observed_enqueue(self, state, inputs, buffer, *args, **kwargs):
            buffers.append((len(looks), buffer.unit.clone(), buffer.percepts.clone(), buffer.activity.clone()))
            return enqueue(self, state, inputs, buffer, *args, **kwargs)

        monkeypatch.setattr(Attention, 'select_occurrence', placed)
        monkeypatch.setattr(Attends, '_read_round', observed_round)
        monkeypatch.setattr(Attends, '_enqueue', observed_enqueue)
        nominated_forms(model, texts)
        with torch.no_grad():
            model(model.inputSpace.prepInput(texts))
        first = looks[0]
        assert bool(first['rows'].all()) and first['index'].tolist() == wanted.tolist()
        on_delimiter = first['delimiters'].gather(1, first['index'][:, None])[:, 0]
        assert on_delimiter.tolist() == [True, True, False, False]
        # The look takes the delimiter as it takes a word.
        assert bool(first['unit'].all())
        # It returns percepts: rows of the first Pi, lit.
        assert bool((first['activity'] > 0).any(-1).all())
        assert bool(((first['percepts'] >= 0) & (first['activity'] > 0)).any(-1).all())
        # It changes the field, in every row.
        changed = (first['after'] - first['before']).abs().flatten(1).sum(-1)
        assert bool((changed > 0).all()), changed
        # The sensory buffer the next round's enqueue reads holds the unit
        # and the percepts the look returned.
        held = next(buffer for at, *buffer in buffers if at == 1)
        assert held[0].tolist() == wanted.tolist()
        assert torch.equal(held[1], first['percepts']) and torch.equal(held[2], first['activity'])
    finally:
        model.End()
        model.symbolSpace.soft_reset()
