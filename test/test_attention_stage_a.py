"""Stage A of Attention on Cognitive State: the one top-down blend, the
budgeted focus idea, and proprioception's own rows carrying a verb's state
past the one-step delay (doc/plans/2026-12-20-attention-on-cognitive-state.md)."""
import sys
from pathlib import Path

import pytest
import torch

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / 'bin'), str(Path(__file__).resolve().parent)]

from SensoryField import combine_top_down, encounter  # noqa: E402


def test_the_blend_passes_silence_selection_negation_and_dispute_as_the_table_gives_them():
    alpha = .75
    evidence = torch.tensor([.8, .6])
    table = {(0., 0.): (alpha, alpha), (1., 0.): (1., 0.), (0., 1.): (0., 1.), (1., 1.): (1., 1.)}
    for attention, gates in table.items():
        met = combine_top_down(evidence, torch.tensor(attention), alpha)
        torch.testing.assert_close(met, evidence * torch.tensor(gates))


def test_the_blend_lights_nothing_the_evidence_did_not_bring():
    attention = torch.rand(64, 2)
    for alpha in (.1, .5, 1.):
        assert not combine_top_down(torch.zeros(64, 2), attention, alpha).any()
        absent_for = torch.stack((torch.zeros(64), torch.rand(64)), -1)
        assert not combine_top_down(absent_for, attention, alpha)[:, 0].any()


def test_the_blend_is_the_sensory_encounter_where_nothing_stands_against():
    observed, expected, beta = torch.rand(32, 2), torch.rand(32), .3
    attention = torch.stack((expected, torch.zeros_like(expected)), -1)
    met = combine_top_down(observed, attention, 1 - beta)
    torch.testing.assert_close(met[:, 0], observed[:, 0] * ((1 - beta) + beta * expected))
    # One expectation for an occurrence, nothing against: the same mix.
    single = encounter(observed[:, 0], expected, beta)
    torch.testing.assert_close(single.experience, observed[:, 0] * ((1 - beta) + beta * expected))
    assert torch.equal(single.surprise, observed[:, 0] - expected)


def test_with_everything_passing_only_a_negation_takes_a_presented_lane_away():
    presence = torch.rand(32, 1)
    wanted, denied = torch.rand(32), torch.rand(32)
    met = combine_top_down(presence, torch.stack((wanted, denied), -1), 1.)
    torch.testing.assert_close(met[:, 0], presence[:, 0] * (1. - denied * (1. - wanted)))
    torch.testing.assert_close(met[:, 1], presence[:, 0] * (1. - wanted * (1. - denied)))
    assert torch.equal(combine_top_down(presence, torch.zeros(32, 2), 1.), presence.expand(32, 2))


def test_the_two_lanes_are_treated_alike_and_an_unknown_mode_is_refused():
    evidence, attention = torch.rand(16, 2), torch.rand(16, 2)
    met = combine_top_down(evidence, attention, .6)
    torch.testing.assert_close(combine_top_down(evidence.flip(-1), attention.flip(-1), .6), met.flip(-1))
    with pytest.raises(ValueError, match='additive'):
        combine_top_down(evidence, attention, .6, mode='additive')


def _geometry(rows, widths):
    from ConceptGeometry import Geometry
    return Geometry(torch.arange(rows), torch.ones(rows, dtype=torch.bool), None, widths)


def test_the_focus_idea_names_a_budget_of_rows_above_order_zero():
    from GraphPump import FOCUS_BUDGET, focus_idea
    rows, low = 3 * FOCUS_BUDGET, FOCUS_BUDGET
    emphasis = torch.rand(2, rows, 2) + .01
    focus = focus_idea(emphasis, _geometry(rows, (low, rows - low)))
    named = (focus > 0).any(-1)
    assert named.sum(1).tolist() == [FOCUS_BUDGET, FOCUS_BUDGET]
    assert not named[:, :low].any()
    assert focus.amax((1, 2)).tolist() == [1., 1.]
    # The rows named are the strongest asked, in the proportions asked.
    score = emphasis[:, low:].sum(-1)
    floor = score.topk(FOCUS_BUDGET, 1).values[:, -1:]
    assert torch.equal(named[:, low:], score >= floor)
    torch.testing.assert_close(focus, torch.where(named[..., None], emphasis, 0.) / emphasis[named].reshape(2, -1).amax(1)[:, None, None])
    # With no higher order every admitted row may be named; silence names none.
    flat = focus_idea(emphasis, _geometry(rows, (rows,)))
    assert (flat > 0).any(-1).sum(1).tolist() == [FOCUS_BUDGET, FOCUS_BUDGET]
    assert not focus_idea(torch.zeros(2, rows, 2), _geometry(rows, (low, rows - low))).any()


def test_a_focus_gates_the_field_and_cannot_light_an_absent_concept():
    from GraphPump import attend, focus_field
    rows = 6
    field = torch.zeros(rows, 2, 2)
    field[0, :, 0], field[1, :, 0], field[2, :, 1] = .8, .5, .4
    focus = torch.zeros(2, rows, 2)
    focus[:, 0, 0] = 1.          # select a present concept
    focus[:, 3, 0] = 1.          # and name one the field does not hold
    focus[:, 2, 0] = 1.          # for, of a concept present only against
    issuing = torch.tensor([True, False])
    source, changed = focus_field(field, focus, _geometry(rows, (rows,)), issuing, .75)
    source = source.squeeze(2)
    assert changed.tolist() == [True, False]
    assert torch.equal(source[:, 1], field[:, 1])
    assert source[0, 0, 0] == field[0, 0, 0]                    # the selected row whole
    torch.testing.assert_close(source[1, 0, 0], field[1, 0, 0] * .75)   # an unmentioned one at alpha
    assert not source[3, 0].any()                              # nothing lit that was absent
    assert source[2, 0, 0] == 0 and source[2, 0, 1] == 0       # selected for: the against lane is taken away
    # A stream whose focus names nothing keeps its field.
    current = field.unsqueeze(2)
    assert torch.equal(attend(current, torch.zeros_like(current), torch.ones(2, dtype=torch.bool), .75), current)


def test_the_idea_is_one_bounded_vector_and_silent_where_nothing_is_named():
    from GraphPump import idea_code
    basis = (torch.nn.functional.normalize(torch.randn(5, 3), dim=1),
             torch.nn.functional.normalize(torch.randn(4, 3), dim=1))
    focus = torch.zeros(2, 9, 2)
    focus[0, 6, 0], focus[0, 7, 1] = 1., .5
    code = idea_code(focus, basis)
    assert code.shape == (2, 2 * 3 * 2)
    assert not code[1].any()
    assert (code[0] >= 0).all() and (code[0] <= 1).all()
    expected = .5 + .5 * torch.cat((torch.zeros(6), basis[1][1], .5 * basis[1][2])) / 2
    torch.testing.assert_close(code[0], expected)
    moved = focus.clone()
    moved[0, 6, 0], moved[0, 8, 0] = 0., 1.
    assert not torch.equal(idea_code(moved, basis)[0], code[0])


def test_proprioception_keeps_seats_for_the_idea_and_its_own_rows():
    from Proprioception import FOCUS_SEATS, LATCH_ROWS, SEATS, focus_seats, latch_seats
    assert latch_seats() == slice(SEATS - 2 * LATCH_ROWS, SEATS)
    assert focus_seats().stop == latch_seats().start
    assert focus_seats().stop - focus_seats().start == FOCUS_SEATS
    # Attention's idea has at most 32 directions on two lanes.
    assert FOCUS_SEATS >= 64 and LATCH_ROWS >= 16


def test_a_row_is_set_holds_while_lit_fades_alone_and_is_cleared_against():
    from Proprioception import LATCH_ROWS, carried
    decay = .9
    kept = torch.zeros(1, 2 * LATCH_ROWS)
    def asked(row, lanes):
        ask = torch.zeros(1, LATCH_ROWS, 2)
        ask[0, row] = torch.tensor(lanes)
        return ask
    kept = carried(kept, asked(3, (1., 0.)), decay)
    assert kept[0, 3] == pytest.approx(decay) and kept.count_nonzero() == 1
    for _ in range(20):                                       # lit at every pump: it stands
        kept = carried(kept, asked(3, (1., 0.)), decay)
    assert kept[0, 3] == pytest.approx(decay)
    for pumps in range(1, 6):                                 # left alone: it fades by the decay
        kept = carried(kept, None, decay)
        assert kept[0, 3] == pytest.approx(decay ** (pumps + 1))
    kept = carried(kept, asked(3, (0., 1.)), decay)           # lit against: what it held for is gone
    assert kept[0, 3] == 0 and kept[0, LATCH_ROWS + 3] == pytest.approx(decay)
    kept = carried(kept, asked(3, (1., 1.)), decay)           # a dispute keeps both lanes
    assert kept[0, 3] == pytest.approx(decay) and kept[0, LATCH_ROWS + 3] == pytest.approx(decay)
    assert carried(kept, asked(3, (7., -2.)), decay).amax() <= decay


def test_a_verb_carries_its_state_through_many_pumps_past_the_unit_delay():
    """A verb's concept of order zero holds one of proprioception's own rows
    as its row and reads a cue and a pending mark beside it. At each pump
    the way up reads the row as the last descent left it, and the one way
    down writes what the verb asks of it. The cue is seen once. Many pumps
    later the verb still answers to it; while the mark stands the state
    does not fade; a negation clears it."""
    import Salience
    from Layers import SelectedSigma
    from Proprioception import LATCH_ROWS, carried
    from symbol_fixtures import write_place
    cue, pending, own = 0, 1, 2
    sigma = SelectedSigma(3, 1, 3)
    sigma.select([0], torch.tensor([[own, cue, pending]]))
    for row in (own, cue, pending):
        write_place(sigma, 0, row, 1.)
    decay = .9

    def pump(kept, *, seen=0., marked=0., negated=False):
        inputs = torch.stack((torch.tensor(seen), torch.tensor(marked), kept[0, 0])).reshape(3, 1, 1, 1)
        verb = sigma(inputs, [cue, pending, own], [0], paired=True, presence=True)
        request = verb.flip(-1) if negated else verb
        down = Salience.rows_asked_lanes(sigma, [own], request, charted=True).squeeze(2)
        asked = torch.zeros(1, LATCH_ROWS, 2)
        asked[:, 0] = down.detach().transpose(0, 1)[:, 0]
        return carried(kept, asked, decay), float(verb.detach()[0, 0, 0, 0])

    kept, _ = pump(torch.zeros(1, 2 * LATCH_ROWS), seen=1.)
    assert kept[0, 0] == pytest.approx(decay)
    answers = []
    for _ in range(6):                                        # the cue is gone
        kept, verb = pump(kept)
        answers.append(verb)
    # One step back alone would be silent from the second pump on.
    assert all(a > .4 for a in answers) and answers == sorted(answers, reverse=True)
    assert kept[0, 0] == pytest.approx(decay ** 7, rel=1e-4)
    for _ in range(24):                                       # the verb is kept lit: no fading
        kept, verb = pump(kept, marked=1.)
    assert kept[0, 0] == pytest.approx(decay) and verb > .9
    kept, _ = pump(kept, negated=True)
    assert kept[0, 0] < .1 and kept[0, LATCH_ROWS] > .5
    kept, verb = pump(kept)
    assert verb < .1


def test_the_round_writes_the_idea_and_its_own_rows_beside_the_record():
    """register() seats the record, the focus idea and the rows the descent
    wrote; a stream that sits the pump out keeps its own rows, and a new
    sentence starts with none."""
    from types import SimpleNamespace as NS
    import GraphPump
    from Proprioception import LATCH_ROWS, SEATS, focus_seats, latch_seats
    streams = 3
    seats = torch.zeros(streams, SEATS)
    seats[:, latch_seats().start + 1] = .5
    rounds = NS(seats=seats, turn=torch.tensor(1))
    rounds._replace = lambda **kw: NS(**{**vars(rounds), **kw})
    active = torch.tensor([True, False, True])
    step = torch.tensor([2, 2, 0])
    reader = NS(model=None, _blink_column=None, _walk_state=NS(owner=NS(_priming_decay=.9), attention_network=NS()))
    state = NS(chooser=NS(use_proprioception=True), accepted=torch.zeros(streams, 1, dtype=torch.bool))
    record = torch.full((streams, 40), .25)
    asked = torch.zeros(streams, LATCH_ROWS, 2)
    asked[:, 0, 0] = 1.
    idea = torch.full((streams, 8), .75)
    original = (GraphPump.pump_time, sys.modules['Proprioception'].last_round)
    GraphPump.pump_time = lambda model, step: torch.zeros(4)
    sys.modules['Proprioception'].last_round = lambda *a, **k: record
    try:
        buffer = NS(painted=None, unit=torch.full((streams,), -1))
        outgoing = NS(feedback=torch.zeros(streams, 26))
        out = GraphPump.register(reader, rounds, state, None, buffer, outgoing, active,
                                 torch.ones(streams, 1, dtype=torch.bool), step, idea=idea, latch=asked).seats
    finally:
        GraphPump.pump_time, sys.modules['Proprioception'].last_round = original
    at, own = focus_seats(), latch_seats()
    assert (out[0, :40] == .25).all() and not out[0, 42:at.start].any()
    assert (out[0, at.start:at.start + 8] == .75).all() and not out[0, at.start + 8:at.stop].any()
    assert out[0, own.start] == pytest.approx(.9) and out[0, own.start + 1] == pytest.approx(.45)
    # Idle: only its own rows, as they were. A new sentence: nothing.
    assert not out[1, :own.start].any() and out[1, own.start + 1] == .5 and out[1, own.start] == 0
    assert not out[2].any()


def test_reading_in_order_is_asked_from_the_age_of_five():
    from Assessment import SERIAL_READING_AGE, serial_reading
    assert SERIAL_READING_AGE == 5.0
    young, old = serial_reading(torch.tensor(4.99)), serial_reading(torch.tensor(5.0))
    assert young['status'] == 'not qualified at that age' and young['required'] == 5.0
    assert old['status'] == 'qualified'
