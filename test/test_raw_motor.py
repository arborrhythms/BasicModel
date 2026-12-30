"""Raw output synapses, before any lexical concepts and after composition."""
from pathlib import Path
from types import SimpleNamespace

import torch

import MotorCortex
import MotorDescent
from Memory import ParseFrontier as C
from Output import single_output
from RawMotor import WORD, unpack, intensity_canvas
from test_motor_descent import clause, drive


def atomic(clause, index=0):
    model, rows, words, state, tree, _ = clause
    yes = torch.ones(1, dtype=torch.bool)
    code = words[index:index+1]
    tree, node = C.deposit(tree, code, yes, row=rows[index:index+1])
    state = state.advance(state.symbols, state.point(code, ~yes)[:, None], yes, syntax=node)
    return state, tree


def forbid(*args, **kwargs):
    raise AssertionError('motor execution used a percept decoder')


def initialized(clause, monkeypatch):
    import FieldReverse
    model = clause[0]
    owner = model._concept_owner()
    reverse = owner.order_zero.raw_motor
    reverse.initialize(owner, MotorCortex.vocabulary(owner, clause[2]))
    for namespace, name in ((MotorDescent, 'route'), (MotorDescent, 'basis'),
                            (MotorCortex, 'match_points'), (MotorCortex, 'decode'),
                            (FieldReverse, '_spelling_inventory'), (owner.basic_percepts, 'felt'),
                            (model.perceptualSpace.percept_store, 'decode_activity')):
        monkeypatch.setattr(namespace, name, forbid, raising=False)
    return model, reverse


@torch.no_grad()
def test_raw_text_from_order_zero(clause, monkeypatch):
    model, reverse = initialized(clause, monkeypatch)
    buffer, _, _ = drive(model, *atomic(clause))
    field = MotorCortex.motor_field(model, buffer.painted)
    action = unpack(field.motor_values)
    assert action.text_raw.shape[-1] == WORD
    assert model.where_registry.decode(action.text_where[:, 0]).tolist() == [0]
    assert single_output(model, SimpleNamespace(grammar_trace=()), field).texts == ('Felix',)
    reverse.calibration.zero_()
    blank, feedback, _ = drive(model, *atomic(clause))
    assert not feedback.any() and not blank.painted[3].any()


@torch.no_grad()
def test_scalar_action_independent_of_canvas(clause, monkeypatch):
    model, reverse = initialized(clause, monkeypatch)
    reverse.calibration.zero_()
    unpack(reverse.bias).intensity_raw.fill_(.75)
    buffer, feedback, _ = drive(model, *atomic(clause))
    field = MotorCortex.motor_field(model, buffer.painted)
    action = unpack(field.motor_values)
    assert action.intensity_raw.shape[-1] == 1
    assert action.intensity_where.size(-1) == action.text_where.size(-1)
    assert feedback[0, -1] > 0
    torch.testing.assert_close(intensity_canvas(model.where_registry, field, (1, 1)),
                               torch.full((1, 1, 1), .75))


@torch.no_grad()
def test_ordered_raw_actions_accumulate_on_both_canvases(clause, monkeypatch):
    from WhereRegistry import WhereRegistry
    from Proprioception import last_stroke
    model, reverse = initialized(clause, monkeypatch)
    registry = WhereRegistry([('text', 16, (1, 0, 0)), ('scene', (4, 4), (1, 1, 1))])
    monkeypatch.setattr(model, 'where_registry', registry)
    canvas = None
    for i, offset in enumerate((0, 5)):
        channels = unpack(reverse.bias)
        channels.intensity_raw.fill_((i+1)*.25)
        channels.intensity_where.copy_(registry.band(torch.tensor([16+i]))[0]
                                       - registry.band(torch.tensor([offset]))[0])
        buffer, _, _ = drive(model, *atomic(clause, i), canvas)
        canvas = buffer.painted
    field = MotorCortex.motor_field(model, canvas)
    action = unpack(field.motor_values)
    assert registry.decode(action.text_where[:, :2]).tolist() == [[0, 5]]
    assert registry.decode(action.intensity_where[:, :2]).tolist() == [[16, 17]]
    assert torch.equal(last_stroke(canvas), action.text_where[:, 1])
    assert single_output(model, SimpleNamespace(grammar_trace=()), field).texts == ('FelixAster',)
    pixels = intensity_canvas(registry, field, (4, 4))
    torch.testing.assert_close(pixels[0, 0], torch.tensor([.25, .5, 0., 0.]))


@torch.no_grad()
def test_young_student_without_brought_concepts(monkeypatch):
    from Models import BaseModel
    from data import Data
    monkeypatch.setenv('MODEL_COMPILE', 'none')
    config = Path(__file__).resolve().parents[1]/'data/MM_early.xml'
    model, _ = BaseModel.from_config(str(config), data=Data())
    try:
        model.eval()
        # Open the normally silent pressure port, leaving acquisition,
        # temporal arbitration, descent and rendering in the live pump.
        model.attention.network.motor.drive.candidate_weight.fill_(1.)
        assert not model._concept_owner()._concept_allocator.brought
        result, = model.conversation([{'text': 'Felix'}])
        assert not model._concept_owner()._concept_allocator.brought
        assert result.strip()
    finally:
        model.End()


@torch.no_grad()
def test_local_credit_updates_only_issued_actions(clause, monkeypatch):
    from LocalLearning import LocalTrainingStep
    model, reverse = initialized(clause, monkeypatch)
    buffer, _, _ = drive(model, *atomic(clause))
    session = LocalTrainingStep(.001)
    yes = torch.ones(1, dtype=torch.bool)
    reverse.teach(session, buffer.painted, ['Aster'], ~yes, model.where_registry)
    assert not session.changes[reverse.calibration]['A'].any()
    reverse.teach(session, buffer.painted, ['Aster'], yes, model.where_registry)
    assert session.changes[reverse.calibration]['A'].any()
    assert not torch.equal(session.resolve()[reverse.calibration], reverse.calibration)
    session.clear()
    reverse.teach(session, buffer.painted, [.75], yes, model.where_registry)
    assert unpack(session.changes[reverse.bias]['A']).intensity_raw.item() > 0


@torch.no_grad()
def test_raw_motor_learns_desired_output_for_untranscribed_focus():
    from LocalLearning import LocalTrainingStep
    from RawMotor import Reverse, WIDTH
    from WhereRegistry import WhereRegistry

    dim = 16
    reverse = Reverse(dim)
    registry = WhereRegistry([('text', 16, (1, 0, 0)), ('scene', (4, 4), (1, 1, 1))])
    codes = torch.rand(1, dim) + 0.1
    evidence = torch.tensor([[0.8, 0.2]])
    bottom = evidence[None, :, None, :].expand(4, 1, 1, 2)
    before = unpack(reverse(codes[:, None], bottom)).text_raw[0, 0]

    # Silent canvas (power == 0) with zero initial transcription buffer.
    canvas = (torch.zeros(1, 2, WIDTH), torch.zeros(1, 2, 1),
              torch.zeros(1, 2, 24), torch.zeros(1, dtype=torch.long))
    yes = torch.ones(1, dtype=torch.bool)
    session = LocalTrainingStep(0.05)
    reverse.teach(session, canvas, ['Felix'], yes, registry, codes=codes, evidence=evidence)
    resolved = session.resolve()
    assert reverse.projection in resolved and reverse.context in resolved
    assert not torch.equal(resolved[reverse.projection], reverse.projection)
    assert not torch.equal(resolved[reverse.context], reverse.context)

    reverse.projection.copy_(resolved[reverse.projection])
    reverse.context.copy_(resolved[reverse.context])
    reverse.bias.copy_(resolved[reverse.bias])
    after = unpack(reverse(codes[:, None], bottom)).text_raw[0, 0]
    assert (after[:5] > before[:5]).all()


@torch.no_grad()
def test_motor_state_persists_in_proprioception_until_canvas_reset():
    from Proprioception import MOTOR_STATE_ROWS, last_motor_state, motor_state_seats
    from RawMotor import BYTE_SCALE, WIDTH, WORD, unpack

    like = torch.zeros(2, 256)
    canvas = MotorCortex.open_canvas(2, 3, WIDTH, like)
    assert motor_state_seats().stop - motor_state_seats().start == MOTOR_STATE_ROWS
    assert not last_motor_state(canvas, like=like).any()

    action = unpack(canvas[0])
    word = torch.tensor(list(b'Felix'), dtype=like.dtype) / BYTE_SCALE
    action.text_raw[0, 0, :5] = word
    action.intensity_raw[0, 0, 0] = 0.75
    canvas[3][0] = 1

    persisted = last_motor_state(canvas, like=like)
    torch.testing.assert_close(persisted[0, :5], word)
    assert not persisted[0, 5:WORD].any()
    assert persisted[0, WORD].item() == 0.75
    assert not persisted[1].any()

    # Resetting the canvas clears the persisted motor state completely.
    reset_canvas = MotorCortex.open_canvas(2, 3, WIDTH, like)
    assert not last_motor_state(reset_canvas, like=like).any()
