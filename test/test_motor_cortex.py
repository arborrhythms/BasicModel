"""Tests for live-symbol act(), MotorNetwork, and accumulating MotorCortex."""

from __future__ import annotations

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

from CognitiveState import CognitiveState  # noqa: E402
import Legacy  # noqa: E402
from Legacy import motor_project_concepts, motor_stroke  # noqa: E402
from MotorCortex import MotorNetwork, empty_canvas, paint_canvas  # noqa: E402
from Understanding import MotorCortex  # noqa: E402
from reading_fixtures import use_eager_reading  # noqa: E402
from test_compiled_word_chunk import _tiny_canonical_model  # noqa: E402
from test_item18_expect import lesson  # noqa: E402


def _small_model(tmp_path, monkeypatch, *, architecture=None, rules="look done act store dequeue apply"):
    tmp_path.mkdir(parents=True, exist_ok=True)
    use_eager_reading(monkeypatch)
    model = _tiny_canonical_model(
        tmp_path,
        monkeypatch,
        batch_size=1,
        concept_rows=64,
        dimension=16,
        ltm_capacity=32,
        architecture_overrides=architecture,
        language_overrides={"rulesAvailable": rules},
    )
    monkeypatch.setattr(model.inputSpace.data, 'has_supervised_outputs', False)
    return model


def _known_rows(model):
    owner = model._concept_owner()
    return sorted({
        row
        for cid in owner.interpret.lexical_identities()
        if (row := owner._concept_row_of(cid)) is not None and owner.word_surface_for_row(row)
    })


def test_motor_network_reads_live_symbols_and_credits_the_symbols_and_its_sparse_reader(tmp_path, monkeypatch):
    from BasicPercepts import WHERE_WIRES
    from test_item17_places import nominate

    model = _small_model(tmp_path, monkeypatch)
    try:
        nominate(model, ("alpha", "beta"))
        # The names were read in eval; what follows is what training reaches
        # (a local learner takes its error only in training).
        model.train()
        owner = model._concept_owner()
        mnet = model.outputSpace.motor_network
        assert isinstance(mnet, MotorNetwork)
        V = int(owner.nVectors)
        rows = _known_rows(model)
        assert len(rows) >= 2
        sym_leaf = torch.zeros(1, V, 2, requires_grad=True)
        one_hot = torch.zeros(1, V, 2)
        one_hot[0, rows[0], 0] = 0.8
        opened = sym_leaf + one_hot
        tail = torch.full((1, 4, 2), 0.25, requires_grad=True)
        cog = CognitiveState.from_open(opened, bind_slots=4)
        cog = cog._replace(symbols=torch.cat((opened, tail), dim=1), primed=torch.cat((opened, tail), dim=1))

        count = torch.zeros(1, dtype=torch.long)
        stroke = motor_stroke(
            mnet, owner,
            cog,
            encoded=model.shared_encoding(cog),
            count=count,
            capacity=8,
            acting=torch.tensor([True]),
            text_grid=model.where_registry.band(torch.arange(4, device=model.where_registry.grid.device)),
        )
        percepts, activity, stroke_where = stroke
        assert percepts.shape[:2] == (1, 1)
        assert bool((percepts >= 0).any())
        assert bool((activity > 0).any())

        # Nearby locations can share their rounded BF16 wires. The cortex
        # writes the registry's precise location even under autocast.
        grid = model.where_registry.band(torch.arange(4, device=model.where_registry.grid.device))
        with torch.no_grad(), torch.autocast('cpu', dtype=torch.bfloat16):
            mixed = motor_stroke(mnet, owner, cog, encoded=model.shared_encoding(cog),
                                 count=count, capacity=8, text_grid=grid)
            canvas = empty_canvas(1, 8, percepts.shape[-1], device=grid.device,
                                  dtype=torch.bfloat16)
            painted = paint_canvas(canvas, mixed)
        torch.testing.assert_close(painted[2][0, 0], grid[0], rtol=0, atol=0)

        loss = activity.sum() + stroke_where.sum()
        loss.backward()
        # The query weighs the live symbols, which take its credit.
        assert sym_leaf.grad is not None and bool(sym_leaf.grad.ne(0).any())
        # The sparse reader (products of a field row and a proprioceptive
        # row) emits the query and the displacement. It reads no pooled tail.
        assert tail.grad is None or not bool(tail.grad.any())
        # It learns locally: an accepted stroke's code and place give each
        # of its weights, and the displacement's scale, a proposal.
        from LocalLearning import LocalTrainingStep, stroke_target
        step = LocalTrainingStep(.1)
        with torch.no_grad():
            stroke_target(mnet, model.shared_encoding(cog), torch.rand(1, mnet.query_width),
                          torch.ones(1, WHERE_WIRES + 2), step.answer)
            updates = step.resolve()
        for name in ('pi', 'sigma', 'tonic'):
            weight = getattr(mnet.sparse, name)
            assert not torch.equal(updates[weight], weight), name
        assert not torch.equal(updates[mnet.where_scale], mnet.where_scale)

        # The same nonzero learned displacement scales with the grid.
        with torch.no_grad():
            mnet.where_bias.fill_(1.)
            steps = []
            for spacing in (1., .25):
                sample = grid.new_zeros((2, WHERE_WIRES))
                sample[1, 0] = spacing
                _, place = motor_project_concepts(mnet, cog, encoded=model.shared_encoding(cog),
                                                  count=count, capacity=8, text_grid=sample)
                steps.append(place)
                torch.testing.assert_close(place.norm(dim=-1), place.new_full((1,), spacing))
            torch.testing.assert_close(steps[0], 4 * steps[1], rtol=0, atol=0)
    finally:
        model.End()


def test_motor_network_owned_by_output_and_checkpoint_compatible(tmp_path, monkeypatch):
    import Models

    orig_load = Models.BaseModel.load_weights
    model = lesson(tmp_path, monkeypatch, "look done act")
    try:
        opt = model.getOptimizer()
        opt_ids = {id(p) for pg in opt.param_groups for p in pg["params"]}
        owners = model.objective_parameter_groups(opt)
        output_ids = {id(p) for p in owners["output"]}
        other_ids = {
            id(p)
            for key in ("expectation", "attention", "reconstruction")
            for p in owners[key]
        }
        for p in model.outputSpace.motor_network.parameters():
            if p.requires_grad:
                assert id(p) in opt_ids
                assert id(p) in output_ids
                assert id(p) not in other_ids

        # Restore original load_weights if lesson()'s test fixture stubbed it.
        monkeypatch.setattr(Models.BaseModel, "load_weights", orig_load)
        # Simulate a pre-MotorNetwork checkpoint missing motor_network.* keys.
        ckpt = tmp_path / "legacy.ckpt"
        model.save_weights(str(ckpt))
        payload = torch.load(ckpt, weights_only=False)
        for k in [k for k in list(payload["state_dict"]) if k.startswith("motor_network.")]:
            payload["state_dict"].pop(k)
        torch.save(payload, ckpt)
        assert model.load_weights(str(ckpt), strict=True, require_match=True)
    finally:
        model.End()


def test_act_accumulates_brush_strokes_across_rounds_and_the_output_earns_credit(tmp_path, monkeypatch):
    from AgeChart import Question
    from Assessment import _text_row
    from What import What
    from reading_fixtures import push_action, pushing
    from test_item17_places import nominate

    # The pump commits each stroke through GraphPump.act: the motor reads the
    # tree's opaque points (MotorNetwork.junctions), not live cognition.
    # The scripted sequence requires the serial pump's four rounds per word.
    model = _small_model(tmp_path, monkeypatch, rules="look done store act",
                         architecture={'fourCortices': 'false'})
    try:
        nominate(model, ("alpha", "beta"))
        assert len(_known_rows(model)) >= 2

        chooser = model._stm_reducer()
        orig_choose = chooser.choose_look
        names = model.attention.control.TREE_OPERATORS
        script = ["act", "act"]

        def scripted_choice(key, can_look, **options):
            push = pushing(chooser, options, can_look)
            action = torch.where(push, push_action(chooser, options), torch.where(can_look, 0, 1))
            if not bool(push.any() | can_look.any()) and script:
                op = script.pop(0)
                assert bool(options["tree_open"][:, names.index(op)].all()), op
                action = torch.full_like(action, push_action(chooser, options) + int(bool(chooser._push_menu_column.numel())) + names.index(op))
            options["replay_action"] = action
            return orig_choose(key, can_look, **options)

        monkeypatch.setattr(chooser, "choose_look", scripted_choice)
        # An untrained temporal selection drives neither source and says
        # nothing: state a present drive, so act says the leaf the tree holds.
        with torch.no_grad():
            model.outputSpace.motor_network.temporal_selection[:, 0].fill_(4.)

        assert isinstance(model.outputSpace.motor_network, MotorNetwork)
        reading = model.understand(model.inputSpace.prepInput(["alpha"]))
        assert not script
        assert isinstance(reading.motor_cortex, MotorCortex)
        assert reading.motor_cortex.motor_activity.shape[2] >= 2
        assert bool(reading.motor_cortex.motor_activity[:, 0, 0].any())
        assert bool(reading.motor_cortex.motor_activity[:, 0, 1].any())

        derivation = model._resolve_answer(reading, What.inference(0))
        construction = model.reverseOutput(reading, derivation)
        assert construction.texts[0]

        # Output earns credit independently via _output_target_cost even when STM was cleared.
        script[:] = ["act"]
        model.train()
        reading_train = model.understand(model.inputSpace.prepInput(["alpha"]))
        deriv_train = model._resolve_answer(reading_train, What.inference(0))
        const_train = model.reverseOutput(reading_train, deriv_train)
        cost = model._output_target_cost(const_train, ["alpha beta"])
        assert float(cost[0].detach()) > 0 and cost.requires_grad

        # Assessment also routes through the MotorCortex output cleanly.
        script[:] = ["act"]
        score = _text_row(model, [Question("alpha", "alpha")])
        assert "cases" in score
    finally:
        model.End()


def test_motor_stroke_and_paint_canvas_fullgraph_compile(tmp_path, monkeypatch):
    from SentenceAttends import strongest
    from BasicPercepts import WHERE_WIRES
    from test_item17_places import nominate

    model = _small_model(tmp_path, monkeypatch)
    try:
        nominate(model, ("alpha", "beta"))
        owner = model._concept_owner()
        mnet = model.outputSpace.motor_network
        V = int(owner.nVectors)
        B = 2
        cog = CognitiveState.from_open(torch.rand(B, V, 2), bind_slots=4)
        canvas = empty_canvas(B, 4, 2, WHERE_WIRES, device=cog.symbols.device, dtype=cog.symbols.dtype)
        acting = torch.tensor([True, True])
        text_grid = model.where_registry.band(torch.arange(4, device=model.where_registry.grid.device))

        def step(symbols, percepts, activity, where, count):
            c_state = cog.with_symbols(symbols)
            motor_concepts, stroke_where = motor_project_concepts(
                mnet, c_state, encoded=model.shared_encoding(c_state), count=count, capacity=4, text_grid=text_grid
            )
            # Compile-safe direct canvas update check using project_concepts + paint_canvas.
            rows = torch.arange(len(owner.basic_percepts.index), device=symbols.device)
            p_ids = rows[:2].reshape(1, 1, 2).expand(B, 1, 2)
            p_act = motor_concepts[:, :2, 0].reshape(B, 1, 2)
            p_act = torch.where(acting[:, None, None], p_act, 0.0)
            p_ids = torch.where(acting[:, None, None], p_ids, -1)
            stroke_w = torch.where(acting[:, None, None], stroke_where[:, None, :], 0.0)
            return paint_canvas((percepts, activity, where, count), (p_ids, p_act, stroke_w))

        compiled = torch.compile(step, fullgraph=True, backend="eager")
        eager_out = step(cog.symbols, *canvas)
        comp_out = compiled(cog.symbols, *canvas)
        for e_t, c_t in zip(eager_out, comp_out):
            torch.testing.assert_close(e_t, c_t)
        assert int(comp_out[3][0]) == 1 and int(comp_out[3][1]) == 1
        assert strongest(range(2), torch.ones(2, 1))[0].numel() > 0
    finally:
        model.End()


def test_the_sparse_motor_reader_is_read_once_for_each_projection(tmp_path, monkeypatch):
    use_eager_reading(monkeypatch)
    model = _tiny_canonical_model(tmp_path, monkeypatch)
    try:
        motor = model.outputSpace.motor_network
        # An empty concept bank has no rows for the query to score.
        from test_item17_places import nominate
        monkeypatch.setattr(model.inputSpace.data, 'has_supervised_outputs', False)
        nominate(model, ("alpha", "beta"))
        model.train()  # what training reaches: a local learner takes its error only in training
        known = _known_rows(model)
        assert len(known) >= 2
        state = CognitiveState.from_open(torch.rand(2, motor.rows, 2, requires_grad=True))
        encoded = model.shared_encoding(state)
        calls = []
        hook = motor.sparse.register_forward_hook(lambda module, args, out: calls.append(module))
        try:
            values, where = motor_project_concepts(motor, state, encoded=encoded)
        finally:
            hook.remove()
        assert calls == [motor.sparse]
        assert values.shape == state.symbols.shape
        assert where.shape[0] == len(state.symbols)
        # The one reader learns locally from an accepted stroke: each of
        # its weights takes a proposal.
        from LocalLearning import LocalTrainingStep, stroke_target
        from MotorCortex import WHERE_WIRES
        step = LocalTrainingStep(.1)
        with torch.no_grad():
            stroke_target(motor, encoded, torch.rand(2, motor.query_width),
                          torch.ones(2, WHERE_WIRES + 2), step.answer)
            updates = step.resolve()
        for name in ('pi', 'sigma', 'tonic'):
            weight = getattr(motor.sparse, name)
            assert not torch.equal(updates[weight], weight), name

        def project(symbols):
            live = state.with_symbols(symbols)
            return motor_project_concepts(motor, live, encoded=model.shared_encoding(live))

        compiled = torch.compile(project, backend="eager", fullgraph=True)
        torch.testing.assert_close(compiled(state.symbols), (values, where))
    finally:
        model.End()


@pytest.mark.parametrize("depth", [0, 3, 1.5, True])
def test_invalid_motor_depth_is_rejected(depth):
    with pytest.raises(ValueError, match='motorLayers'):
        Legacy.motor_layers(depth)


def test_an_untaught_drive_starts_with_variance_above_indifference(tmp_path, monkeypatch):
    """Alec (2026-12-22): a drive of exactly zero paints nothing, so there
    is no stroke to teach from. Each direct drive of a new motor network
    has its own draw above zero and within ``Articulation.DRIVE_START``;
    what a symbol does to its peers starts at nothing."""
    from Articulation import DRIVE_START, SELECTION_SCALE

    model = _small_model(tmp_path, monkeypatch)
    try:
        motor = model.outputSpace.motor_network
        direct, peers = motor.selection.detach().unbind(-1)
        for drive in (direct, motor.temporal_selection.detach()):
            assert bool((drive >= 0).all()) and bool((drive <= DRIVE_START).all())
            assert bool((drive > 0).any()) and float(drive.var()) > 0
            # The stroke's power is ``tanh(score).relu()``: there is one.
            assert bool(((drive / SELECTION_SCALE).tanh().relu() > 0).any())
        now, prior = motor.temporal_selection.detach().unbind(1)
        assert (now > prior).all()
        assert not bool(peers.any())
    finally:
        model.End()
        model.symbolSpace.soft_reset()


def _spoken(tmp_path, monkeypatch, *, declined, act, architecture=None):
    """Read ``alpha`` where silence is wanted and return what was said, what
    it costs against silence and what it costs against ``beta``. ``declined``:
    the motor has learned not to say the word. ``act``: one ``act`` is made
    once the word is read."""
    import SentencePath
    from What import What, WhatAnswer
    from reading_fixtures import SourceOrder, push_action, pushing
    from test_item17_places import nominate
    model = _small_model(tmp_path, monkeypatch, rules="look done act", architecture=architecture)
    try:
        nominate(model, ("alpha", "beta"))
        motor = model.outputSpace.motor_network
        with torch.no_grad():
            motor.emit_bias.zero_()
            if declined:
                motor.temporal_selection.fill_(-1e-2)
                motor.selection[:, 0].fill_(-1e-2)
        monkeypatch.setattr(model.inputSpace.data, 'has_supervised_outputs', True)
        monkeypatch.setattr(model.inputSpace.data, 'what', lambda question: WhatAnswer(question, ""))
        monkeypatch.setattr(model, '_attention_supplied_reading', SourceOrder(), raising=False)
        chooser = model._stm_reducer()
        choose = chooser.choose_look
        speak = model.attention.control.TREE_OPERATORS.index('act')
        made = []

        def read_then_speak(key, can_look, **options):
            push = pushing(chooser, options, can_look)
            action = torch.where(push, push_action(chooser, options), torch.where(can_look, 0, 1))
            if act and not made and not bool((can_look | push).any()):
                action = torch.full_like(action, push_action(chooser, options) + int(bool(chooser._push_menu_column.numel())) + speak)
                made.append(True)
            options['replay_action'] = action
            return choose(key, can_look, **options)
        monkeypatch.setattr(chooser, 'choose_look', read_then_speak)
        output = SentencePath.output
        heard = []

        def capture(*args, **kwargs):
            result = output(*args, **kwargs)
            construction = result[1]
            heard.append((construction.texts[0],
                          float(model._output_target_cost(construction, [''])),
                          float(model._output_target_cost(construction, ['beta']))))
            return result
        monkeypatch.setattr(SentencePath, 'output', capture)
        with torch.no_grad():
            model.runBatch(train=False, optimizer=model.getOptimizer(lr=.003), batchSize=1,
                           questions=(What.supervised(0),),
                           batch_override=(model.inputSpace.prepInput(['alpha']), torch.empty(1, 0)))
        assert made == [True] * act and len(heard) == 1
        return heard[0]
    finally:
        model.End()
        model.symbolSpace.soft_reset()


@pytest.mark.usefixtures('taught_models')
@pytest.mark.parametrize('architecture', [{'fourCortices': 'false'}, {'fourCortices': 'true'}])
def test_silence_is_an_act_that_puts_out_zeros(tmp_path, monkeypatch, architecture):
    """Alec, 2026-12-22: "Silence should be produced by outputting zeros, not
    by a global power parameter", and where silence is wanted "we should not
    rely on the non-emission of action". A motor that has learned not to say
    a word and acts says nothing, and that is the silence wanted. The same
    motor not acting has put out nothing at all, which costs the charge of an
    unpainted answer, and a motor that says the word is wrong."""
    from util import TheXMLConfig
    large = float(TheXMLConfig.training('unpaintedCharge')) / 2
    text, silent, unsaid = _spoken(tmp_path / 'a', monkeypatch, architecture=architecture, declined=True, act=True)
    assert text.strip('\x00') == ''
    assert silent < 1.
    _, untouched, _ = _spoken(tmp_path / 'b', monkeypatch, architecture=architecture, declined=True, act=False)
    assert untouched > large
    said, loud, wrong = _spoken(tmp_path / 'c', monkeypatch, architecture=architecture, declined=False, act=True)
    # Said whole or letter by letter, as the untaught reading falls.
    assert 'alpha' in said.replace('\x00', '')
    assert silent < loud
    # Where a word is wanted, saying nothing still costs more than a wrong word.
    assert unsaid > wrong
