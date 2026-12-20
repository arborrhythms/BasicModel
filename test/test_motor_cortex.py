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
from MotorCortex import MotorNetwork, empty_canvas, paint_canvas  # noqa: E402
from Understanding import MotorCortex  # noqa: E402
from reading_fixtures import use_eager_reading  # noqa: E402
from test_compiled_word_chunk import _tiny_canonical_model  # noqa: E402
from test_item18_expect import lesson  # noqa: E402


def _small_model(tmp_path, monkeypatch, *, architecture=None, rules="look done enqueue act remember dequeue apply"):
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


def _stage_learns(credit, name, stage):
    """A motor stage's credit: the gradient on its ``pi.raw`` (an
    optimizer's parameter) or, once ``getOptimizer`` has started the
    inverse session (``nominate`` reads through one), the output error its
    inverse receipt takes, which the session's commit applies."""
    if hasattr(stage, '_inverse_receipt'):
        return credit[name + '._inverse_receipt'] > 0
    grad = stage.pi.raw.grad
    return grad is not None and bool(grad.isfinite().all()) and bool(grad.ne(0).any())


def _known_rows(model):
    owner = model._concept_owner()
    return sorted({
        row
        for cid in owner.interpret.lexical_identities()
        if (row := owner._concept_row_of(cid)) is not None and owner.word_surface_for_row(row)
    })


@pytest.mark.parametrize('cut', (True, False), ids=('cut', 'uncut'))
def test_motor_network_reads_live_symbols_and_backprops_to_symbols_tail_and_weights(tmp_path, monkeypatch, cut):
    from BasicPercepts import WHERE_WIRES
    from test_item17_places import nominate

    # This test exercises the dense motor stages, not SparseMotor.
    model = _small_model(tmp_path, monkeypatch, architecture={'singlePump': False, 'synchronousRounds': False, 'sparseGraph': False})
    # training.localBoundaryCut, read when nominate's getOptimizer starts
    # the inverse session: with the cut, a stack's local learner keeps the
    # error and nothing reaches what enters only through the stack's input.
    model.local_boundary_cut = cut
    try:
        nominate(model, ("alpha", "beta"))
        # The names were read in eval; what follows is what training reaches
        # (a local learner takes its error only in training).
        model.train()
        owner = model._concept_owner()
        mnet = model.outputSpace.motor_network
        assert isinstance(mnet, MotorNetwork)
        # Non-zero tail scale so tail gradients flow cleanly into pool_tail.
        with torch.no_grad():
            mnet.tail_scale.fill_(0.05)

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
        stroke = mnet.stroke(
            owner,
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
            mixed = mnet.stroke(owner, cog, encoded=model.shared_encoding(cog),
                                count=count, capacity=8, text_grid=grid)
            canvas = empty_canvas(1, 8, percepts.shape[-1], device=grid.device,
                                  dtype=torch.bfloat16)
            painted = paint_canvas(canvas, mixed)
        torch.testing.assert_close(painted[2][0, 0], grid[0], rtol=0, atol=0)

        loss = activity.sum() + stroke_where.sum()
        from chooser_fixtures import learned_credit
        credit = learned_credit(mnet, loss)
        loss.backward()
        # The symbols are read beside the stack too; the tail only through it.
        assert sym_leaf.grad is not None and bool(sym_leaf.grad.ne(0).any())
        # tail_scale weighs the tail on its way into the stack.
        if cut:
            assert tail.grad is None or not bool(tail.grad.any())
            assert mnet.tail_scale.grad is None or not bool(mnet.tail_scale.grad.any())
        else:
            assert tail.grad is not None and bool(tail.grad.ne(0).any())
            assert mnet.tail_scale.grad is not None and bool(mnet.tail_scale.grad.ne(0).any())
        assert _stage_learns(credit, 'stages.0', mnet.stages[0])
        last = len(mnet.stages) - 1
        if hasattr(mnet.stages[-1], '_inverse_receipt'):
            assert _stage_learns(credit, f'stages.{last}', mnet.stages[-1])
        else:
            assert any(p.grad is not None and bool(p.grad.ne(0).any()) for p in mnet.stages[-1].sigma.parameters())
        assert mnet.where_scale.grad is not None and bool(mnet.where_scale.grad.ne(0).any())

        # The same nonzero learned displacement scales with the grid.
        with torch.no_grad():
            mnet.where_bias.fill_(1.)
            steps = []
            for spacing in (1., .25):
                sample = grid.new_zeros((2, WHERE_WIRES))
                sample[1, 0] = spacing
                _, place = mnet.project_concepts(cog, encoded=model.shared_encoding(cog),
                                                  count=count, capacity=8, text_grid=sample)
                steps.append(place)
                torch.testing.assert_close(place.norm(dim=-1), place.new_full((1,), spacing))
            torch.testing.assert_close(steps[0], 4 * steps[1], rtol=0, atol=0)
    finally:
        model.End()


def test_motor_network_owned_by_output_and_checkpoint_compatible(tmp_path, monkeypatch):
    import Models

    orig_load = Models.BaseModel.load_weights
    model = lesson(tmp_path, monkeypatch, "look done enqueue act")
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


def test_act_accumulates_brush_strokes_and_expresses_live_detail_omitted_from_stm(tmp_path, monkeypatch):
    from AgeChart import Question
    from Assessment import _text_row
    from SentenceAttends import Attends
    from What import What
    from reading_fixtures import push_action, pushing
    from test_item17_places import nominate

    # act strokes through Attends._act on the dense motor stages; singlePump
    # commits strokes directly.
    model = _small_model(tmp_path, monkeypatch, rules="look done enqueue remember act",
                         architecture={'singlePump': False, 'synchronousRounds': False, 'sparseGraph': False})
    try:
        nominate(model, ("alpha", "beta"))
        rows = _known_rows(model)
        assert len(rows) >= 2
        row_a, row_b = rows[0], rows[1]

        chooser = model._stm_reducer()
        orig_choose = chooser.choose_look
        names = model.languageSpace.TREE_OPERATORS
        script = ["remember", "act", "act"]

        def scripted_choice(key, can_look, **options):
            push = pushing(chooser, options, can_look)
            action = torch.where(push, push_action(chooser, options), torch.where(can_look, 0, 1))
            if not bool(push.any() | can_look.any()) and script:
                op = script.pop(0)
                assert bool(options["tree_open"][:, names.index(op)].all()), op
                action = torch.full_like(action, push_action(chooser, options) + 1 + names.index(op))
            options["replay_action"] = action
            return orig_choose(key, can_look, **options)

        # Inject a live-cognition symbol (row_b) omitted from STM/WFF right after remember() clears STM.
        orig_act = Attends._act
        injected = []

        def act_with_omitted_detail(self, inputs, acting, painted, *, pool_tail=None, encoded=None, **kwargs):
            boost = torch.zeros_like(inputs.current)
            boost[0, row_b, 0] = 1.0
            boosted = inputs.with_cognitive(inputs.cognitive_state().with_symbols(inputs.current + boost))
            injected.append(float(boosted.current[0, row_b, 0].detach()))
            return orig_act(self, boosted, acting, painted, pool_tail=pool_tail, encoded=encoded, **kwargs)

        monkeypatch.setattr(chooser, "choose_look", scripted_choice)
        monkeypatch.setattr(Attends, "_act", act_with_omitted_detail)

        assert isinstance(model.outputSpace.motor_network, MotorNetwork)
        reading = model.understand(model.inputSpace.prepInput(["alpha"]))
        assert len(injected) == 2
        assert isinstance(reading.motor_cortex, MotorCortex)
        assert reading.motor_cortex.motor_activity.shape[2] >= 2
        assert bool(reading.motor_cortex.motor_activity[:, 0, 0].any())
        assert bool(reading.motor_cortex.motor_activity[:, 0, 1].any())

        derivation = model._resolve_answer(reading, What.inference(0))
        construction = model.reverseOutput(reading, derivation)
        assert construction.texts[0]

        # Output earns credit independently via _output_target_cost even when STM was cleared.
        script[:] = ["remember", "act"]
        model.train()
        reading_train = model.understand(model.inputSpace.prepInput(["alpha"]))
        deriv_train = model._resolve_answer(reading_train, What.inference(0))
        const_train = model.reverseOutput(reading_train, deriv_train)
        cost = model._output_target_cost(const_train, ["alpha beta"])
        assert float(cost[0].detach()) > 0 and cost.requires_grad

        # Assessment also routes through the MotorCortex output cleanly.
        script[:] = ["remember", "act"]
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
            motor_concepts, stroke_where = mnet.project_concepts(
                c_state, encoded=model.shared_encoding(c_state), count=count, capacity=4, text_grid=text_grid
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


@pytest.mark.parametrize("depth", [1, 2])
def test_motor_layers_read_cognition_once_per_stage(tmp_path, monkeypatch, depth):
    from SigmaPi4 import SigmaPi4Layer
    from util import TheXMLConfig

    use_eager_reading(monkeypatch)
    model = _tiny_canonical_model(tmp_path, monkeypatch, architecture_overrides={
        "motorLayers": depth, "ramsifiedOrders": depth == 1, "singlePump": False, "synchronousRounds": False, "sparseGraph": False})
    try:
        motor = model.outputSpace.motor_network
        assert TheXMLConfig.get("architecture.ramsifiedOrders") is (depth == 1)
        assert len(motor.stages) == depth
        assert all(isinstance(stage, SigmaPi4Layer) for stage in motor.stages)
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
        hooks = [layer.register_forward_hook(lambda module, args, out: calls.append(module))
                 for layer in motor.stages]
        try:
            values, where = motor(state, encoded=encoded)
        finally:
            for hook in hooks:
                hook.remove()
        assert calls == list(motor.stages)
        assert values.shape == state.symbols.shape
        assert where.shape[0] == len(state.symbols)
        cost = values[:, known[0], 0].sum()
        from chooser_fixtures import learned_credit
        credit = learned_credit(motor, cost)
        cost.backward()
        for i, layer in enumerate(motor.stages):
            assert _stage_learns(credit, f'stages.{i}', layer)

        def project(symbols):
            live = state.with_symbols(symbols)
            return motor(live, encoded=model.shared_encoding(live))

        compiled = torch.compile(project, backend="eager", fullgraph=True)
        torch.testing.assert_close(compiled(state.symbols), (values, where))
    finally:
        model.End()


@pytest.mark.parametrize("depth", [0, 3, 1.5, True])
def test_invalid_motor_depth_is_rejected(monkeypatch, depth):
    from util import TheXMLConfig
    get = TheXMLConfig.get
    monkeypatch.setattr(TheXMLConfig, 'get', lambda key, *a, **kw:
                        depth if key == 'architecture.motorLayers' else get(key, *a, **kw))
    with pytest.raises(ValueError, match='motorLayers'):
        MotorNetwork(2, 4, encoding=SimpleNamespace())
