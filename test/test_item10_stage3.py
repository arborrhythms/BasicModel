"""Synchronous refill, issue tags, independent stage reads and sentence credit."""
import io
from itertools import permutations
from types import SimpleNamespace

import pytest
import torch

from Attention import RegisteredRound, stage_choices
from SensoryField import Surface, SensoryField
from SentenceAttends import Attends


def test_credit_starts_at_the_physical_lane_boundary():
    stub = SimpleNamespace(
        _compose_rounds=SimpleNamespace(stages=True),
        _walk_state=SimpleNamespace(live=torch.ones(2, 1, dtype=torch.bool)),
        _stream_seg_hist=torch.tensor([[0, 0], [0, 0], [1, 0], [1, 1]]),
        decision_column=lambda name: torch.tensor([[True, False, True], [False, True, False]]))
    assert Attends._unread_text(stub, torch.empty(2, 4)).tolist() == [
        [True, False, True, False], [True, True, False, True]]


def test_look_imagine_and_stroke_share_the_old_address():
    scores = torch.tensor([[4., -1., -1., -1., 2., 3.], [4., 8., -1., -1., 2., 3.]])
    live = torch.ones(2, dtype=torch.bool)
    result = stage_choices(scores, torch.ones_like(scores, dtype=torch.bool), torch.zeros(2, 3),
                           ~live, live, live, ~live, 2, 3, 4, 6, 4, 0., 1)
    assert result['stages'].actions.tolist() == [[0, 5, 4], [6, 6, 1]]
    prior = Surface(SensoryField.empty((2, 3, 1)), torch.tensor([[1, 2], [1, 2]]), live.long())
    projection = prior.imagine(torch.ones(1, 2, 2), result['tree'] == 1)
    looked = prior.observe(torch.tensor([0]), torch.ones(1, 2, 2, 2),
                           torch.tensor([[False, True], [False, False]]), live.long())
    merged = looked.commit_image(projection)
    assert merged.focus.tolist() == [2, 1]
    assert merged.field.img_count[:, :, 0].tolist() == [[0, 1, 0], [0, 0, 0]]
    assert merged.field.obs_count[:, :, 0].tolist() == [[0, 0, 1], [0, 0, 0]]
    assert not prior.field.obs_count.any()


def test_register_checkpoint_stale_lane_and_issue_tick():
    lanes = torch.arange(4)
    tag = RegisteredRound(lanes, lanes, lanes * 0 + 2, lanes == 0, lanes == 1, lanes == 2)
    file = io.BytesIO()
    torch.save(tuple(tag), file)
    file.seek(0)
    restored = RegisteredRound(*torch.load(file, weights_only=True))
    assert restored.current(lanes + (lanes == 2), 3).tolist() == [True, True, False, True]
    assert not restored.current(lanes, 4).any()


@pytest.mark.parametrize('sigma_pi', (False, True), ids=('linear', 'sigma_pi'))
@pytest.mark.parametrize('lagged,sync', [(False, False), (True, False), (False, True)])
@pytest.mark.usefixtures('serial_loop')
def test_registered_network_read_orders(monkeypatch, tmp_path, lagged, sync, sigma_pi):
    """Run all orders on identical snapshots with the normal grammar, look and motor."""
    import Attention
    from Assessment import begin_echo_lesson
    from test_item18_expect import lesson
    from test_item17_places import nominate
    from torch.utils._pytree import tree_flatten

    model = lesson(tmp_path, monkeypatch, 'look enqueue imagine blink act done',
                   dict(sensoryField=True, pipelinedRounds=True, laggedRounds=lagged, synchronousRounds=sync,
                        singlePump=False, sparseGraph=False, sigmaPiPredictors=sigma_pi))
    try:
        begin_echo_lesson(model, include_act=True)
        model.eval()
        nominate(model, ('alpha',))
        net = model.attention_network
        assert net.lagged_rounds == lagged
        names = model.languageSpace.TREE_OPERATORS
        original = Attention.stage_choices
        step = [0]
        tested = []

        def force(scores, legal, idle, pending, available, opened, push_open,
                  looks, pushes, trees, reverses, act, temperature, *options, **named):
            force_scores = torch.full_like(scores, -4.)
            t = step[0]
            if t in (0, 2):
                force_scores[:, 0] = 4.
                force_scores[:, act] = 4.
                force_scores[:, trees + names.index('imagine') if t == 0 else pushes] = 4.
            if t == 4:
                force_scores[:, trees + names.index('blink')] = 4.
            if t >= 5:
                force_scores[:, 1] = 4.
            return original(force_scores + scores - scores.detach(), legal, idle - idle.detach(), pending, available, opened, push_open,
                            looks, pushes, trees, reverses, act, 0., *options, **named)

        def compare(*reads):
            step[0] += 1
            expected = None
            rng = torch.get_rng_state()
            # Three-way Attention has already selected this tick's commands.
            for order in permutations(range(4) if lagged or sync else range(1, 4)):
                torch.set_rng_state(rng)
                results = [None] * 4
                for i in order:
                    results[i] = reads[i]()
                flat = [x for x in tree_flatten(results)[0] if torch.is_tensor(x)]
                loss = sum(torch.nan_to_num(x.float(), neginf=0.).sum() for x in flat if x.requires_grad)
                look = model.inputSpace.look_network
                if net.use_sigma_pi:
                    # The Sigma/Pi stacks learn locally, not by autograd:
                    # the networks' other parameters are probed.
                    parameters = ((*[p for p in net.parameters() if p.requires_grad],) if lagged else
                                  (*[p for p in look.parameters() if p.requires_grad],
                                   model.outputSpace.motor_network.selection))
                else:
                    parameters = ((net.first.weight, net.idle_bias) if lagged else
                                  (look.ask.weight, model.outputSpace.motor_network.selection))
                grads = torch.autograd.grad(loss, parameters, retain_graph=True, allow_unused=not lagged)
                actual = [x.detach() for x in flat] + [g for g in grads if g is not None]
                if expected is None:
                    expected = actual
                else:
                    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
            tested.append(tuple(x is not None for x in (*results[2], results[1], results[3])))
            return results

        monkeypatch.setattr(Attention, 'stage_choices', force)
        monkeypatch.setattr(Attends, '_stage_reads', staticmethod(compare))
        model.understand(model.inputSpace.prepInput(['alpha']))
        assert net.synchronous_rounds == sync
        assert len(tested) == 5
        assert tested[0] == (False, True, True, True)
        assert tested[2] == (True, False, True, True)
    finally:
        model.End()


@pytest.mark.usefixtures('serial_loop')
def test_committed_schedule_gradients_and_registered_restart(monkeypatch):
    from Assessment import begin_echo_lesson
    from Attention import ComposeRounds
    from SentenceAttends import RoundCheckpoint
    from test_item11_joint_candidates import student

    choose = ComposeRounds.choose
    rng = torch.get_rng_state()

    def schedule(self, chooser, scores, left, **kw):
        forced = scores.new_full(scores.shape, -32.)
        if 'pipeline' in kw:
            idle, *rest = kw['pipeline']
            kw['pipeline'] = (torch.zeros_like(idle), *rest)
        turn = int(self.turn)
        columns = (chooser._look_menu_columns[0], chooser._push_menu_column[0],
                   chooser._tree_menu_columns[0], chooser._look_menu_columns[1])
        forced[:, columns[min(turn, 3)]] = 32.
        return choose(self, chooser, forced, left, **kw)

    monkeypatch.setattr(ComposeRounds, 'choose', schedule)
    original = Attends.end
    committed = []

    def finish(reader):
        result = original(reader)
        committed.append((reader.decision_column('pushed').clone(), reader._painted,
                          reader._look_inputs.previous, reader._compose_rounds.history.action,
                          reader._failed_ops))
        if reader.model.attention_network.lagged_rounds:
            committed[-1] += (reader._compose_rounds.stages, reader.clause_credit(1.))
        return result

    monkeypatch.setattr(Attends, 'end', finish)

    def build(mode):
        torch.set_rng_state(rng)
        model = student()
        model.eval()
        begin_echo_lesson(model)
        net = model.attention_network
        if mode:
            net.idle_head = torch.nn.Parameter(torch.zeros(3, net.width))
            net.idle_bias = torch.nn.Parameter(torch.zeros(3))
            net.progress_idle = torch.nn.Parameter(torch.zeros(4, 3))
        if mode == 4:
            net.lagged_rounds = True
        return model

    def evaluate(model, mode, saved=None):
        from torch.utils._pytree import tree_map_only
        if mode == 4:
            model.round_checkpoint = RoundCheckpoint(1, saved)
        output = model.understand(model.inputSpace.prepInput(['ab']))
        loss = output.input_reconstruction.sentence_costs
        loss.sum().backward()
        grads = {k: v.grad.detach().clone() for k, v in model.named_parameters() if v.grad is not None}
        assert grads and committed[-1][0].any()
        payload = model.round_checkpoint.state_dict() if mode == 4 else None
        record = tree_map_only(torch.Tensor, torch.Tensor.detach, committed.pop())
        return (record, loss.detach(), grads), payload

    def run(mode):
        model = build(mode)
        try:
            return evaluate(model, mode)
        finally:
            model.End()

    serial, _ = run(0)
    staged, _ = run(3)
    torch.testing.assert_close(serial, staged, rtol=0, atol=0)
    lagged, state = run(4)
    data = io.BytesIO()
    torch.save(state, data)
    data.seek(0)
    saved = torch.load(data, weights_only=True)

    def permuted(*reads):
        results = [None] * 4
        for i in order:
            results[i] = reads[i]()
        return results

    monkeypatch.setattr(Attends, '_stage_reads', staticmethod(permuted))
    # Restore one fresh reader to its pre-sentence state for each order.
    from Assessment import preserved
    model = build(4)
    try:
        for order in permutations(range(4)):
            with preserved(model), torch.enable_grad():
                model.zero_grad(set_to_none=True)
                resumed, _ = evaluate(model, 4, saved)
                torch.testing.assert_close(lagged, resumed, rtol=0, atol=0)
    finally:
        model.End()


def test_registered_empty_look_and_rollover_retire_once_fullgraph():
    from Attention import ComposeRounds

    def tick(keys, unit, episode):
        initial = ComposeRounds.empty(keys, 4, 6, pipeline=True)
        live = ~initial.closed
        none = torch.full_like(unit, -1)
        push = live
        rounds = initial._replace(turn=initial.turn + 1)
        cmd = (rounds, live, none, live, none, push, none, unit * 0, none, keys, live)
        due = RegisteredRound.issue(cmd, torch.zeros_like(unit))
        resolved = due.retire(cmd, episode, unit)
        return resolved[0].stages.failed, resolved[3], resolved[5], resolved[7], resolved[9]

    args = (torch.randn(4, 8), torch.tensor([-1, 1, 2, -1]), torch.tensor([0, 0, 1, 1]))
    eager = tick(*args)
    failed, look, pushed, penalty, stroke = eager
    assert failed.sum() == 1 and failed[0, 0, 1]
    assert penalty.tolist() == [1, 0, 0, 0]
    assert look.tolist() == stroke.tolist() == [True, True, False, False]
    assert pushed.tolist() == [False, True, False, False]
    compiled = torch.compile(tick, backend='aot_eager', fullgraph=True)
    torch.testing.assert_close(compiled(*args), eager, rtol=0, atol=0)


def test_synchronous_modal_encounters():
    from SensoryField import encounter
    noise = torch.rand(128, 2) * .5 + .5
    expected = torch.eye(2).repeat(64, 1)
    awake = encounter(noise, expected, 0.)
    dream = encounter(noise, expected, 1.)
    assert torch.equal(awake.experience, noise)
    assert torch.equal(dream.experience, noise * expected)
    assert torch.equal(dream.experience > 0, expected.bool())
    assert torch.equal(dream.surprise, awake.surprise)
    assert torch.equal(awake.imagined, expected)
    contrary = encounter(torch.tensor([0., 1.]), torch.tensor([1., 0.]), .5)
    assert torch.equal(contrary.experience, torch.tensor([0., .5]))
    assert torch.equal(contrary.surprise, torch.tensor([-1., 1.]))


def test_synchronous_sum_silent_gate_and_position():
    from MotorCortex import empty_canvas, sum_stroke
    canvas = empty_canvas(1, 2, 2, 1, device='cpu', dtype=torch.float32)
    m = torch.zeros(1, requires_grad=True)
    weights = torch.tensor([[[.25, .125]]], requires_grad=True)
    stroke = (torch.tensor([[[1, 2]]]), weights, torch.ones(1, 1, 1))
    silent = sum_stroke(canvas, stroke, m)
    for before, after in zip(canvas, silent):
        assert torch.equal(before, after)
    loss = (silent[1] - 1).square().sum()
    dm, dw = torch.autograd.grad(loss, (m, weights))
    assert dm.item() < 0 and not dw.any()
    once = sum_stroke(canvas, stroke, torch.ones_like(m))
    twice = sum_stroke(once, stroke, torch.ones_like(m))
    assert twice[3].item() == 1
    assert torch.equal(twice[1][:, :1], 2 * weights)


def test_telescope_ordered_attachments_preserve_one_opening():
    """Given the two readings, measure might/must without a new witness."""
    from SyntheticMath import clause_examples
    from SensoryField import encounter
    scene = 'I saw the man with the telescope'
    cases = [c for c in clause_examples('test') if c.text == scene and c.context]
    assert {c.answer for c in cases} == {'I', 'the man'}
    # The two addresses denote the shared seeing and using the instrument.
    source = torch.tensor([[1., 0.], [1., 1.]])
    witness = encounter(source, torch.ones_like(source), .1)
    original = witness.imagined.clone()
    for readings in (cases, cases[::-1]):
        focus = torch.tensor([[[1., 0.], [float(c.answer == 'I'), float(c.answer != 'I')]]
                              for c in readings])
        views = encounter(witness.observed, focus, 1.)
        seeing, using = views.experience[..., 0].bool().unbind(1)
        assert seeing.all() and using.any() and not using.all()
        premise = torch.tensor([c.answer == 'I' for c in readings])
        assert using[premise].all() and not using.all()
        assert torch.equal(witness.imagined, original)
        assert torch.equal(witness.observed, source)


def test_bea_focus_preserves_roles_and_source_stamp():
    """Bea stayed late to help me. Distinguish attention from role reversal."""
    from SensoryField import encounter
    words = 'Bea stayed late to help me'.split()
    roles = (words.index('Bea'), words.index('me'))
    raw = torch.ones(len(words), 2)
    opening = encounter(raw, torch.ones_like(raw), 0.)
    focus = torch.zeros_like(raw)
    focus[roles[1], 0] = 1
    first = encounter(opening.observed, focus.clone(), 1.)
    focus[words.index('late'), 0] = 1
    second = encounter(opening.observed, focus, 1.)
    assert second.experience[2, 0] > first.experience[2, 0]
    assert torch.equal(second.experience[list(roles)], first.experience[list(roles)])
    assert not torch.equal(second.experience[list(roles)], second.experience[list(reversed(roles))])
    assert opening.imagined.eq(1).all()
