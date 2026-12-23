"""Opt-in Summit and private syntax snapshots."""
from types import SimpleNamespace

import torch


def test_publication_without_syntax_archive():
    from WffCompiler import start, evaluate, Request
    from WffRound import snapshot
    from Memory import STMChunks as C
    from test_parallel_wff import addr
    tree = C.empty(1, 3, 3, nodes=8, percepts=1, order_caps=(4, 4))
    yes = torch.tensor([True])
    zero = torch.zeros(1, dtype=torch.long)
    tree, _ = C.deposit(tree, torch.rand(1, 3), yes, row=zero, truth=torch.rand(1, 2))
    command = Request(snapshot(tree, None, zero, True, {}), addr(-1), yes, zero-1)
    codes = torch.rand(8, 3)
    old = evaluate(command, start(tree, 2), codes, 8)
    new = evaluate(command, start(tree, 2, pin_tree=False), codes, 8)
    assert old.publish.all() and old.state.pinned and not new.state.pinned
    torch.testing.assert_close(old._replace(state=old.state._replace(pinned=())), new, atol=0, rtol=0)


def test_graph_only_cortex_and_silent_drive():
    from AttentionRF import Cortex, SummitMotor
    from LookNetwork import Encoded
    rows = 4096
    ac = Cortex(SimpleNamespace(rows=rows, order_caps=(rows-64, 64)))
    mc = SummitMotor(ac.width, 8)
    z = torch.zeros(2, rows, 2)
    x = z.clone()
    x[:, -1, 0] = 1
    x[:, 157] = 1
    e = Encoded(torch.rand(2, 16), torch.rand(2, 8), torch.rand(2, 256), torch.rand(2, 8), torch.rand(2, 64))
    h = ac(x, z, e)
    altered = e._replace(fields=e.fields + 1, proprio=e.proprio + 1, percepts=e.percepts + 1)
    assert torch.equal(h, ac(x, z, altered))
    assert h.shape == (2, 200) and ac.read.rf_indices.shape == (32, 8)
    assert h[:, :64].view(2, 16, 4)[:, -1, 0].eq(1).all()
    assert h[:, 64:128].view(2, 16, 4)[:, 0, :2].eq(1).all()
    assert not mc(h).any()
    pending = SimpleNamespace(state=h, active=torch.ones(2, dtype=torch.bool), terminal=lambda a: a)
    mc.teach(pending, torch.ones(2), lambda p, d: p.add_(d))
    assert (mc(h) > 0).all()
    run = torch.compile(ac, backend='aot_eager', fullgraph=True)
    torch.testing.assert_close(run(x, z, e), h, atol=0, rtol=0)


def test_four_cortex_live_round(tmp_path, monkeypatch):
    from Assessment import begin_echo_lesson
    from test_item18_expect import lesson
    from test_item17_places import nominate
    import Proprioception
    model = lesson(tmp_path, monkeypatch, 'look enqueue act done',
                   architecture_overrides={'fourCortices': 'true'})
    def forbidden(*args, **kw):
        raise AssertionError('unexpected direct control input')
    try:
        begin_echo_lesson(model, include_act=True)
        model.eval()
        nominate(model, ('alpha',))
        net = model.attention_network
        assert model.two_way_pump and net.width == net.cortex.width
        assert net.critic.inputs == net.width + net.field_width
        monkeypatch.setattr(Proprioception, 'control_phase', forbidden)
        monkeypatch.setattr(net, 'units', forbidden)
        outputs = []
        net.motor.register_forward_hook(lambda m, a, y: outputs.append(y))
        model.understand(model.inputSpace.prepInput(['alpha']))
        assert outputs and not torch.stack(outputs).any()
    finally:
        model.End()


def test_summit_pressure_is_independent_of_grammar():
    from Attention import stage_choices
    scores = torch.tensor([[0., 0., 2., 4., 128.], [0., 0., 2., 4., -128.]])
    live = torch.ones(2, dtype=torch.bool)
    pressure = torch.tensor([0., .5])
    choice = stage_choices(scores, torch.ones_like(scores, dtype=torch.bool),
                           torch.zeros(2, 3), live, live, live,
                           2, 3, 4, 5, 4, 0., parallel=True, summit_drive=pressure)
    assert choice['push'].all() and choice['rule'].eq(0).all()
    assert torch.equal(choice['motor_gain'], pressure)
    assert choice['stages'].actions[:, 2].eq(scores.size(1)).all()


def test_sensory_encounter_does_not_rewrite_opening_inverse():
    from SensoryCortex import ReconstructionCortex, conjunction
    from SensoryField import combine_top_down, world_weight
    observed = torch.rand(3, 16, 2)
    imagined = torch.rand_like(observed)
    saved = imagined.clone()
    rc = ReconstructionCortex(imagined)
    for request in (imagined, 1 - imagined):
        ps = conjunction(observed, request, .1)
        assert torch.equal(ps, combine_top_down(observed, request, world_weight(.1)))
        assert torch.equal(rc.prediction, saved)
