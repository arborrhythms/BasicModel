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
    from AttentionRF import Cortex, SummitHeads
    from LookNetwork import Encoded
    rows = 4096
    ac = Cortex(SimpleNamespace(rows=rows, order_caps=(rows-64, 64)))
    mc = SummitHeads(ac.width, 8, 1, 1)
    z = torch.zeros(2, rows, 2)
    x = z.clone()
    x[:, -1, 0] = 1
    x[:, 157] = 1
    e = Encoded(torch.rand(2, 16), torch.rand(2, 8), torch.rand(2, 256), torch.rand(2, 8), torch.rand(2, 64))
    h = ac(x, z, e)
    altered = e._replace(fields=e.fields + 1, proprio=e.proprio + 1, percepts=e.percepts + 1)
    assert torch.equal(h, ac(x, z, altered))
    assert h.shape == (2, 200) and ac.read.rf_indices.shape == (32, 8)
    torch.testing.assert_close(h[:, :64].view(2, 16, 4)[:, -1, 0], torch.full((2,), 0.9), atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(h[:, 64:128].view(2, 16, 4)[:, 0, :2], torch.full((2, 2), 0.9), atol=1e-6, rtol=1e-6)
    assert not mc(h).any()
    mc.teach_points(h, torch.ones(2, 9), torch.ones(2, dtype=torch.bool),
                    lambda p, d: p.add_(.001 * d), .001)
    assert mc(h).any()
    run = torch.compile(ac, backend='aot_eager', fullgraph=True)
    torch.testing.assert_close(run(x, z, e), h, atol=0, rtol=0)


def test_four_cortex_live_round(tmp_path, monkeypatch):
    from Assessment import begin_echo_lesson
    from test_item18_expect import lesson
    from test_item17_places import nominate
    import Proprioception
    model = lesson(tmp_path, monkeypatch, 'look act done',
                   architecture_overrides={'fourCortices': 'true', 'attentionHeads': '2'})
    def forbidden(*args, **kw):
        raise AssertionError('unexpected direct control input')
    try:
        begin_echo_lesson(model, include_act=True)
        model.eval()
        nominate(model, ('alpha',))
        net = model.attention.network
        assert model.two_way_pump and net.width == net.cortex.width
        assert net.critic.inputs == net.width + net.field_width
        monkeypatch.setattr(Proprioception, 'control_phase', forbidden)
        monkeypatch.setattr(net, 'units', forbidden)
        import GraphPump
        events, outputs = [], []
        up, down, rollover = GraphPump.cognize, GraphPump.imagine, GraphPump.register

        def ascent(model, tick):
            events.append(('A', tick.proprio))
            return up(model, tick)

        def summit(cognitive):
            events.append(('S', cognitive))
            return coactivate(cognitive)

        coactivate = model.mtm.summit_coactivate
        if net.cortex.mtm_tree:
            from MTMSuperposition import MTMTree
            attached = MTMTree.ascend
            def lateral(tree, cognitive):
                events.append(('S', cognitive))
                return attached(tree, cognitive)
            monkeypatch.setattr(MTMTree, 'ascend', lateral)
        else:
            monkeypatch.setattr(model.mtm, 'summit_coactivate', summit)

        def descent(model, tick):
            events.append(('B', tick.idea))
            return down(model, tick)

        def publish(*args, **kwargs):
            result = rollover(*args, **kwargs)
            events.append(('C', (result.seats, args[3].state.points_at())))
            return result

        monkeypatch.setattr(GraphPump, 'cognize', ascent)
        monkeypatch.setattr(GraphPump, 'imagine', descent)
        monkeypatch.setattr(GraphPump, 'register', publish)
        net.downward.register_forward_hook(lambda m, a, y: outputs.append(y))
        model.understand(model.inputSpace.prepInput(['alpha']))
        assert outputs and not torch.stack(outputs).any()
        assert net.downward.heads == 2 and not hasattr(net, "motor")
        assert ''.join(k for k, _ in events) == 'ASBC' * len(outputs)
        assert len(outputs) > 1
        for i in range(3, len(events)-1, 4):
            seats, points = events[i][1]
            core = Proprioception.SEATS
            expected = Proprioception.summit_record(seats[:, :core], points, seats[:, core:])
            assert torch.equal(expected, events[i+1][1])
            assert seats[:, :core].any()
        assert not events[3][1][0][:, -2:].any()
    finally:
        model.End()


def test_summit_pressure_is_independent_of_grammar():
    from Attention import stage_choices
    scores = torch.tensor([[0., 0., 2., 4., 128.], [0., 0., 2., 4., -128.]])
    live = torch.ones(2, dtype=torch.bool)
    pressure = torch.tensor([0., .5])
    choice = stage_choices(scores, torch.ones_like(scores, dtype=torch.bool),
                           torch.zeros(2, 3), live, live, live,
                           2, 3, 4, 5, 4, 0., parallel=True, head_pressure=pressure)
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


def test_spatial_saccade_without_object_and_order_interpolation():
    from AttentionRF import SummitHeads
    from ConceptGeometry import Geometry
    from GraphPump import summon
    from Salience import event_band_asked
    from BasicPercepts import WHERE_WIRES, WHEN_WIRES
    dim = 1 + WHERE_WIRES + WHEN_WIRES
    bank = SummitHeads(8, dim, 2, 1)
    # The first coordinate is .what. Only the first .where wire is lit.
    codes = torch.eye(dim)[1:2].repeat(2, 1)
    basis = tuple(codes.split(1))
    idea = codes[:1].expand(4, -1)[:, None]
    order = torch.tensor([[0.], [.25], [1.], [0.]], requires_grad=True)
    idea = idea.clone()
    idea[-1].neg_()
    focus = bank.project(idea, order, basis)
    assert torch.equal(focus[:, :, 0], torch.tensor([[1., 0.], [.75, .25], [0., 1.], [0., 0.]]))
    assert focus[-1, 0, 1] == 1
    assert torch.autograd.grad(focus[1, 1, 0], order)[0][1] == 1
    geo = Geometry(torch.arange(2), torch.ones(2, dtype=torch.bool), torch.arange(2), (1, 1))
    field = torch.zeros(2, 4, 2)
    source, changed = summon(field, focus, geo, torch.ones(4, dtype=torch.bool))
    assert changed.all() and not field.any()
    cb = SimpleNamespace(W=codes, mereology=SimpleNamespace(percept_width=1, percept_event_width=dim))
    owner = SimpleNamespace(similarity_codebook=cb, _order_caps=lambda: (1, 1))
    where = event_band_asked(owner, source.squeeze(2))
    assert where[0, 0, 0] == 1 and not where[2].any()
    untouched = torch.rand_like(field)
    source, changed = summon(untouched, focus * 0, geo, torch.ones(4, dtype=torch.bool))
    assert torch.equal(source.squeeze(2), untouched) and not changed.any()


def test_summit_head_outputs_and_independent_credit():
    from AttentionRF import SummitHeads
    bank = SummitHeads(16, 8, 3, 2)
    x = torch.rand(3, 16)
    basis = tuple(torch.eye(8) for _ in range(3))
    current = torch.rand(3, 24, 2)
    result = bank.read(x, current, basis)
    assert result[0].shape == result[2].shape == (3, 18)
    assert not result[1].any()
    compiled = torch.compile(bank.read, backend='aot_eager', fullgraph=True)
    torch.testing.assert_close(compiled(x, current, basis), result, atol=0, rtol=0)
    delta = torch.zeros_like(result[0])
    delta[:, 0] = 1
    bank.teach(x, delta, torch.zeros(3, bank.stages[0].sigma.inputs), lambda p, d: p.add_(d))
    idea, order = bank.emit(x)
    assert idea[:, 0].abs().sum() > 0 and not idea[:, 1].any()
    assert ((order >= 0) & (order <= 2)).all()


def test_summit_replay_cannot_select_look_or_act_and_done_can_paint():
    from Attention import stage_choices
    scores = torch.tensor([[16., 1., 2., 0., 32.], [32., 2., 1., 0., 16.]])
    live = torch.ones(2, dtype=torch.bool)
    result = stage_choices(scores, torch.ones_like(scores, dtype=torch.bool),
                           torch.zeros(2, 3), live, live, torch.zeros_like(live),
                           2, 3, 4, 5, 4, 0., head_pressure=torch.ones(2),
                           replay_action=torch.tensor([0, 4]))
    # Replaying an automatic look or act rests the grammar.
    assert result['action'].tolist() == [scores.size(1)] * 2
    assert result['motor_gain'].eq(1.).all()
    assert result['stages'].logits[:, 1, [0, 4]].isneginf().all()


def test_combined_motor_credit_is_segmented_and_settles_once():
    from AttentionRF import SummitHeads, Cortex
    from ViterbiCredit import OnlineCredit
    from LocalLearning import LocalTrainingStep
    from WhereRegistry import WhereRegistry
    ac = Cortex(SimpleNamespace(rows=32, order_caps=(32,)))
    heads = SummitHeads(ac.width, 36, 1, 1)
    heads.registry = WhereRegistry([('text', 32), ('motor', 16)])
    heads.when_start = 32
    x = torch.ones(2, ac.width)
    trace = torch.ones(2, ac.read.rf_indices.numel() + 2)
    book = OnlineCredit.empty(x, 2, ac.width, ac.width)
    book = book._replace(motor_sum=x.new_zeros(2, ac.width + trace.size(1) + 1),
                         pending=book.pending._replace(active=torch.ones(2, dtype=torch.bool),
                                                       episode=torch.zeros(2, dtype=torch.long)))
    for issued in (torch.tensor([True, False]), torch.tensor([True, True])):
        book = book.accumulate_motor(torch.zeros(2, dtype=torch.long), x, trace, issued)
    assert book.motor_sum[:, -1].tolist() == [2, 1]
    assert not heads(x).any()
    calls = []
    step = LocalTrainingStep(.001)
    step.answer = lambda p, delta: calls.append((id(p), delta))
    net = SimpleNamespace(cortex=ac, downward=heads, width=ac.width, sigma_pi_critic=True)
    class Receipt(OnlineCredit):
        def close(self, session, network, terminal, inverse_weight):
            return terminal
    parts = torch.tensor([[.5, .25, 1.], [.5, .25, 0.]])
    labels = (torch.rand(2, 36), torch.ones(2, dtype=torch.bool), torch.tensor([True, False]))
    charge = step.attention(net, Receipt(*book), parts, motor_labels=labels)
    assert charge.eq(.75).all()
    assert len(calls) == len(set(p for p, _ in calls)) == 6
    assert any(d.ne(0).any() for _, d in calls)


def test_summit_credits_single_operand_from_stm_without_phase_bits():
    from AttentionRF import Cortex
    from LookNetwork import Encoded
    from LocalLearning import LocalTrainingStep
    # Two STM roots followed by this tick's proposed leaf and a spare.
    ac = Cortex(SimpleNamespace(rows=32, order_caps=(16, 16), stack=(2, 4), node_width=8))
    # Use a legacy root page distinct from the 32-wire temporal summary.
    nodes = torch.zeros(3, 5, 8)
    nodes[:, 0, 4] = 1
    nodes[1, 1, 4] = 1
    nodes[2, 2, 4] = 1
    graph = torch.zeros(3, 32, 2)
    encoded = Encoded(None, torch.zeros(3, 8), None, None, nodes.flatten(1))
    h = ac(graph, graph, encoded)
    changed = nodes.clone()
    changed[:, :, :4] = torch.rand_like(changed[:, :, :4])
    torch.testing.assert_close(h, ac(graph, graph, encoded._replace(stm=changed.flatten(1))), atol=0, rtol=0)
    assert h[:, ac.frontier][:, :3].tolist() == [[0, 1, 0], [0, 1, 1], [1, 1, 0]]
    model = SimpleNamespace(cortex=ac, critic=SimpleNamespace(names=('bind',)),
                            operation_layer=SimpleNamespace(_bind_rules=torch.tensor([True]),
                              r_apply=0, _rule_menu_columns=torch.tensor([0])))
    receipt = SimpleNamespace(state=torch.cat((h, torch.rand(3, 8)), 1),
                              action=torch.zeros(3, dtype=torch.long),
                              active=torch.ones(3, dtype=torch.bool), cost=torch.ones(3))
    charge = LocalTrainingStep.binding_charge(model, receipt, 1., 2.)
    assert charge.tolist() == [-2., 2., 2.]


def test_ports_project_and_learn_under_bf16_autocast():
    from AttentionRF import ports
    p = ports(16, 8)
    x = torch.randn(3, 16)
    d = torch.randn(3, 8)
    updates = {}
    with torch.autocast('cpu', dtype=torch.bfloat16):
        y = p.project(x)
        p.learn(x, d, lambda param, delta: updates.setdefault(id(param), (param, delta)))
    assert y.shape == (3, 8) and y.dtype == torch.float32 and torch.isfinite(y).all()
    for param, delta in updates.values():
        assert delta.dtype == param.dtype and torch.isfinite(delta).all()


def test_ports_replace_candidate_columns_under_autocast():
    from AttentionRF import ports
    bank = ports(16, 8)
    x = torch.rand(2, 16, dtype=torch.float32)
    with torch.autocast(x.device.type, dtype=torch.bfloat16):
        candidate = x @ bank.candidate_weight.T
        y = bank.project(x)
    assert candidate.dtype == torch.bfloat16 and y.dtype == x.dtype
    assert torch.equal(y[:, bank.seats], candidate.float())


def test_summit_admission_and_live_clock_agree():
    from StreamBrick import sentence_limits, stream_sentence_limit, stream_round_budget
    for rate in (2, 4):
        plan = SimpleNamespace(rounds_per_unit=rate, count=torch.tensor([2, 1]),
                               starts=torch.tensor([[0, 3], [0, 0]]), max_packed=2,
                               ends=torch.tensor([[3, 7], [7, 0]]))
        caps = sentence_limits(plan, 128)
        assert caps.tolist() == [[rate*3+8, rate*4+8], [rate*7+8, 0]]
        assert caps[0].sum() == stream_round_budget(128, 7, 2, rate)
        for slot in (0, 1):
            assert torch.equal(caps[:, slot], stream_sentence_limit(
                128, plan, torch.full((2,), slot)))


def test_summit_forest_covers_each_frontier_before_content_credit():
    from AttentionNetwork import SparseCritic
    from AttentionRF import Cortex
    critic = SparseCritic(('bind', 'enqueue'), Cortex.width + 8, 8,
                          field_width=8, forest=True, phase_width=0)
    assert critic.forest
    bit = torch.arange(3)
    patterns = (torch.arange(8)[:, None] >> bit) % 2
    assert torch.equal(critic.cost_pi[:, :, :3], (2. * patterns - 1).expand(3, -1, -1))
    assert torch.count_nonzero(critic.cost_pi[:, :, 3:]) == 0


def test_attention_cortex_dual_world_modulation():
    from AttentionRF import Cortex
    from LookNetwork import Encoded
    from SensoryCortex import conjunction
    from SensoryField import combine_top_down, world_weight
    rows = 32
    ac = Cortex(SimpleNamespace(rows=rows, order_caps=(16, 16)))
    e = Encoded(None, torch.zeros(1, 8), None, None, None)
    def canopy_for(world_val, mind_val, *, beta, alpha):
        w = torch.full((1, rows, 2), world_val)
        m = torch.full((1, rows, 2), mind_val)
        h = ac(w, m, e, beta=beta, alpha=alpha)
        return h[:, :64].view(1, 16, 4)[:, -1, :2]
    torch.testing.assert_close(canopy_for(1., 0., beta=0.1, alpha=0.0), conjunction(torch.ones(1, 2), torch.zeros(1, 2), 0.1))
    torch.testing.assert_close(canopy_for(1., 0., beta=0.1, alpha=0.0), torch.full((1, 2), 0.9))
    torch.testing.assert_close(canopy_for(1., 1., beta=0.1, alpha=0.0), torch.ones(1, 2))
    torch.testing.assert_close(canopy_for(0., 1., beta=0.1, alpha=0.0), torch.zeros(1, 2))
    expected_alpha = combine_top_down(torch.zeros(1, 2), torch.ones(1, 2), b=world_weight(0.1), alpha=0.5)
    torch.testing.assert_close(canopy_for(0., 1., beta=0.1, alpha=0.5), expected_alpha)
    torch.testing.assert_close(expected_alpha, torch.full((1, 2), 0.5 / (9.0 + 1.0 + 0.5)))


def test_multi_head_attention_combines_ideas_into_state():
    from AttentionRF import SummitHeads
    from SensoryField import blend_errors, world_weight
    bank = SummitHeads(8, 4, 2, 2)
    basis = (torch.eye(4), torch.eye(4))
    idea = torch.zeros(1, 2, 4)
    idea[0, 0, 0] = 1.0
    idea[0, 1, 1] = 1.0
    order = torch.zeros(1, 2)
    combined = bank.project(idea, order, basis)
    assert combined[0, 0, 0] == 1.0 and combined[0, 1, 0] == 1.0
    assert combined[0, 2, 0] == 0.0 and combined[0, 3, 0] == 0.0
    evidence = torch.zeros_like(combined)
    evidence[0, 0, 0] = 1.0
    z, e_mind, _ = blend_errors(evidence, combined, b=world_weight(0.1), alpha=0.0)
    assert z[0, 0, 0] == 1.0 and e_mind[0, 0, 0] == 0.0
    assert z[0, 1, 0] == 0.0 and e_mind[0, 1, 0] == -1.0



def test_first_contact_is_local_to_the_rising_lane():
    from Attention import stage_choices
    scores = torch.tensor([[0., 1., 4., 8., 0.]]).expand(2, -1)
    live = torch.ones(2, dtype=torch.bool)
    waiting = torch.tensor([True, False])
    choice = stage_choices(scores, torch.ones_like(scores, dtype=torch.bool),
                           torch.zeros(2, 3), live, live, ~waiting,
                           2, 3, 4, 5, 4, 0., head_pressure=torch.zeros(2),
                           rising=waiting)
    assert choice['action'].tolist() == [scores.size(1), 2]
    assert choice['push'].tolist() == [False, True]
    assert choice['probability'].isfinite().all()


def test_motor_response_learns_each_address_from_ordinary_binary_targets():
    from MotorCortex import MotorResponse
    from LocalLearning import LocalTrainingStep
    motor = MotorResponse(16)
    address = torch.tensor([[3], [9]])
    live = torch.ones_like(address, dtype=torch.bool)
    initial = motor(address).detach()
    assert initial.gt(0).all() and initial[0] != initial[1]

    def lesson(target):
        session = LocalTrainingStep(.003)
        motor.loss(address, target, live, session)
        with torch.no_grad():
            for p, value in session.resolve().items():
                p.copy_(value)

    for _ in range(8):
        lesson(torch.tensor([[False], [True]]))
    response = motor(address).clamp(0, 1)
    assert response[:, 0].tolist() == [0., 1.]
    assert torch.equal(motor(address.flip(0)), motor(address).flip(0))
    assert motor(torch.tensor([[-1]])).item() == 0
    for _ in range(8):
        lesson(torch.tensor([[True], [False]]))
    assert motor(address).clamp(0, 1)[:, 0].tolist() == [1., 0.]


def test_addressed_motor_local_credit_matches_binary_loss_gradient():
    from Articulation import SELECTION_SCALE
    from MotorCortex import MotorResponse
    from LocalLearning import LocalTrainingStep

    motor = MotorResponse(16)
    ids = torch.tensor([[3, -1], [3, 4], [6, 8]])
    live = torch.tensor([[True, False], [True, True], [False, False]])
    target = torch.tensor([[True, False], [False, True], [False, False]])
    session = LocalTrainingStep(.003)
    loss = motor.loss(ids, target, live, session)
    assert loss[2] == 0.
    loss.sum().backward()
    for p in motor.parameters():
        change = session.changes[p]['A']
        torch.testing.assert_close(change, -SELECTION_SCALE * p.grad)
        assert not change[[0, 6, 8]].any()


def test_default_summit_and_explicit_legacy_reader(tmp_path, monkeypatch):
    from test_item18_expect import lesson
    from AttentionRF import Cortex
    for name, flags in [('default', {}), ('legacy', {'fourCortices': 'false'})]:
        root = tmp_path / name
        root.mkdir()
        model = lesson(root, monkeypatch, 'look act done', architecture_overrides=flags)
        try:
            net = model.attention.network
            assert net.sigma_pi_critic
            if name == 'default':
                assert isinstance(net.cortex, Cortex)
                assert model.two_way_pump and model.rounds_per_unit == 2
            else:
                assert net.cortex is None and model.rounds_per_unit == 4
        finally:
            model.End()


def test_empty_sensory_order_has_zero_discrepancy():
    from GraphPump import discrepancies
    empty = torch.empty(0, 2, 2)
    live = torch.tensor([True, False])
    assert torch.equal(discrepancies(empty, empty, .5, live), empty.new_zeros((2, 2)))


def test_cortex_read_learns_from_cost_not_surprise():
    from AttentionNetwork import SparseCritic
    from AttentionRF import Cortex
    from LocalLearning import LocalTrainingStep
    from LookNetwork import Encoded
    from ViterbiCredit import OnlineCredit

    rows = 64
    ac = Cortex(SimpleNamespace(rows=rows, order_caps=(rows - 16, 16)))
    z = torch.zeros(2, rows, 2)
    x = z.clone()
    x[:, 5, 0] = 1.0  # large surprise |world - mind|
    e = Encoded(torch.zeros(2, 16), torch.zeros(2, 8), torch.zeros(2, 64), torch.zeros(2, 8), torch.zeros(2, 8))

    # Surprise-only forward pass must submit zero updates to Cortex.read.
    called = []
    def record(param, delta):
        called.append((param, delta.clone()))

    h = ac(x, z, e, submit=record, active=torch.ones(2, dtype=torch.bool))
    assert not called, f'Cortex.read updated on surprise alone: {len(called)}'

    # Cost credit via OnlineCredit must wake sigma (step 1) and propagate non-zero
    # Bellman cost updates into Cortex.read (step 2) with bounded ridged inverse gain.
    critic = SparseCritic(('look', 'done', 'act'), ac.width + 8, 8, field_width=8, forest=False, phase_width=0)
    assert float(critic.cortex_control(ac.learned).abs().max()) <= 0.51
    network = SimpleNamespace(critic=critic, field_width=8, downward=None, cortex=ac)
    features = torch.cat((h, torch.zeros(2, 8)), 1)
    actions = torch.tensor([0, 1])
    zero = torch.zeros(2, dtype=torch.long)
    for _ in range(2):
        step = LocalTrainingStep(0.05)
        step.begin_online(network)
        step._td.cortex_source['latest'] = x.flatten(1).detach()
        book = OnlineCredit.empty(features, 2, critic.inputs, 8)
        book = book.record(zero, features, actions, torch.zeros(2), zero, torch.ones(2, dtype=torch.bool), zero - 1)
        book.close(step, network, torch.ones(2), 0.0)
        if _ == 0:
            step.publish_offline()
    assert any(p is ac.read.candidate_weight or p is ac.read.rf_weights for p in step.changes), (
        'expected cost credit to propose updates to Cortex.read'
    )
    assert any(delta.abs().sum() > 0 for p, delta in
               ((p, step.changes[p]['Q']) for p in (ac.read.candidate_weight, ac.read.rf_weights)
                if p in step.changes and 'Q' in step.changes[p]))


def test_cortex_leading_ports_and_topk_motor_witness():
    from AttentionRF import Cortex, SummitHeads
    from LocalLearning import LocalTrainingStep
    from SparseGraph import K
    from ViterbiCredit import OnlineCredit

    ac = Cortex(SimpleNamespace(rows=7698, order_caps=(4237, 2272, 1189)))
    flat = ac.read.rf_indices.flatten()
    # Leading order-zero candidate and promoted rows (0..159) are directly wired.
    expected_o0_for = torch.arange(160) * 2
    assert torch.isin(expected_o0_for, flat).all()
    # Both higher orders also receive leading for-pole coverage.
    assert (flat == 2 * 4237).any()
    assert (flat == 2 * (4237 + 2272)).any()
    # Every learned cortex neuron receives order-0-for coverage (interleaved layout).
    assert ((ac.read.rf_indices % 2 == 0) & (ac.read.rf_indices < 2 * 4237)).any(1).all()

    # teach_summit must scatter all K top witness poles into Cortex.read.candidate_weight.
    heads = SummitHeads(ac.width, 8, 1, 1)
    net = SimpleNamespace(cortex=ac, downward=heads, width=ac.width)
    hidden = torch.rand(1, ac.width)
    source = torch.zeros(1, ac.read.inputs)
    witness_poles = torch.tensor([14, 28, 42, 56, 70, 84, 98, 112])
    source[0, witness_poles] = torch.linspace(0.2, 0.9, K)
    _, seats = source.abs().topk(K, 1)
    evidence = torch.cat((ac.read.gather(source).flatten(1), seats.float(), source.gather(1, seats)), 1)
    yes = torch.ones(1, dtype=torch.bool)
    book = OnlineCredit.empty(hidden, 1, ac.width, ac.width)
    book = book._replace(
        motor_sum=hidden.new_zeros(1, ac.width + evidence.size(1) + 1),
        pending=book.pending._replace(active=yes, episode=torch.zeros(1, dtype=torch.long)),
    )
    book = book.accumulate_motor(torch.zeros(1, dtype=torch.long), hidden, evidence, yes)
    labels = (torch.ones(1, 8), yes, yes)
    for _ in range(2):
        step = LocalTrainingStep(0.05)
        step.teach_summit(net, book, labels)
        updates = step.resolve()
        if _ == 0:
            for p, v in updates.items():
                p.copy_(v)
    assert ac.read.candidate_weight in updates
    delta = (updates[ac.read.candidate_weight] - ac.read.candidate_weight).abs()
    assert (delta[:, witness_poles].amax(0) > 0).all()


def test_summit_heads_learn_distinct_targets_bounded():
    from AttentionRF import SummitHeads
    from LocalLearning import LocalTrainingStep

    heads = SummitHeads(16, 8, 2, 1)
    x = torch.tensor([
        [0.8, 0.1, 0.2, 0.0, 0.3, 0.7, 0.1, 0.4, 0.2, 0.5, 0.1, 0.3, 0.6, 0.2, 0.0, 0.4],
        [0.1, 0.9, 0.0, 0.6, 0.2, 0.1, 0.8, 0.0, 0.5, 0.2, 0.7, 0.1, 0.0, 0.4, 0.8, 0.1],
        [0.3, 0.2, 0.9, 0.5, 0.8, 0.1, 0.2, 0.7, 0.1, 0.6, 0.3, 0.8, 0.4, 0.0, 0.2, 0.9],
    ])
    targets = torch.tensor([
        [0.8, -0.5, 0.6, -0.4, 0.2, 0.7, -0.3, 0.5, -6.0],
        [-0.7, 0.8, -0.4, 0.6, -0.3, 0.1, 0.8, -0.5, -6.0],
        [0.2, 0.3, -0.8, 0.7, 0.6, -0.7, 0.4, -0.6, -6.0],
    ])
    active = torch.ones(3, dtype=torch.bool)
    for _ in range(200):
        step = LocalTrainingStep(0.001)
        heads.teach_points(x, targets, active, step.answer, step.lr)
        updates = step.resolve()
        for p, v in updates.items():
            p.copy_(v)
    ideas, orders = heads.emit(x)
    emitted = ideas[:, 0]
    goal = targets[:, :-1]
    assert (emitted - goal).abs().max().item() < 0.35
    assert orders.max().item() < 0.2
    sigma = heads.stages[0].sigma
    assert sigma.rf_weights.isfinite().all()
    assert sigma.rf_weights.float().norm(dim=-1).max().item() < 150.0

