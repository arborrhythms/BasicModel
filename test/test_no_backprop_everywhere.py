"""Learning in a forward-only brick."""
import pytest
import torch
from LocalLearning import delta, teach


def test_normalized_delta_contracts_and_ignores_absence():
    x, y = torch.randn(1, 5), torch.randn(1, 2)
    w = torch.randn(2, 5)
    e = y - x @ w.T
    updated = w + .4 * delta(x, e)
    norm = x.square().sum()
    torch.testing.assert_close(y - x @ updated.T, e * (1 - .4 * norm / (1.e-6 + norm)))
    assert not delta(torch.zeros_like(x), e).any()


def test_independent_log_inverse_caches_map_and_retracts_nulls():
    from SigmaPi4 import Pi4
    pi = Pi4(3, 2, free=True)
    pi.normalized = False
    with torch.no_grad():
        # Expand the original signed fixture into independent literal columns.
        pi.raw.zero_()
        pi.raw[0, :4].copy_(torch.tensor([[.6, 0., 0., .1], [0., .6, .1, 0.],
                                          [0., .2, .5, 0.], [.2, 0., 0., .5]]))
        x = torch.tensor([[[.6, .3, .2], [.6, .8, .4]]])
        z = pi.reverse(pi(x))
        torch.testing.assert_close(z[..., :2], x[..., :2])
        assert not z[..., 2].any()
        cached = pi.operator().M
        pi.reverse(pi(x))
        assert pi.operator().M is cached
        pi.raw.zero_()
        assert not pi.reverse(pi(x)).any()
        assert pi.operator().M is not cached


def test_stage_target_is_local_and_silent_on_absence():
    from SigmaPi4 import SigmaPi4Layer
    stage = SigmaPi4Layer(3, 3, 3, ergodic=False)
    with torch.no_grad():
        x = torch.rand(2, 2, 3) * .5 + .2
        writes = {}
        def submit(p, d):
            writes[p] = d
        dx = teach(stage, x, torch.full_like(x, .03), submit)
        assert dx.abs().sum() > 0
        assert writes[stage.pi.raw].abs().sum() > 0
        assert writes[stage.sigma.weight].abs().sum() > 0
        teach(stage, x * 0, torch.ones_like(x), submit)
        assert all(not w.any() for w in writes.values())


def test_recording_operator_is_pure_inside_cond():
    from SigmaPiOperator import Operator
    op = Operator(torch.eye(2), record=True)
    x = torch.rand(2, 2)
    with torch.no_grad():
        y = torch.cond(x.sum() > 0, lambda a: op.forward(a), lambda a: a.clone(), (x,))
    torch.testing.assert_close(x, y)
    assert not op.samples


def test_one_step_chain_needs_four_encounters():
    from ViterbiCredit import Bellman
    q = torch.zeros(4, 1)
    lane = torch.zeros(1, dtype=torch.long)
    for encounter in range(4):
        state = Bellman.empty(q, 1, 1, 4, 1)
        for i in range(4):
            legal = torch.arange(4)[None] == i
            state = state.observe(q.T, legal, lane + i, lane, legal.any(1), lane.float(), torch.ones(1, 1))
        result = state.finish(torch.ones(1, 1))
        q += result.change
        assert torch.isfinite(q).all()
        torch.testing.assert_close(q[:, 0], (torch.arange(4) >= 3 - encounter).float())


def test_cost_learning_masks_illegal_and_drains_each_segment_once():
    from ViterbiCredit import Bellman
    q = torch.tensor([[4., 3., -100.], [1., 2., -100.]])
    active = torch.ones(2, dtype=torch.bool)
    x = torch.ones(2, 1)
    first = torch.zeros(2, dtype=torch.long)
    legal = q >= 0
    state = Bellman.empty(q, 2, 2, 3, 1)
    state = state.observe(q, legal, first, first, active, x[:, 0], x)
    state = state.observe(q, legal, first + 1, torch.tensor([0, 1]), active, x[:, 0], x)
    state = state.observe(q, ~torch.ones_like(legal), first, first, ~active, x[:, 0], x)
    result = state.finish(torch.tensor([[4., 0.], [2., 5.]]))
    torch.testing.assert_close(result.coverage, torch.tensor([2., 2., 0.]))
    torch.testing.assert_close(result.errors, torch.tensor([2., 6., 0.]))
    assert result.change.isfinite().all()


def test_shared_parameter_protects_only_conflicting_rows():
    from LocalLearning import LocalTrainingStep
    step = LocalTrainingStep(1.)
    w = torch.zeros(2, 2)
    step.reconstruct(w, torch.eye(2))
    step.answer(w, torch.tensor([[-1., 2.], [1., 1.]]))
    torch.testing.assert_close(step.resolve()[w], torch.tensor([[1., 2.], [1., 2.]]))
    assert not w.any()


def forbid(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("autograd/optimizer forbidden in noBackprop mode")
    monkeypatch.setattr(torch.Tensor, 'backward', forbidden)
    monkeypatch.setattr(torch.autograd, 'grad', forbidden)
    monkeypatch.setattr(torch.autograd, 'backward', forbidden)
    monkeypatch.setattr(torch.optim.Optimizer, '__init__', forbidden)


def config(tmp_path, name, *, critic=False):
    from pathlib import Path
    from xml.etree import ElementTree as ET
    xml = ET.parse(Path(__file__).resolve().parents[1] / 'data' / name)
    from LocalLearning import enable_local_learning
    enable_local_learning(xml.find('architecture'), critic=critic)
    path = tmp_path / name
    xml.write(path)
    return str(path)


@pytest.mark.parametrize('critic', (False, True))
def test_math_chain_local_brick(monkeypatch, tmp_path, critic):
    from Models import BaseModel
    from data import Data
    from HostReads import accelerator_rules
    from test_item10_sentence_bricks import _install_space_cut
    from LocalLearning import LocalLearningSession
    forbid(monkeypatch)
    data = Data()
    data.load('math_chain')
    data.refresh_math_chain(answer_line=False)
    model, _ = BaseModel.from_config(config(tmp_path, 'BasicModel_dev4096.xml', critic=critic), data=data)
    try:
        model._batch_size_calibrated = True
        model._install_unit_span_fn()
        _install_space_cut(monkeypatch, model)
        opt = model.getOptimizer()
        assert isinstance(opt, LocalLearningSession)
        assert not any(p.requires_grad for p in model.parameters())
        network = model.attention_network
        assert network.sigma_pi_critic == critic
        if critic:
            assert not any(hasattr(network, k) for k in (
                'local_cost', 'progress_menu', 'progress_idle', 'pending_gain', 'idle_head', 'idle_bias', 'op_head'))
            encoder = {k: v.clone() for k, v in network.encoder.named_parameters()}
            head = network.critic.cost_sigma if network.critic.normalized else network.critic.bias
            counts = network.critic.coverage
        else:
            head = network.op_head.stages[-1].sigma.weight
            counts = network.action_coverage
        before = head.clone()
        with accelerator_rules(), torch.no_grad():
            model.runEpoch(optimizer=opt, batchSize=2, max_batches=1)
        assert not torch.equal(before, head)
        assert counts.sum() > 0
        if critic:
            assert all(torch.equal(v, encoder[k]) for k, v in network.encoder.named_parameters())
        import pytest
        from Meaning import require_sentence_tensor
        original = model._commit_sentence
        def reject(*args, **kwargs):
            require_sentence_tensor(torch.tensor([True, False]), 'injected', streams=True)
            return original(*args, **kwargs)
        monkeypatch.setattr(model, '_commit_sentence', reject)
        frozen = {k: v.clone() for k, v in model.named_parameters()}
        coverage = counts.clone()
        frames = {b: b.clone() for name, b in model.named_buffers()
                  if name.endswith(('._local_u', '._local_s', '._local_v'))}
        assert frames
        with pytest.raises(ValueError, match='injected'), accelerator_rules(), torch.no_grad():
            model.runEpoch(optimizer=opt, batchSize=2, max_batches=1)
        assert torch.equal(coverage, counts)
        assert all(torch.equal(b, old) for b, old in frames.items())
        changed = [k for k, v in model.named_parameters() if not torch.equal(frozen[k], v)]
        assert not changed, ', '.join(changed)
        assert not any(p.requires_grad or p.grad is not None for p in model.parameters())
    finally:
        model.End()


@torch.no_grad()
def test_numeric_xor_learns_and_reconstructs(monkeypatch, tmp_path):
    from numeric_xor import fit
    from LocalLearning import LocalLearningSession
    forbid(monkeypatch)
    changed = set()
    original = LocalLearningSession.commit
    def checked(session):
        layer = session.model.outputSpace.field_readout
        sigma = session.model._concept_owner().order_zero
        before = {p: p.clone() for p in (layer.weight, sigma.candidate_weight) if p not in changed}
        original(session)
        changed.update(p for p, value in before.items() if not torch.equal(p, value))
    monkeypatch.setattr(LocalLearningSession, 'commit', checked)
    model, pred, _ = fit(config(tmp_path, 'MM_xor.xml'))
    try:
        assert len(changed) == 2
        assert (pred - pred.new_tensor([0., 1., 1., 0.])).abs().max() < 1.e-6
    finally:
        model.End()


def test_rejected_proposal_cannot_publish_other_writers(monkeypatch):
    from LocalLearning import LocalLearningSession
    from BreakPacket import BreakPacket
    import pytest
    forbid(monkeypatch)
    with torch.no_grad():
        model = torch.nn.Module()
        model.w = torch.nn.Parameter(torch.rand(2))
        model.register_buffer('count', torch.ones(2))
        before = {k: v.clone() for k, v in model.state_dict().items()}
        session = LocalLearningSession(model, .1)
        packet = BreakPacket()
        for reject in (True, False):
            session.clear()
            with pytest.raises((ValueError, FloatingPointError)):
                with packet.training_brick(2, 'cpu'):
                    session.stats[model.count] = torch.ones(2)
                    session.answer(model.w, torch.full_like(model.w, 1. if reject else torch.nan))
                    if reject:
                        packet.require(torch.tensor([True, False]), 'rejected', streams=True)
                    session.commit(packet)
            assert all(torch.equal(v, before[k]) for k, v in model.state_dict().items())


@torch.no_grad()
def test_sleep_replays_held_ideas_without_optimizer(monkeypatch):
    from types import SimpleNamespace
    from Consolidation import Consolidation
    from Expectation import ConceptExpectation
    forbid(monkeypatch)

    class Ideas:
        slots = torch.eye(4)
        parts = SimpleNamespace(refresh_effective=lambda: None, indices=lambda: torch.empty(0, dtype=torch.long))

        def __len__(self):
            return len(self.slots)

        def order_of_row(self, i):
            return 0

    reader = ConceptExpectation(4, hidden=8).requires_grad_(False)
    before = [p.clone() for p in reader.parameters()]
    assert Consolidation.present_ltm(SimpleNamespace(concept_expectation=reader), Ideas(), 2) == dict(s0=4, s1=0)
    assert any(not torch.equal(p, initial) for p, initial in zip(reader.parameters(), before))


@torch.no_grad()
def test_chooser_writes_tools_and_generation(monkeypatch):
    from Language import MLPTransformChooser
    from LocalLearning import choice_target, LocalTrainingStep
    forbid(monkeypatch)
    chooser = MLPTransformChooser(d_model=8, n_copy=1, n_op=2, sigma_pi=True)
    chooser.extend(2, 2)
    x = torch.rand(1, 8)
    for generation, embedding in enumerate((chooser.tool_embedding, chooser.generate_embedding)):
        initial = embedding.clone()
        index = len(chooser.table())-2 if generation else 0
        for _ in range(3):
            step = LocalTrainingStep(.01)
            error = torch.ones(1, 1) if generation else torch.ones(1)
            choice_target(chooser, x, torch.tensor([index]), error, step.q, generation=generation)
            for p, t in step.resolve().items():
                p.copy_(t)
        assert not torch.equal(embedding[0], initial[0])
        assert torch.equal(embedding[1:], initial[1:])


@torch.no_grad()
def test_stroke_credit_requires_an_issued_stroke(monkeypatch):
    from LocalLearning import LocalTrainingStep, stroke_target
    from MotorCortex import MotorNetwork, WHERE_WIRES
    from types import SimpleNamespace
    forbid(monkeypatch)
    encoding = SimpleNamespace(fields_width=6, proprio_width=3, stm_width=2)
    motor = MotorNetwork(4, 8, encoding=encoding)
    encoded = SimpleNamespace(fields=torch.rand(2, 6), proprio=torch.rand(2, 3),
                              tail=torch.rand(2, 8), stm=torch.rand(2, 2))
    code = torch.rand(2, 4)
    feedback = torch.ones(2, WHERE_WIRES + 2)
    step = LocalTrainingStep(.1)
    stroke_target(motor, encoded, code, feedback*0, step.answer)
    assert all(torch.equal(p, w) for p, w in step.resolve().items())
    step.clear()
    feedback[1].zero_()
    stroke_target(motor, encoded, code, feedback, step.answer)
    updates = step.resolve()
    for p in motor.sparse.parameters():
        assert not torch.equal(updates[p], p)
    before = motor._query(encoded)[0]
    for p, t in updates.items():
        p.copy_(t)
    target = torch.nn.functional.normalize(code, dim=1)[0]
    assert (motor._query(encoded)[0][0]-target).norm() < (before[0]-target).norm()


@torch.no_grad()
def test_local_fixation_reaches_encoder(monkeypatch):
    from LocalLearning import LocalTrainingStep, fixation_target
    from LookNetwork import LookNetwork
    from types import SimpleNamespace
    forbid(monkeypatch)
    look = LookNetwork(4, 8, concept_dim=4, sigma_pi=True)
    enc = look.encoding
    encoded = SimpleNamespace(fields=torch.rand(2, enc.fields_width), tail=torch.rand(2, 8),
                              proprio=torch.rand(2, enc.proprio_width), stm=torch.rand(2, enc.stm_width),
                              percepts=torch.rand(2, enc.percept_width))
    step = LocalTrainingStep(.01)
    fixation_target(look, encoded, torch.rand(2, 4, 2), step.expectation)
    changes = step.resolve()
    assert any(not torch.equal(changes[p], p) for p in look.encoder.parameters() if p in changes)


@torch.no_grad()
def export_functional_pump():
    """Trace the tensor step. Publication of the two inverse maps is outside the pump."""
    from SigmaPiOperator import Operator
    from ViterbiCredit import Bellman
    from Layers import membership_log

    class Pump(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.pi = Operator(torch.eye(4) + .05 * torch.rand(4, 4), chart='pi')
            self.sigma = Operator(torch.rand(3, 4))
            self.pi.reverse_product(torch.zeros(4, 2))

        def forward(self, x, legal, cost, accumulated):
            h = self.pi.product(self.pi.forward(membership_log(x)), x)
            y = self.sigma.forward(h)
            q = (y[..., 1] - y[..., 0]).T
            action = q.masked_fill(~legal, torch.inf).argmin(1)
            picked = torch.arange(len(y))[:, None] == action
            target = y * picked[..., None]
            inverse = self.sigma.reverse(target)
            down = self.pi.reverse_product(membership_log(inverse.clamp(0, 1))).exp()
            features = h.transpose(0, 1).flatten(1)
            state = Bellman.empty(q, len(q), 1, len(y), features.size(1))
            state = state.observe(q, legal, action, torch.zeros_like(action), legal.any(1),
                                  torch.zeros_like(cost), features).finish(cost[:, None])
            return action, down, accumulated + state.change

    pump = Pump()
    args = torch.rand(4, 2, 2), torch.tensor([[True, False, True], [False, True, False]]), torch.ones(2), torch.zeros(3, 8)
    exported = torch.export.export(pump, args, strict=False)
    graph = exported.graph
    assert not any('autograd' in str(n.target) or 'backward' in str(n.target) for n in graph.nodes)
    expected = pump(*args)
    assert expected[-1].abs().sum() > 0
    torch.testing.assert_close(exported.module()(*args), expected)
    print('Functional pump FX nodes', len(list(graph.nodes)))
    return exported


def test_export_functional_pump_for_executorch_mlx():
    export_functional_pump()


@torch.no_grad()
def test_teacher_practice_reload(monkeypatch, tmp_path):
    from Models import BaseModel
    from data import Data
    from Teacher import Teacher, early_lessons
    from Assessment import begin_echo_lesson
    forbid(monkeypatch)
    recipe = config(tmp_path, 'MM_early.xml')
    model, _ = BaseModel.from_config(recipe, data=Data())
    model._tensor_peer_while_eager = True
    path = tmp_path / 'student.pt'
    try:
        begin_echo_lesson(model)
        session = model.getOptimizer()
        model._optimizer = session
        before = model.outputSpace.motor_network.temporal_selection.clone()
        Teacher.teach(model, early_lessons('train')['one word'][:1], session, previous_input=True)
        learned = model.outputSpace.motor_network.temporal_selection.clone()
        assert not torch.equal(before, learned)
        baseline = model.symbolSpace.expectation.word_predictor.base_rate
        baseline.copy_(torch.tensor([.125, -.25]))
        Teacher.save_checkpoint(model, path)
    finally:
        model.End()
    # An omitted selector and the legacy explicit true recipe must
    # construct the same writers and agree across checkpoint reload.
    from xml.etree import ElementTree as ET
    xml = ET.parse(recipe)
    assert xml.find('.//noBackprop') is None
    ET.SubElement(xml.find('architecture/training'), 'noBackprop').text = 'true'
    xml.write(recipe)
    loaded, _ = BaseModel.from_config(recipe, data=Data())
    try:
        assert loaded.load_weights(str(path), require_match=True)
        assert torch.equal(loaded.outputSpace.motor_network.temporal_selection, learned)
        assert torch.equal(loaded.symbolSpace.expectation.word_predictor.base_rate, baseline)
        assert loaded.getOptimizer().state_dict()['local_learning'] == 1
    finally:
        loaded.End()


@torch.no_grad()
def test_local_reciprocal_sleep(tmp_path, monkeypatch):
    import test_compiled_word_chunk as built
    from test_item16_naming import naming_model
    from test_item16_scene_field import known, present
    from reading_fixtures import use_eager_reading
    from Sleep import sleep
    from SymbolField import replay_transitions
    forbid(monkeypatch)
    tiny = built._tiny_canonical_model
    def configured(*args, **kw):
        kw['training_overrides'] = dict(kw.get('training_overrides') or {}, noBackprop='true')
        return tiny(*args, **kw)
    monkeypatch.setattr(built, '_tiny_canonical_model', configured)
    model = naming_model(tmp_path, monkeypatch, concept_rows=96, ltm_capacity=256, episodic_concepts=4)
    try:
        assert model.no_backprop
        use_eager_reading(monkeypatch)
        session = model.getOptimizer()
        words = [dict(text=name, scene=None) for name in ('two', 'five')]
        pixels = [dict(text='', scene=[[3, 2, 0, level]]) for level in (50, 125)]
        known(model, words)
        known(model, pixels)
        for _ in range(4):
            present(model, words)
            present(model, pixels)
        model.dispatch_per_row_reset([True, True])
        store = model.symbolSpace.ltm_store
        predictor = model.symbolSpace.expectation
        before = model.sequence_replay_loss(batch_size=len(store.parts))
        layers = model._concept_owner()._concept_allocator.layer(0)
        frozen = {p: p.clone() for layer in (*layers.orders, *layers.field_pi)
                  if layer.n_candidates for p in [layer.candidate_weight]}
        def no_import(*args, **kwargs):
            raise AssertionError("sleep reconstructed an SVD")
        with monkeypatch.context() as guard:
            guard.setattr("SigmaPiOperator._basis", no_import)
            report = sleep(model, optimizer=session, transition_steps=16, batch_size=len(store.parts))
        assert report['presented']['s0'] > 0
        assert any(not torch.equal(p, x) for p, x in frozen.items())
        assert report['transitions_replayed'] == 16
        assert replay_transitions(predictor, store, len(store.parts)) < before
    finally:
        model.End()


@torch.no_grad()
def test_affine_layouts_and_composed_lane_credit(monkeypatch):
    from LocalLearning import LocalTrainingStep, affine_target, lane_target
    from Layers import LinearLayer
    from MeaningKernels import LaneKernel
    from SigmaPiOperator import SignedSigmaMap
    forbid(monkeypatch)
    step = LocalTrainingStep(.1)
    x = torch.tensor([[.2, .4, .7]])
    for layer in (SignedSigmaMap(3, 2), LinearLayer(3, 2)):
        def read():
            if hasattr(layer, 'weight'):
                return layer(x)
            return x @ layer.W + layer.biasWeight
        y = read()
        error = torch.ones_like(y) - y
        affine_target(layer, x, error, step.answer)
        step.publish_offline()
        assert (read()-1).norm() < error.norm()
        step.clear()
    kernel = LaneKernel(4)
    head = torch.tensor([[.3, .6, .7, .4]])
    other = 1-head
    target = torch.full_like(head, .55)
    lane_target(kernel, head, other, target, step.reconstruct)
    step.publish_offline()
    assert kernel.context.abs().sum() > 0
    assert (kernel(head, other)-target).norm() < (head-target).norm()


@torch.no_grad()
def test_active_row_reconstruction_against_frozen_table(monkeypatch):
    from LocalLearning import LocalTrainingStep, row_target
    forbid(monkeypatch)
    for width in (128, 256):
        p = torch.rand(4, width)
        before = p.clone()
        step = LocalTrainingStep(.2)
        rows = torch.tensor([1, 1, -1, 2])
        target = torch.ones(4, width)
        target[-1] = 0
        row_target(p, rows, target, p[rows], step.reconstruct)
        step.publish_offline()
        assert (p[1] - 1).norm() < (before[1] - 1).norm()
        assert torch.equal(p[[0, 2, 3]], before[[0, 2, 3]])


@torch.no_grad()
def test_phase_credit_has_logit_units_and_keeps_unselected_phases():
    from types import SimpleNamespace
    from LocalLearning import LocalTrainingStep
    from AttentionNetwork import AttentionNetwork

    # The raw parameter chart amplifies a .137 update enough to override
    # a simultaneous enqueue/act. Credit is measured in menu logits.
    width = 95
    network = SimpleNamespace(progress_menu=torch.zeros(3, width), progress_idle=torch.zeros(4, 3))
    step = LocalTrainingStep(.01)
    change = torch.zeros(width + 1, 7)
    change[10, 0] = -13.7
    change[-1, -1] = 8.4
    step.progress(network, change)
    step.publish_offline()
    yes = torch.tensor([True])
    no = ~yes
    menu = AttentionNetwork.progress_scores(network, torch.zeros(1, width), yes, no, no)
    idle = AttentionNetwork.progress_idle_scores(network, torch.zeros(1, 3), width, no, no, no, yes)
    torch.testing.assert_close(menu[0], .01 * change[:-1, 0])
    torch.testing.assert_close(idle[0], torch.tensor([0., .084, 0.]))
    assert network.progress_menu.count_nonzero() == network.progress_idle.count_nonzero() == 1


@torch.no_grad()
def test_stroke_batches_match_rounds_including_silence_and_final_tail(monkeypatch):
    from types import SimpleNamespace
    from LocalLearning import LocalLearningSession, LocalTrainingStep, stroke_target
    from MotorCortex import MotorNetwork, WHERE_WIRES
    forbid(monkeypatch)
    encoding = SimpleNamespace(fields_width=6, proprio_width=3, stm_width=2)
    motor = MotorNetwork(4, 8, encoding=encoding)
    session = LocalLearningSession(motor, .01)
    session.clear()
    reference = LocalTrainingStep(.01)
    for i in range(19):
        encoded = SimpleNamespace(fields=torch.rand(3, 6), proprio=torch.rand(3, 3))
        code = torch.rand(3, 4)
        feedback = torch.rand(3, WHERE_WIRES + 2)
        feedback[:i % 4] = 0
        stroke_target(motor, encoded, code, feedback, reference.answer)
        session.record_stroke(motor, encoded, code, feedback, *motor._query(encoded))
    assert session.stroke_count == 3
    expected = reference.resolve()
    session.commit()
    for p, value in expected.items():
        torch.testing.assert_close(p, value)


@torch.no_grad()
def test_aligned_descent_reuses_accumulator_and_matches_permuted_addresses(monkeypatch):
    from LocalLearning import LocalLearningSession
    from types import SimpleNamespace
    forbid(monkeypatch)
    module = torch.nn.Module()
    module.weight = torch.nn.Parameter(torch.rand(3, 8))
    module.against = torch.nn.Parameter(torch.rand(3, 8))
    sigma = SimpleNamespace(candidate_weight=module.weight, candidate_against=module.against,
                            nInput=8, n_candidates=3, full_start=0, candidate_indices=lambda: torch.arange(3))
    owner = SimpleNamespace(order_zero=sigma, basic_percepts=SimpleNamespace(),
                            _concept_allocator=SimpleNamespace(layer=lambda i: None))
    session = LocalLearningSession(module, .1)
    session.clear()
    ids = torch.tensor([5, 1, 4])
    obs = torch.rand(3, 2, 1, 2)
    down = torch.rand_like(obs)
    down[:, 0, :, 1] = 0
    values = torch.rand(3, 2, 1)
    session.append((owner, 0, (ids, obs, ids.flip(0), values.flip(0), down)))
    buffers = [session.changes[w]['R'] for w in module.parameters()]
    initial = [t.clone() for t in buffers]
    def forbidden(*args, **kw):
        raise AssertionError('already aligned rows must not be sorted or searched')
    monkeypatch.setattr(torch.Tensor, 'argsort', forbidden)
    monkeypatch.setattr(torch, 'searchsorted', forbidden)
    session.append((owner, 0, (ids, obs, ids, values, down)))
    for p, buffer, once in zip(module.parameters(), buffers, initial):
        assert session.changes[p]['R'] is buffer
        torch.testing.assert_close(buffer, 2 * once)


@torch.no_grad()
def test_compiled_pump_transition_matches_lane_rollover():
    from ViterbiCredit import Bellman, pump_transition
    compiled = torch.compile(pump_transition, backend='eager', fullgraph=True)
    q = torch.rand(3, 4)
    legal = torch.ones_like(q, dtype=torch.bool)
    legal[:, 3] = False
    q[:, 3] = torch.inf
    state = Bellman.empty(q, 3, 2, 4, 7)
    actual = state
    for episode, done in (([0, 0, 0], [True, False, False]),
                          ([1, 0, 0], [False, True, False]),
                          ([1, 1, 0], [True, True, True])):
        args = (q, legal, q.argmin(-1), torch.tensor(episode), legal.any(1),
                torch.rand(3), torch.rand(3, 7), torch.tensor(done))
        state = pump_transition(state, *args)
        actual = compiled(actual, *args)
        torch.testing.assert_close(actual, state)



@torch.no_grad()
def test_published_operator_defers_factors_until_reverse(monkeypatch):
    import SigmaPiOperator
    from SigmaPi4 import Pi4, Sigma4

    calls = 0
    orig = SigmaPiOperator.factors

    def counted(w):
        nonlocal calls
        calls += 1
        return orig(w)

    monkeypatch.setattr(SigmaPiOperator, 'factors', counted)
    for layer, x in (
        (Pi4(4, 3, free=True), torch.rand(2, 2, 4) * 0.5 + 0.2),
        (Sigma4(4, 3, nonlinear=False, hasBias=True), torch.randn(2, 4, 2)),
    ):
        calls = 0
        y = layer(x)
        assert calls == 0, f'{type(layer).__name__}.forward should not eagerly factor'
        _ = layer.reverse(y)
        after_first = calls
        assert after_first > 0
        _ = layer.reverse(y)
        assert calls == after_first, f'{type(layer).__name__}.reverse should reuse cached factors'


@torch.no_grad()
def test_bounded_record_sample_running_mean_and_dtype():
    from SigmaPiOperator import Operator

    for dtype in (torch.float32, torch.float64):
        op = Operator(torch.eye(3, dtype=dtype), record=True)
        op.bounded_samples = True
        xs = [torch.randn(3, 2, dtype=dtype) for _ in range(5)]
        ys = [torch.randn(3, 2, dtype=dtype) for _ in range(5)]
        for x, y in zip(xs, ys):
            op.record_sample(x, y)
        mx, my = op.sample_matrices()
        assert mx.dtype == dtype and my.dtype == dtype
        torch.testing.assert_close(mx, torch.stack(xs).mean(0))
        torch.testing.assert_close(my, torch.stack(ys).mean(0))
        op.samples.clear()
        op.sample_count = 0
        op.record_sample(xs[0], ys[0])
        mx1, my1 = op.sample_matrices()
        torch.testing.assert_close(mx1, xs[0])
        torch.testing.assert_close(my1, ys[0])



@torch.no_grad()
def test_field_pool_nograd_and_core_match_reference():
    from Symbols import FieldPi, _field_pool_core

    torch.manual_seed(0)
    # Large enough width/activity to exercise tiling in _pool_field_nograd.
    codes = torch.rand(16, 4, 256)
    lanes = torch.rand(16, 4, 20, 2)
    ref = 1 - (1 - lanes.clamp(0, 1).unsqueeze(-1) * codes.clamp(0, 1)[:, :, None, None, :]).prod(0)
    torch.testing.assert_close(_field_pool_core(codes, lanes), ref, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(FieldPi.field(codes, lanes), ref, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(FieldPi.field(codes, lanes, pool=_field_pool_core), ref, rtol=1e-5, atol=1e-5)


@torch.no_grad()
def test_sparse_pi_eval_core_matches_operator_forward_product():
    from Layers import membership_log
    from SigmaPiOperator import Operator
    from SparseGraph import _pi_eval_core

    torch.manual_seed(1)
    # Mix of zeros, fractional, and mandatory (>= 1.0) nonnegative exponents.
    fixed = torch.zeros(4, 12)
    fixed[0, [0, 3]] = torch.tensor([1.0, 0.5])
    fixed[1, [1, 5, 7]] = torch.tensor([1.0, 1.0, 0.25])
    fixed[2, [2, 4]] = torch.tensor([0.75, 0.5])
    fixed[3, [6, 9]] = torch.tensor([1.0, 0.3])
    pool = (torch.rand(3, 12) * 1.3).masked_fill(torch.rand(3, 12) < 0.4, 0.0)
    op = Operator(torch.cat((fixed, pool)), torch.arange(7), narrow=4, record=True, chart='pi', nonneg=True)
    field = torch.rand(2, 5, 2, 12).masked_fill(torch.rand(2, 5, 2, 12) < 0.2, 0.0)

    x = field.movedim(-1, 0).float()
    logs_base = membership_log(x)
    exact = torch.where(x > 0, x, 1.).log()
    logs_pair = torch.stack((exact, logs_base), 1)
    y_ref = op.forward(logs_pair)
    y_ref = torch.cat((y_ref[:4, 0], y_ref[4:, 1]))
    ref = op.product(y_ref, x).to(field.dtype)

    for chart in (None, membership_log(field.float())):
        out, xm, ym = _pi_eval_core(
            field, op.weight[op.narrow:], op.indices, op.weights,
            op._pool_sign, op._pool_mandatory, chart, True)
        torch.testing.assert_close(out, ref, rtol=1e-5, atol=1e-5)
        assert xm is not None and ym is not None and xm.shape == (12, 2) and ym.shape == (7, 2)

    # Wide-only (narrow == 0) and narrow-only (wide == 0) edge cases.
    out_w, _, _ = _pi_eval_core(
        field, op.weight[op.narrow:], op.indices[:0], op.weights[:0],
        op._pool_sign, op._pool_mandatory, None, False)
    torch.testing.assert_close(out_w, ref[4:], rtol=1e-5, atol=1e-5)
    out_n, _, _ = _pi_eval_core(
        field, op.weight[:0], op.indices, op.weights,
        op._pool_sign[:0], op._pool_mandatory[:0], None, False)
    torch.testing.assert_close(out_n, ref[:4], rtol=1e-5, atol=1e-5)


@torch.no_grad()
def test_sparse_window_core_matches_reference():
    import torch.nn.functional as F
    from SigmaPiOperator import paired
    from SparseGraph import _window_core

    torch.manual_seed(2)
    P, B, L, N, S = 6, 3, 5, 4, 3
    stated = torch.rand(P, B, L, 2)
    y = torch.rand(N, B, L, 2)
    replace = torch.tensor([0, 2, 6, 6], dtype=torch.long)
    gain = torch.tensor([0.3, 0.7], dtype=torch.float32)
    current_weight = torch.randn(5, P + N)
    suffix_weight = torch.randn(5, S)
    suffix = torch.rand(S, B, 1, 2)
    slot_idx = torch.tensor([[0, 1, 2], [2, 3, 4], [4, 0, 1], [1, 2, 0]], dtype=torch.long)
    valid = torch.tensor([[True, True, False], [True, False, True], [True, True, True], [False, True, True]])

    padded = F.pad(stated, (0, 0, 0, 0, 0, 0, 0, 1))
    n = y.size(0) - gain.size(0)
    dense = torch.lerp(y[n:], padded.index_select(0, replace[n:]), gain[:, None, None, None])
    y_mix = torch.cat((y[:n], dense))
    current = torch.cat((padded.index_fill(0, replace, 0.)[:-1], y_mix))
    total = paired(current_weight, current.float()) + paired(suffix_weight, suffix.float())
    ref = total[slot_idx, torch.arange(B)[None]] * valid[..., None, None]

    got, mean, y_mean = _window_core(
        stated, y, replace, gain, current_weight, suffix_weight, suffix, slot_idx, valid)
    torch.testing.assert_close(got, ref.to(stated), rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(mean, current.flatten(1, 2).mean(1), rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(y_mean, total.flatten(1, 2).mean(1), rtol=1e-5, atol=1e-5)


if __name__ == '__main__':
    # Optional offline lowering check on hosts with the ExecuTorch toolchain.
    from executorch import exir
    from executorch.backends.mlx.partitioner import MLXPartitioner
    edge = exir.to_edge_transform_and_lower(export_functional_pump(), partitioner=[MLXPartitioner()])
    calls = [str(node.target) for node in edge.exported_program().graph.nodes if node.op == 'call_function']
    delegates = sum('executorch_call_delegate' in op for op in calls)
    remaining = [op for op in calls if 'executorch_call_delegate' not in op]
    print('MLX partitions', delegates, 'remaining calls', remaining)
    assert delegates == 1
    assert all('getitem' in op for op in remaining)
    print('Serialized program bytes', len(edge.to_executorch().buffer))


def test_cost_critic_add_train_drop_not(monkeypatch):
    from AttentionNetwork import OperatorCritic
    from LocalLearning import LocalTrainingStep
    from ViterbiCredit import CostTape
    from types import SimpleNamespace
    forbid(monkeypatch)
    state = torch.randn(7, 131)
    old = OperatorCritic(('enqueue', 'done'), state.size(1), normalized=False)
    old.cost_sigma.normal_()
    old.bias.uniform_()
    old.coverage.uniform_()
    expected = old(state)
    expanded = OperatorCritic(('done', 'NOT', 'enqueue'), state.size(1), normalized=False)
    expanded.load_state_dict(old.state_dict())
    assert expanded(state)[:, 1].eq(0).all()

    def unchanged(model):
        rows = [model.names.index(k) for k in old.names]
        for k in ('cost_pi', 'cost_sigma', 'bias', 'coverage'):
            assert torch.equal(getattr(model, k)[rows], getattr(old, k))
        assert torch.equal(model(state)[:, rows], expected)

    unchanged(expanded)
    tape = CostTape.empty(state, 2, len(state), state.size(1))
    action = torch.ones(len(state), dtype=torch.long)
    tape = tape.record(torch.tensor([0]), state, action, state[:, 0], action-1, action.bool(), -action)
    learner = LocalTrainingStep(.04)
    network = SimpleNamespace(critic=expanded, write=None)
    for _ in range(2):
        learner.cost_credit(network, tape, torch.full_like(tape.cost, .3))
        learner.publish_offline()
        unchanged(expanded)
    assert expanded.coverage[1] == 2 * len(state)
    assert expanded(state)[:, 1].ne(0).all()
    restored = OperatorCritic(old.names[:-1], state.size(1), normalized=False)
    restored.load_state_dict(expanded.state_dict())
    unchanged(restored)


def test_cost_critic_phase_xor():
    from AttentionNetwork import OperatorCritic
    from Proprioception import control_phase
    model = OperatorCritic(('enqueue',), 11, normalized=False)
    # A quadratic product and a linear product straddle the mixed phases.
    model.cost_pi.zero_()
    model.cost_pi[:, 0, -3:-1] = 2
    model.cost_pi[:, 1, -3:-1] = 1
    model.cost_sigma[0, 0, :2] = torch.tensor([-1., .55])
    model.bias[0, 1] = .005
    live = torch.ones(4, 2, dtype=torch.bool)
    accepted = torch.tensor([[1, 0], [1, 0], [0, 0], [0, 0]], dtype=torch.bool)
    pending = torch.tensor([False, True, False, True])
    phase = control_phase(live, accepted, live.any(1), pending, None)
    shared = torch.rand(1, 8).expand(4, -1)
    q = model(torch.cat((shared, phase), 1))
    assert torch.equal(q.argmin(1), torch.tensor([0, 1, 1, 0]))
    assert (q[:, 0] != q[:, 1]).all()


def test_cost_critic_first_encounter_and_packed_cut():
    from ViterbiCredit import CostTape
    from AttentionNetwork import OperatorCritic
    from LocalLearning import LocalTrainingStep
    from types import SimpleNamespace
    x = torch.rand(2, 9)
    tape = CostTape.empty(x, 5, 4, 9)
    for t in range(4):
        tape = tape.record(torch.tensor([t, t % 2]), x, torch.tensor([t, 0]), torch.zeros(2),
                           torch.tensor([0, t // 2]), torch.ones(2, dtype=torch.bool), torch.tensor([-1, -1]))
    result = tape.returns(torch.tensor([[1., 0.], [.25, .5]]), 4, .25)
    torch.testing.assert_close(result[:4, 0], torch.full((4,), .4))
    torch.testing.assert_close(result[:2, 1], torch.full((2,), .1))
    torch.testing.assert_close(result[:2, 3], torch.full((2,), .2))
    assert not result[~tape.active].any()
    network = SimpleNamespace(critic=OperatorCritic(('a', 'b', 'c'), 9), write=None)
    step = LocalTrainingStep(.01)
    step.cost_credit(network, tape, result)
    step.publish_offline()
    assert (network.critic(x)[0] > 0).all()
    q = torch.tensor([[.3, -.4, .6]]).expand(4, -1)
    cut = tape.returns(torch.zeros(2), 4, .25, successor=(
        q, q >= 0, torch.tensor([0, 1, 1, 1])))
    torch.testing.assert_close(cut[0], torch.tensor([.3, 0., 0., .3]))
    assert tape._replace(cost=torch.ones_like(tape.cost)).returns(torch.ones(2), 4, .25).amax() <= .8


def test_cost_critic_fullgraph_and_mlx():
    import importlib.util
    from AttentionNetwork import OperatorCritic

    from LocalLearning import cost_proposals
    from ViterbiCredit import CostTape

    class Flush(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.head = OperatorCritic(('enqueue', 'done'), 13)
            self.head.cost_sigma.normal_()

        def forward(self, state, action, goal, active):
            q = self.head(state)
            tape = CostTape(state[:, None], action[:, None], goal[:, None],
                            torch.zeros_like(action[:, None]), active[:, None],
                            torch.full_like(action[:, None], -1))
            target = tape.returns(goal[:1], 4, .25)
            buffers = tuple(torch.zeros_like(p) for p in
                            (self.head.cost_pi, self.head.cost_sigma, self.head.bias))
            coverage, dx = cost_proposals(self.head, tape, target, buffers)
            return q, coverage, dx, *buffers

    model = Flush()
    action = torch.tensor([1, 1, 2, -1])
    args = (torch.randn(4, 13), action, torch.rand(4) * .8, action >= 0)
    expected = model(*args)
    assert all(torch.isfinite(x).all() for x in expected)
    assert not expected[2][-1].any()
    assert all(not x[0].any() for x in expected[3:])
    compiled = torch.compile(model, backend='eager', fullgraph=True)
    torch.testing.assert_close(compiled(*args), expected)
    program = torch.export.export(model, args)
    torch.testing.assert_close(program.module()(*args), expected)
    if importlib.util.find_spec('executorch') is not None:
        from executorch import exir
        from executorch.backends.mlx.partitioner import MLXPartitioner
        edge = exir.to_edge_transform_and_lower(program, partitioner=[MLXPartitioner()])
        calls = [str(n.target) for n in edge.exported_program().graph.nodes if n.op == 'call_function']
        assert [op for op in calls if 'getitem' not in op and 'executorch_call_delegate' not in op] == []
        assert sum('executorch_call_delegate' in op for op in calls) == 1
        assert len(edge.to_executorch().buffer) > 0


@pytest.mark.parametrize('hidden', (8, 16))
def test_cost_critic_log_inverse(hidden):
    from AttentionNetwork import OperatorCritic
    from SigmaPiOperator import cost_pi_inverse
    w = OperatorCritic(('enqueue', 'done'), 131, hidden).cost_pi
    bank = torch.cat((w, torch.zeros_like(w[:1])))
    inverse = cost_pi_inverse(bank)
    torch.testing.assert_close(w @ inverse[:-1], torch.eye(hidden).expand(len(w), -1, -1))
    assert not inverse[-1].any()


def test_persistent_predictor_frames_train_reload_and_replay_without_decomposition(monkeypatch):
    import SigmaPiOperator as maps
    from SigmaPi4 import SigmaPi4Layer
    from LocalLearning import LocalLearningSession, LocalTrainingStep
    from HostReads import HostReads, accelerator_rules

    layer = SigmaPi4Layer(4, 4, 3, ergodic=False)
    session = LocalLearningSession(layer, .02)
    forbid(monkeypatch)
    def forbidden(*args, **kwargs):
        raise AssertionError("unexpected decomposition after import")
    monkeypatch.setattr(maps, 'factors', forbidden)
    x = torch.rand(5, 2, 4).clamp_min(.1)
    initial = layer(x).clone()
    for _ in range(3):
        session.clear()
        with accelerator_rules(), HostReads() as census:
            teach(layer, x, torch.full_like(initial, .02), session.q)
        census.assert_boundary()
        session.commit()
    assert not torch.equal(initial, layer(x))
    for child in (layer.pi, layer.sigma):
        u, s, v = maps.frame_of(child)
        torch.testing.assert_close(u.T @ u, torch.eye(len(s)))
        torch.testing.assert_close(v.T @ v, torch.eye(len(s)))
        # The signed frame is the raw parameter. Both dense layers now
        # publish its independent nonnegative literal magnitudes.
        raw = child.raw[0].T if child is layer.pi else child.weight
        torch.testing.assert_close(raw, (u * s) @ v.T)
        torch.testing.assert_close(child.coefficients(), raw.abs())
    # A restored frame survives another binding. Replay updates the
    # actual frame as well as its dense checkpoint compatibility view.
    restored = SigmaPi4Layer(4, 4, 3, ergodic=False)
    restored.load_state_dict(layer.state_dict())
    session = LocalLearningSession(restored, .02)
    torch.testing.assert_close(restored(x), layer(x))
    step = LocalTrainingStep(.01)
    teach(restored, x, torch.full_like(initial, .03), step.expectation)
    step.publish_offline(session)
    assert not torch.equal(restored(x), layer(x))
    before = restored(x).clone()
    restored.sigma.weight.zero_()
    restored.sigma.__dict__.pop('_published', None)
    torch.testing.assert_close(restored(x), before)


def test_projected_row_inverse_matches_small_references():
    from SigmaPiOperator import row_inverse
    from HostReads import HostReads, accelerator_rules
    for w in (torch.tensor([[1., 2., 0., 0.], [2., 4., 0., 0.], [0., 1., 3., 0.]]),
              torch.tensor([[1., 0.], [0., 0.], [1., 1.]]),
              torch.zeros(3, 6), torch.diag(torch.tensor([1., 2.**-18]))):
        with accelerator_rules(), HostReads() as census:
            actual = row_inverse(w)
        census.assert_boundary()
        torch.testing.assert_close(actual, torch.linalg.pinv(w, rtol=2.**-12, atol=2.**-20))


def test_audit_rejects_jacobi_between_batches(monkeypatch):
    import pytest
    from Models import BasicModel
    from SigmaPiOperator import factors
    from probe_brick_host_boundary import decomposition_audit
    monkeypatch.setattr(BasicModel, 'runBatch', lambda model: None)
    with pytest.raises(AssertionError, match="1 Jacobi"):
        with decomposition_audit():
            factors(torch.eye(2))
            BasicModel.runBatch(None)
            factors(torch.eye(2))
            BasicModel.runBatch(None)


def test_zero_gain_off_diagonal_credit_rotates_without_a_solve():
    from SigmaPiOperator import advance_frame, materialize
    frame = (torch.eye(2), torch.zeros(2), torch.eye(2))
    change = torch.tensor([[0., .1], [.1, 0.]])
    after = advance_frame(frame, change)
    assert (materialize(after) - change).norm() < change.norm()
    for q in (after[0], after[2]):
        torch.testing.assert_close(q.T @ q, torch.eye(2))


def test_local_admission_rotates_reserved_rows_and_is_transactional(monkeypatch):
    import SigmaPiOperator as maps
    from LocalLearning import LocalLearningSession
    from SigmaPi4 import SparseSigma4
    from SparseGraph import Sigma, reserve, adopt
    layer = SparseSigma4(8, 3, 2, n_candidates=2)
    layer.negation.scale = 0.
    layer.seat_candidates(0, 0)
    layer.full_start = 0
    reserve(layer, 2, 1)
    with torch.no_grad():
        layer.candidate_weight.zero_()
        layer.candidate_against.zero_()
        layer.candidate_weight[0, 3] = 1.
        layer.rf_previous[0, -1] = 3
        layer.rf_stability[0] = 1
    LocalLearningSession(layer, .01)
    frozen = [p.clone() for p in maps.frame_of(layer)]
    def forbidden(*args, **kwargs):
        raise AssertionError("admission refactored the bank")
    monkeypatch.setattr(maps, 'factors', forbidden)
    bank = Sigma(layer)
    bank.op.record_sample(torch.zeros(8, 1), torch.tensor([[0.], [1.], [0.]]))
    staged = {}
    adopt([bank], .1, updates=staged)
    assert not layer.rf_live.any()
    assert staged[layer.rf_live].all()
    for current, before in zip(maps.frame_of(layer), frozen):
        assert torch.equal(current, before)
    u, s, v = (staged[p] for p in maps.frame_of(layer))
    torch.testing.assert_close(u.T @ u, torch.eye(len(s)))
    assert u[0].abs().sum() > 0
    assert 0 < u[1].abs().sum() < .01
    for p, value in staged.items():
        p.copy_(value)
    bank = Sigma(layer)
    assert bank.op.weight[0, 3] > 0
    torch.testing.assert_close(bank.op.M, torch.linalg.pinv(bank.op.weight))


def test_retired_training_selector_rejected_before_learning(tmp_path):
    from pathlib import Path
    from Models import BaseModel
    from data import Data
    from LocalLearning import enable_local_learning
    from xml.etree import ElementTree as ET
    xml = ET.parse(Path(__file__).resolve().parents[1] / 'data/XOR_exact.xml')
    ET.SubElement(xml.find('architecture/training'), 'noBackprop').text = 'false'
    recipe = tmp_path / 'legacy.xml'
    xml.write(recipe)
    with pytest.raises(ValueError, match='noBackprop=false is retired'):
        enable_local_learning(xml.find('architecture'))
    with pytest.raises(ValueError, match='noBackprop=false is retired'):
        BaseModel.from_config(str(recipe), data=Data())


def test_empty_routed_group_teaches_neither_edges_nor_bias():
    from SigmaPi4 import SigmaPi4Layer
    stage = SigmaPi4Layer(3, 3, 3, ergodic=False)
    submitted = []
    x = torch.empty(0, 2, 3)
    correction = teach(stage, x, torch.empty_like(x), lambda *args: submitted.append(args))
    assert correction.shape == x.shape
    assert not submitted
