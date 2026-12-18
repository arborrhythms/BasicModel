"""Learning in a forward-only brick."""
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


def test_paired_log_inverse_caches_both_maps_and_retracts_nulls():
    from SigmaPi4 import Pi4
    pi = Pi4(3, 2, free=True)
    with torch.no_grad():
        pi.raw.copy_(torch.tensor([[[.6, -.1], [-.2, .5], [0., 0.]]]))
        x = torch.tensor([[[.6, .3, .2], [.6, .8, .4]]])
        z = pi.reverse(pi(x))
        torch.testing.assert_close(z[..., :2], x[..., :2])
        assert not z[..., 2].any()
        cached = pi.operator()._absolute_inverse
        pi.reverse(pi(x))
        assert pi.operator()._absolute_inverse is cached
        pi.raw.zero_()
        assert not pi.reverse(pi(x)).any()
        assert pi.operator()._absolute_inverse is not cached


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
    monkeypatch.setattr(torch.optim.Optimizer, '__init__', forbidden)


def config(tmp_path, name):
    from pathlib import Path
    from xml.etree import ElementTree as ET
    xml = ET.parse(Path(__file__).resolve().parents[1] / 'data' / name)
    from LocalLearning import enable_local_learning
    enable_local_learning(xml.find('architecture'))
    path = tmp_path / name
    xml.write(path)
    return str(path)


def test_math_chain_local_brick(monkeypatch, tmp_path):
    from Models import BaseModel
    from data import Data
    from HostReads import accelerator_rules
    from test_item10_sentence_bricks import _install_space_cut
    from LocalLearning import LocalLearningSession
    forbid(monkeypatch)
    data = Data()
    data.load('math_chain')
    data.refresh_math_chain(answer_line=False)
    model, _ = BaseModel.from_config(config(tmp_path, 'BasicModel_dev4096.xml'), data=data)
    try:
        model._batch_size_calibrated = True
        model._install_unit_span_fn()
        _install_space_cut(monkeypatch, model)
        opt = model.getOptimizer()
        assert isinstance(opt, LocalLearningSession)
        assert not any(p.requires_grad for p in model.parameters())
        head = model.attention_network.op_head.stages[-1].sigma.weight
        before = head.clone()
        with accelerator_rules(), torch.no_grad():
            model.runEpoch(optimizer=opt, batchSize=2, max_batches=1)
        assert not torch.equal(before, head)
        assert model.attention_network.action_coverage.sum() > 0
        import pytest
        from Meaning import require_sentence_tensor
        original = model._commit_sentence
        def reject(*args, **kwargs):
            require_sentence_tensor(torch.tensor([True, False]), 'injected', streams=True)
            return original(*args, **kwargs)
        monkeypatch.setattr(model, '_commit_sentence', reject)
        frozen = {k: v.clone() for k, v in model.named_parameters()}
        coverage = model.attention_network.action_coverage.clone()
        frames = {b: b.clone() for name, b in model.named_buffers()
                  if name.endswith(('._local_u', '._local_s', '._local_v'))}
        assert frames
        with pytest.raises(ValueError, match='injected'), accelerator_rules(), torch.no_grad():
            model.runEpoch(optimizer=opt, batchSize=2, max_batches=1)
        assert torch.equal(coverage, model.attention_network.action_coverage)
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
        torch.testing.assert_close(child.coefficients(), (u * s) @ v.T)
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
