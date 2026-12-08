"""Targeted tests for the Item 1.3 prototype (doc/extend_proposal.md).

No test pins a random seed in order to pass (todo.md standing rule).
"""

import torch

from ExtendPrototype import (
    DYNAMIC_SLICE,
    FEATURE_INDEX,
    HI,
    INTRINSIC_SLICE,
    INTRANSITIVE_VERBS,
    KIND_INDEX,
    LO,
    ChartActionVerbOp,
    ConceptualWorld,
    ModifierOp,
    NotOp,
    PiNotSigmaHierarchy,
    TransitiveVerbOp,
    compare_separate_vs_superposed,
    feature_sign_accuracy,
    flat_superpose_extend,
    run_unified_operation_mux_experiment,
    train_hierarchy,
    train_intransitive_verbs,
    train_modifier_fast,
    train_temporal_verb_extension,
    train_transitive_chase,
)


def test_running_unicorn_is_held_out_of_both_hierarchy_and_verb_training():
    world = ConceptualWorld()
    data = world.build_dataset(held_out_noun='unicorn', held_out_verbs=INTRANSITIVE_VERBS)
    labels = data['hierarchy_labels']
    assert ('unicorn', 'rest_before') in labels
    assert ('unicorn', 'run') not in labels
    target = world.basic_state('unicorn', 'run')
    assert not (data['hierarchy_basic'] == target).flatten(1).all(1).any()
    training = data['verb_train']['run']
    assert all(noun != 'unicorn' for noun, *_ in training)
    assert len({noun for noun, *_ in training}) > 1
    held_out = data['verb_held_out']['run']
    assert held_out
    for noun, _, observed, _ in held_out:
        assert noun == 'unicorn'
        torch.testing.assert_close(observed, target)


def test_two_form_operator_contract_and_exact_inverses():
    hierarchy = PiNotSigmaHierarchy()
    verb_op = ChartActionVerbOp(hierarchy.n_concepts)
    trans_op = TransitiveVerbOp(hierarchy.n_concepts, hierarchy.roles)
    not_op = NotOp()
    mod_op = ModifierOp(hierarchy.n_concepts)

    for op in (verb_op, trans_op, not_op, mod_op):
        assert callable(getattr(op, 'compose', None))
        assert callable(getattr(op, 'generate', None))
        assert not hasattr(op, 'compose_extend')
        assert not hasattr(op, 'generate_extend')

    # Random non-identity parameters must remain exactly invertible
    with torch.no_grad():
        for op in (verb_op, mod_op, trans_op.agent_action, trans_op.patient_action):
            op.reflections.copy_(torch.randn_like(op.reflections))
            op.log_scale.copy_(torch.randn_like(op.log_scale) * 0.5)
            op.shift.copy_(torch.randn_like(op.shift) * 0.5)

    x = torch.empty(4, 2, hierarchy.n_concepts).uniform_(0.1, 0.9)
    y = torch.empty(4, 2, hierarchy.n_concepts).uniform_(0.1, 0.9)

    torch.testing.assert_close(verb_op.generate(verb_op.compose(x)), x, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(mod_op.generate(mod_op.compose(x)), x, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(not_op.generate(not_op.compose(x)), x, atol=1e-6, rtol=1e-6)

    rec_x, rec_y = trans_op.generate(trans_op.compose(x, y))
    torch.testing.assert_close(rec_x, x, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(rec_y, y, atol=1e-4, rtol=1e-4)


def test_held_out_unicorn_ran_extend_vs_nearest_row_ablation():
    world = ConceptualWorld()
    # Hold out unicorn from every intransitive verb (unicorn only seen at rest)
    hierarchy, data = train_hierarchy(world, held_out_noun='unicorn', held_out_verbs=INTRANSITIVE_VERBS)
    verb_ops = train_intransitive_verbs(hierarchy, world, data)

    with torch.no_grad():
        u_before = world.basic_state('unicorn', 'rest_before')
        u_run_target = world.basic_state('unicorn', 'run')
        u_before_pt, _ = hierarchy.encode(u_before)
        u_run_pt = verb_ops['run'].compose(u_before_pt)

        ext = hierarchy.extend(u_run_pt)
        nearest_ext = hierarchy.nearest_row_extend(u_run_pt)
        inv_ext = hierarchy.extend(verb_ops['run'].generate(u_run_pt))

    # Dynamic changed features match held-out running unicorn
    assert feature_sign_accuracy(ext.basic, u_run_target, DYNAMIC_SLICE) == 1.0
    assert float((ext.basic - u_run_target).square().mean().item()) < 0.03

    # Persistent unicorn properties stay intact
    assert feature_sign_accuracy(ext.basic, u_run_target, INTRINSIC_SLICE) == 1.0
    assert float(ext.basic[0, FEATURE_INDEX['horn']].item()) > 0.75
    assert float(ext.basic[1, FEATURE_INDEX['horn']].item()) < 0.25
    assert float(ext.basic[0, FEATURE_INDEX['hooves']].item()) > 0.75
    assert float(ext.basic[0, FEATURE_INDEX['mane']].item()) > 0.75
    assert float(ext.basic[1, FEATURE_INDEX['wings']].item()) > 0.75

    # Higher-order kinds light up both participant type and event
    assert float(ext.kinds[0, KIND_INDEX['horned']].item()) > 0.75
    assert float(ext.kinds[0, KIND_INDEX['running_event']].item()) > 0.75

    # Beats nearest-row lookup decisively (nearest row loses either horn or running features)
    shared_mse = float((ext.basic - u_run_target).square().mean().item())
    nearest_mse = float((nearest_ext.basic - u_run_target).square().mean().item())
    assert shared_mse < nearest_mse
    assert feature_sign_accuracy(nearest_ext.basic, u_run_target) < 1.0

    # Inverse extension recovers unicorn before the verb
    assert float((inv_ext.basic - u_before).square().mean().item()) < 0.03
    assert feature_sign_accuracy(inv_ext.basic, u_before) == 1.0


def test_transitive_role_reversal_and_shared_extend_recovery():
    world = ConceptualWorld()
    hierarchy, data = train_hierarchy(
        world,
        held_out_noun='unicorn',
        held_out_verbs=('run',),
        held_out_transitive=(('dog', 'cat'), ('cat', 'dog')),
    )
    chase_op = train_transitive_chase(hierarchy, data)

    with torch.no_grad():
        dog_before = world.basic_state('dog', 'rest_before')
        cat_before = world.basic_state('cat', 'rest_before')
        dog_pt, _ = hierarchy.encode(dog_before)
        cat_pt, _ = hierarchy.encode(cat_before)

        e_dc = chase_op.compose(dog_pt, cat_pt)
        e_cd = chase_op.compose(cat_pt, dog_pt)
        ext_dc = hierarchy.extend(e_dc)
        ext_cd = hierarchy.extend(e_cd)

        rec_dog_1, rec_cat_1 = chase_op.generate(e_dc)
        rec_cat_2, rec_dog_2 = chase_op.generate(e_cd)

    # Distinguishable role-bound events
    assert feature_sign_accuracy(ext_dc.roles['agent'].basic, world.basic_state('dog', 'chase_agent')) == 1.0
    assert feature_sign_accuracy(ext_dc.roles['patient'].basic, world.basic_state('cat', 'chase_patient')) == 1.0
    assert feature_sign_accuracy(ext_cd.roles['agent'].basic, world.basic_state('cat', 'chase_agent')) == 1.0
    assert feature_sign_accuracy(ext_cd.roles['patient'].basic, world.basic_state('dog', 'chase_patient')) == 1.0

    # Whiskers flip cleanly between agent and patient across role reversal
    w_idx = FEATURE_INDEX['whiskers']
    assert float(ext_dc.roles['agent'].basic[0, w_idx].item()) < 0.25
    assert float(ext_dc.roles['patient'].basic[0, w_idx].item()) > 0.75
    assert float(ext_cd.roles['agent'].basic[0, w_idx].item()) > 0.75
    assert float(ext_cd.roles['patient'].basic[0, w_idx].item()) < 0.25

    # Inverse recovers exact operands in the right order
    assert feature_sign_accuracy(hierarchy.extend(rec_dog_1).basic, dog_before) == 1.0
    assert feature_sign_accuracy(hierarchy.extend(rec_cat_1).basic, cat_before) == 1.0
    assert feature_sign_accuracy(hierarchy.extend(rec_cat_2).basic, cat_before) == 1.0
    assert feature_sign_accuracy(hierarchy.extend(rec_dog_2).basic, dog_before) == 1.0


def test_temporal_pi_not_sigma_verb_extension_and_operator_chaining():
    world = ConceptualWorld()
    hierarchy, data = train_hierarchy(world, held_out_noun='unicorn', held_out_verbs=('run',))
    verb_ops = train_intransitive_verbs(hierarchy, world, data)
    temporal_ext = train_temporal_verb_extension(hierarchy, data)
    fast_op = train_modifier_fast(hierarchy, world, verb_ops['walk'])
    not_op = NotOp()

    with torch.no_grad():
        u_before_pt, _ = hierarchy.encode(world.basic_state('unicorn', 'rest_before'))
        u_run_pt = verb_ops['run'].compose(u_before_pt)
        logits = temporal_ext(u_before_pt, u_run_pt)
        assert INTRANSITIVE_VERBS[int(logits.argmax().item())] == 'run'

        # Modifier chaining: fast(walk(unicorn)) shifts speed_moderate -> speed_fast while keeping horn
        u_fast_walk_pt = fast_op.compose(verb_ops['walk'].compose(u_before_pt))
        u_fast_walk_ext = hierarchy.extend(u_fast_walk_pt)
        assert float(u_fast_walk_ext.basic[0, FEATURE_INDEX['horn']].item()) > 0.75
        assert float(u_fast_walk_ext.basic[0, FEATURE_INDEX['speed_fast']].item()) > 0.75

        # Negation operator flips for/against lanes cleanly
        u_not_ext = hierarchy.extend(not_op.compose(u_before_pt))
        assert float(u_not_ext.basic[1, FEATURE_INDEX['horn']].item()) > 0.75


def test_soft_superposition_agreement_and_crosstalk_avoidance():
    world = ConceptualWorld()
    res_opp = compare_separate_vs_superposed(
        world, candidate_verbs=('run', 'sleep'), held_out_noun='unicorn', batch_size=64, timing_steps=16
    )
    res_ovl = compare_separate_vs_superposed(
        world, candidate_verbs=('run', 'walk'), held_out_noun='unicorn', batch_size=64, timing_steps=16
    )

    for res in (res_opp, res_ovl):
        assert res['bound_sign_agree'] >= 0.98
        assert res['bound_mae'] < 0.08
        assert res['changed_sign_agree'] >= 0.95
        assert res['changed_mae'] < 0.10
        assert res['chooser_agree'] >= 0.95
        # Horn preserved in BOTH candidate selections on held-out unicorn
        assert all(val > 0.75 for val in res['unicorn_horn_sup'])

    # Soft superposition at one-hot alpha equals select() identically
    with torch.no_grad():
        u_pt, _ = res_opp['h1'].encode(world.basic_state('unicorn', 'rest_before').unsqueeze(0))
        shared = res_opp['sup_field'].open_pass(u_pt)
        sel_b, sel_k = res_opp['sup_field'].select(shared, [0, 1])
        onehot = torch.tensor([[1.0, 0.0]])
        sup_b, sup_k = res_opp['sup_field'].soft_superpose(shared, [0, 1], onehot)
        torch.testing.assert_close(sup_b, sel_b[0], atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(sup_k, sel_k[0], atol=1e-5, rtol=1e-5)

    # Naive flat superposition interferes on opposing features and cannot represent
    # both run and sleep from one activation, whereas select() recovers both.
    u_run = world.basic_state('unicorn', 'run')
    u_sleep = world.basic_state('unicorn', 'sleep')
    assert float((sel_b[0, 0] - u_run).square().mean().item()) < 0.03
    assert float((sel_b[1, 0] - u_sleep).square().mean().item()) < 0.03

    flat_b = res_opp['flat_superpose_basic']
    opposing_idx = [FEATURE_INDEX[name] for name in ('gait_stride', 'speed_fast', 'posture_upright', 'arousal_alert', 'resting_calm')]
    flat_polarity = (flat_b[0, opposing_idx] - flat_b[1, opposing_idx]).abs().mean().item()
    sel_polarity = (sel_b[:, 0, 0, opposing_idx] - sel_b[:, 0, 1, opposing_idx]).abs().mean().item()
    assert flat_polarity < sel_polarity
    flat_worst_mse = max(
        float((flat_b - u_run).square().mean().item()),
        float((flat_b - u_sleep).square().mean().item()),
    )
    assert flat_worst_mse > 0.10


def test_soft_superposition_training_update_convergence_and_timing():
    world = ConceptualWorld()
    res_k2 = compare_separate_vs_superposed(
        world, candidate_verbs=('run', 'sleep'), held_out_noun='unicorn', batch_size=64, timing_steps=32
    )
    res_k4 = compare_separate_vs_superposed(
        world, candidate_verbs=INTRANSITIVE_VERBS, held_out_noun='unicorn', batch_size=64, timing_steps=32
    )

    for res in (res_k2, res_k4):
        assert res['arm1_heldout_acc'] >= 0.95
        assert res['arm2_heldout_acc'] >= 0.95
        assert res['arm1_heldout_mse'] <= 0.02
        assert res['arm2_heldout_mse'] <= 0.02

    # At K=4 candidates, one shared Pi-Not-Sigma pass beats K separate passes in ms/step
    assert res_k4['arm2_ms_per_step'] < res_k4['arm1_ms_per_step']
    print(
        f"\n[Timing B=64] K=2: sep={res_k2['arm1_ms_per_step']:.2f}ms sup={res_k2['arm2_ms_per_step']:.2f}ms "
        f"({res_k2['step_speedup']:.2f}x) | "
        f"K=4: sep={res_k4['arm1_ms_per_step']:.2f}ms sup={res_k4['arm2_ms_per_step']:.2f}ms "
        f"({res_k4['step_speedup']:.2f}x)"
    )


def test_unified_operation_np_adj_vp_adv_and_mux():
    metrics = run_unified_operation_mux_experiment(verbose=False)

    # ADJ(NP) zero-shot on held-out horse -> unicorn and exact inverse back to horse
    assert metrics['adj_horned_horse_acc'] == 1.0
    assert metrics['adj_horned_horse_horn'] > 0.75
    assert metrics['adj_inverse_horse_acc'] == 1.0

    # ADV(VP) trained purely in T and applied before MUX on held-out unicorn
    assert metrics['adv_quickly_walk_acc'] == 1.0
    assert metrics['adv_quickly_walk_horn'] > 0.75
    assert metrics['adv_quickly_walk_fast'] > 0.75

    assert metrics['adv_slowly_run_acc'] == 1.0
    assert metrics['adv_slowly_run_horn'] > 0.75
    assert metrics['adv_slowly_run_mod'] > 0.75
    assert metrics['adv_slowly_run_fast'] < 0.25

    # Joint novel ADJ(NP) + ADV(VP) composition
    assert metrics['joint_hh_qw_acc'] == 1.0

    # Exact inverses inside T
    assert metrics['adv_inverse_walk_err'] < 1e-4
    assert metrics['adv_inverse_run_err'] < 1e-4


def test_mux_pi_not_sigma_affordance_gating_and_superposed_adv():
    metrics = run_unified_operation_mux_experiment(verbose=False)

    # Legged unicorn affords running; legless fish affords sleeping
    assert metrics['aff_unicorn_run'] > 0.75
    assert metrics['aff_fish_sleep'] > 0.75
    assert metrics['fish_sleep_calm'] > 0.75

    # Legless fish does NOT afford running or held-out leaping, suppressing gait_stride
    assert metrics['aff_fish_run'] < 0.25
    assert metrics['aff_fish_leap'] < 0.25
    assert metrics['fish_leap_gait'] < 0.40

    # Superposed ADV(VP) over ONE spatial descent matches individual MUX calls identically
    assert metrics['sup_max_diff'] < 1e-5


def test_atomic_only_regularization_and_temporal_identity():
    from ExtendPrototype import PiNotSigmaMux, PiNotSigmaStage, subspace_identity

    stage = PiNotSigmaStage(4, 4, 3)
    penalty = stage.l1_penalty()
    expected = stage.pi_l1() + (stage.sigma_for.weight.abs().mean() +
                                stage.sigma_against.weight.abs().mean()) / 8
    torch.testing.assert_close(penalty, expected)
    penalty.backward()
    assert all(torch.isfinite(p.grad).all() for p in (stage.pi.raw, stage.sigma_for.weight,
                                                       stage.sigma_against.weight))

    hierarchy = PiNotSigmaHierarchy()
    mux = PiNotSigmaMux(hierarchy)
    point = torch.rand(3, 2, hierarchy.n_concepts)
    expected = hierarchy.extend(point)
    identity = subspace_identity(mux.n_temporal, batch=(3,))
    with torch.no_grad():
        mux.replace_basic_head.normal_()
        mux.replace_kinds_head.normal_()
    single = mux.mux(point, identity)
    candidates = torch.stack((identity, torch.rand_like(identity)))
    many = mux.mux_superposed(point, candidates)
    for name in ('basic', 'kinds'):
        assert torch.equal(getattr(single, name), getattr(expected, name))
        assert torch.equal(getattr(many, name)[0], getattr(expected, name))


def test_fresh_points_descend_the_real_hierarchy_with_separate_bindings(monkeypatch):
    from FieldProjection import extend
    from test_cs_sparse_weights import _cs, _mint_row
    from symbol_fixtures import readable, weigh
    space = _cs(nS=64, order=2)
    first, second = [_mint_row(space, 0, cid) for cid in (9101, 9102)]
    a, b = [_mint_row(space, 1, cid) for cid in (9201, 9202)]
    readable(space, first, second, a, b)
    for higher, lower in ((a, first), (b, second)):
        weigh(space, space.add_concept_edge(higher, lower), 1.)
    codes = torch.zeros(space.nVectors, 2)
    codes[a, 0] = codes[b, 1] = 1.
    monkeypatch.setattr(space.similarity_codebook, 'lookup_rows', lambda rows: codes[rows])
    points = torch.tensor([[[.8, -.2], [.6, -.4]]], requires_grad=True)
    where = torch.tensor([[[2, 3], [5, 6]]])
    field = extend(space, points, order=1, where=where)
    def lanes(cid):
        return field.evidence[field.concept_ids.tolist().index(cid), 0]
    torch.testing.assert_close(lanes(9101)[:, 0], points[0, :, 0])
    torch.testing.assert_close(lanes(9102)[:, 1], -points[0, :, 1])
    torch.testing.assert_close(field.where, where)
    lanes(9101)[0, 0].backward()
    assert points.grad[0, 0, 0] > 0 and not points.grad[0, 1].any()


def test_parts_of_an_idea_include_both_sigma_members(monkeypatch):
    from FieldProjection import extend, parts
    from symbol_fixtures import only_stated, readable, weigh
    from test_cs_sparse_weights import _cs, _mint_row

    space = _cs(nS=64, order=2)
    first, second, also_held, unrelated = [_mint_row(space, 0, cid) for cid in (9101, 9102, 9103, 9104)]
    kind = _mint_row(space, 1, 9201)
    readable(space, first, second, also_held, unrelated, kind)
    for member, weight in ((first, 1.), (second, .5)):
        weigh(space, space.add_concept_edge(kind, member), weight)
    store = space._concept_allocator.layer(0)
    store.symbol_table.admit(second, 9103, 1.)
    only_stated(store, kind)

    codes = torch.zeros(space.nVectors, 2)
    codes[kind, 0] = 1.
    monkeypatch.setattr(space.similarity_codebook, 'lookup_rows', lambda rows: codes[rows])
    point = torch.tensor([1., 0.])
    below, _ = extend(space, point, order=1, with_wholes=True)
    for field in (below, parts(space, 9201)):
        lit = field.concept_ids[field.evidence[:, 0, 0, 0] > 0]
        assert set(lit.tolist()) == {9201, 9101, 9102, 9103}
        assert not field.evidence[..., 1].any()


def test_point_orders_in_a_batch_match_individual_extension(monkeypatch):
    from FieldProjection import extend
    from test_cs_sparse_weights import _cs, _mint_row
    from symbol_fixtures import readable, weigh
    space = _cs(nS=64, order=2)
    member = _mint_row(space, 0, 9101)
    kind = _mint_row(space, 1, 9201)
    readable(space, member, kind)
    weigh(space, space.add_concept_edge(kind, member), 1.)
    codes = torch.zeros(space.nVectors, 2)
    codes[member, 0] = codes[kind, 1] = 1.
    monkeypatch.setattr(space.similarity_codebook, 'lookup_rows', lambda rows: codes[rows])
    points = torch.tensor([[.8, -.4], [.3, -.7]])
    orders = torch.tensor([0, 1])
    field = extend(space, points, order=orders)
    assert field.evidence.shape[1:] == (2, 1, 2)
    for stream, point in enumerate(points):
        single = extend(space, point, order=orders[stream])
        torch.testing.assert_close(field.evidence[:, stream], single.evidence[:, 0])
    together = extend(space, points[None], order=orders)
    torch.testing.assert_close(together.evidence[:, 0], field.evidence[:, :, 0])


def test_extension_of_a_node_uses_its_identity_for_both_directions(monkeypatch):
    from FieldProjection import extend, parts, wholes
    from test_cs_sparse_weights import _cs, _mint_row
    from symbol_fixtures import readable, weigh
    space = _cs(nS=64, order=2)
    member = _mint_row(space, 0, 9101)
    kind = _mint_row(space, 1, 9201)
    other = _mint_row(space, 1, 9202)
    readable(space, member, kind, other)
    weigh(space, space.add_concept_edge(kind, member), 1.)

    def unexpected(*args):
        raise AssertionError('an identified node needs no point match')

    monkeypatch.setattr(space.similarity_codebook, 'lookup_rows', unexpected)
    below, above = extend(space, 9201, with_wholes=True)
    torch.testing.assert_close(below.evidence, parts(space, 9201).evidence)
    torch.testing.assert_close(above.evidence, wholes(space, 9201).evidence)
    assert below.evidence[below.concept_ids == 9101].amax() == 1
    assert below.evidence[below.concept_ids == 9202].amax() == 0
