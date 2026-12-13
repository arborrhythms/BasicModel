"""Anonymous seats participate in ordinary symbols before any admission."""
from pathlib import Path

import torch

from CandidateField import order_fields
from Models import BaseModel
from data import Data


def student():
    config = Path(__file__).resolve().parents[1] / 'data' / 'MM_early.xml'
    model, _ = BaseModel.from_config(str(config), data=Data())
    model._tensor_peer_while_eager = True
    return model


def test_each_candidate_has_one_local_seat_and_one_order():
    model = student()
    try:
        owner = model._concept_owner()
        store = owner._concept_allocator.layer(0)
        optimizer = model.getOptimizer()
        params = {id(p) for group in optimizer.param_groups for p in group['params']}
        for layer in model._active_candidate_layers(owner):
            seats = layer.candidate_seats
            assert len(seats) == len(set(seats.tolist())) == layer.n_candidates
            assert seats.min() >= layer.nOutput
        assert owner.order_zero.candidate_order == 0
        occupied = set(range(store.nOutput))
        for layer in (owner.order_zero, *store.orders, *store.field_pi):
            if not layer.n_candidates:
                continue
            assert occupied.isdisjoint(layer.candidate_seats.tolist())
            occupied.update(layer.candidate_seats.tolist())
        for sigma in (owner.order_zero, *store.orders):
            codes = store.sigma_seat_codes(sigma)
            assert codes.shape == (sigma.n_candidates, owner.outputShape[1])
            assert id(store.field_pi[sigma.candidate_order].anonymous_codes) in params
        for order, sigma in zip(store._order_of_sigma, store.orders, strict=True):
            assert sigma.candidate_order == order
            assert id(sigma.candidate_columns) in params
            pi = store.field_pi[order - 1]
            assert pi.candidate_order == order - 1
            assert id(pi.anonymous_codes) in params
        before = dict(store._tensor_row_keys)
        x = torch.rand(owner.order_zero.n_candidates, 2, 1, 2, requires_grad=True)
        levels = order_fields(owner, x)
        assert len(levels) == 1 + len(store.orders)
        assert before == store._tensor_row_keys
        for upper in levels[1:]:
            assert torch.isfinite(upper).all() and upper.abs().sum() > 0
        grads = torch.autograd.grad(levels[-1].sum(), (x, store.field_pi[0].candidate_weight,
                                                      store.orders[0].candidate_columns))
        assert all(torch.isfinite(g).all() and g.abs().sum() > 0 for g in grads)
        # Changing the field of a peer stream must leave this one alone.
        other = x.detach().clone()
        other[:, 1].uniform_()
        torch.testing.assert_close(order_fields(owner, other)[-1][:, 0], levels[-1][:, 0])
    finally:
        model.End()


def test_candidate_pi_geometry_and_sigma_columns_survive_reload(tmp_path):
    model = student()
    try:
        owner = model._concept_owner()
        store = owner._concept_allocator.layer(0)
        x = torch.rand(owner.order_zero.n_candidates, 1, 1, 2)
        with torch.no_grad():
            store.orders[0].candidate_columns.uniform_()
            store.field_pi[0].anonymous_codes.uniform_()
            expected = order_fields(owner, x)
            seated = [(sigma.candidate_seats.clone(), store.sigma_seat_codes(sigma).clone())
                      for sigma in (owner.order_zero, *store.orders)]
            model.save_weights(str(tmp_path / 'student.ckpt'))
    finally:
        model.End()
    fresh = student()
    try:
        assert fresh.load_weights(str(tmp_path / 'student.ckpt'), require_match=True)
        owner = fresh._concept_owner()
        store = owner._concept_allocator.layer(0)
        for sigma, (ids, codes) in zip((owner.order_zero, *store.orders), seated, strict=True):
            assert torch.equal(sigma.candidate_seats, ids)
            torch.testing.assert_close(store.sigma_seat_codes(sigma), codes)
        actual = order_fields(owner, x)
        for a, b in zip(actual, expected, strict=True):
            torch.testing.assert_close(a, b)
    finally:
        fresh.End()


def test_two_simultaneous_readings_activate_one_pi_in_a_changing_field():
    """The same Pi must see support from either reading in each stream."""
    from Understanding import ConceptualField
    model = student()
    try:
        owner = model._concept_owner()
        store = owner._concept_allocator.layer(0)
        pi = store.field_pi[0]
        count = owner.order_zero.n_candidates
        # Isolate one ordinary product with two coordinate factors. Vary all
        # other seats independently. This tests routing, not discovery.
        with torch.no_grad():
            pi.anonymous_codes[:, :2].zero_()
            pi.anonymous_codes[:2, :2].copy_(torch.eye(2))
            pi.candidate_weight[:3].zero_()
            pi.candidate_weight[:2, :2] = torch.eye(2)
            pi.candidate_weight[2, :2] = 1.
            # The first two symbols are recognized separately. The third
            # would falsely fire if we merged raw conceptual coordinates.
            joint = store.field_pi[1]
            joint.anonymous_codes[:, :2].zero_()
            joint.anonymous_codes[:2, :2].copy_(torch.eye(2))
            joint.candidate_weight[0].zero_()
            joint.candidate_weight[0, :2] = 1.
            for sigma in store.orders[:2]:
                sigma.candidate_columns.copy_(torch.eye(count))
        readings = torch.rand(count, 3, 2, 2)
        readings[:2].zero_()
        readings[0, :2, 0, 0] = .6
        readings[1, 1:, 1, 0] = .8
        blank = torch.zeros(3, 2, 2, dtype=torch.long)
        field = ConceptualField(torch.full((1,), -1), torch.zeros(1, 3, 2, 2),
                                blank, blank + torch.tensor([5, 6]), None)
        levels = order_fields(owner, readings.requires_grad_(), field=field)
        assert not levels[1][2, :, :, 0].any()
        response = levels[2][0, :, 0, 0]
        torch.testing.assert_close(response, torch.tensor([0., .48, 0.]))
        gradient, = torch.autograd.grad(response.sum(), readings)
        assert gradient[0, 1, 0, 0] > 0 and gradient[1, 1, 1, 0] > 0
        # Touching intervals, missing readings and empty intervals never join.
        for interval in ([6, 7], [-1, -1], [5, 5]):
            field.when[1, 1] = torch.tensor(interval)
            assert not order_fields(owner, readings, field=field)[2][0, :, :, 0].any()
        field.when[1] = torch.tensor([[4, 6], [5, 7]])
        overlapped = order_fields(owner, readings, field=field)[2]
        torch.testing.assert_close(overlapped[0, 1, :, 0], torch.tensor([0., .48]))
    finally:
        model.End()


def test_terminal_sigma_coordinates_participate_without_an_extra_order():
    from CandidateField import compose

    model = student()
    try:
        owner = model._concept_owner()
        store = owner._concept_allocator.layer(0)
        top = store.orders[-1]
        terminal = store.field_pi[top.candidate_order]
        assert terminal.n_candidates == 0
        # New feedback gains start silent. Exercise the learned path with
        # nonzero gains and a positive field, keeping the actual topology.
        with torch.no_grad():
            for pi in store.field_pi:
                if pi.n_candidates:
                    pi.candidate_gain.fill_(.5)
            top.candidate_gain.fill_(.5)
        x = torch.rand(owner.order_zero.n_candidates, 2, 1, 2)
        gradient, = torch.autograd.grad(compose(owner, x).sum(), terminal.anonymous_codes)
        assert torch.isfinite(gradient).all() and gradient.abs().sum() > 0
    finally:
        model.End()


def test_paired_lesson_word_and_intensity_reach_pi_on_the_same_tick(monkeypatch):
    import secrets
    import CandidateField
    from SyntheticMath import examples
    from pretrain_to_age import teach

    model = student()
    try:
        model.set_present(37)
        seen = []
        original = CandidateField.compose

        def capture(owner, values, *, field=None, reading=None):
            if field is not None and values is field.candidates:
                # The scalar occupies the final reading. A zero level
                # still supplies a place even though it has no value row.
                tick = model.present()
                assert int(owner._percept_delay_tick) == tick
                assert field.when.shape[1] >= 2
                assert field.when[0].tolist() == [[tick, tick + 1]] * field.when.shape[1]
                assert values[:, 0, :-1].any() and values[:, 0, -1].any()
                assert field.what.shape == (*field.when.shape[:2], owner.basic_percepts.width)
                assert field.what[:, :-1].any()
                seen.append(tick)
            return original(owner, values, field=field, reading=reading)

        monkeypatch.setattr(CandidateField, 'compose', capture)
        cases = examples('number names', 'train', secrets.randbits(63), 11, model.inputSpace.scene_shape)
        paired = [case for case in cases if case.task == 'paired word and feeling']
        assert len(paired) == 11
        teach(model, paired, model.getOptimizer())
        assert len(seen) == len(set(seen)) == 11
    finally:
        model.End()


def test_named_symbol_requires_a_common_instant_for_all_factors():
    from test_item17_symbols import _small_space
    cs, store, ids, (_, a, b, _, _) = _small_space()
    store.symbol_table.admit(a, ids[2], 1.)
    evidence = torch.zeros(2, 2, 3, 2)
    evidence[0, :, 0, 0] = .6
    evidence[1, :, 2, 0] = .8
    # A long middle reading overlaps both ends but cannot connect them.
    when = torch.tensor([[[1, 2], [1, 4], [2, 3]], [[1, 3], [1, 4], [2, 3]]])
    lanes, names = cs.symbol_lanes(evidence, torch.tensor([a, b]), when=when)
    torch.testing.assert_close(lanes[names == a][:, 0], torch.tensor([0., .48]))


def test_feedback_only_reaches_coincident_readings_and_trains_zero_gain():
    from CandidateField import compose
    from Understanding import ConceptualField
    model = student()
    try:
        owner = model._concept_owner()
        pi = owner._concept_allocator.layer(0).field_pi[0]
        x = torch.rand(owner.order_zero.n_candidates, 1, 3, 2, requires_grad=True)
        when = torch.tensor([[[1, 2], [1, 3], [2, 3]]])
        field = ConceptualField(torch.full((1,), -1), torch.zeros(1, 1, 3, 2),
                                torch.zeros_like(when) + torch.tensor([0, 1]), when, None)
        with torch.no_grad():
            pi.candidate_gain.zero_()
        gain, = torch.autograd.grad(compose(owner, x, field=field).sum(), pi.candidate_gain)
        assert torch.isfinite(gain).all() and gain.abs().sum() > 0
        with torch.no_grad():
            pi.candidate_gain.fill_(.5)
        response = compose(owner, x, field=field)
        gradient, = torch.autograd.grad(response[:, :, 0].sum(), x)
        assert not gradient[:, :, 2].any()
    finally:
        model.End()


def test_weaker_symbol_activation_contributes_only_during_overlap():
    from ConceptEvidence import coincidence, colocate
    when = torch.tensor([[[2, 4], [3, 4], [4, 5], [-1, -1]]])
    x = torch.tensor([[[[.6, 0.], [.2, 0.], [.9, 0.], [1., 1.]]]], requires_grad=True)
    joint = colocate(x, coincidence(when))
    torch.testing.assert_close(joint[0, 0, :, 0], torch.tensor([.6, .12, .9, 0.]))
    gradient, = torch.autograd.grad(joint[0, 0, 1, 0], x)
    torch.testing.assert_close(gradient[0, 0, :, 0], torch.tensor([.2, .6, 0., 0.]))


def test_percept_pi_multiplies_native_vectors_and_activation():
    from BasicPercepts import BasicPercepts
    from PerceptField import PerceptField
    from types import SimpleNamespace
    vectors = torch.tensor([[.5, .3, .8], [.4, .5, .1]], requires_grad=True)
    basic = SimpleNamespace(index=range(3), place_rows={}, conjunctions={2: (0, 1)},
                            code=lambda member: vectors[member])
    product = BasicPercepts.code(basic, 2)
    torch.testing.assert_close(product, torch.tensor([.2, .15, .08]))
    activity = torch.tensor([[[[.25, 0.]]]], requires_grad=True)
    reading = PerceptField((('bp', 2),), activity, activity, None, None, None,
                           codes=product[None])
    expected = torch.tensor([[[.05, .0375, .02]]])
    torch.testing.assert_close(reading.active_what(), expected)
    grad, act = torch.autograd.grad(reading.active_what().sum(), (vectors, activity))
    torch.testing.assert_close(grad, vectors.flip(0) * .25)
    torch.testing.assert_close(act.flatten(), torch.tensor([.43, 0.]))


def test_concept_pi_reads_native_what_place_and_time_as_separate_factors():
    from Understanding import ConceptualField
    model = student()
    try:
        owner = model._concept_owner()
        store = owner._concept_allocator.layer(0)
        pi = store.field_pi[0]
        width = owner.basic_percepts.width
        registry = owner.where_registry
        clock = width + registry.grid.shape[-1]
        where = registry.intervals('text', torch.tensor([[0], [1], [0]]))
        when = torch.tensor([[[1, 2]], [[1, 2]], [[100, 101]]])
        what = torch.zeros(3, 1, width)
        what[:, :, 0] = .4
        field = ConceptualField(torch.tensor([-1]), torch.zeros(1, 3, 1, 2),
                                where, when, None, what=what)
        x = torch.zeros(owner.order_zero.n_candidates, 3, 1, 2)
        x[0, :, 0, 0] = .5
        with torch.no_grad():
            pi.anonymous_codes[:, 0].zero_()
            pi.candidate_weight[:3].zero_()
            pi.candidate_weight[0, 0] = 1
            pi.candidate_weight[1, width + 2] = 1
            pi.candidate_weight[2, clock + 2] = 1
            store.orders[0].candidate_columns.copy_(torch.eye(len(x)))
        y = order_fields(owner, x, field=field)[1][:3, :, 0, 0]
        torch.testing.assert_close(y[0], torch.full((3,), .2))
        torch.testing.assert_close(y[1], registry.band(where[:, 0, 0])[:, 2] * .5)
        torch.testing.assert_close(y[2], model.when_encoding.encode(when[:, 0, 0])[:, 2] * .5)
        assert y[1, 0] != y[1, 1] and y[2, 0] != y[2, 2]
    finally:
        model.End()
