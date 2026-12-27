"""Ordinary Pi and Sigma seats, with indexed or full receptive fields."""
from pathlib import Path
import secrets
import pytest

import torch
from Models import BaseModel
from data import Data


def student():
    config = Path(__file__).resolve().parents[1] / 'data' / 'MM_early.xml'
    model, _ = BaseModel.from_config(str(config), data=Data())
    model._tensor_peer_while_eager = True
    return model


def test_each_full_row_is_a_concept_and_has_a_principal_at_its_own_order():
    from CognitiveState import CognitiveState
    from Understanding import ConceptualField
    config = Path(__file__).resolve().parents[1] / 'data' / 'MM_early.xml'
    model, _ = BaseModel.from_config(str(config), data=Data())
    try:
        owner = model._concept_owner()
        assert model.shared_encoding.order_caps == tuple(w for w in owner._order_caps() if w)
        assert model.shared_encoding.fields_width == 4 * (owner.concept_dim + 1) * len(model.shared_encoding.order_caps)
        store = owner._concept_allocator.layer(0)
        params = {id(p) for group in model.getOptimizer().param_groups for p in group['params']}
        occupied = set()
        assert 'candidates' not in CognitiveState._fields
        assert 'candidates' not in ConceptualField.__dataclass_fields__
        for order, sigma in enumerate((owner.order_zero, *store.orders)):
            pi = store.field_pi[order]
            seats = sigma.candidate_seats
            lo, hi = owner.order_slice(order)
            assert len(seats) == len(set(seats.tolist())) == sigma.n_candidates
            assert lo <= seats.min() and seats.max() < hi
            assert occupied.isdisjoint(seats.tolist())
            occupied.update(seats.tolist())
            for seat in seats.tolist():
                identity = owner.concept_id_at_row(seat)
                assert identity is not None and store.symbol_table.of(identity) == seat
            assert id(sigma.candidate_weight) not in params
            assert sigma.candidate_weight.shape == (len(seats), sigma.nInput)
            if pi.n_candidates:
                assert torch.equal(pi.candidate_seats, seats)
                assert id(pi.candidate_weight) not in params
                assert pi.candidate_weight.shape == (len(seats), pi.nInput)
    finally:
        model.End()


def test_paired_lesson_updates_shared_placement_and_survives_reload(tmp_path, monkeypatch):
    from SyntheticMath import examples
    from Teacher import Teacher
    import IntuitionField
    model = student()
    try:
        owner = model._concept_owner()
        store = owner._concept_allocator.layer(0)
        geometry = owner.similarity_codebook.mereology
        seats = [sigma.candidate_seats.clone() for sigma in (owner.order_zero, *store.orders)]
        initial = geometry.placement.clone()
        names = dict(store._tensor_row_keys)
        seen = []
        original = IntuitionField.observed
        compose = owner._compose_at_rows
        muxed = []

        def inspect(*args, **kwargs):
            reading = kwargs.get('reading')
            where = getattr(reading, 'where', None)
            if where is not None and where.shape[1] > 1:
                # One reading of the opening holds the word and its feeling:
                # places of the text and a place of the scene (one intensity
                # modality; no second field is joined to the words').
                start, stop = where[0].unbind(-1)
                def inside(name):
                    lo, hi = model.where_registry.slices[name]
                    return bool(((start >= lo) & (stop <= hi) & (stop > start)).any())
                if inside('text') and inside('scene'):
                    muxed.append(model.present())
            return compose(*args, **kwargs)

        monkeypatch.setattr(owner, '_compose_at_rows', inspect)

        def capture(cs, field):
            knowing, rows = original(cs, field)
            if cs is owner and field.where.shape[1] > 1:
                tick = model.present()
                assert int(owner._percept_delay_tick) == tick
                assert field.when[0].tolist() == [[tick, tick + 1]] * field.when.shape[1]
                assert tick in muxed
                assert all(knowing[0, group].any() for group in seats)
                basic = field.evidence[torch.isin(rows.flatten(), seats[0])]
                assert basic[:, 0, :-1].any() and basic[:, 0, -1].any()
                seen.append(tick)
            return knowing, rows

        monkeypatch.setattr(IntuitionField, 'observed', capture)
        cases = examples('number names', 'train', secrets.randbits(63), 11, model.inputSpace.scene_shape)
        paired = [case for case in cases if case.task == 'paired word and feeling']
        assert len(paired) == 11
        # A word read beside its value. ``pretrain_to_age.teach`` declares
        # these names as definitions instead and reads no sentence (71f42c4683).
        Teacher.teach_stage(model, paired, model.getOptimizer())
        assert len(seen) == len(set(seen)) == 11
        assert names == store._tensor_row_keys
        for group in seats:
            assert geometry.placement_witnesses[group].gt(0).all()
            assert not torch.equal(initial[group], geometry.placement[group])
        held = geometry.placement.clone(), geometry.placement_witnesses.clone()
        model.save_weights(str(tmp_path / 'student.ckpt'))
        # Saving runs sleep replay. Compare against the actual post-replay
        # weights serialized by save_weights, including every candidate.
        weights = [layer.candidate_weight.detach().clone() for layer in model._active_candidate_layers(owner)]
    finally:
        model.End()
    fresh = student()
    try:
        assert fresh.load_weights(str(tmp_path / 'student.ckpt'), require_match=True)
        restored = fresh._concept_owner()
        bank = restored.similarity_codebook.mereology
        assert names == restored._concept_allocator.layer(0)._tensor_row_keys
        assert torch.equal(bank.placement, held[0]) and torch.equal(bank.placement_witnesses, held[1])
        for expected, layer in zip(weights, fresh._active_candidate_layers(restored), strict=True):
            assert torch.equal(expected, layer.candidate_weight)
    finally:
        fresh.End()


def test_full_and_indexed_pi_have_identical_values_and_credit():
    from Layers import OrderFieldPi
    pi = OrderFieldPi(3, 2, 1)
    pi.seat_candidates(0, 1)
    pi.full_start = 1
    with torch.no_grad():
        pi.coordinates[0, :2] = torch.tensor([0, 2])
        pi.exponents[0, :2] = torch.tensor([.4, 1.])
        pi.candidate_weight[0] = torch.tensor([.4, 0., 1.])
    x = torch.rand(2, 3, 2, 3, requires_grad=True)
    values, extra = pi(x, x.new_zeros(2, 2, 3, 2))
    assert extra is None
    torch.testing.assert_close(values[0], values[1])
    torch.testing.assert_close(values[1], x[..., 0].pow(.4) * x[..., 2])
    sparse, full = torch.autograd.grad(values.sum(), (pi.exponents, pi.candidate_weight))
    torch.testing.assert_close(sparse[0, :2], full[0, [0, 2]])
    assert full.abs().sum() > 0


def test_common_column_read_propagates_credit_across_orders_and_isolates_streams(monkeypatch):
    model = student()
    try:
        owner = model._concept_owner()
        store = owner._concept_allocator.layer(0)
        layers = (owner.order_zero, *store.orders)
        rows = torch.cat([layer.candidate_seats for layer in layers])
        caps = tuple(layer.n_candidates for layer in layers)
        x = torch.rand(5, 2, 1, 2, requires_grad=True)
        # A built model is off the tape (local learning). The read's own
        # derivative is taken here on a tape of this test's.
        for layer in (*layers, *store.field_pi):
            if layer.n_candidates:
                layer.candidate_weight.requires_grad_(True)
        def read(v):
            zero = owner.order_zero_field(v, range(5), layers[0].candidate_seats)
            return owner._compose_at_rows(zero, caps, rows, packed=True)[0]
        y = read(x)
        loss = y[-caps[-1]:, 0].square().sum()
        params = [layer.candidate_weight for layer in (*layers, *store.field_pi) if layer.n_candidates]
        dx, *gradients = torch.autograd.grad(loss, [x, *params])
        assert dx[:, 0].any() and not dx[:, 1].any()
        assert all(torch.isfinite(g).all() and g.abs().sum() > 0 for g in gradients)
        # Re-evaluate every source Pi at every target as an independent
        # reference for both forward values and credit to all orders.
        rung = owner._concept_rung_presence
        def independent(*args, **kwargs):
            kwargs.pop('ascent', None)
            return rung(*args, **kwargs)
        with monkeypatch.context() as patch:
            patch.setattr(owner, '_concept_rung_presence', independent)
            reference = read(x)
            torch.testing.assert_close(y, reference, rtol=0, atol=0)
            expected = torch.autograd.grad(reference[-caps[-1]:, 0].square().sum(), [x, *params])
            torch.testing.assert_close((dx, *gradients), expected)
        other = x.detach().clone()
        other[:, 1].uniform_()
        torch.testing.assert_close(y[:, 0], read(other)[:, 0])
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
    # Cross-modal / orthogonal constituent vectors stay intact on their own rows;
    # the basic conjunction carries activation only (a * b) rather than u odot v.
    vectors = torch.tensor([[.5, 0., .8], [0., .6, 0.]], requires_grad=True)
    basic = SimpleNamespace(index=range(3), place_rows={}, conjunctions={2: (0, 1)},
                            code=lambda member: vectors[member])
    conj_code = BasicPercepts.code(basic, 2)
    torch.testing.assert_close(conj_code, torch.zeros(3))
    activity = torch.tensor([[[[.5, 0.]]], [[[.4, 0.]]], [[[.2, 0.]]]], requires_grad=True)
    codes = torch.stack((vectors[0], vectors[1], conj_code))
    reading = PerceptField((('bp', 0), ('bp', 1), ('bp', 2)), activity, activity, None, None, None,
                           codes=codes)
    expected = torch.tensor([[[.25, .24, .40]]])
    torch.testing.assert_close(reading.active_what(), expected)
    grad, act = torch.autograd.grad(reading.active_what().sum(), (vectors, activity))
    assert (grad[0] > 0).all() and (grad[1] > 0).all()
    assert act[0, 0, 0, 0] > 0 and act[1, 0, 0, 0] > 0 and act[2, 0, 0, 0] == 0


def test_opening_mux_and_temporal_product_have_no_cross_time_gradient():
    from ConceptEvidence import coincidence, colocate, mux, placement
    from Understanding import ConceptualField
    model = student()
    try:
        owner = model._concept_owner()
        width = owner.basic_percepts.width
        registry = owner.where_registry
        where = registry.intervals('text', torch.tensor([[0, 1, 0]]))
        when = torch.tensor([[[1, 2], [1, 2], [100, 101]]])
        what = torch.zeros(1, 3, width)
        what[..., 0] = .4
        x = torch.full((1, 1, 3, 2), .5, requires_grad=True)
        field = ConceptualField(torch.tensor([-1]), x, where, when, None, what=what)
        pooled = torch.zeros(1, 3, 2, owner.outputShape[1])
        y = mux(pooled, x, placement(owner, field, x), width, sensory=True)
        torch.testing.assert_close(y[0, :, 0, 0], torch.full((3,), .2))
        # ``.where`` carries both corners of the region, then ``.when`` follows.
        place = registry.span_band(where[0])
        clock = width + place.shape[-1]
        assert place.shape[-1] == 2 * registry.grid.shape[-1]
        torch.testing.assert_close(y[0, :, 0, width:clock], (place * .5).to(y))
        time = model.when_encoding.encode(when[0, :, 0], when[0, :, 1])
        torch.testing.assert_close(y[0, :, 0, clock:clock + time.shape[-1]], (time * .5).to(y))
        pi = owner._concept_allocator.layer(0).field_pi[0]
        with torch.no_grad():
            pi.candidate_weight[0].zero_()
            pi.candidate_weight[0, 0] = 1.
        assert pi.activations
        # A Pi reads the concepts' activations, not the muxed wires.
        y = torch.nn.functional.pad(x[0][..., None], (0, pi.nInput - 1))
        stated = x.new_zeros(pi.nOutput, 1, 3, 2)
        # The products, before a normalized order divides them by its total.
        _, products = pi(y, stated, separate=True)
        expected = [.25, .25, .5]
        torch.testing.assert_close(colocate(products[:1], coincidence(when))[0, 0, :, 0], torch.tensor(expected))
        symbols, _ = pi(y, stated)
        response = colocate(symbols[pi.full_start:pi.full_start + 1], coincidence(when))
        gradient, = torch.autograd.grad(response[0, 0, 0, 0], x)
        assert gradient[0, 0, :2, 0].gt(0).all() and not gradient[:, :, 2].any()
    finally:
        model.End()


def test_upper_request_uses_full_and_indexed_symbol_columns():
    from Salience import descend_orders
    model = student()
    try:
        owner = model._concept_owner()
        store = owner._concept_allocator.layer(0)
        upper = store.orders[0]
        lower = owner.order_zero.candidate_start
        with torch.no_grad():
            upper.candidate_weight.zero_()
            upper.candidate_against.zero_()
            upper.candidate_weight[0, lower] = 1.
        request = torch.zeros(owner.nVectors, 1, 1, 2)
        request[upper.candidate_start, 0, 0, 0] = .6
        returned = descend_orders(owner, request)
        torch.testing.assert_close(returned[lower, 0, 0, 0], torch.tensor(.6))
        assert not returned[lower+1, 0].any()
    finally:
        model.End()


def test_shared_encoding_keeps_independent_sigma_coordinates_mass_and_credit():
    from LookNetwork import SharedEncoding
    bank = torch.nn.Module()
    bank.W = torch.tensor([[1., 0.], [0., 1.], [1., 0.], [0., 1.]])
    reader = SharedEncoding(4, concept_dim=2, codebook=bank, order_caps=(2, 0, 2))
    now = torch.rand(3, 4, 2, requires_grad=True)
    trace = torch.rand_like(now)
    result = reader.given(now, trace)
    assert result.shape == (3, reader.fields_width) == (3, 24)
    centers, masses = result[:, :16].reshape(3, 2, 2, 2, 2), result[:, 16:].reshape(3, 2, 2, 2)
    for slot, field in enumerate((now, trace)):
        for order, block in enumerate(field.split(2, dim=1)):
            mass = block.sum(1)
            torch.testing.assert_close(masses[:, slot, order], mass.log1p())
            torch.testing.assert_close(centers[:, slot, order],
                                       block.transpose(1, 2) / mass[..., None].clamp_min(1.))
    credit, = torch.autograd.grad(centers[:, 0, 1, :, 0].sum() + masses[:, 0, 1].sum(), now)
    assert not credit[:, :2].any() and credit[:, 2:].abs().sum() > 0
    # Missing upper rows and explicit zero evidence must agree.
    torch.testing.assert_close(reader.given(now[:, :2], trace[:, :2]),
                               reader.given(torch.nn.functional.pad(now[:, :2], (0, 0, 0, 2)),
                                            torch.nn.functional.pad(trace[:, :2], (0, 0, 0, 2))))
    # Rotate the upper basis by a quarter turn. Only its coordinates rotate.
    rotation = torch.tensor([[0., 1.], [-1., 0.]])
    bank.W[2:] = bank.W[2:] @ rotation
    rotated = reader.given(now, trace)
    expected = centers.detach().clone()
    expected[:, :, 1] = expected[:, :, 1] @ rotation
    torch.testing.assert_close(rotated[:, :16], expected.flatten(1))
    torch.testing.assert_close(rotated[:, 16:], result[:, 16:])


def test_probe_reads_the_pi_that_supplied_the_opening_sigma(tmp_path):
    from probe_symbol_colocation import opening, _State
    # The sums below are the Sigma's own output: the order's masked softmax
    # (``NormalizeConcepts``, default true since 208fc64bae) would share unit
    # mass across the active poles after it.
    config = tmp_path / 'literal.xml'
    xml = (Path(__file__).resolve().parents[1] / 'data' / 'MM_early.xml').read_text()
    config.write_text(xml.replace('<architecture>', '<architecture><NormalizeConcepts>false</NormalizeConcepts>', 1))
    model, _ = BaseModel.from_config(str(config), data=Data())
    model._tensor_peer_while_eager = True
    try:
        store = model._concept_owner()._concept_allocator.layer(0)
        sigma = store.orders[0]
        # Over normalized percepts the Sigma is the weighted sum itself.
        assert sigma.normalized and not sigma.nonlinear
        state = _State(model)
        for cue in ('three', dict(text='three', scalar=75/255)):
            observed = opening(model, state, cue)
            pi = observed['pi']
            # Two-channel non-negative (w⁺, w⁻) Sigma preserves both lanes without
            # subtracting for - against; bias sits on the for pole.
            w_pos = sigma.candidate_weight.clamp_min(0.)
            w_neg = sigma.candidate_against.clamp_min(0.)
            # Part 2 gates both lanes by concentration over the legal
            # source order, bias and delayed columns, before projection.
            lo, hi = sigma.source_range
            mass = w_pos + w_neg
            cols = torch.arange(mass.size(1), device=mass.device)
            mass = mass * (((cols >= lo) & (cols < hi)) | (cols >= sigma._bias_column))
            gate = sigma.cross_weight_gate(mass)
            w_pos, w_neg = w_pos * gate, w_neg * gate
            s_for = (torch.einsum('ij,jbk->ibk', w_pos[:, :len(pi)], pi[..., 0])
                     + torch.einsum('ij,jbk->ibk', w_neg[:, :len(pi)], pi[..., 1])
                     + w_pos[:, sigma._bias_column, None, None])
            s_against = (torch.einsum('ij,jbk->ibk', w_pos[:, :len(pi)], pi[..., 1])
                         + torch.einsum('ij,jbk->ibk', w_neg[:, :len(pi)], pi[..., 0])
                         + w_neg[:, sigma._bias_column, None, None])
            actual = observed['sigma'].narrow(0, sigma.full_start, sigma.n_candidates)
            torch.testing.assert_close(actual, torch.stack((s_for, s_against), -1))
    finally:
        model.End()
