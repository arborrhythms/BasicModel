"""Speculative learning belongs to one trial until the sentence chooses its rows."""
from types import SimpleNamespace

import pytest
import torch

import CandidateGrowth as growth


def test_provisional_sigma_serves_later_reads_without_registering_a_parameter():
    from test_item17_symbols import _small_space
    owner, store, ids, rows = _small_space()
    root, first, second, kind, _ = ids
    # Each concept is read through its own row's symbol.
    owner.kind_entry(kind, first)
    # The kind's entries are its order's Sigma's, whose storage is made once.
    weight = store.sigma_of(rows[3])[1].value
    optimizer = torch.optim.Adam([weight], lr=.01)
    edges = store._index.copy()
    sibling, discarded = growth.GrowthTrial(owner), growth.GrowthTrial(owner)
    with discarded.active():
        assert discarded.promote(kind, second) == rows[3]
        assert owner.reads_concept(rows[3], rows[2])
        projection = growth.visible_store(store)
        assert projection.nnz == store.nnz + 1
        local_cost = projection.values.square().sum()
        assert any(p is weight for p in store.parameters())
        assert not optimizer.state
    with sibling.active():
        assert not owner.reads_concept(rows[3], rows[2])
        assert growth.visible_store(store) is store
    assert store._index == edges and store.sigma_of(rows[3])[1].value is weight
    assert torch.equal(torch.autograd.grad(local_cost, weight)[0], 2 * weight)
    assert weight.grad is None
    assert optimizer.param_groups[0]['params'] == [weight]


def test_mixed_winners_replay_observations_in_look_then_stream_order(monkeypatch):
    from test_item17_symbols import _small_space
    owner, _, _, _ = _small_space()
    left, right = growth.GrowthTrial(owner), growth.GrowthTrial(owner)
    def observation(value):
        return ({value: .5}, {value: 1.}, [(value, .25)])
    left.looks = [{0: observation(1), 1: observation(2)}, {0: observation(3)}]
    right.looks = [{0: observation(4), 1: observation(5)}, {0: observation(6), 1: observation(7)}]
    actual = []
    monkeypatch.setattr(growth, 'pi_step', lambda owner, sentence: actual.append(('pi', sentence)))
    monkeypatch.setattr(growth, 'sigma_step', lambda owner, present, expected:
                        actual.append(('sigma', present, expected)))
    growth.GrowthTrial.commit([left, right], torch.tensor([1, 0]))
    assert actual == [event for cid in (4, 2, 6) for event in
                      [('pi', {cid: 1.}), ('sigma', {cid: .5}, [(cid, .25)])]]


@pytest.mark.parametrize('native', [False, True])
def test_published_pairs_cannot_be_renominated_by_later_winning_reads(native):
    from test_item17_symbols import _small_space
    baseline, _, names, _ = _small_space()
    owner, _, trial_names, _ = _small_space()
    assert names == trial_names
    _, left, right, first, second = names
    retained = growth.GrowthTrial(owner)
    first_read = {left: 1., right: 1.}
    next_read = {**first_read, first: 1., second: 1.}
    bound = torch.tensor(sorted(next_read))
    def observation(read):
        if native:
            values = torch.tensor([read.get(name, 0.) for name in bound.tolist()])
            read = (bound, values, torch.arange(len(bound)), len(bound))
        return read, read, []
    retained.looks = [{0: observation(first_read), 1: observation(next_read)} for _ in range(6)]
    for space in (baseline, owner):
        growth.matrices(space)
    for turn in retained.looks:
        for present, sentence, expected in turn.values():
            growth.pi_step(baseline, sentence)
            growth.sigma_step(baseline, present, expected)
    growth.GrowthTrial.commit([retained], [0, 0])
    assert growth.pair_rows(owner) == growth.pair_rows(baseline) == [(left, right), (first, second)]
    oracle = growth.matrices(baseline)['pi']
    actual = growth.matrices(owner)['pi']
    assert actual.counts() == oracle.counts()
    for name in actual.trial_columns:
        assert torch.equal(getattr(actual, name), getattr(oracle, name)), name


def test_trial_restores_on_error_and_retained_forecast_only_has_winner_gradients():
    from test_item17_symbols import _small_space
    owner, _, _, _ = _small_space()
    owner._expected_knowing = torch.zeros(2, 16, 2)
    from Memory import ModelState
    stm = ModelState()
    model = SimpleNamespace(conceptualSpace=SimpleNamespace(stm=SimpleNamespace(model_state=stm)))
    opening = owner._expected_knowing.clone()
    left, right = growth.GrowthTrial(owner), growth.GrowthTrial(owner)
    costs = [torch.tensor([2., 3.], requires_grad=True), torch.tensor([5., 7.], requires_grad=True)]
    for index, trial in enumerate((left, right)):
        with trial.active(model, 2):
            assert torch.equal(owner._expected_knowing, opening)
            owner._expected_knowing.fill_(index + 1)
            stm.look_costs = torch.stack((costs[index], torch.zeros_like(costs[index]))), torch.tensor([True, True])
        assert torch.equal(owner._expected_knowing, opening)
        assert stm.look_costs is None
    with pytest.raises(ValueError):
        with growth.GrowthTrial(owner).active(model, 2):
            owner._expected_knowing.fill_(99)
            raise ValueError
    assert torch.equal(owner._expected_knowing, opening)
    growth.GrowthTrial.keep_forecasts(model, (left, right), torch.tensor([1, 0]))
    assert torch.equal(owner._expected_knowing[:, 0, 0], torch.tensor([2., 1.]))
    from ConceptSpread import loss as forecast_loss
    loss = forecast_loss(model).sum()
    left_grad, right_grad = torch.autograd.grad(loss, costs)
    assert left_grad.tolist() == [0., 1.]
    assert right_grad.tolist() == [1., 0.]


def test_mixed_streams_read_their_own_promotions_and_compact_live_rows():
    from test_item17_symbols import _small_space
    from FieldProjection import close
    owner, store, ids, rows = _small_space()
    _, first, second, kind, _ = ids
    # Each concept is read through its own row's symbol.
    owner.kind_entry(kind, first)
    trial = growth.GrowthTrial(owner)
    trial.streams[1] = private = growth.GrowthTrial(owner)
    with private.active():
        private.promote(kind, second)
    evidence = torch.zeros(5, 3, 1, 2)
    evidence[2, :, 0, 0] = .7
    evidence.requires_grad_()
    with trial.active():
        visible = close(owner, rows, evidence)[3, :, 0, 0]
        live = torch.tensor([False, True, True])
        compact = growth.read_streams(owner, lambda: torch.full((2,), growth.visible_store(store).nnz),
                                      axis=0, live=live)
    with private.active():
        reference = close(owner, rows, evidence[:, 1:2])[3, 0, 0, 0]
    assert reference > 0
    assert visible.tolist() == [0., reference.item(), 0.]
    assert compact.tolist() == [store.nnz + 1, store.nnz]
    gradient, = torch.autograd.grad(visible.sum(), evidence)
    reference_gradient, = torch.autograd.grad(reference, evidence)
    assert reference_gradient[2, 1, 0, 0] > 0
    assert torch.equal(gradient[2], reference_gradient[2])


def test_rejected_trial_preserves_an_existing_adam_moment():
    from ConceptSpread import loss
    from test_item17_symbols import _small_space
    owner, _, _, _ = _small_space()
    owner._expected_knowing = torch.zeros(1, 16, 2)
    from Memory import ModelState
    stm = ModelState()
    model = SimpleNamespace(conceptualSpace=SimpleNamespace(stm=SimpleNamespace(model_state=stm)))
    kept, rejected = [torch.nn.Parameter(torch.ones(1)) for _ in range(2)]
    optimizer = torch.optim.Adam([kept, rejected], lr=.01)
    (kept + rejected).sum().backward()
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    before = [parameter.detach().clone() for parameter in (kept, rejected)]
    state = {key: value.clone() for key, value in optimizer.state[rejected].items()}
    assert state['exp_avg'].abs().sum() > 0

    trials = [growth.GrowthTrial(owner), growth.GrowthTrial(owner)]
    for trial, cost in zip(trials, (kept * 0., rejected.square()), strict=True):
        with trial.active(model, 1):
            stm.look_costs = torch.stack((cost, torch.zeros_like(cost))), torch.ones_like(cost, dtype=torch.bool)
    growth.GrowthTrial.keep_forecasts(model, trials, torch.tensor([0]))
    loss(model).sum().backward()
    assert torch.equal(kept.grad, torch.zeros_like(kept)) and rejected.grad is None
    optimizer.step()
    assert not torch.equal(kept, before[0])
    assert torch.equal(rejected, before[1])
    for key, value in state.items():
        assert torch.equal(optimizer.state[rejected][key], value)


def test_each_fixation_path_grades_its_own_requests_against_the_shared_page():
    from Layers import Error
    from LookForecast import OccurrenceCredit
    greedy = OccurrenceCredit.__new__(OccurrenceCredit)
    greedy.observed = torch.ones(2, 3)
    greedy.terms = []
    explore = greedy.fork()
    assert explore.observed is greedy.observed
    costs = [torch.tensor([.1, .2], requires_grad=True), torch.tensor([.3, .4], requires_grad=True)]
    winners = torch.tensor([1, 0])
    registry = Error(row_mask=torch.ones(2, dtype=torch.bool))
    for i, path in enumerate((greedy, explore)):
        path.terms.append((costs[i], torch.ones(2), torch.ones(2, dtype=torch.bool)))
        path.for_rows(winners == i).register(registry)
    loss = Error._value(registry._terms['attention.next_observation']).sum()
    left, right = torch.autograd.grad(loss, costs)
    assert left[0] == right[1] == 0
    assert left[1] == right[0] > 0

# The rule of a candidate pool, stated over plain records (dual averaging).
# A candidate enters at nothing, room made by forgetting the weakest (least
# |v|, then fewest reads, then the oldest). Each read adds its gradient to G
# and sets v = -sign(G) * max(|G|/n - penalty, 0) over its n reads. One read
# above nothing `hold` times in a row is promoted; one returned to nothing
# after it held is forgotten. A pair's tally (the least of its two
# presences, and each presence) outlives its candidate, the oldest dropped
# past sixteen times the room; its worth is 2 * least ratio - 1.
def _rule(capacity, strength, hold=3):
    return dict(capacity=capacity, strength=strength, hold=hold, entries={}, tallies={},
                entered=0, promoted=0, forgotten=0)


def _offer(rule, key):
    entries = rule['entries']
    if key in entries:
        return
    if len(entries) >= rule['capacity']:
        del entries[min(entries, key=lambda k: (abs(entries[k]['value']), entries[k]['steps']))]
        rule['forgotten'] += 1
    entries[key] = dict(value=0., held=0, steps=0, gathered=0.)
    rule['entered'] += 1


def _meet(rule, key, left, right):
    tally = rule['tallies'].pop(key, None) or [0., 0., 0.]
    tally[0] += min(float(left), float(right))
    tally[1] += float(left)
    tally[2] += float(right)
    rule['tallies'][key] = tally
    while len(rule['tallies']) > 16 * rule['capacity']:
        del rule['tallies'][next(iter(rule['tallies']))]
    meet, left, right = tally
    return -1. if left <= 0. or right <= 0. else 2. * min(meet / left, meet / right) - 1.


def _step(rule, gradients):
    promoted = []
    for key, gradient in gradients.items():
        entry = rule['entries'].get(key)
        if entry is None:
            continue
        entry['gathered'] += float(gradient)
        entry['steps'] += 1
        mean = entry['gathered'] / entry['steps']
        size = max(abs(mean) - rule['strength'], 0.)
        entry['value'] = -size if mean > 0 else size
        if entry['value'] != 0.:
            entry['held'] += 1
            if entry['held'] >= rule['hold']:
                promoted.append(key)
                del rule['entries'][key]
                rule['tallies'].pop(key, None)
                rule['promoted'] += 1
        elif entry['held']:
            del rule['entries'][key]
            rule['forgotten'] += 1
    return promoted


def _counts(rule):
    return dict(entered=rule['entered'], promoted=rule['promoted'], forgotten=rule['forgotten'],
                held=len(rule['entries']))


def test_mtm_relation_slots_match_ordered_admission_eviction_and_promotion():
    from Memory import MTM1
    native = MTM1(3, strength=.2, hold=3).double()
    reference = _rule(3, .2, hold=3)
    for offers, expected, things in (
            ([(0, 4), (1, 4), (2, 5), (3, 6)], {0: .8, 1: .7, 3: .75}, {4: 1., 5: .5, 6: 1.}),
            ([(1, 4), (3, 6)], {1: .7, 3: .75}, {4: 1., 6: 1.}),
            ([(4, 5), (5, 6)], {1: .7, 3: .75, 4: .8}, {4: 1., 5: .75, 6: 1.}),
            ([], {}, {5: 1., 6: 1.}),
            ([], {}, {}),
            ([(2, 4)], {2: .4}, {4: 1.}),
            ([], {}, {4: 1.})):
        for key in offers:
            _offer(reference, key)
        # A kind expected and not read, with its thing present.
        promoted = _step(reference, {key: -max(expected.get(key[0], 0.), 0.) * things[key[1]]
                                     for key in reference['entries'] if key[1] in things})
        result = native.observe(native.refs.new_tensor(offers).reshape(-1, 2),
            native.refs.new_tensor(list(expected)), native.activity.new_tensor(list(expected.values())),
            native.refs.new_tensor(list(things)), native.activity.new_tensor(list(things.values())))
        assert [tuple(pair) for pair in result.tolist() if pair[0] >= 0] == promoted
        assert native.counts() == _counts(reference)
        assert native.diagnostic_entries() == {str(k): v for k, v in reference['entries'].items()}
    private = native.fork()
    private.activity.fill_(.8)
    assert not torch.equal(native.activity, private.activity)


@pytest.mark.parametrize('strength', [.2, .125])
def test_float32_relation_pool_preserves_the_promotion_boundary(strength):
    from Memory import MTM1
    pool = MTM1(3, strength=strength, hold=1).float()
    midpoint = pool.activity.new_tensor(2 * strength)
    levels = torch.stack((midpoint.nextafter(torch.zeros_like(midpoint)), midpoint,
                          midpoint.nextafter(torch.ones_like(midpoint))))
    keys = pool.refs.new_tensor([[1, 4], [2, 5], [3, 6]])
    result = pool.observe(keys, keys[:, 0], levels, keys[:, 1], torch.full_like(levels, .5))
    expected = [tuple(key) for key, level in zip(keys.tolist(), levels.tolist(), strict=True)
                if level * .5 > strength]
    assert [tuple(key) for key in result.tolist() if key[0] >= 0] == expected


def test_distinct_observed_nominations_match_serial_eviction():
    import random
    from Memory import MTM1
    rng = random.Random(108)
    reference = MTM1(4, strength=.2).double()
    batched = reference.fork()
    kinds = torch.arange(3)
    symbols = torch.arange(5)
    for _ in range(100):
        nominations = rng.sample([(k, s) for k in range(3) for s in range(5)], rng.randrange(1, 15))
        offers = torch.tensor([pair if rng.random() < .8 else (-1, -1) for pair in nominations])
        forecast = torch.tensor(rng.choices([0., .25, .75], k=3), dtype=torch.float64)
        values = torch.tensor(rng.choices([.5, .75, 1.], k=5), dtype=torch.float64)
        args = offers, kinds, forecast, symbols, values
        expected = reference.observe(*args)
        assert torch.equal(batched.observe(*args, read_pairs=True), expected)
        for name in ('refs', 'ref_kinds', 'entered_at', 'activity', 'held', 'read_count', 'totals', 'count'):
            assert torch.equal(getattr(batched, name), getattr(reference, name)), name


def test_departures_inherit_one_opening_in_independent_mtm_slots(monkeypatch):
    from test_item17_symbols import _small_space
    owner, _, _, _ = _small_space()
    owner.mtm.reserve_relation_trials(1, 4, owner.similarity_codebook.W.device)
    model = SimpleNamespace(explore_paths=2)
    observed = []
    def look(*_, forecast=None, binding=None):
        trial = growth._current_trial
        observed.append(trial.path)
        trial.looks.append({0: ('opening',)})
        stream = growth.GrowthTrial(owner, path=trial.path, stream=0)
        trial.streams[0] = stream
        with stream.active():
            pool = growth.matrices(owner)['sigma']
            pair = pool.refs.new_tensor([[2, 4]])
            pool.observe(pair, pair[:, 0], pool.activity.new_ones(1), pair[:, 1], pool.activity.new_ones(1))
    monkeypatch.setattr(growth, 'at_look', look)
    greedy = growth.GrowthTrial(owner, path=0)
    with greedy.active():
        opening = growth.at_opening(model, None, None, None)
    slots = [opening.streams[0].candidates['sigma'], greedy.streams[0].candidates['sigma']]
    slots[1].held.add_(5)
    for path in (1, 2):
        child = growth.GrowthTrial(owner, path=path)
        with child.active():
            assert growth.at_opening(model, None, None, None, prior=opening) is opening
        assert child.looks == [{0: ('opening',)}]
        held = child.streams[0].candidates['sigma']
        assert torch.equal(held.held, slots[0].held) and int(held.held[1]) == 1
        held.held.add_(path)
        slots.append(held)
    assert observed == [0]
    assert len({pool.refs.data_ptr() for pool in slots}) == 4


def test_native_pair_candidates_preserve_lru_tallies_and_admission_order():
    import itertools
    import random
    from Memory import MTMPairRows
    for device in ('cpu', 'mps') if torch.backends.mps.is_available() else ('cpu',):
        rng = random.Random(614)
        oracle = _rule(3, .2)
        native = MTMPairRows(3, strength=.2).to(device=device, dtype=torch.float32 if device == 'mps' else torch.float64)
        symbols = torch.arange(14, device=device)
        for _ in range(240):
            presence = rng.choices([0., 0., .25, .5, .75, 1.], k=len(symbols))
            offers = list(itertools.combinations([i for i, v in enumerate(presence) if v >= .5], 2))
            for key in offers:
                _offer(oracle, key)
            # A pair's row against its worth: the gradient of half the
            # squared difference, a worth below nothing read as nothing.
            gradients = {key: entry['value'] - max(_meet(oracle, key, presence[key[0]], presence[key[1]]), 0.)
                         for key, entry in oracle['entries'].items() if any(presence[i] for i in key)}
            kept = _step(oracle, gradients)
            results = native.observe_pairs(native.refs.new_tensor(offers).reshape(-1, 2),
                                           symbols, native.activity.new_tensor(presence))
            assert native.publish(results) == kept
            assert native.counts() == _counts(oracle)
            assert list(native.diagnostic_tallies().items()) == [(str(key), value) for key, value in oracle['tallies'].items()]
            state = native.diagnostic_entries()
            assert state.keys() == {str(k) for k in oracle['entries']}
            for key, entry in oracle['entries'].items():
                assert state[str(key)] == pytest.approx(entry, abs=1e-7)


def test_retained_pair_history_outgrows_one_look_and_isolates_forks():
    from Memory import MTMPairRows
    pool = MTMPairRows(2, strength=.2)
    pool.pack_trial_columns()
    room = len(pool.tally_refs)
    expected = [[i, i + 1] for i in range(room + 2)]
    for pair in expected:
        pool.append_pairs(torch.tensor([[-1, -1], pair]), 1)
    assert len(pool.tally_refs) == room
    assert pool.promoted_pairs().tolist() == expected
    trial = pool.fork()
    trial.pack_trial_columns()
    trial.append_pairs(torch.tensor([[40, 41]]), 1)
    assert trial.promoted_pairs().tolist() == expected + [[40, 41]]
    assert pool.promoted_pairs().tolist() == expected
    trial.reset_from(pool)
    assert trial.promoted_pairs().tolist() == expected


def test_eager_padding_removal_preserves_dense_nomination_and_eviction_order(monkeypatch):
    from Memory import MTM1
    pool = MTM1(2, strength=.2)
    dense = pool.fork()
    for real in ([[1, 2], [2, 3]], [[3, 4], [1, 2], [4, 5]], []):
        offers = torch.tensor([[-1, -1], *real, [-1, -1], [-1, -1]])
        pool.offer_read_pairs(offers)
        with monkeypatch.context() as scoped:
            scoped.setattr(torch.compiler, 'is_compiling', lambda: True)
            dense.offer_read_pairs(offers)
        for column in pool.trial_columns:
            assert torch.equal(getattr(pool, column), getattr(dense, column)), column


def test_private_mtm_columns_remain_views_when_moved_and_reset():
    from copy import deepcopy
    from Memory import MTMPairRows
    source = MTMPairRows(3, strength=.2)
    private = source.fork()
    for pool in (source, private):
        pool.pack_trial_columns()
    source._write_count(1)
    for device in ('cpu', 'mps') if torch.backends.mps.is_available() else ('cpu',):
        dtype = torch.float64 if device == 'cpu' else torch.float32
        source.to(device=device, dtype=dtype)
        private.to(device=device, dtype=dtype)
        for index, name in enumerate(source.trial_columns, start=1):
            getattr(source, name).fill_(index)
        base = private.refs.data_ptr()
        private.reset_from(source)
        assert private.refs.data_ptr() == base and int(private.count) == 1
        clone = deepcopy(private)
        for index, name in enumerate(private.trial_columns, start=1):
            assert torch.equal(getattr(source, name), getattr(private, name))
            getattr(private, name).zero_()
            assert (getattr(source, name) == index).all()
        private.reset_from(clone)
        assert all(torch.equal(getattr(private, name), getattr(source, name)) for name in source.trial_columns)


def test_bound_field_uses_first_location_and_last_positive_observation_per_stream():
    ids = torch.tensor([[8, 3], [3, 8], [8, 3], [8, -1]])
    positive = torch.tensor([[.75, .5], [1., .8], [.6, .75], [0., 1.]])
    lanes = torch.stack((positive, torch.zeros_like(positive)), -1).unsqueeze(2)
    names = torch.tensor([3, 8, 17])
    for active in (torch.tensor([True, True]), torch.tensor([True, False])):
        values, first = growth.field_levels(ids, lanes, names, active)
        assert torch.equal(values[0], torch.tensor([1., .6, 0.]))
        assert first[0].tolist() == [1, 0, 4]
        assert torch.equal(values[1], torch.tensor([.75, .8, 0.]) * active[1])
        assert first[1].tolist() == ([0, 1, 4] if active[1] else [4, 4, 4])
