"""Speculative learning belongs to one trial until the sentence chooses its rows."""
from types import SimpleNamespace

import pytest
import torch

import CandidateGrowth as growth


def _look(owner, names, levels, kind_row):
    model = SimpleNamespace(training=True, _concept_owner=lambda: owner)
    evidence = torch.stack((levels, torch.zeros_like(levels)), -1)[:, :, None, :]
    field = SimpleNamespace(concept_ids=torch.tensor(names), evidence=evidence)
    active = torch.ones(levels.shape[1], dtype=torch.bool)
    growth.at_look(model, field, active[:, None], active,
                   forecast=(torch.tensor([kind_row]), torch.ones(len(active), 1)))


def test_pi_and_sigma_promote_between_sentences_and_keep_the_optimizer_parameter():
    from test_item17_symbols import _small_space
    owner, store, ids, rows = _small_space()
    _, first, second, kind, _ = ids
    owner.kind_entry(kind, first)
    weight = store.sigma_of(rows[3])[1].value
    optimizer = torch.optim.Adam([weight], lr=.01)
    held = growth.matrices(owner)
    selected, rejected = growth.GrowthTrial(owner), growth.GrowthTrial(owner)
    with selected.active():
        for _ in range(max(pool.hold for pool in held.values()) + 1):
            _look(owner, [first, second], torch.ones(2, 1), rows[3])
            assert not owner.reads_concept(rows[3], rows[2])
            assert (first, second) not in growth.pair_rows(owner)
    with rejected.active():
        assert not owner.reads_concept(rows[3], rows[2])
    growth.GrowthTrial.commit([selected, rejected], [0])
    with growth.GrowthTrial(owner).active():
        assert (first, second) in growth.pair_rows(owner)
        assert owner.reads_concept(rows[3], rows[2])
    assert store.sigma_of(rows[3])[1].value is weight
    assert optimizer.param_groups[0]['params'] == [weight]
    assert not optimizer.state and weight.grad is None


def test_mixed_winners_replay_observations_in_look_then_stream_order(monkeypatch):
    from test_item17_symbols import _small_space
    owner, _, _, _ = _small_space()
    left, right = growth.GrowthTrial(owner), growth.GrowthTrial(owner)
    def observation(value):
        return ({value: .5}, {value: 1.}, [(value, .25)])
    left.looks = [{0: observation(1), 1: observation(2)}, {0: observation(3)}]
    right.looks = [{0: observation(4), 1: observation(5)}, {0: observation(6), 1: observation(7)}]
    for trial in (left, right):
        trial.looks = [growth.CandidateLook(torch.tensor([b in entries for b in range(2)]), entries)
                       for entries in trial.looks]
    # The captured reading has a padded observation after stream 1 closed.
    left.looks[1].events[1] = observation(8)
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
    retained.looks = [growth.CandidateLook(torch.ones(2, dtype=torch.bool),
        {0: observation(first_read), 1: observation(next_read)}) for _ in range(6)]
    for space in (baseline, owner):
        growth.matrices(space)
    for turn in retained.looks:
        for present, sentence, expected in turn.events.values():
            growth.pi_step(baseline, sentence)
            growth.sigma_step(baseline, present, expected)
    growth.GrowthTrial.commit([retained], [0, 0])
    assert growth.pair_rows(owner) == growth.pair_rows(baseline) == [(left, right), (first, second)]
    oracle = growth.matrices(baseline)['pi']
    actual = growth.matrices(owner)['pi']
    assert actual.counts() == oracle.counts()
    for name in ('refs', 'ref_kinds', 'activity', 'entered_at', 'read_count', 'held', 'gathered',
                 'gathered_low', 'totals', 'tally_refs', 'tally_time', 'tally_clock', 'mass_bits',
                 'gradient_bits', 'value_bits'):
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


def test_mixed_streams_share_topology_and_only_retained_observations_promote():
    from test_item17_symbols import _small_space
    owner, _, ids, rows = _small_space()
    _, first, second, kind, _ = ids
    held = growth.matrices(owner)
    left, right = growth.GrowthTrial(owner), growth.GrowthTrial(owner)
    for trial, values in ((left, [1., 0.]), (right, [0., 1.])):
        with trial.active():
            for _ in range(max(pool.hold for pool in held.values()) + 1):
                _look(owner, [first, second], torch.tensor(values).expand(2, 2), rows[3])
                assert not growth.pair_rows(owner)
    growth.GrowthTrial.commit([left, right], [1, 0])
    assert not growth.pair_rows(owner)
    assert not owner.reads_concept(rows[3], rows[2])
    growth.GrowthTrial.commit([left, right], [0, 1])
    assert (first, second) in growth.pair_rows(owner)
    assert owner.reads_concept(rows[3], rows[2])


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
    from copy import deepcopy
    batched = deepcopy(reference)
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


def test_departures_share_the_opening_and_keep_their_own_later_observations(monkeypatch):
    from test_item17_symbols import _small_space
    owner, _, _, _ = _small_space()
    observed = []
    def look(*args):
        observed.append(growth._current_trial)
        growth._current_trial.looks.append({0: ('opening',)})
    monkeypatch.setattr(growth, 'at_look', look)
    first = growth.GrowthTrial(owner)
    with first.active():
        opening = growth.at_opening(None, None, None, None)
    first.looks.append({0: ('first',)})
    for _ in range(2):
        child = growth.GrowthTrial(owner)
        with child.active():
            assert growth.at_opening(None, None, None, None, prior=opening) is opening
        assert child.looks == [{0: ('opening',)}]
        child.looks.append({0: ('child',)})
    assert observed == [first]
    assert first.looks == [{0: ('opening',)}, {0: ('first',)}]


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


def test_eager_padding_removal_preserves_dense_nomination_and_eviction_order(monkeypatch):
    from Memory import MTM1
    pool = MTM1(2, strength=.2)
    from copy import deepcopy
    dense = deepcopy(pool)
    for real in ([[1, 2], [2, 3]], [[3, 4], [1, 2], [4, 5]], []):
        offers = torch.tensor([[-1, -1], *real, [-1, -1], [-1, -1]])
        pool.offer_read_pairs(offers)
        with monkeypatch.context() as scoped:
            scoped.setattr(torch.compiler, 'is_compiling', lambda: True)
            dense.offer_read_pairs(offers)
        for column, value in pool.named_buffers():
            assert torch.equal(value, dense.get_buffer(column)), column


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


def test_both_lanes_nominate_distinct_pi_products_at_sentence_close():
    from ConceptSpread import stage_values
    from test_item17_symbols import _small_space

    owner, store, ids, rows = _small_space()
    store.negation.scale = 0
    _, cats, dogs, _, _ = ids
    model = SimpleNamespace(training=True, _concept_owner=lambda: owner)
    evidence = torch.tensor([[[[.8, .8]]], [[[.9, 0.]]]])
    field = SimpleNamespace(concept_ids=torch.tensor([cats, dogs]), evidence=evidence)
    held = growth.matrices(owner)['pi']
    trial = growth.GrowthTrial(owner)
    with trial.active():
        for _ in range(held.hold + 1):
            growth.at_look(model, field)
        assert growth.pair_rows(owner) == []
    growth.GrowthTrial.commit([trial], [0])
    pairs = growth.pair_rows(owner)
    assert (cats, dogs) in pairs and (-2 - cats, dogs) in pairs
    observed = evidence.new_zeros(owner.nVectors, 1, 2)
    observed[rows[1], 0] = torch.tensor([.1, .8])
    observed[rows[2], 0] = torch.tensor([.9, 0.])
    products = stage_values(owner, observed)['symbols'][-len(pairs):]
    torch.testing.assert_close(products[pairs.index((-2 - cats, dogs)), 0], torch.tensor([.72, 0.]))
    torch.testing.assert_close(products[pairs.index((cats, dogs)), 0], torch.tensor([.09, 0.]))


def test_wide_captured_look_keeps_each_streams_positive_and_contrary_nominations():
    def read(ids, evidence):
        field = growth.NominationField.read(SimpleNamespace(concept_ids=ids, evidence=evidence), independent=True)
        return growth._compiled_readings(None, field, None, None, None, 2)

    ids = torch.tensor([[2, 5], [3, 7], [4, 11]])
    levels = torch.rand(3, 2, 1, 2) * .4 + .6
    captured = torch.compile(read, backend='eager', fullgraph=True)(ids, levels)
    for page, present, _ in captured:
        names, values, _, _ = growth.compact_reading(present, 2)
        expected = {int(cid): level[0, 0] for cid, level in zip(ids[:, page], levels[:, page], strict=True)}
        expected.update({-2 - int(cid): level[0, 1] for cid, level in zip(ids[:, page], levels[:, page], strict=True)})
        assert names.tolist() == sorted(expected)
        torch.testing.assert_close(values, torch.stack([expected[key] for key in sorted(expected)]))


def test_offer_read_pairs_device_and_chunked_match_cpu_filtered():
    from Memory import MTM1, SYMBOL

    def _seed_pool(cap=3):
        pool = MTM1(cap, strength=0.05, hold=3)
        return pool

    # Case 1: free > 0 with -1 padding and huge padded width forcing chunked branch
    # (cap=3 -> C=3, (1<<18)//3 + 64 = 87445 -> > 1<<18).
    offers_small = torch.tensor([
        [-1, -1], [10, 1], [-1, -1], [10, 1], [11, 2], [12, 3], [-1, -1], [13, 4], [14, 5],
    ], dtype=torch.long)
    pad_n = (1 << 18) // 3 + 64
    padded_big = torch.full((pad_n, 2), -1, dtype=torch.long)
    padded_big[1] = offers_small[1]
    padded_big[3] = offers_small[3]
    padded_big[5] = offers_small[4]
    padded_big[pad_n // 2] = offers_small[5]
    padded_big[pad_n - 3] = offers_small[7]
    padded_big[pad_n - 1] = offers_small[8]

    cpu_pool = _seed_pool(3)
    cpu_pool.offer_read_pairs(offers_small)

    comp_pool = _seed_pool(3)
    orig_compiling = torch.compiler.is_compiling
    try:
        torch.compiler.is_compiling = lambda: True
        comp_pool.offer_read_pairs(offers_small)
    finally:
        torch.compiler.is_compiling = orig_compiling
    torch.testing.assert_close(comp_pool.refs, cpu_pool.refs)
    torch.testing.assert_close(comp_pool.entered_at, cpu_pool.entered_at)
    torch.testing.assert_close(comp_pool.totals, cpu_pool.totals)

    if torch.backends.mps.is_available():
        mps_free = _seed_pool(3).to('mps')
        mps_free.offer_read_pairs(padded_big.to('mps'))
        torch.testing.assert_close(mps_free.refs.cpu(), cpu_pool.refs)
        torch.testing.assert_close(mps_free.entered_at.cpu(), cpu_pool.entered_at)
        torch.testing.assert_close(mps_free.totals.cpu(), cpu_pool.totals)

    # Case 2: free == 0 with eviction and re-entry of evicted victim across chunk boundary.
    def _full_pool():
        p = _seed_pool(3)
        p.ref_kinds[1:].fill_(SYMBOL)
        p.refs[1:] = torch.tensor([[1, 1], [2, 2], [3, 3]])
        p.activity[1:] = torch.tensor([0.5, 0.1, 0.5])  # seat index 1 (pair [2,2]) is weakest -> victim
        p.read_count[1:] = torch.tensor([2, 1, 2])
        p.entered_at[1:] = torch.tensor([1, 2, 3])
        p.totals[0] = 3
        p.count.fill_(3)
        return p

    reenter_offers = torch.tensor([
        [2, 2],    # re-read BEFORE first absent offer (kept)
        [9, 9],    # evicts victim [2, 2]
        [-1, -1],
        [2, 2],    # re-enters into same victim seat after eviction
        [8, 8],    # replaces [2, 2] in victim seat
    ], dtype=torch.long)
    reenter_big = torch.full((pad_n, 2), -1, dtype=torch.long)
    reenter_big[0] = reenter_offers[0]
    reenter_big[10] = reenter_offers[1]
    reenter_big[pad_n // 2] = reenter_offers[3]
    reenter_big[-1] = reenter_offers[4]

    full_cpu = _full_pool()
    full_cpu.offer_read_pairs(reenter_offers)

    full_comp = _full_pool()
    try:
        torch.compiler.is_compiling = lambda: True
        full_comp.offer_read_pairs(reenter_offers)
    finally:
        torch.compiler.is_compiling = orig_compiling
    torch.testing.assert_close(full_comp.refs, full_cpu.refs)
    torch.testing.assert_close(full_comp.entered_at, full_cpu.entered_at)
    torch.testing.assert_close(full_comp.totals, full_cpu.totals)

    if torch.backends.mps.is_available():
        mps_pool = _full_pool().to('mps')
        mps_pool.offer_read_pairs(reenter_big.to('mps'))
        torch.testing.assert_close(mps_pool.refs.cpu(), full_cpu.refs)
        torch.testing.assert_close(mps_pool.entered_at.cpu(), full_cpu.entered_at)
        torch.testing.assert_close(mps_pool.totals.cpu(), full_cpu.totals)


def test_sigma_step_elides_publish_sync_until_hold_threshold(monkeypatch):
    from test_item17_symbols import _small_space
    owner, _, ids, rows = _small_space()
    _, first, second, kind, _ = ids
    owner.kind_entry(kind, first)
    held = growth.matrices(owner)['sigma']
    assert held.hold >= 3

    pub_calls = []
    orig_publish = held.publish

    def _spy_publish(promoted):
        pub_calls.append(len(pub_calls))
        return orig_publish(promoted)

    monkeypatch.setattr(held, 'publish', _spy_publish)
    trial = growth.GrowthTrial(owner)
    with trial.active():
        for _ in range(held.hold):
            _look(owner, [first, second], torch.ones(2, 1), rows[3])
    growth.GrowthTrial.commit([trial], [0])
    # First (hold - 1) steps elide publish(), only firing once _max_possible_held >= hold.
    assert len(pub_calls) == 1
    assert owner.reads_concept(rows[3], rows[2])


def test_unpromoted_offers_names_matches_chunked_path():
    names = torch.tensor([10, 20, 35, 50, 90], dtype=torch.long)
    offers = torch.tensor([
        [10, 20],
        [10, 35],
        [-1, -1],
        [20, 50],
        [35, 90],
        [50, 90],
    ], dtype=torch.long)
    # Include an exact match, a padded (-1, -1), a foreign pair [15, 20], and a partial foreign pair [10, 99].
    prior = torch.tensor([
        [-1, -1],
        [10, 35],
        [15, 20],
        [10, 99],
        [50, 90],
    ], dtype=torch.long)

    expected = growth.unpromoted_offers(offers, prior)
    actual = growth.unpromoted_offers(offers, prior, names=names)
    torch.testing.assert_close(actual, expected)

    if torch.backends.mps.is_available():
        actual_mps = growth.unpromoted_offers(offers.to('mps'), prior.to('mps'), names=names.to('mps'))
        torch.testing.assert_close(actual_mps.cpu(), expected)


def test_pending_ring_flush_boundary_preserves_multi_turn_commit():
    from test_item17_symbols import _small_space
    owner, _, ids, rows = _small_space()
    _, first, second, _, _ = ids
    pool = growth.matrices(owner)['pi']
    width = pool.capacity - 1
    # Force a tiny preallocated slab so commit flushes between turns.
    pool.register_buffer('_pending_pairs', pool.refs.new_full((2 * width, 2), -1), persistent=False)

    flush_counts = []
    orig_flush = pool.flush_pending

    def _spy_flush():
        res = orig_flush()
        flush_counts.append(res)
        return res

    pool.flush_pending = _spy_flush
    trial = growth.GrowthTrial(owner)
    with trial.active():
        for _ in range(pool.hold + 4):
            _look(owner, [first, second], torch.ones(2, 1), rows[3])
    growth.GrowthTrial.commit([trial], [0])

    # Expect mid-commit inter-turn flushes once staged count reaches slab budget,
    # and the pair promoted exactly once.
    assert len(flush_counts) >= 2
    assert growth.pair_rows(owner).count((first, second)) == 1
    assert pool._pending_staged == 0
