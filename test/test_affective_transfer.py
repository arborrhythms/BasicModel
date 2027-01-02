"""Signed bodily outcomes have no place in a concept's identity or evidence."""
import pytest
import torch

import Proprioception as P
from data import Data, read_conversations
from EpisodicMemory import experience, recall_cost
from Memory import LongTermMemory
from ViterbiCredit import DecisionBatch, OnlineCredit, bellman_trace_backup, intrinsic_cost


def test_reserved_seats_and_legacy_episode_checkpoint():
    from architecture import WHEN_WIRES
    assert P.SEATS == 256 and P.ucs_seats() == slice(222, 224)
    assert P.latch_seats() == slice(224, 256)
    assert P.rows(63)['now'] == slice(66, 66 + WHEN_WIRES)
    core = torch.rand(3, 260)
    poles = P.ucs(torch.tensor([2., -2., 0.], requires_grad=True))
    assert poles.tolist() == [[1, 0], [0, 1], [0, 0]] and not poles.requires_grad
    record = P.with_ucs(core, poles)
    assert torch.equal(record[:, :222], core[:, :222])
    assert torch.equal(record[:, 224:], core[:, 224:])
    assert torch.equal(record[:, P.ucs_seats()], poles)
    memory = LongTermMemory(64, capacity=4)
    legacy = memory.state_dict()
    del legacy['episodic_ucs']
    memory.episodic_ucs.fill_(1)
    memory.load_state_dict(legacy, strict=True)
    assert not memory.episodic_ucs.any()


def test_xml_signed_turns_and_rejected_values(tmp_path):
    path = tmp_path/'turns.xml'
    def write(*attrs):
        turns = ''.join(f'<turn trust=".6" {a}><text>bell</text><scene>[[1,2,0,99]]</scene></turn>'
                        for a in attrs)
        path.write_text(f'<WikiOracle><conversation>{turns}</conversation></WikiOracle>')
    write('', 'valence="+0.5"', 'valence="-1"')
    turns, = read_conversations(path)
    assert [turn['valence'] for turn in turns] == [0., .5, -1.]
    data = Data()
    data.loadXML(path)
    assert data.xml_valence['train'] == [0., .5, -1.]
    assert data.xml_trust['train'] == [.6]*3 and data.train_input == ['bell']*3
    assert data.xml_scenes['train'] == [[[1, 2, 0, 99]]]*3
    for invalid in ('nan', 'inf', '-inf', '1.001', '-1.01'):
        write(f'valence="{invalid}"')
        with pytest.raises(ValueError, match='valence'):
            data.loadXML(path)


def test_signed_bellman_segments_and_normalized_critic():
    from AttentionNetwork import OperatorCritic
    t = torch.tensor([-10., -1., 0., 1., 10.])
    torch.testing.assert_close(OnlineCredit.scale_terminal(t), .5*t/(1+t.abs()))
    costs = torch.tensor([[.1, -.2, .2, -.1]])
    segment = torch.tensor([[0, 0, 1, 1]])
    taken = torch.ones_like(segment, dtype=torch.bool)
    terminal = torch.tensor([[-.5, .5]])
    expected = torch.tensor([[-.6, -.7, .6, .4]])
    _, result, _ = bellman_trace_backup(costs, terminal, taken, segment_ids=segment, num_segments=2)
    torch.testing.assert_close(result, expected)
    _, single, _ = bellman_trace_backup(costs, terminal[:, 1], taken, segment_ids=segment, num_segments=2)
    torch.testing.assert_close(single, torch.tensor([[-.1, -.2, .6, .4]]))
    book = DecisionBatch(costs.T[..., None], segment.T, costs.T, segment.T, taken.T, segment.T)
    torch.testing.assert_close(book.returns(terminal, 2, .5).T, expected / 2.5)
    critic = OperatorCritic(['store'], 8, normalized=True)
    critic.cost_sigma[0].fill_(-.1)
    assert critic(torch.ones(1, 8))[0, 0] < 0


def test_second_order_pairing_and_extinction_use_only_graph_connections(tmp_path):
    from AnimusConditioning import Animal
    from LocalLearning import associate_ucs
    animal = Animal(tmp_path, .7, explore=False)
    try:
        owner = animal.model._concept_owner()
        owner.prepare_delay(1, owner.order_zero.candidate_weight.device)
        sigma = owner.order_zero
        at = owner.proprioceptive_input(P.ucs_seats().start)
        w = torch.zeros_like(sigma.candidate_weight)
        # Two distinct sensory readers. A third cue predicts the bell.
        w[:3, :3] = .25 * torch.eye(3)
        updates = {sigma.candidate_weight: w}
        def pair(before, after, value):
            past, now = owner._percept_delay_previous, owner._percept_delay_current
            past.zero_()
            now.zero_()
            if before is not None:
                past[before, 0, 0] = 1.
            now[after, 0, 0] = 1.
            associate_ucs(owner, torch.tensor([[value]]), updates)
            return updates[sigma.candidate_weight][:, at:at+2]
        for _ in range(5):
            learned = pair(0, 1, 1.)
        assert learned[0, 0] > .5 and not learned[:, 1].any()
        second = pair(2, 0, 0.)
        assert 0 < second[2, 0] < learned[0, 0]
        for _ in range(12):
            extinct = pair(None, 0, 0.)
        assert extinct[0, 0] < .05
        assert torch.equal(updates[sigma.candidate_weight][:, :at], w[:, :at])
        assert not hasattr(sigma, 'valence')
        assert not any('valence' in name or 'ucs' in name for name, _ in sigma.named_buffers())
    finally:
        animal.model.End()


def test_intrinsic_relief_and_transfer_once_without_wireheading():
    change = torch.tensor([-.3, .3], requires_grad=True)
    cost = intrinsic_cost(.01, change, -change)
    assert not cost.requires_grad and cost[0] < 0 < cost[1]
    poles = P.ucs(torch.tensor([1., -1.]))
    trace = experience(poles, cost)[:, 2]
    assert trace.tolist() == [-1., 1.]
    row = torch.arange(2)
    hit = torch.ones(2, dtype=torch.bool)
    first, spent = recall_cost(trace, row, hit, torch.zeros(2, 2, dtype=torch.bool))
    again, _ = recall_cost(trace, row, hit, spent)
    assert .01 + .9 * first[0] < 0 < .01 + .9 * first[1]
    assert (again == 0).all() and (.01 + .9 * again > 0).all()


def test_opposite_bodily_signs_leave_identical_evidence_and_reconstruction():
    from SensoryField import truth_lane_errors, combine_top_down
    point = torch.rand(1, 64)
    truth = torch.tensor([[.75, 0.]])
    clause = dict(held=torch.tensor([True]), root=0, nodes=point,
                  children=torch.tensor([[-1, -1]]), truth=truth)
    attention = torch.rand_like(truth)
    def observe(valence):
        store = LongTermMemory(64, capacity=4)
        poles = P.ucs(torch.tensor([valence]))
        store.write_wff([clause], trust=.75, experience=experience(poles, torch.zeros(1)))
        recorded = store.tree_bands[:1, :2]
        assert torch.equal(recorded, truth)
        return (store.episodic_ucs[0], store.slots, store.trust, *truth_lane_errors(recorded, attention),
                combine_top_down(recorded, attention))
    happy, hurt = observe(1.), observe(-1.)
    assert happy[0].tolist() == [1., 0., -1.] and hurt[0].tolist() == [0., 1., 1.]
    assert all(torch.equal(x, y) for x, y in zip(happy[1:], hurt[1:]))


def test_cold_scene_store_and_recall_surface_episode_on_ascent(tmp_path, monkeypatch):
    import GraphPump
    from test_item18_expect import lesson
    from test_item14_tree_operators import supplied
    model = lesson(tmp_path, monkeypatch, 'look done act activate store recall',
                   {'attentionBudget': 10, 'fourCortices': True, 'sceneShape': '32 32 1'})
    observed = []
    original = GraphPump.cognize
    def read(model, tick):
        observed.append(tick.proprio[:, P.ucs_seats()].clone())
        return original(model, tick)
    monkeypatch.setattr(GraphPump, 'cognize', read)
    try:
        model.eval()
        for action, feeling in [('store', 1.), ('recall', 0.)]:
            observed.clear()
            model.dispatch_per_row_reset([True])
            with monkeypatch.context() as patch, torch.no_grad():
                supplied(model, patch, [action])
                model.conversation([dict(text='', scene=[[2, 7, 0, 224]], valence=feeling)])
            assert torch.stack(observed)[..., 0].max() > 0
            assert not torch.stack(observed)[..., 1].any()
            if action == 'store':
                assert len(model.ltm) > 0
                assert model.ltm.episodic_ucs[:len(model.ltm), 2].min() < 0
            else:
                assert not model.ltm.episodic_ucs[:, 2].any()
    finally:
        model.End()


@pytest.mark.parametrize('modality', ['intensity', 'text'])
def test_animus_ucs_reaches_ascent_and_signed_online_cost(tmp_path, monkeypatch, modality):
    import GraphPump
    from AnimusConditioning import Animal, stimulus
    animal = Animal(tmp_path, .7, explore=False)
    readings, charges = [], []
    ascend, record = GraphPump.cognize, OnlineCredit.record

    def observe(model, tick):
        readings.append(tick.proprio[:, P.ucs_seats()].clone())
        return ascend(model, tick)

    def price(self, turn, features, action, cost, *args, **kwargs):
        charges.append(cost.detach().clone())
        return record(self, turn, features, action, cost, *args, **kwargs)

    monkeypatch.setattr(GraphPump, 'cognize', observe)
    monkeypatch.setattr(OnlineCredit, 'record', price)
    try:
        for valence in (1., -1.):
            animal.reset()
            readings.clear()
            charges.clear()
            animal.present(stimulus(modality, 96), learn=True, valence=valence)
            assert torch.equal(readings[0], P.ucs(torch.tensor([valence])))
            assert charges[0].item() * valence < 0
    finally:
        animal.model.End()


@pytest.mark.parametrize('separate', [False, True])
def test_packed_turns_charge_each_bodily_outcome_once(tmp_path, monkeypatch, separate):
    import xml.etree.ElementTree as ET
    import LocalLearning
    from test_decoupled_school import xml_dataset
    from test_compiled_word_chunk import _tiny_canonical_model

    path = tmp_path / 'train.xml'
    data = xml_dataset(path, [('a',), ('b',)] if separate else [('a', 'b')])
    tree = ET.parse(path)
    first, second = tree.findall('.//turn')
    first.remove(first.find('target'))
    if separate:
        # No supervised motor projection to supply the delay in this case.
        second.remove(second.find('target'))
    first.set('valence', '1')
    second.set('valence', '-1')
    tree.write(path)
    data.loadXML(path)
    model = _tiny_canonical_model(tmp_path, monkeypatch, batch_size=1, data=data,
        architecture_overrides={'attentionBudget': 20, 'fourCortices': True, 'perceptDelay': True},
        training_overrides={'sentencesPerBrick': 2})
    record = OnlineCredit.record
    seen = {}
    delays = []
    associate = LocalLearning.associate_ucs

    def observe_delay(owner, valence, updates, packed=None):
        delays.append(packed)
        return associate(owner, valence, updates, packed)

    monkeypatch.setattr(LocalLearning, 'associate_ucs', observe_delay)

    def observe(self, turn, features, action, cost, episode, active, *args, **kwargs):
        if active.item():
            seen.setdefault(episode.item(), []).append(cost.item())
        return record(self, turn, features, action, cost, episode, active, *args, **kwargs)

    monkeypatch.setattr(OnlineCredit, 'record', observe)
    try:
        model.runEpoch(optimizer=model.getOptimizer(), batchSize=1, max_batches=1)
        assert seen[0][0] < 0 < seen[1][0]
        assert all(abs(cost) < 1 for costs in seen.values() for cost in costs[1:])
        assert not hasattr(model, '_turn_valence')
        (frames, priors, completed), = delays
        assert completed.tolist() == [2]
        assert frames[0, 0].any() and not priors[0, 0].any()
        if separate:
            assert not priors[0, 1].any()
        else:
            assert torch.equal(priors[0, 1], frames[0, 0])
        assert not torch.equal(frames[0, 1], frames[0, 0])
    finally:
        model.End()


def test_packed_second_order_and_extinction_match_serial_delay(tmp_path):
    from AnimusConditioning import Animal
    from LocalLearning import associate_ucs

    animal = Animal(tmp_path, .7, explore=False)
    try:
        owner = animal.model._concept_owner()
        param = owner.order_zero.candidate_weight
        owner.prepare_delay(1, param.device)
        start = owner.proprioceptive_input(P.ucs_seats().start)
        initial = torch.zeros_like(param)
        initial[:3, :3] = .25 * torch.eye(3)
        serial, packed = {param: initial}, {param: initial}

        def train(pairs):
            # Each pair starts a new conversation. The last slot in lane
            # zero is unconsumed, and lane one is entirely padding.
            turns = [turn for pair in pairs for turn in ((None, pair[0], 0.), pair)]
            frames = param.new_zeros(2, len(turns)+1, len(owner._percept_delay_current), 2)
            priors = torch.zeros_like(frames)
            values = param.new_full(frames.shape[:2], -1.)
            frames[:, :, 0, 0] = 1.
            for i, (before, now, value) in enumerate(turns):
                frames[0, i].zero_()
                frames[0, i, now, 0] = 1.
                if before is not None:
                    priors[0, i, before, 0] = 1.
                values[0, i] = value
                owner._percept_delay_current[:, 0].copy_(frames[0, i])
                owner._percept_delay_previous[:, 0].copy_(priors[0, i])
                associate_ucs(owner, values[:1, i:i+1], serial)
            associate_ucs(owner, values, packed, (frames, priors, torch.tensor([len(turns), 0])))
            torch.testing.assert_close(packed[param], serial[param])
            return packed[param][:, start:start+2]

        learned = train([(0, 1, 1.)]*5 + [(2, 0, 0.)])
        assert 0 < learned[2, 0] < learned[0, 0]
        assert not learned[:, 1].any()
        extinct = train([(0, 1, 0.)]*6)
        assert extinct[0, 0] < .05
        assert extinct[2, 0] == learned[2, 0]
    finally:
        animal.model.End()


def test_joyful_memory_recall_is_rewarding_downweighted_and_non_addictive(tmp_path, monkeypatch):
    import GraphPump
    from AttentionNetwork import OperatorCritic
    from EpisodicMemory import RECALL_UCS_SCALE
    from IdentityCredit import configure, settle_birth
    from LocalLearning import LocalTrainingStep
    from test_item18_expect import lesson
    from test_item14_tree_operators import supplied

    assert 0.0 < RECALL_UCS_SCALE < 1.0
    model = lesson(tmp_path, monkeypatch, 'look done act activate store recall',
                   {'attentionBudget': 10, 'fourCortices': True, 'sceneShape': '32 32 1'})
    observed = []
    original = GraphPump.cognize

    def read(model, tick):
        observed.append(tick.proprio[:, P.ucs_seats()].clone())
        return original(model, tick)

    monkeypatch.setattr(GraphPump, 'cognize', read)
    try:
        model.eval()
        # Store a joyful scene (live pleasure = 1.0).
        model.dispatch_per_row_reset([True])
        with monkeypatch.context() as patch, torch.no_grad():
            supplied(model, patch, ['store'])
            model.conversation([dict(text='', scene=[[2, 7, 0, 224]], valence=1.)])
        live_pleasure = float(torch.stack(observed)[..., 0].max().item())
        assert live_pleasure == pytest.approx(1.0)
        assert model.ltm.episodic_ucs[:len(model.ltm), 2].min() < 0

        # Recall on a neutral probe (live valence = 0.0): recalled pleasure is
        # strictly positive yet strictly downweighted relative to live stimulus.
        observed.clear()
        model.dispatch_per_row_reset([True])
        with monkeypatch.context() as patch, torch.no_grad():
            supplied(model, patch, ['recall'])
            model.conversation([dict(text='', scene=[[2, 7, 0, 224]], valence=0.)])
        recalled_pleasure = float(torch.stack(observed)[..., 0].max().item())
        assert 0.0 < recalled_pleasure <= RECALL_UCS_SCALE < live_pleasure

        # Repeated pull of the same memory yields 0 transfer (still pays step effort).
        trace = experience(P.ucs(torch.tensor([1., -1.])), torch.zeros(2))[:, 2]
        row = torch.arange(2)
        hit = torch.ones(2, dtype=torch.bool)
        first, spent = recall_cost(trace, row, hit, torch.zeros(2, 2, dtype=torch.bool))
        second, _ = recall_cost(trace, row, hit, spent)
        assert first[0].item() == pytest.approx(-RECALL_UCS_SCALE)
        assert .05 + .9 * first[0].item() < 0
        assert (second == 0).all() and (.05 + .9 * second[0].item() > 0)

        # settle_birth rebates a joyful store relative to a painful store.
        def price_for(sign):
            store = LongTermMemory(64, capacity=4)
            step = LocalTrainingStep(1.)
            critic = OperatorCritic(('store',), 8, normalized=True)
            configure(store, critic, step)
            store.ltm_settled[0] = False
            store.ltm_choose_witness.write((0,), torch.ones(1, critic.inputs))
            store.episodic_ucs[0, 2] = sign
            settle_birth(store, [0], used=True, cost=.05)
            step.publish_offline()
            return float(critic(torch.ones(1, critic.inputs))[0, critic.names.index('store')].item())

        assert price_for(-1.) < price_for(1.)
    finally:
        model.End()


def test_store_recall_emits_word_after_dropping_stimulus_reward(tmp_path, monkeypatch):
    import GraphPump
    from test_item18_expect import lesson
    from test_item14_tree_operators import supplied

    model = lesson(tmp_path, monkeypatch, 'look done act activate store recall',
                   {'attentionBudget': 10, 'fourCortices': True, 'sceneShape': '32 32 1'})
    observed = []
    original = GraphPump.cognize

    def read(model, tick):
        observed.append(tick.proprio[:, P.ucs_seats()].clone())
        return original(model, tick)

    monkeypatch.setattr(GraphPump, 'cognize', read)
    try:
        model.eval()
        # Phase 1: store with stimulus reward.
        model.dispatch_per_row_reset([True])
        with monkeypatch.context() as patch, torch.no_grad():
            supplied(model, patch, ['store'])
            model.conversation([dict(text='', scene=[[2, 7, 0, 224]], valence=1.)])
        n_ltm = len(model.ltm)
        trust_before = model.ltm.trust[:n_ltm].clone()
        slots_before = model.ltm.slots[:n_ltm].clone()

        # Phase 2: drop stimulus reward (valence = 0.0) and verify neutral recall
        # + output/terminal credit path leaves truth poles and trust unchanged.
        observed.clear()
        model.dispatch_per_row_reset([True])
        with monkeypatch.context() as patch, torch.no_grad():
            supplied(model, patch, ['recall'])
            model.conversation([dict(text='', scene=[[2, 7, 0, 224]], valence=0.)])
        assert torch.stack(observed)[..., 0].max() > 0
        assert torch.equal(model.ltm.trust[:n_ltm], trust_before)
        assert torch.equal(model.ltm.slots[:n_ltm], slots_before)
        output_reward = OnlineCredit.scale_terminal(torch.tensor([-1.0])).item()
        output_error = OnlineCredit.scale_terminal(torch.tensor([1.0])).item()
        assert output_reward < 0.0 < output_error
    finally:
        model.End()


def test_conceptualize_static_corpus_has_balanced_foils_and_valence(tmp_path):
    from collections import Counter
    import json
    import Assessment

    paths = Assessment.emit_stage_xml('s1_conceptualize', tmp_path, count=24)
    seen = {}
    for split in ('train', 'test'):
        episodes = [ep[1:] for ep in read_conversations(paths[split])]
        assert len(episodes) == 24
        assert Counter(ep[-1]['target'] for ep in episodes) == {
            'Ciao': 4, 'dog': 4, 'mat': 4, '': 12}
        assert Counter((ep[0]['scene'][0][3], ep[-1]['scene'][0][3])
                       for ep in episodes if not ep[-1]['target']) == {
            (a, b): 2 for a in (192, 128, 112) for b in (192, 128, 112) if a != b}
        for i in range(0, len(episodes), 2):
            match, foil = episodes[i:i+2]
            assert match[0] == foil[0]
            assert match[0]['valence'] == 0.
            assert match[-1]['target'] == match[0]['text'] and foil[-1]['target'] == ''
            shifted = [[x+1, y+1, z, level] for x, y, z, level in match[0]['scene']]
            assert match[-1]['scene'] == shifted != foil[-1]['scene']
            assert match[-1]['valence'] == foil[-1]['valence'] == 0.
            if split == 'train' and i < 12:
                assert len(match) == len(foil) == 3
                assert match[1] == foil[1]
                assert match[1]['target'] == match[0]['text']
                assert match[1]['valence'] == .5
                assert match[1]['scene'] == [[x+1, y, z, v] for x, y, z, v in match[0]['scene']]
            else:
                assert len(match) == len(foil) == 2
        seen[split] = {
            json.dumps([{k: v for k, v in turn.items() if k != 'target'} for turn in ep], sort_keys=True)
            for ep in episodes
        }
    assert seen['train'].isdisjoint(seen['test'])
