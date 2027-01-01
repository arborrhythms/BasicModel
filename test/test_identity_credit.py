"""Temporal edges, deferred write credit, and located conceptual composition."""
from types import SimpleNamespace

import pytest
import torch

from AttentionNetwork import OperatorCritic
from BreakPacket import BreakPacket
from IdentityCredit import BindTargetCritic, configure, settle_birth
from LocalLearning import LocalTrainingStep
from TemporaryPools import BindSymbolLinks


def attach(pool, scorer, step, name, evidence):
    rows = torch.tensor([name])
    pool.bind_everywhere(scorer, rows > 0, rows, rows + 100,
        torch.ones(1, pool.width), torch.zeros(1, pool.where_wires), rows,
        torch.rand(1, pool.bind_slots, 14), pool.sigma_active.clone(),
        evidence=torch.tensor([evidence]), step=step)


def test_temporal_subtree_routes_mass_not_sibling_blame():
    pool = BindSymbolLinks(1, bind_slots=3)
    scorer = BindTargetCritic()
    step = LocalTrainingStep(.1)
    attach(pool, scorer, step, 1, [1., 0.])
    attach(pool, scorer, step, 2, [0., 1.])
    earlier = pool.sigma_weight.clone()
    attach(pool, scorer, step, 3, [1., 0.])
    tail = pool.sigma_occ == 103
    assert tail.sum() == 3 and (tail & pool.link_is_fresh).sum() == 1
    assert pool.link_settled[tail].tolist() == [False, True, False]
    mass = pool.sigma_weight[tail]
    assert (mass > 0).all() and (mass <= 1).all()
    torch.testing.assert_close(mass.sum(), torch.tensor(1.))
    assert torch.equal(earlier[0, 1, :2], pool.sigma_weight[0, 1, :2])
    pool.route(torch.tensor([[1., 0., 0.]]), torch.zeros(1, 3), cost=.05, rebate=.2, step=step)
    assert pool.sigma_weight[tail][0] > mass[0]
    torch.testing.assert_close(pool.sigma_weight[tail].sum(), torch.tensor(1.))
    before = scorer.cost_sigma.clone()
    step.publish_offline()
    assert not torch.equal(before, scorer.cost_sigma)
    saved = pool.snapshot()
    pool.resize_streams(2)
    assert torch.equal(pool.link_target_features[0], saved['link_target_features'][0])
    pool.reset()
    pool.resize_streams(1)
    pool.restore(saved)
    assert all(torch.equal(buf, saved[name]) for name, buf in pool.named_buffers())


def test_rollback_and_unused_eviction():
    pool = BindSymbolLinks(1)
    scorer = BindTargetCritic()
    step = LocalTrainingStep(.1)
    packet = BreakPacket()
    with pytest.raises(ValueError, match='reject'), packet.brick(1, pool.sigma_weight.device):
        attach(pool, scorer, step, 1, [1., 0.])
        packet.require(torch.tensor(False), 'reject')
    assert not pool.sigma_active.any() and not step.changes
    attach(pool, scorer, step, 1, [1., 0.])
    attach(pool, scorer, step, 2, [1., 0.])
    pool.release_identity(1)
    pool.sweep_deleted()
    assert step.changes[scorer.cost_sigma]['Q'].abs().sum() > 0
    assert not pool.link_valid[:, 0].any()


def test_recalled_birth_rebate_and_unused_cost_are_once_only():
    store = torch.nn.Module()
    store.columns = ()
    store.capacity = 3
    store.slots = torch.zeros(3, 4)
    step = LocalTrainingStep(1.)
    critic = OperatorCritic(('bind', 'store'), 8, normalized=False)
    configure(store, critic, step)
    store.ltm_settled[:2] = False
    store.ltm_choose_witness.write((0, 1), torch.ones(2, critic.inputs))
    def settle(row, used):
        settle_birth(store, [row], used=used, cost=.05, rebate=.2)
        step.publish_offline()
    with pytest.raises(ValueError, match='reject'), BreakPacket().brick(1, store.slots.device) as packet:
        settle_birth(store, [0], used=True, cost=.05, rebate=.2)
        packet.require(torch.tensor(False), 'reject')
    assert not store.ltm_settled[0]
    settle(0, True)
    assert critic.bias[1, 0] < 0 and not critic.bias[0].any()
    first = critic.bias.clone()
    settle(0, False)
    settle(2, False)
    assert torch.equal(critic.bias, first)
    settle(1, False)
    assert critic.bias[1, 0] > first[1, 0] and store.ltm_settled.all()


def test_recalled_outcome_prices_the_original_store_in_both_directions():
    from Memory import LongTermMemory
    for sign in (-1., 1.):
        memory = LongTermMemory(64, capacity=4)
        step = LocalTrainingStep(1.)
        critic = OperatorCritic(('store',), 8, normalized=True)
        configure(memory, critic, step)
        memory.ltm_settled[0] = False
        memory.ltm_choose_witness.write((0,), torch.ones(1, critic.inputs))
        memory.episodic_ucs[0, 2] = sign
        settle_birth(memory, [0], used=True, cost=.05)
        step.publish_offline()
        assert memory.ltm_settled[0]
        assert sign * critic(torch.ones(1, critic.inputs))[0, critic.names.index("store")] > 0


def test_head_restriction_and_phase():
    from Language import ModifierLayer, GRAMMAR_LAYER_CLASSES
    assert 'compound' not in GRAMMAR_LAYER_CLASSES
    restrict = ModifierLayer.restrict
    gun, oil = torch.tensor([[1., 1., 0.]]), torch.tensor([[0., 1., 1.]])
    universe = torch.ones_like(gun)
    assert torch.equal(restrict(universe, gun), gun)
    assert torch.equal(restrict(gun, universe), gun)
    assert not restrict(gun, 0 * universe).any()
    assert not restrict(0 * universe, gun).any()
    assert not torch.equal(restrict(gun, oil), restrict(oil, gun))
    phases = torch.eye(3)
    assert torch.equal(restrict(phases, phases[1]), phases * phases[1])


def test_region_end_survives_state_stamp_and_tree_join():
    from architecture import POINT_WIRES
    from BasicPercepts import muxed, region_of, when_of, has_state
    from WhereRegistry import WhereRegistry
    from Memory import STMChunks as C
    from GraphTree import Attachment
    registry = WhereRegistry([("text", 16)])
    with torch.no_grad():
        registry.grid.copy_(torch.arange(16, device=registry.grid.device)[:, None])
    span = torch.tensor([[[6, 9], [2, 5]]])
    # The where code of a span is the registry's band of its two occupied endpoints.
    code = registry.span_band(span).detach()
    assert code[0, :, POINT_WIRES].tolist() == [8., 4.]
    clock = torch.ones(1, 2, 4)
    all_wires = torch.cat((code, clock), -1)
    table = muxed(torch.ones(1, 2, 1), torch.stack((all_wires, 1 - all_wires), -1))
    assert not has_state(table, 1)
    assert torch.equal(region_of(table, 1)[..., 0], code)
    assert torch.equal(when_of(table, 1)[..., 0], clock)
    state = C.empty(1, 3, 5, percepts=1)
    x = torch.ones(1, 5)
    one = torch.ones(1, dtype=torch.long)
    for point in span.unbind(1):
        state, node = C.deposit(state, x, one.bool())
        state = C.put(state, node, {C.REGION: point}, one.bool())
    action = Attachment(one, one, one*0, one*2, one.bool(), one.bool(), one, one, one,
                        -one, one, x, None)
    state = C.apply_choice(state, action)
    assert C.gather(state[C.REGION], C.at(state)).tolist() == [[2, 9]]


def test_functional_bind_round_reaches_hubs_and_rolls_back():
    from IdentityCredit import open_links, bind_round, publish_links
    links = BindSymbolLinks(2, bind_slots=3, max_members=3, width=5)
    carry = open_links(links.initial_loop_carry(2, width=5, device=links.sigma_weight.device, dtype=torch.float32), links)
    scorer = BindTargetCritic()
    step = LocalTrainingStep(.1)
    args = (scorer, torch.tensor([True, False]), torch.rand(2, 5),
            torch.rand(2, links.where_wires), torch.tensor([[1., 0.], [0., 1.]]), torch.ones(2, dtype=torch.long))
    carry = bind_round(carry, *args)
    carry = torch.compile(bind_round, fullgraph=True, backend='eager')(carry, *args)
    held = links.snapshot()
    with pytest.raises(ValueError, match='reject'), BreakPacket().brick(2, links.sigma_weight.device) as packet:
        publish_links(links, carry, scorer, step)
        packet.require(torch.tensor(False), 'reject')
    assert all(torch.equal(value, held[key]) for key, value in links.named_buffers())
    publish_links(links, carry, scorer, step)
    assert links.link_valid.sum((1, 2)).tolist() == [3, 0]
    assert links.link_is_fresh.sum() == 2
    torch.testing.assert_close(links.sigma_weight[0, 0, 1] + links.sigma_weight[0, 1, 0], torch.tensor(1.))


def test_bind_and_birth_config_in_training_brick(tmp_path, monkeypatch):
    from xml.etree import ElementTree as ET
    from data import Data
    from Models import BaseModel
    from HostReads import accelerator_rules
    from test_item10_sentence_bricks import _install_space_cut
    from test_no_backprop_everywhere import config
    path = config(tmp_path, 'BasicModel_dev4096.xml', critic=True)
    xml = ET.parse(path)
    # This probe checks the serial critic's explicit concept_ready phase bit.
    ET.SubElement(xml.find('architecture'), 'fourCortices').text = 'false'
    ET.SubElement(xml.find('architecture'), 'bindTargetCritic').text = 'true'
    xml.write(path)
    data = Data()
    data.load('math_chain')
    data.refresh_math_chain(answer_line=False)
    model, _ = BaseModel.from_config(path, data=data)
    try:
        model._batch_size_calibrated = True
        model._install_unit_span_fn()
        _install_space_cut(monkeypatch, model)
        session = model.getOptimizer()
        assert model._concept_owner().components.reference_close.bind_target is not None
        assert model.ltm.ltm_choose_witness.shape == (model.ltm.capacity, model.attention.network.critic.inputs)
        # Match each price to its actual attachment verdict, including
        # refusals after the initial arity check. No forced choices.
        import GraphTree
        from Language import round_cost
        from SentenceAttends import Attends
        from ViterbiCredit import OnlineCredit
        choose, attach, record = Attends._choose_round, GraphTree.attach, OnlineCredit.record
        pending, prices = [], []
        def watch_choice(reader, *args, **kwargs):
            result = choose(reader, *args, **kwargs)
            pending.append((kwargs['concept_ready'], result[7]))
            return result
        def watch_attachment(*args, **kwargs):
            result = attach(*args, **kwargs)
            ready, failed = pending.pop()
            prices.append((ready, failed + result[-1]))
            return result
        compared = []
        def watch_record(tape, turn, features, action, cost, *args, **kwargs):
            ready, failures = prices.pop()
            expected = round_cost() + failures.float() * model.attention.control.illegal_operator_cost
            compared.append((features[:, -2], ready.to(features), cost, expected))
            return record(tape, turn, features, action, cost, *args, **kwargs)
        monkeypatch.setattr(Attends, '_choose_round', watch_choice)
        monkeypatch.setattr(GraphTree, 'attach', watch_attachment)
        monkeypatch.setattr(OnlineCredit, 'record', watch_record)
        with accelerator_rules(), torch.no_grad():
            model.runEpoch(optimizer=session, batchSize=2, max_batches=1)
        assert compared and not pending and not prices
        for feature, ready, actual, expected in compared:
            assert torch.equal(feature, ready)
            assert torch.equal(actual, expected)
        saved = model.mtm.state()
        model.mtm.restore(saved)
        for name, value in model.mtm.bind_links.named_buffers():
            saved_tensor = saved['identity_graph'][name]
            assert torch.equal(value.to(saved_tensor.device), saved_tensor), name
    finally:
        model.End()


def test_forest_critic_prices_acquisition_and_join_separately_at_brick_break():
    from credit_reference import Trajectory
    # A single input feature block, only the number of available roots
    # changes. No answer, parse, label or grammatical identity is an input.
    names = ('intake', 'reduce', *(f'other{i}' for i in range(80)))
    critic = OperatorCritic(names, 127, normalized=True, forest=True)
    state = torch.zeros(4, critic.inputs)
    state[:, -3:] = torch.tensor([[0., 1., 0.], [0., 1., 0.],
                                 [1., 1., 1.], [1., 1., 1.]])
    actions = torch.tensor([0, 1, 0, 1])
    costs = torch.tensor([.25, .75, .75, .25])
    tape = Trajectory.empty(state, 1, 4, critic.inputs)
    tape = tape.record(actions * 0, state, actions, costs, actions * 0, actions >= 0, -torch.ones_like(actions))
    before = critic(state)
    step = LocalTrainingStep(.0005)
    step.cost_credit(SimpleNamespace(critic=critic), tape, tape.cost)
    assert torch.equal(critic(state), before)
    step.publish_offline()
    after = critic(state)
    assert after[0, 0] < after[0, 1]
    assert after[2, 0] > after[2, 1]
    assert torch.equal(after[:, 2:], before[:, 2:])
    assert critic.cost_sigma.abs().sum(0).amax() <= 1


def test_balance_applies_only_to_exploration_and_preserves_menu():
    from Attention import stage_choices
    # At a tie one push competes with three equally priced rules.
    scores = torch.zeros(4, 6)
    idle = torch.zeros(4, 3)
    available = torch.ones(4, dtype=torch.bool)
    legal = torch.ones_like(scores, dtype=torch.bool)
    legal[:, :2] = False
    args = (scores, legal, idle, available, available, available, 2, 5, 6, 6, 7)
    result = stage_choices(*args, 1., cost_critic=True, balance_intake=True)
    assert torch.all(result['action'] >= 2)
    torch.testing.assert_close(result['proposal'], torch.where(result['push'], 2., 6.))
    assert torch.equal(result['probability'], scores.new_full((4,), .25))
    greedy = stage_choices(*args, 0., cost_critic=True, balance_intake=True)
    reference = stage_choices(*args, 0., cost_critic=True)
    assert torch.equal(greedy['action'], reference['action'])
    assert torch.equal(greedy['logits'], reference['logits'])


def test_graph_bind_retains_shift_and_never_selects_its_own_slot():
    import ChunkJournal as journal
    from Memory import STMChunks as C

    identity = torch.tensor([17, 17, 21])
    reserved = torch.tensor([[True, False], [True, True], [False, False]])
    state = {C.IDENTITY: identity[:, None], C.DEPTH: torch.tensor([1, 1, 0]),
             C.ROOTS: torch.zeros(3, 1, dtype=torch.long)}
    records = torch.zeros(3, 4, journal.RECORD_WIDTH, dtype=torch.long)
    values = torch.zeros(3, 4, 4 * 8 + 3)
    column = torch.tensor([2, 2, 2])
    accepted = journal.bind_available(state, records, reserved)
    assert accepted.tolist() == [True, False, False]
    scope = torch.zeros(3, 1, journal.SCOPE_WIDTH, dtype=torch.long)
    scope[:, 0, journal.IDENTITY] = identity
    scope[:, 0, journal.SOURCE] = -6
    scope[:, 0, journal.WORD] = -1
    scope[:, 0, journal.RESOLVED] = 1
    contents = torch.rand(3, 8)
    records, values = journal.record_graph_bind(records, values, column, scope,
        identity, torch.zeros_like(identity), contents, accepted)
    assert not journal.bind_available(state, records, reserved).any()
    assert not records[1:].any() and not values[1:].any()
    row = records[0, 2]
    assert row[2:7].tolist() == [17, -1, -1, -1, -1]
    assert torch.equal(values[0, 2, :8], contents[0])
    origins, leaves = journal.identity_origins(identity[:1], torch.zeros(1, 3, dtype=torch.long),
        row[12:36].reshape(2, -1), row[None], accepted[:1], torch.tensor([2, 5]))
    assert origins.tolist() == [[4, 5, 1]]
    assert leaves.tolist() == [0, 1]


def test_local_forest_charge_exempts_kept_binds_and_does_not_double_charge_failures():
    # Local rule 0 reduces, 1 swaps, 2 binds, 3 is unary. The critic
    # columns are deliberately permuted relative to these local indices.
    chooser = SimpleNamespace(_pair_rewrite_rules=torch.tensor([False, True, False]),
                              r_apply=1, _rule_menu_columns=torch.tensor([3, 2, 0, 1]))
    network = SimpleNamespace(operation_layer=chooser, critic=SimpleNamespace(names=range(6)))
    actions = torch.tensor([[0, 0, 3, 2, 1, 4, -1]])
    raw = torch.tensor([[1., 5., 1., 1., 5., 1., 0.]])
    state = SimpleNamespace(action=actions, active=actions >= 0, cost=raw.clone())
    charges = LocalTrainingStep.forest_charge(network, state, 1., 4.)
    assert charges.tolist() == [[0., 4., 0., 4., 4., 0., 0.]]
    assert torch.equal(raw, state.cost)


def test_explicit_antecedent_survives_soft_mention_publication():
    from MemoryLink import Occurrence, link

    first, second, mention = [('ltm', 'name-v1', i) for i in (1, 2, 3)]
    entries = {key: SimpleNamespace(pending=False, symbol=None, occurrences=(key,),
                                    refinement={'member_order': 0}) for key in (first, second)}
    records = []
    pool = SimpleNamespace(entries=entries, token_of=lambda key: key,
        value_of=lambda entry, **kw: torch.ones(4),
        bind=lambda target, address, **kw: target, record_reading=lambda *args: None,
        reference_ledger=SimpleNamespace(_record_key=lambda *args, **kw: records.append(args)))
    resolver = SimpleNamespace(bind_target=BindTargetCritic())
    owner = SimpleNamespace(mtm=pool, components=SimpleNamespace(reference_close=resolver))
    for target in (first, second):
        site = Occurrence(mention, selected=target, order=0)
        assert link(owner, site, {}, value=torch.rand(4), where=None, when=0, stream=0) == target
        assert records[-1] == (target, mention, 0)


def test_binding_credit_only_rebates_a_complete_successful_root():
    chooser = SimpleNamespace(_bind_rules=torch.tensor([False, True]),
                              r_apply=1, _rule_menu_columns=torch.tensor([3, 2, 0]))
    network = SimpleNamespace(operation_layer=chooser, critic=SimpleNamespace(names=range(4)))
    actions = torch.tensor([[2, 2, 2, 2, 2, 3, -1]])
    phase = torch.tensor([[[1,0,0], [1,1,0], [1,0,1], [1,0,0], [1,0,0], [1,0,0], [1,0,0]]])
    state = SimpleNamespace(action=actions, active=actions >= 0, state=phase,
                            cost=torch.tensor([[1., 1., 1., 5., 2., 1., 0.]]))
    charge = LocalTrainingStep.binding_charge(network, state, 1., 4.)
    assert charge.tolist() == [[-4., 4., 4., 0., -4., 0., 0.]]


def test_reserved_mention_teaches_isolated_cost_only_at_the_break():
    critic = OperatorCritic(('bind', 'other'), 16, normalized=True, forest=True)
    x = torch.zeros(2, 4, 16)
    x[..., -3:] = 1
    tape = SimpleNamespace(state=x)
    closing = x[0].clone()
    closing[:, -2:] = 0
    before = critic(closing)
    for successful in (False, True):
        step = LocalTrainingStep(.0005)
        step.simplex[critic.cost_sigma] = True
        step.reservation_credit(critic, tape, torch.full((2, 4), .25 if successful else 0.), 1/64)
        assert torch.equal(critic(closing), before)
        step.publish_offline()
        after = critic(closing)
        if successful:
            assert (after[:, 0] < before[:, 0]).all()
        else:
            assert torch.equal(after, before)
        assert torch.equal(after[:, 1:], before[:, 1:])
        assert (x[..., -3:] == 1).all()


def test_pump_shift_owns_trial_address_independent_of_concept_order():
    import ChunkJournal as journal
    from Memory import STMChunks as C

    tree = C.empty(3, 4, 8, percepts=1, order_caps=(4, 4))
    gate = torch.tensor([True, True, False])
    tree, _ = C.deposit(tree, torch.rand(3, 8), gate, row=torch.tensor([0, 4, 0]))
    scope = torch.zeros(3, 4, journal.SCOPE_WIDTH, dtype=torch.long)
    records = torch.zeros(3, 4, journal.RECORD_WIDTH, dtype=torch.long)
    options = dict(word=torch.full((3,), -1), index=torch.tensor([1, 2, 3]),
                   resolved=gate, free_ids=torch.tensor([17, 18]), records=records)
    original, _ = journal.push(tree, scope, gate, **options)
    shifted, stamp = journal.push(tree, scope, gate, graph_mention=True, **options)
    assert original[C.IDENTITY][0, 0] == -1
    assert stamp[:, 0, journal.SOURCE].tolist() == [-2, -3, 0]
    assert journal.bind_available(shifted, records, torch.zeros(3, 2, dtype=torch.bool)).tolist() == gate.tolist()
    assert torch.equal(tree[C.ROWS], shifted[C.ROWS])
    assert torch.equal(tree[C.BUFFER], shifted[C.BUFFER])


def test_unnamed_competition_excludes_mentions_from_previous_documents_and_lanes():
    from ReferenceClose import ReferenceClose
    stamps = [(0, 8), (0, 9), (1, 10), (0, 10)]
    pool = SimpleNamespace(closes={0: 10}, entries={
        i: SimpleNamespace(refinement={'mentions': {i: pair}})
        for i, pair in enumerate(stamps)})
    menu = {i: {'token': i} for i in pool.entries}
    assert ReferenceClose._discourse_menu(pool, menu, 0, 1) == {}
    assert list(ReferenceClose._discourse_menu(pool, menu, 0, 2)) == [3]
    assert list(ReferenceClose._discourse_menu(pool, menu, 0, 3)) == [1, 3]


def test_birth_witness_storage_follows_births_through_cache_and_compaction():
    from IdentityCredit import BirthRows
    def table(capacity):
        return BirthRows(SimpleNamespace(slots=torch.empty(0), capacity=capacity), 34730)
    durable, resident = table(16384), table(4096)
    assert sum(t.nbytes for bank in (durable, resident) for t in bank.buffers()) < 2**19
    x = torch.randn(2, 34730).to(durable.values)
    durable.write((16383, 0), x)
    assert len(durable.values) == 3
    rows = torch.tensor([0, 1, 2])
    at = torch.tensor([0, 77, 16383])
    resident.remap(durable, rows, at, reset=True)
    resident.write((1,), x[:1])
    durable.remap(resident, at, rows)
    durable.remap(durable, rows, at, reset=True)
    assert torch.equal(durable.index_select(0, rows), x[[1, 0, 0]])
    assert len(durable.values) == 4
    saved = durable.state_dict(prefix='birth.')
    loaded = table(16384)
    settled = durable.slots == 0
    loaded.prepare(saved, 'birth', settled)
    loaded.load_state_dict({k.removeprefix('birth.'): v for k, v in saved.items()})
    assert torch.equal(loaded.index_select(0, rows), x[[1, 0, 0]])
    legacy = {'birth': x}
    small = table(2)
    small.prepare(legacy, 'birth', torch.tensor([True, False]))
    assert torch.equal(legacy['birth.values'][1:], x[1:])


def test_ltm_birth_witness_survives_strict_reload_then_reset():
    from IdentityCredit import configure
    from Memory import LongTermMemory
    def store():
        obj = LongTermMemory(32, 16, percept_width=28, relation_capacity=32, episodic_concepts=2)
        configure(obj, SimpleNamespace(names=('store',), inputs=64), None)
        return obj
    a, b = store(), store()
    a.append_idea(torch.randn(32), trust=.5)
    a.ltm_choose_witness.write((0,), torch.randn(1, 64))
    a.ltm_settled[0] = False
    a.episodic_ucs[0] = torch.tensor([.75, 0., -.75])
    b.load_state_dict(a.state_dict(), strict=True)
    assert not b.ltm_settled[0]
    assert torch.equal(b.episodic_ucs, a.episodic_ucs)
    assert torch.equal(b.ltm_choose_witness.values, a.ltm_choose_witness.values)
    b.reset()
    assert b.ltm_settled.all() and len(b.ltm_choose_witness.values) == 1


@pytest.mark.parametrize("error", [0., 1.])
@torch.no_grad()
def test_output_prices_bind_and_only_current_antecedent(error):
    from IdentityCredit import open_links, bind_round, publish_links, settle_bind
    from MTMSuperposition import MTMIdentitySuperposition
    links = BindSymbolLinks(1, bind_slots=3, max_members=3, width=5)
    sup = MTMIdentitySuperposition(width=5)
    scorer = BindTargetCritic()
    critic = OperatorCritic(('bind', 'other'), 16, normalized=True, forest=True)
    step = LocalTrainingStep(.01)
    carry = open_links(links.initial_loop_carry(1, width=5, device=torch.device('cpu'),
                                              dtype=torch.float32), links, sup)
    for _ in range(2):
        carry = bind_round(carry, scorer, torch.tensor([True]), torch.ones(1, 5),
                           torch.zeros(1, links.where_wires), torch.tensor([[1., 0.]]),
                           torch.ones(1, dtype=torch.long), superposition=sup)
    publish_links(links, carry, scorer, step)
    pending = links.link_pending.clone()
    assert pending.sum() == 1
    before = links.sigma_weight.clone()
    old = scorer.cost_sigma.clone()
    original = critic.cost_sigma.clone()
    witness = torch.rand(1, 16)
    witness[:, -3:] = torch.tensor([1., 0., 0.])
    settle_bind(step, critic, witness, torch.tensor([True]), torch.tensor([error]),
                cost=.015625, rebate=.25, links=links)
    assert not links.link_pending.any()
    assert (links.sigma_weight[pending] > before[pending]).item() == (error == 0.)
    assert torch.equal(links.sigma_weight[:, 0, 0], before[:, 0, 0])
    assert torch.equal(old, scorer.cost_sigma) and torch.equal(original, critic.cost_sigma)
    step.publish_offline()
    assert not torch.equal(old, scorer.cost_sigma)
    assert not torch.equal(original[0], critic.cost_sigma[0])


@torch.no_grad()
def test_closed_bind_replaces_partial_lesson_and_ignores_terminal_sum(monkeypatch):
    from ViterbiCredit import Decision
    from util import TheXMLConfig

    original = TheXMLConfig.get
    monkeypatch.setattr(TheXMLConfig, 'get', lambda key, *a, **kw:
                        True if key == 'architecture.bindTargetCritic' else original(key, *a, **kw))
    critic = OperatorCritic(('bind', 'motor'), 16, normalized=True, forest=True)
    chooser = SimpleNamespace(_bind_rules=torch.tensor([True]), _pair_rewrite_rules=torch.tensor([False]),
                              r_apply=0, _rule_menu_columns=torch.tensor([0]))
    net = SimpleNamespace(critic=critic, operation_layer=chooser, field_width=0, downward=None)
    step = LocalTrainingStep(.001)
    step.begin_online(net, pages=1)
    recorded = []
    corrections = critic.corrections

    def watch(features, action, target, active, **kw):
        recorded.extend(zip(action[active].tolist(), target[active].tolist()))
        return corrections(features, action, target, active, **kw)

    monkeypatch.setattr(critic, 'corrections', watch)
    zero = torch.zeros(1, dtype=torch.long)
    one = zero + 1
    for pending in (1, 0):
        x = torch.rand(1, 16)
        x[:, -3:] = torch.tensor([1., pending, 0.])
        decision = Decision(x, zero, zero.float() + step._td.base, zero, one.bool(),
                            one, zero, zero, zero.bool())
        step.cost_credit(net, decision, torch.tensor([9.]))
    # A successful partial reservation consumes a turn, not an illegal
    # action. Its complete-root witness settles once against the answer.
    price = step._td.base
    step.finish_online(net, torch.zeros(1))
    assert [goal for action, goal in recorded if action == 0] == [price, 0.]
    assert [goal for action, goal in recorded if action == 1] == [9., 9.]


@torch.no_grad()
def test_packed_bind_routes_each_answer_to_its_own_episode():
    from IdentityCredit import open_links, bind_round, publish_links, settle_bind
    scorer = BindTargetCritic()
    links = BindSymbolLinks(1, bind_slots=3, max_members=3, width=5)
    carry = open_links(links.initial_loop_carry(1, width=5, device=torch.device('cpu'),
                                              dtype=torch.float32), links)
    for episode in (0, 0, 1):
        carry = bind_round(carry, scorer, torch.tensor([True]), torch.ones(1, 5),
                           torch.zeros(1, links.where_wires), torch.tensor([[1., 0.]]),
                           torch.ones(1, dtype=torch.long), episode=torch.tensor([episode]))
    step = LocalTrainingStep(.01)
    publish_links(links, carry, scorer, step)
    before = links.sigma_weight.clone()
    critic = OperatorCritic(('bind',), 16, normalized=True, forest=True)
    settle_bind(step, critic, torch.rand(2, 16), torch.tensor([True, True]),
                torch.tensor([[0.], [1.]]), cost=.015625, rebate=.25, links=links)
    assert links.sigma_weight[0, 0, 1] > before[0, 0, 1]
    assert links.sigma_weight[0, 0, 2] < before[0, 0, 2]


def test_partial_forest_cannot_reverse_the_closed_witness_or_swap_poles():
    from LocalLearning import _protect_reservation

    correction = torch.tensor([0., -1., 0.])
    partial = torch.tensor([1., 2., -3.])
    assert torch.equal(_protect_reservation(partial, correction), torch.tensor([1., 0., -3.]))
    assert torch.equal(_protect_reservation(-partial, correction), -partial)
    assert torch.equal(_protect_reservation(partial, torch.zeros_like(partial)), partial)

    step = LocalTrainingStep(.5)
    weights = torch.tensor([[1., -1., 0.], [1., -1., 0.]])
    request = torch.tensor([[-4., 4., -1.], [-4., 4., -1.]])
    step.q(weights, request)
    step._bound_refund(weights, torch.tensor([True, False]))
    prices = step.resolve()[weights]
    assert torch.equal(prices[0], torch.zeros(3))
    assert torch.equal(prices[1], weights[1] + .5 * request[1])
