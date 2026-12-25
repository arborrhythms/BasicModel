import torch


def test_one_identity_store_seat_lifetime_and_legacy_restore():
    from Memory import MediumTermMemory
    from IdentityCredit import open_links
    mtm = MediumTermMemory(streams=2, concept_dim=4)
    links = mtm.bind_links
    assert links is mtm.superposition
    gate = torch.ones(2, dtype=torch.bool)
    one = gate.long()
    basis = torch.eye(4)
    links.bind_batch(gate, one, one+1, basis[:2], torch.zeros(2, links.where_wires), one)
    links.soft_bind(0, basis[2], tick=4, order=2, bind_seat=0, concept_row=3)
    carry = links.initial_loop_carry(2, width=4, device=one.device, dtype=basis.dtype)
    opened = open_links(carry, links, links)
    assert torch.equal(opened[1][0, 0], basis[2])
    assert opened[2][0, 0] == 2 and opened[11][0, 0] == 4
    assert torch.equal(links.sigma_intension[0, 0, 0], basis[2])
    state = mtm.state()
    graph = state['identity_graph']
    old = {k:v for k,v in graph.items() if k.startswith(('chain_', 'part_'))}
    state['identity_graph'] = {k:v for k,v in graph.items() if k not in old}
    state['mtm_superposition'] = dict(state.pop('identity_metadata'), buffers=old)
    mtm.restore(state)
    assert links.part_valid[0].any()
    links._clear_mask(torch.arange(links.bind_slots)[None] == 0)
    assert not links.part_valid[0].any()
    assert links.sigma_active[1, 0]
    mtm.resize_streams(3)
    assert links.chain_bind_seat[2].eq(-1).all()
    assert links.sigma_occ[2].eq(-1).all()


def test_outer_price_is_round_plus_the_actual_inner_settlement(monkeypatch):
    import IdentityCredit as ic
    from AttentionNetwork import OperatorCritic
    from LocalLearning import LocalTrainingStep
    from Memory import MediumTermMemory
    step = LocalTrainingStep(.01)
    links = MediumTermMemory(streams=1, concept_dim=4).identity
    scorer = ic.BindTargetCritic()
    carry = ic.open_links(links.initial_loop_carry(1, width=4, device='cpu', dtype=torch.float32), links)
    for _ in range(2):
        carry = ic.bind_round(carry, scorer, torch.tensor([True]), torch.ones(1, 4),
            torch.zeros(1, links.where_wires), torch.tensor([[1., 0.]]), torch.ones(1, dtype=torch.long))
    ic.publish_links(links, carry, scorer, step)
    critic = OperatorCritic(('bind',), 16, normalized=True, forest=True)
    seen = []
    original = links.settle_links
    def capture(price, mass, **kw):
        seen.append(price[mass > 0])
        return original(price, mass, **kw)
    monkeypatch.setattr(links, 'settle_links', capture)
    labels = []
    teach = ic.teach
    def observe(step, owner, index, x, target, active):
        if owner is critic:
            labels.append(target[active])
        return teach(step, owner, index, x, target, active)
    monkeypatch.setattr(ic, 'teach', observe)
    ic.settle_bind(step, critic, torch.rand(1, 16), torch.tensor([True]),
                   torch.tensor([.8], requires_grad=True), cost=.015625, rebate=.25, links=links)
    assert len(seen) == len(labels) == 1
    assert seen[0].numel() == 1 and not seen[0].requires_grad
    assert torch.equal(labels[0], seen[0] + .015625)
    assert not links.link_pending.any()


def test_option_prices_replace_only_the_delegating_witness():
    from ViterbiCredit import Decision
    z = torch.zeros(3, dtype=torch.long)
    decision = Decision(z[:, None], z, z.float(), z, z.bool(), z, z, z, z.bool())
    chosen = torch.tensor([[0, 1, 3], [0, -1, 2], [2, 1, -1]])
    delegated = torch.tensor([[0, 1], [2, -1], [-1, 1]])
    costs = torch.tensor([[.25, .5], [.75, .9], [.2, .125]], requires_grad=True)
    result = decision._replace(options=torch.stack((delegated, costs), -1)).prices(
        chosen, torch.ones(3), .125)
    assert torch.equal(result, torch.tensor([[.375, .625, 1.], [1., 1., .875], [1., .25, 1.]]))
    assert not result.requires_grad


@torch.no_grad()
def test_parallel_bind_settles_once_without_charging_its_neighbor(monkeypatch):
    from types import SimpleNamespace
    from AttentionNetwork import OperatorCritic
    from LocalLearning import LocalTrainingStep
    from ViterbiCredit import Decision
    from util import TheXMLConfig
    original = TheXMLConfig.get
    monkeypatch.setattr(TheXMLConfig, 'get', lambda key, *args, **kw:
                        True if key == 'architecture.bindTargetCritic' else original(key, *args, **kw))
    critic = OperatorCritic(('bind', 'act'), 16, normalized=True, forest=True)
    chooser = SimpleNamespace(_bind_rules=torch.tensor([True]), _pair_rewrite_rules=torch.tensor([False]),
                              r_apply=0, _rule_menu_columns=torch.tensor([0]))
    net = SimpleNamespace(critic=critic, operation_layer=chooser, field_width=0, downward=None)
    step = LocalTrainingStep(.001)
    step.begin_online(net, pages=1)
    base = step._td.base
    recorded = []
    correct = critic.corrections
    def watch(features, action, target, active, **kw):
        recorded.extend(zip(action[active].tolist(), target[active].tolist()))
        return correct(features, action, target, active, **kw)
    monkeypatch.setattr(critic, 'corrections', watch)
    z = torch.zeros(1, dtype=torch.long)
    decision = Decision(torch.rand(1, 16), z-1, z.float()+base, z, ~z.bool(), z+1, z, z,
                        z.bool(), concurrent=torch.tensor([[0, 0]]), options=torch.tensor([[[1., .25]]]))
    step.cost_credit(net, decision, torch.tensor([9.]))
    step.finish_online(net, torch.ones(1))
    assert sorted(recorded) == [(0, base + .5), (1, base + .25)]


def test_recycled_chain_drops_prior_symbolic_handle():
    from MTMSuperposition import MTMIdentitySuperposition
    members = MTMIdentitySuperposition(max_chains=2, width=3)
    for tick, token in enumerate(('first', 'second', 'third')):
        members.bind_handle(0, token, token, features=torch.eye(3)[tick], tick=tick)
    assert not members.are_equated(0, 'first', 'third')
    assert not members.handle_distribution(0, 'first')['members']
    assert members.handle_distribution(0, 'second')['dominant'] == 'second'


def test_look_owns_only_the_immediate_next_observation():
    from types import SimpleNamespace
    from ViterbiCredit import OnlineCredit
    state = torch.rand(3, 5)
    episode = torch.zeros(3, dtype=torch.long)
    live = episode == 0
    choices = torch.tensor([0, 1, 0])
    step = OnlineCredit.empty(state, 3, 5, 0)
    step = step.record(episode, state, choices, state[:, 0], episode, live, episode-1)
    network = SimpleNamespace(critic=SimpleNamespace(names=('look', 'act')))
    seen = []
    session = SimpleNamespace(cost_credit=lambda net, prior, goal: seen.append(prior))
    q = torch.rand(3, 2)
    observed = torch.tensor([.25, .5, .75])
    paid = step.bootstrap(session, network, torch.tensor([1, 1, 2]), episode, live, q, q.isfinite(),
                          observed=observed)
    assert paid.tolist() == [True, False, False]
    price = seen[0].prices(choices[:, None], torch.ones(3), .125)
    assert price.flatten().tolist() == [.375, 1., 1.]


def test_online_credit_close_scales_large_terminal_below_clamp():
    from types import SimpleNamespace
    from ViterbiCredit import OnlineCredit
    raw = torch.tensor([0., 0.2, 2.78, 11.85])
    scaled = OnlineCredit.scale_terminal(raw)
    assert scaled[0].item() == 0.
    assert bool((scaled[1:] > scaled[:-1]).all())
    assert bool((scaled < 0.5).all())

    state = torch.rand(1, 5)
    ep = torch.zeros(1, dtype=torch.long)
    live = ep == 0
    step_cost = torch.tensor([0.05])
    book = OnlineCredit.empty(state, 1, 5, 0)
    book = book.record(ep, state, torch.tensor([1]), step_cost, ep, live, ep - 1)
    targets = []
    network = SimpleNamespace(critic=SimpleNamespace(names=('look', 'done')))
    session = SimpleNamespace(
        cost_credit=lambda net, pending, goal: targets.append(goal.clone()),
        finish_online=lambda net: None,
    )
    book.close(session, network, torch.tensor([10.0]), 0.)
    assert len(targets) == 1
    assert targets[0].item() < 0.55
    assert targets[0].item() < 1.0


def test_done_beats_stalling_under_scaled_terminal():
    from types import SimpleNamespace
    from ViterbiCredit import OnlineCredit
    state = torch.rand(1, 5)
    ep = torch.zeros(1, dtype=torch.long)
    live = ep == 0
    c_step = torch.tensor([0.05])
    raw_terminal = torch.tensor([10.0])
    network = SimpleNamespace(critic=SimpleNamespace(names=('look', 'done')))
    done_now = []
    session_now = SimpleNamespace(
        cost_credit=lambda net, pending, goal: done_now.append(goal.clone()),
        finish_online=lambda net: None,
    )
    b0 = OnlineCredit.empty(state, 1, 5, 0).record(ep, state, torch.tensor([1]), c_step, ep, live, ep - 1)
    b0.close(session_now, network, raw_terminal, 0.)

    stall_targets = []
    session_stall = SimpleNamespace(
        cost_credit=lambda net, pending, goal: stall_targets.append(goal.clone()),
        finish_online=lambda net: None,
    )
    b_stall = OnlineCredit.empty(state, 1, 5, 0).record(ep, state, torch.tensor([0]), c_step, ep, live, ep - 1)
    # Next step takes done whose optimal Q is done_now[0], so stalling pays an extra c_step.
    q_next = torch.tensor([[1.0, float(done_now[0].item())]])
    b_stall.bootstrap(session_stall, network, torch.tensor([1]), ep, live, q_next, q_next.isfinite())
    assert stall_targets[0].item() > done_now[0].item()
    assert torch.isclose(stall_targets[0], done_now[0] + c_step)


def test_terminal_share_only_changes_the_grammar_witness():
    from ViterbiCredit import Decision
    z = torch.zeros(2, dtype=torch.long)
    decision = Decision(z[:, None], z, z.float(), z, z.bool(), z, z, z, z.bool())
    actions = torch.tensor([[0, 1], [2, 1]])
    end = torch.tensor([.25, .375])
    goals = end + torch.tensor([.125, .375])
    result = decision.prices(actions, goals, .125, terminal=end)
    assert torch.equal(result[:, 0], goals - end + .125 * end)
    assert torch.equal(result[:, 1], goals)
    options = torch.tensor([[[0., .5]], [[1., .25]]])
    delegated = decision._replace(options=options).prices(actions, goals, .125, terminal=end)
    assert torch.equal(delegated, torch.tensor([[.625, .375], [.421875, .375]]))


def test_forest_close_charges_one_round_and_leaves_simultaneous_motor_whole():
    from types import SimpleNamespace
    from ViterbiCredit import OnlineCredit
    x = torch.rand(2, 4)
    episode = torch.zeros(2, dtype=torch.long)
    live = episode == 0
    base = 1. / 64
    cost = torch.full((2,), base)
    book = OnlineCredit.empty(x, 2, 4, 0)
    book = book.record(episode, x, episode, cost, episode, live, episode + 1)
    network = SimpleNamespace(critic=SimpleNamespace(forest=True))
    seen = []

    def settle(net, receipt, goals, *, terminal):
        actions, active = receipt.witnesses()
        assert active.all()
        seen.append(receipt.prices(actions, goals, base, terminal=terminal))

    session = SimpleNamespace(cost_credit=settle, finish_online=lambda net: None)
    losses = torch.tensor([2.78, 11.85])
    book.close(session, network, losses, 0.)
    prices, = seen
    compressed = .5 * losses / (1. + losses)
    assert torch.equal(prices[:, 0], cost + base * compressed)
    assert torch.equal(prices[:, 1], cost + compressed)
    assert base < prices[0, 0] < prices[1, 0] < 2 * base


def test_graph_owned_bind_store_is_the_checkpoint_and_resize_authority():
    import weakref
    from Memory import MediumTermMemory
    class Owner:
        pass
    owner = Owner()
    mtm = MediumTermMemory(streams=1, concept_dim=4)
    owner.bind_links = MediumTermMemory(streams=1, concept_dim=4).identity
    mtm._owner = weakref.ref(owner)
    links = owner.bind_links
    gate = torch.ones(1, dtype=torch.bool)
    one = gate.long()
    links.bind_batch(gate, one, one + 1, torch.ones(1, 4),
                     torch.zeros(1, links.where_wires), one)
    saved = mtm.state()
    assert saved['identity_graph']['sigma_weight'].sum() > 0
    links.reset()
    mtm.restore(saved)
    for name, value in links.named_buffers():
        assert torch.equal(value.cpu(), saved['identity_graph'][name]), name
    mtm.resize_streams(2)
    assert links.batch_size == 2 and mtm.identity.batch_size == 1
