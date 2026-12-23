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
