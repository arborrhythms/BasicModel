import torch
from Memory import STMChunks as C


def test_paired_reduction_intake_and_atomic_full_refusal():
    from GraphTree import Attachment
    from WffRound import reserve
    z = torch.zeros(2, dtype=torch.long)
    live = z == 0
    tree = C.empty(2, 2, 4, nodes=4)
    for _ in range(2):
        tree, _ = C.deposit(tree, torch.rand(2, 4), live, truth=torch.rand(2, 2))
    # Lane 1 already owns three of its four physical slots.
    tree[C.CHILDREN][1, 1, 0] = 2
    rule, push, failed = reserve(tree, z, live, ~live)
    assert failed.tolist() == [False, True]
    assert push.tolist() == [True, False]
    choice = Attachment(z+1, z, z, z+2, ~failed, ~failed, z, z+1, z, z-1, z+1,
                        torch.rand(2, 4), None)
    after, slot = C.deposit(C.apply_choice(tree, choice), torch.rand(2, 4), push)
    assert C.vine(tree).tolist() == [[0, 1], [0, 1]]
    assert C.vine(after)[1].tolist() == [0, 1] and rule[1] == -1
    parent, word = C.vine(after)[0]
    assert word == slot[0] and parent != word
    assert after[C.CHILDREN][0, parent].tolist() == [0, 1]
    assert torch.equal(after[C.BUFFER][:, :2], tree[C.BUFFER][:, :2])




def test_cold_frontier_export_has_only_live_page_inputs():
    from HostReads import accelerator_rules
    from MLXTraining import Page
    from WffFrontier import Cache, Composer, plain_frontier
    from test_parallel_wff import addr, formula
    layer = Composer(3)
    f = formula([(-1, -1), (-1, -1), (0, 1)])
    f = f._replace(weight=layer.weight, identity=torch.zeros_like(f.valid))
    target, cache, reach = addr(2), Cache.empty(f), torch.ones_like(f.valid)
    with torch.no_grad(), accelerator_rules(), Page(None, resident=True) as page:
        result = plain_frontier(layer, f, target, cache, reach)
    assert id(result.idea) in page.values
    assert page.inputs
    assert all(getattr(x, 'fake_mode', None) is None and not x.is_meta for x in page.inputs.values())


def test_head_specific_perception_is_lagged_and_lane_local():
    from AttentionRF import SummitHeads
    from SensoryField import blend_errors, world_weight
    bank = SummitHeads(8, 4, 2, 2)
    basis = (torch.eye(4), torch.eye(4))
    current = torch.zeros(2, 8, 2)
    current[:, :2, 0] = 1.
    idea = torch.eye(4)[:2].expand(2, -1, -1)
    order = torch.zeros(2, 2)
    prior = bank.encode(idea, order)
    prior[1].zero_()  # rollover
    z, mental = bank.perceive(current, prior, basis, beta=.25)
    for h in range(2):
        request = bank.project(idea[:1, h:h+1], order[:1, h:h+1], basis)
        expected = blend_errors(current[:1], request, b=world_weight(.25))
        assert torch.equal(z[0, h], expected[0][0])
        assert torch.equal(mental[0, h], expected[1][0])
    assert not torch.equal(z[0, 0], z[0, 1])
    assert torch.equal(z[1], current[1].expand_as(z[1])) and not mental[1].any()
    hidden = torch.rand(2, 8)
    contact, focus, _ = bank.read(hidden, current, basis, previous=prior, beta=.25)
    # The new commands are still neutral, while the two prior views differ.
    assert not focus.any()
    heads = contact.reshape(2, 2, -1)
    assert heads[0, 0, 0] > heads[0, 1, 0]
    assert torch.equal(heads[1, 0], heads[1, 1])


def test_returning_point_keeps_its_order_when_the_next_command_changes():
    from AttentionRF import SummitHeads
    bank = SummitHeads(8, 4, 3, 2)
    basis = (torch.eye(4),) * 3
    current = torch.zeros(1, 12, 2)
    current[:, [0, 9], 0] = 1.
    prior = bank.encode(torch.eye(4)[:2][None], torch.tensor([[0., 2.]]))
    contact, _, new = bank.read(torch.zeros(1, 8), current, basis, previous=prior)
    # A neutral new request has order one. Its evidence arrives next tick.
    assert torch.equal(new.view(2, 5)[:, -1], torch.full((2,), .5))
    assert torch.equal(contact.view(2, 5)[:, -1], torch.tensor([0., 1.]))
