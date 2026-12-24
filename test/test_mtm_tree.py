"""A lane's MTM links attach to the graph for one pump tick."""
import pytest
import torch
from CognitiveState import CognitiveState
from ConceptGeometry import Geometry
from MTMSuperposition import MTMIdentitySuperposition


def linked():
    sup = MTMIdentitySuperposition(batch_size=2, max_chains=3, max_participants=3)
    sup.chain_active[0, :2] = True
    sup.part_valid[0, :2] = True
    sup.part_concept_row[0, :2] = torch.tensor([[5, 0, -1], [0, 2, 99]])
    sup.part_mass[0, :2] = torch.tensor([[1., .5, 1.], [1., 1., 1.]])
    sup.chain_bind_seat[0, 1] = 0
    return sup


def test_cross_order_return_precedes_choice_and_does_not_cascade():
    sup = linked()
    cog = CognitiveState.from_open(torch.zeros(2, 6, 2), bind_slots=1)
    cog.symbols[:, 5, 0] = 1.
    cog.bind_slice[:, 0, 1] = .75
    expected = sup.coactivate_at_summit(cog)
    tree = sup.attach(cog)
    out = tree.ascend(cog)
    assert torch.equal(out.symbols, expected.symbols)
    assert out.symbols[0, 0].tolist() == [.5, .75]
    assert out.symbols[0, 2].tolist() == [0., .75]
    assert torch.equal(out.symbols[1], cog.symbols[1])
    assert not cog.symbols[:, 0].any()


def test_downward_request_uses_tick_entry_links_and_one_expansion():
    from GraphPump import summon
    sup = linked()
    geom = Geometry(torch.tensor([0, 2, 5, 5]), torch.tensor([True, True, True, False]),
                    torch.tensor([0, 4, 1, 4, 4, 2]))
    field = torch.rand(6, 2, 2)
    tree = sup.attach(CognitiveState.from_open(field.transpose(0, 1)))
    sup.part_mass.zero_()
    sup.part_concept_row.zero_()
    request = torch.zeros(2, 4, 2)
    request[:, 2, 1] = 1.
    request[:, 3, 0] = 1.  # padding
    live = torch.ones(2, dtype=torch.bool)
    def step(request, live):
        return summon(field, request, geom, live, tree=tree)
    run = torch.compile(step, backend='eager', fullgraph=True)
    result, named = run(request, live)
    expected, _ = summon(field, request, geom, live)
    expected[0, 0, 0, 1] = .5
    assert named.all() and torch.equal(result, expected)
    assert not result[2].any()  # no same-tick second hop
    assert torch.equal(run(request, ~live)[0].squeeze(2), field)
    assert torch.equal(run(request * 0, live)[0].squeeze(2), field)


@pytest.mark.parametrize('incremental', [False, True])
def test_live_tree_shares_one_attachment_without_another_pump(tmp_path, monkeypatch, incremental):
    from Assessment import begin_echo_lesson
    from test_item18_expect import lesson
    from test_item17_places import nominate
    from MTMSuperposition import MTMTree
    import GraphPump
    monkeypatch.setenv('BASICMODEL_MTM_TREE', '1')
    monkeypatch.setenv('BASICMODEL_INCREMENTAL_AC', str(int(incremental)))
    model = lesson(tmp_path, monkeypatch, 'look enqueue act done',
                   architecture_overrides={'fourCortices': 'true'})
    try:
        begin_echo_lesson(model, include_act=True)
        model.eval()
        nominate(model, ('alpha',))
        events = []
        def watch(owner, name, label=None):
            original = getattr(owner, name)
            def traced(*args, **kwargs):
                events.append((label or name, args[0] if owner is MTMTree else None))
                return original(*args, **kwargs)
            monkeypatch.setattr(owner, name, traced)
        watch(GraphPump, 'cognize')
        watch(MTMTree, 'ascend', 'identity')
        watch(model, 'Summit')
        watch(model.attention.network.cortex, 'ascend' if incremental else 'forward')
        watch(MTMTree, 'descend')
        watch(GraphPump, 'imagine')
        watch(model.mtm, 'summit_coactivate')
        model.understand(model.inputSpace.prepInput(['alpha']))
        # The whole-field builder runs inside Summit. The incremental
        # builder runs before it. Both must consume the identity return.
        build = ['ascend', 'Summit'] if incremental else ['Summit', 'forward']
        tick = ['cognize', 'identity', *build, 'descend', 'imagine']
        assert len(events) >= 2 * len(tick)
        assert [name for name, _ in events] == tick * (len(events) // len(tick))
        for at in range(0, len(events), len(tick)):
            assert events[at+1][1] is events[at+4][1]
    finally:
        model.End()


def test_carried_bind_cue_changes_the_next_ac_winner():
    from types import SimpleNamespace as NS
    from Attention import Attention
    from AttentionRF import Cortex
    from IdentityCredit import BindTargetCritic, bind_round, open_links

    sup = MTMIdentitySuperposition(batch_size=1, bind_slots=3, width=5)
    carry = open_links(sup.initial_loop_carry(1, width=5, device=torch.device('cpu'),
                                              dtype=torch.float32), sup)
    cortex = Cortex(NS(rows=64, order_caps=(32, 32)))
    cortex.incremental = True
    owner = NS(network=NS(cortex=cortex))
    walk = NS(model=NS(expectation_beta=.1))
    blank = CognitiveState.from_open(torch.zeros(1, 64, 2))

    def prepare(tail):
        cog = blank.with_bind_seats(tail)
        return Attention.ascend(owner, walk, cog, tree=sup.attach(cog))

    before, earlier = prepare(carry[0])
    carry = bind_round(carry, BindTargetCritic(), torch.tensor([True]), torch.ones(1, 5),
                       torch.zeros(1, sup.where_wires), torch.tensor([[1., 0.]]),
                       torch.ones(1, dtype=torch.long), superposition=sup)
    # Model the link to the new seat explicitly. Reserving a seat alone
    # does not establish that a particular concept belongs to the chain.
    sup.chain_active[0, 0] = True
    sup.chain_bind_seat[0, 0] = 0
    sup.part_valid[0, 0, 0] = True
    sup.part_concept_row[0, 0, 0] = 3
    sup.part_mass[0, 0, 0] = 1.
    after, returning = prepare(carry[0])
    assert not before.symbols.any() and not earlier[2].any()
    assert after.symbols[0, 3].tolist() == [1., 0.]
    assert (returning[2].view(-1, 4)[:, 2] == 4 / 64).any()
    assert not blank.symbols.any()


def test_examined_lane_is_isolated_while_waking_peer_uses_chain_both_ways():
    from GraphPump import summon
    sup = linked()
    for bank in (sup.chain_active, sup.part_valid, sup.part_concept_row, sup.part_mass):
        bank[1].copy_(bank[0])
    cog = CognitiveState.from_open(torch.zeros(2, 6, 2))
    cog.symbols[:, 5, 0] = 1.
    tree = sup.attach(cog).waking(torch.tensor([True, False]))
    observed = tree.ascend(cog)
    assert observed.symbols[:, 0, 0].tolist() == [0., .5]
    geom = Geometry(torch.arange(6), torch.ones(6, dtype=torch.bool), torch.arange(6))
    request, named = summon(cog.symbols.transpose(0, 1), cog.symbols, geom,
                            torch.ones(2, dtype=torch.bool), tree=tree)
    assert named.all()
    assert request[0, :, 0, 0].tolist() == [0., .5]
    assert not cog.symbols[:, 0].any()
    assert sup.part_valid[:, 0].all()

    # The next encounter, with identical evidence, chooses a different
    # percept only in the waking lane. The observation itself stays intact.
    from dataclasses import make_dataclass
    from GraphPump import gate
    values = torch.ones(2, 2, 1, 2)
    values[1] *= 1.25
    bank = make_dataclass('Bank', [('values', torch.Tensor)])(values)
    perceived = gate(bank, request[:2, :, 0], .5, two_way=True)
    assert perceived.values[:, :, 0, 0].tolist() == [[.5, .75], [.625, .625]]
    assert perceived.values[:, :, 0, 0].argmax(0).tolist() == [1, 0]
    assert torch.equal(bank.values[0], torch.ones_like(bank.values[0]))


@torch.no_grad()
def test_active_links_preserve_summit_operator_prices_and_decisions():
    from types import SimpleNamespace
    from Attention import stage_choices
    from AttentionNetwork import OperatorCritic
    from AttentionRF import Cortex

    n = 32
    sup = MTMIdentitySuperposition(batch_size=n, max_chains=2, max_participants=2)
    sup.chain_active[:, 0] = True
    sup.part_valid[:, 0] = True
    sup.part_mass[:, 0] = torch.tensor([1., .5])
    sup.part_concept_row[:, 0] = torch.tensor([48, 3])
    current = torch.rand(n, 64, 2)
    current[:, 3] = 0.
    current[:, 48, 0] = 1.
    entry = CognitiveState.from_open(current)
    old = sup.coactivate_at_summit(entry)
    new = sup.attach(entry).ascend(entry)
    assert (new.symbols[:, 3, 0] > entry.symbols[:, 3, 0]).all()
    encoded = SimpleNamespace(stm=torch.rand(n, 19), tail=torch.rand(n, 8))
    ac = Cortex(SimpleNamespace(rows=64, order_caps=(32, 32)))
    expected = ac(*old.conceptual_fields(), encoded)
    got = ac.finish(ac.ascend(*new.conceptual_fields(), routes=ac.prepare_routes()), encoded)
    assert torch.equal(expected, got)
    critic = OperatorCritic(('look', 'done', 'enqueue', 'bind', 'act'), got.shape[1],
                            normalized=True, forest=True, phase_width=0)
    live = torch.ones(n, dtype=torch.bool)

    def decide(state):
        q = critic.evaluate(state)[0]
        scores = -q[:, :-1]
        result = stage_choices(scores, torch.ones_like(scores, dtype=torch.bool),
                               -q[:, -1:].expand(-1, 3), live, live, live,
                               2, 3, 4, 5, 4, 0., summit_drive=torch.ones(n))
        return q, result['action']

    prices, actions = decide(got)
    reference, choices = decide(expected)
    assert torch.equal(prices, reference)
    assert torch.equal(actions, choices)
