"""Parallel construction and closed-root evaluation contracts."""
import torch

from Attention import stage_choices
from Memory import STMChunks as C


def test_parallel_intake_and_motor_do_not_displace_binary():
    # look, done, binary, enqueue, act
    scores = torch.tensor([[0., 0., 2., 4., 1.], [0., 0., 2., -1., 1.]])
    live = torch.ones(2, dtype=torch.bool)
    choice = stage_choices(scores, torch.ones_like(scores, dtype=torch.bool),
                           torch.zeros(2, 3), live, live, live,
                           2, 3, 4, 5, 4, 0., parallel=True)
    assert choice['push'].tolist() == [True, False]
    assert choice['rule'].tolist() == [0, 0]
    assert choice['stroke'].all()


def make_tree(n=3):
    from WffRound import start
    tree = C.empty(1, n, 4, nodes=16, percepts=1)
    for i in range(n):
        tree, _ = C.deposit(tree, torch.full((1, 4), float(i)), torch.tensor([True]))
    columns = [None]*26
    columns[17] = torch.zeros(1, n, 2, dtype=torch.long)
    columns[22] = torch.full((1, n), -1)
    columns[24] = torch.zeros(1, n, 1)
    columns[25] = torch.zeros(1, 10, 2, 2, dtype=torch.long)
    return start(((), (), (tree, tuple(columns), ()), (), (), (), ()))


def test_spill_keeps_oldest_operand_live_and_ordered():
    from WffRound import spill, replace, reset
    g = spill(make_tree(), torch.tensor([True]))
    tree, cols, _ = g[2]
    assert C.vine(tree).tolist() == [[1, 2, -1]]
    assert C.held(tree)[0, 0]
    tree, slot = C.deposit(tree, torch.ones(1, 4), torch.tensor([True]))
    assert slot.item() == 3
    tree = C.with_roots(tree, torch.tensor([[1, 2, -1]]))
    g = spill(replace(g, tree, cols), torch.tensor([False]))
    assert C.vine(g[2][0]).tolist() == [[0, 1, 2]]
    tree, _ = reset(g[2][0], g[4], torch.tensor([True]))
    assert not C.held(tree).any()


from WffFrontier import Address, Bindings, Cache, Formula, compose, understand


def formula(children, negate=()):
    n = len(children)
    values = torch.rand(1, n, 3, 2)
    neg = torch.zeros(1, n, dtype=torch.bool)
    neg[:, list(negate)] = True
    return Formula(torch.tensor([children]), torch.rand(1, n, 3), neg,
                   torch.ones_like(neg), values, torch.zeros(1, dtype=torch.long))


def addr(i):
    return Address(torch.tensor([i]), torch.zeros(1, dtype=torch.long))


def test_frontier_deep_single_graph_and_generation():
    f = formula([(-1,-1)] + [(j,-1) for j in range(127)], range(1,128))
    compiled = torch.compile(understand, backend='eager', fullgraph=True)
    from HostReads import HostReads, accelerator_rules
    target, cache = addr(127), Cache.empty(f)
    compiled(f, target, cache)
    with accelerator_rules(), HostReads() as census:
        result = compiled(f, target, cache)
    census.assert_boundary()
    torch.testing.assert_close(result.idea, f.values[:, 0].flip(-1))
    assert result.steps == 127
    assert compiled(f, addr(127), result.cache).steps == 0
    assert not understand(f._replace(generation=f.generation+1), addr(127), result.cache).complete.any()


def test_order_scope_and_reuse():
    f = formula([(-1,-1),(-1,-1),(0,1),(2,-1),(3,-1)], [3,4])
    a, b = f.values[:, 0], f.values[:, 1]
    w = f.operator[:, 2, :, None]
    expected = (.5 + .125*w)*a + (.25-.125*w)*b + .25*a*b
    mid = understand(f, addr(2), Cache.empty(f))
    result = understand(f, addr(4), mid.cache)
    assert result.steps == 2
    torch.testing.assert_close(result.idea, expected)
    swapped = f._replace(children=f.children.flip(-1))
    assert not torch.equal(understand(swapped, addr(2), Cache.empty(f)).idea, expected)
    assert torch.equal(understand(f, addr(3), mid.cache).idea, expected.flip(-1))
    bad = f._replace(children=torch.tensor([[[-1,-1],[-1,-1],[2,1],[2,-1],[3,-1]]]))
    assert not understand(bad, addr(4), Cache.empty(f)).complete.any()


def test_correlated_uses_open_cache_and_overflow():
    f = formula([(-1,-1),(-1,-1),(0,1)])
    domain = torch.rand(1,1,2,3,2)
    env = Bindings(torch.tensor([[7]]), torch.tensor([[2]]), torch.tensor([[7,7,-1]]),
                   domain, torch.tensor([[[.25,.75]]]), torch.tensor([[0]]))
    cache = Cache(torch.ones_like(f.values), torch.tensor([[True,True,False]]), f.generation)
    result = understand(f, addr(2), cache, env, 2)
    assert result.complete.all()
    x = domain[:, 0]
    expected = (.75*x + .25*x.square())
    torch.testing.assert_close(result.idea, .25*expected[:, 0] + .75*expected[:, 1])
    assert not result.cache.ready[:, :2].any()
    over = understand(f, addr(2), cache, env, 1)
    assert over.overflow.all() and not over.complete.any()


def test_nested_shadowing_and_disjoint_quantifier_domains():
    # exists x. pair(x, forall x. x) with two independent two-point domains.
    f = formula([(-1,-1),(-1,-1),(1,-1),(0,2),(3,-1)])
    domain = torch.rand(1,2,2,3,2)
    env = Bindings(torch.tensor([[3,3]]), torch.tensor([[4,2]]),
                   torch.tensor([[3,3,-1,-1,-1]]), domain, torch.ones(1,2,2),
                   torch.tensor([[1,2]]))
    def quant(x, exists):
        a, b = x.unbind(-1)
        return torch.stack((a.amax(1) if exists else a.amin(1),
                            b.amin(1) if exists else b.amax(1)), -1)
    def unary(x, slot):
        return x * (.5+.5*f.operator[:,slot,None,:,None])
    inner = quant(unary(domain[:,1],2), False)[:,None]
    left = domain[:,0]
    w = f.operator[:,3,None,:,None]
    outer = (.5+.125*w)*left + (.25-.125*w)*inner + .25*left*inner
    expected = quant(unary(outer,4), True)
    result = understand(f, addr(4), Cache.empty(f), env, 2)
    assert not result.overflow.any()
    torch.testing.assert_close(result.idea, expected)


def test_pump_sections_apply_the_closed_idea_before_descent(monkeypatch):
    from types import SimpleNamespace
    import GraphPump
    import WffCompiler
    order = []

    class Space:
        def __init__(self, name):
            self.name = name

        def __call__(self, tick):
            order.append(self.name)
            return tick

        def reverse(self, tick):
            order.append('-'+self.name)
            assert tick.inputs.current[0].sum() > 0
            assert tick.inputs.current[1].sum() == 0
            return tick

    ps, cs, ss = Space('ps'), Space('cs'), Space('ss')
    model = SimpleNamespace(wff_assignments=8, perceptualSpace=ps, symbolSpace=ss, _concept_owner=lambda: cs)
    reader = SimpleNamespace(model=model, _walk_state=SimpleNamespace(codebook_w=None))
    GraphPump.cognize(model, SimpleNamespace(owner=cs))
    class Inputs:
        current = torch.zeros(2, 3, 2)

        def cognitive_state(self):
            return SimpleNamespace(with_symbols=lambda v: SimpleNamespace(current=v))

        def with_cognitive(self, cog):
            return cog
    def evaluate(*args):
        order.append('treelet')
        return WffCompiler.Effects(None, torch.ones(2, 3, 2), torch.tensor([True, False]), None)
    monkeypatch.setattr(WffCompiler, 'evaluate', evaluate)
    monkeypatch.setattr(WffCompiler, 'projection', lambda m, x, codes, idea, mask: idea)
    live = torch.ones(2, dtype=torch.bool)
    tick = GraphPump.Descent(reader, Inputs(), None, None, None, ~live, None, (), None)
    tick, _ = GraphPump.apply(tick, None, None)
    GraphPump.imagine(model, tick)
    assert order == ['ps', 'cs', 'ss', 'treelet', '-ss', '-cs', '-ps']


def test_live_lexical_close_runs_inside_one_pump(tmp_path, monkeypatch):
    from test_item18_expect import lesson
    from test_item17_places import nominate
    from Assessment import begin_echo_lesson
    from HostReads import accelerator_rules
    import GraphPump
    import GraphTree
    model = lesson(tmp_path, monkeypatch, 'look enqueue understand done',
                   dict(singlePump=True, parallelWff=True))
    try:
        begin_echo_lesson(model)
        model.eval()
        # A one-letter word: its letter and its word are the same extent, so one
        # enqueue covers it whichever occurrence the untrained field prefers.
        # A longer word read letter by letter leaves a forest that this
        # grammar, which has no binary operator, cannot close.
        nominate(model, ('a',))
        events = []
        published = []
        def trace(name):
            original = getattr(GraphPump, name)
            def traced(*args, **kwargs):
                events.append(name)
                result = original(*args, **kwargs)
                if name == 'apply':
                    published.append(result[1].state.statistics.detach())
                return result
            monkeypatch.setattr(GraphPump, name, traced)
        for name in ('cognize', 'apply', 'imagine'):
            trace(name)
        def forbidden(*args):
            raise AssertionError('intermediate graph execution')
        for name in ('highlight', 'inject', 'finish'):
            monkeypatch.setattr(GraphTree, name, forbidden)
        from AttentionNetwork import AttentionNetwork
        original = AttentionNetwork.decide
        def forced(network, *args, **kwargs):
            result = original(network, *args, **kwargs)
            scores = torch.full_like(result.scores, -8.)
            for op in ('enqueue', 'done', 'understand'):
                scores[:, model.attention.control.rule_names.index(op)] = 8.
            return result._replace(scores=scores, idle=torch.zeros_like(result.idle))
        monkeypatch.setattr(AttentionNetwork, 'decide', forced)
        with torch.no_grad(), accelerator_rules():
            model.understand(model.inputSpace.prepInput(['a']))
        assert events == ['cognize','apply','imagine'] * len(published)
        assert len(published) >= 2
        assert published[-1][0,1] == 1
    finally:
        model.End()


def test_parallel_snapshot_at_capacity_and_atomic_reservation():
    from types import SimpleNamespace as NS
    from ClauseScope import ClauseScope
    from GraphTree import Attachment
    import WffRound as w
    grammar = make_tree(4)
    tree, columns, _ = grammar[2]
    scope = ClauseScope((), (NS(method_name='non'),))
    owner = NS(interpret=NS(mandatory=True),
               _concept_allocator=NS(layer=lambda order: NS(concept_rows=lambda op: op)),
               similarity_codebook=NS(W=torch.ones(3, 4)))
    language = NS(clause_scope=scope, _typed_orders=False, rule_names=('part','non','understand'),
                  operator_concept=lambda kind, op: op+1, rule_available=torch.ones(3,dtype=torch.bool))
    model = NS(attention=NS(control=language), _concept_owner=lambda: owner)
    chooser = NS(training=False, r_apply=1, r_reduce=1, _bind_rules=torch.tensor([False]),
                 _pair_rewrite_rules=torch.tensor([False]), _rule_menu_columns=torch.arange(2))
    yes = torch.tensor([True])
    zero = torch.tensor([0])
    edits = w.plan(model, chooser, tree, columns, torch.ones(1,3), torch.zeros(1,3),
                   yes, zero, torch.ones(1,2,dtype=torch.bool), yes)
    assert edits.unary.tolist() == [[-1,-1,0,0]]
    assert edits.understand.item() == -1  # lexical leaf
    grammar = w.wrap(model, grammar, edits)
    before, columns, _ = grammar[2]
    choice = Attachment(zero+1, zero, zero, zero+2, yes, yes, zero, zero+1,
                        zero, zero-1, zero+1, torch.ones(1,4), None)
    reduced = C.apply_choice(before, choice)
    grammar = w.spill(w.replace(grammar, reduced, columns), yes)
    after, slot = C.deposit(grammar[2][0], torch.full((1,4), 4.), yes)
    roots = C.vine(after)[0]
    assert roots[-1] == slot
    assert after[C.CHILDREN][0,roots[-2]].tolist() == [2,3]
    assert after[C.CHILDREN][0,roots[:2],0].tolist() == [0,1]
    assert C.vine(tree).tolist() == [[0,1,2,3]]
    from WffCompiler import start, view
    cache = start(reduced, 1).cache
    def read_target():
        return w.plan(model, chooser, view(reduced, cache), columns, torch.ones(1,3),
                      torch.zeros(1,3), yes, zero-1, torch.ones(1,2,dtype=torch.bool), yes).understand
    assert torch.equal(read_target(), C.at(reduced))
    cache.ready[0, C.at(reduced)] = True
    assert read_target().item() == -1
    assert torch.equal(after[C.BUFFER][0,:4], tree[C.BUFFER][0,:4])


def test_refused_pair_keeps_both_operands_and_unread_leaf():
    from WffRound import reserve
    tree = list(C.empty(1, 2, 1, nodes=4, percepts=1))
    tree[C.ROOTS] = torch.tensor([[0,1]])
    tree[C.DEPTH] = torch.tensor([2])
    tree[C.CHILDREN][0,1,0] = 2
    rule, pushing, failed = reserve(tree, torch.tensor([0]), torch.tensor([True]), torch.tensor([False]))
    assert rule.item() == -1 and not pushing.any() and failed.all()
    assert C.vine(tree).tolist() == [[0,1]]


def test_parse_bind_is_inert_until_its_target_is_compiled():
    from IdentityCredit import open_links
    from TemporaryPools import BindSymbolLinks
    from ReferenceClose import ReferenceClose
    from OrderContract import rule_id
    from GraphTree import Attachment
    from WffRound import snapshot
    from WffCompiler import Request, evaluate, start

    links = BindSymbolLinks(1, bind_slots=2, width=3, where_wires=24)
    pool = open_links(links.initial_loop_carry(1, width=3, device='cpu', dtype=torch.float32), links)
    original = tuple(x.clone() for x in pool)
    tree = C.empty(1, 3, 3, nodes=8, percepts=1, order_caps=(4,4))
    yes, zero = torch.tensor([True]), torch.tensor([0])
    tree, first = C.deposit(tree, torch.rand(1,3), yes, row=zero, truth=torch.rand(1,2))
    tree, second = C.deposit(tree, torch.rand(1,3), yes, row=zero+1, truth=torch.rand(1,2))
    one = zero + 1
    build = Attachment(one, zero, zero, one, yes, yes, zero, one, one, zero-1, one,
                       C.gather(tree[C.BUFFER], second), zero + rule_id('bind'))
    tree = tuple(C.apply_choice(tree, build))
    root = C.at(tree)
    assert root.item() != second.item()
    syntax = snapshot(tree, None, zero, True, {})
    saved = tuple(x.clone() for x in tree)
    state = start(tree, 2, pool)
    codes = torch.rand(8,3)
    scorer = ReferenceClose(None)
    def read(node, state, pool):
        return evaluate(Request(syntax, Address(node, zero), ~yes, zero-1),
                        state, codes, 2, pool, scorer)
    other = read(first, state, pool)
    assert all(torch.equal(x,y) for x,y in zip(other.pool, original))
    assert not other.state.cache.ready[0,root]
    result = read(root, other.state, other.pool)
    assert result.state.cache.ready[0,root]
    assert not result.publish.any()
    assert result.state.proposals[4].sum() == 1
    assert not result.pool[4].any()
    replay = read(root, result.state, result.pool)
    assert all(torch.equal(x,y) for x,y in zip(replay.pool,result.pool))
    assert all(torch.equal(x,y) for x,y in zip(replay.state.proposals,result.state.proposals))
    reduced = tuple(C.apply_choice(tree, build._replace(
        stack_arity=zero+2, rule_id=zero+rule_id('surface'))))
    closed = snapshot(reduced, None, zero, True, {})
    end = evaluate(Request(closed, Address(zero-1, zero), yes, zero-1),
                   result.state, codes, 2, pool, scorer)
    assert end.publish.all() and end.pool[4].sum() == 1
    next_state = end.state.reset(yes)
    assert not next_state.cache.ready.any()
    assert torch.equal(next_state.published[:, 0], end.idea)
    stale = read(root, next_state, end.pool)
    assert not stale.state.cache.ready.any()
    assert all(torch.equal(x,y) for x,y in zip(stale.pool,end.pool))
    assert all(torch.equal(x,y) for x,y in zip(saved,tree))
    assert all(torch.equal(x,y) for x,y in zip(pool,original))


def test_lca_disjoint_uncertain_clauses_fit_and_joint_overflow_is_reported():
    from BreakPacket import BreakPacket
    from Meaning import require_sentence_tensor
    import pytest
    f = formula([(-1,-1), (-1,-1), (0,1), (-1,-1), (-1,-1), (3,4), (2,5)])
    env = Bindings(torch.tensor([[1,2]]), torch.tensor([[6,6]]),
                   torch.tensor([[1,1,-1,2,2,-1,-1]]), torch.rand(1,2,3,3,2),
                   torch.full((1,2,3), 1/3), torch.zeros(1,2,dtype=torch.long))
    result = understand(f,addr(6),Cache.empty(f),env,3)
    assert result.complete.all()
    # Interleaving both sets of uses requires all nine joint assignments.
    mixed = env._replace(uses=torch.tensor([[1,2,-1,1,2,-1,-1]]))
    result = understand(f,addr(6),Cache.empty(f),mixed,8)
    assert not result.complete.any()
    packet = BreakPacket()
    with pytest.raises(OverflowError,match='wffAssignments'):
        with packet.brick(1,'cpu'):
            require_sentence_tensor(~result.overflow, 'WFF joint binding exceeds wffAssignments',
                                    OverflowError, streams=True)
            assert not packet.sound().any()
    assert understand(f,addr(6),Cache.empty(f),mixed,9).complete.all()


def test_local_composer_learns_only_live_roles_and_has_a_bounded_output():
    from WffFrontier import Composer
    from LocalLearning import LocalTrainingStep
    layer = Composer(3)
    ports = torch.tensor([[[[.5, .1]]*3, [[.2, .4]]*3]]).expand(2,-1,-1,-1)
    key = torch.full((2, 3), .3)
    pair = torch.tensor([True, False])
    x, y = ports.unbind(1)
    before = layer(x, y, key, pair, ~pair)
    before.sum().backward()
    assert layer.weight.grad[:, :3].abs().sum() > 0
    assert torch.equal(before[1], x[1].flip(-1))
    with torch.no_grad():
        learn = LocalTrainingStep(.1)
        learn.composition(layer, ports, key, pair, torch.ones_like(x), pair)
        assert torch.equal(before, layer(x, y, key, pair, ~pair))
        learn.publish_offline()
        after = layer(x, y, key, pair, ~pair)
        assert not torch.equal(before[0], after[0])
        assert torch.equal(before[1], after[1])
        assert (after >= 0).all() and (after <= 1).all()


def test_compiler_rollover_clears_private_state_only_on_advanced_lanes():
    from WffCompiler import start
    tree = C.empty(2, 3, 4, nodes=8, percepts=1)
    mask = torch.tensor([True, False])
    state = start(tree, 2, (torch.ones(2, 4, dtype=torch.bool), torch.ones(2, 4, 2)))
    failed = torch.ones_like(mask)
    state = state._replace(overflow=failed, packet_overflow=failed)
    reset = state.reset(mask)
    assert torch.equal(reset.overflow, ~mask)
    assert reset.packet_overflow.all()
    for before, after in zip(state.proposals, reset.proposals):
        assert before.dtype == after.dtype
        assert not after[0].any() and torch.equal(after[1], before[1])


def test_bind_without_critic_and_saturated_or_wide_mention_banks():
    from GraphTree import Attachment
    from OrderContract import rule_id
    from IdentityCredit import open_links
    from TemporaryPools import BindSymbolLinks
    from ReferenceClose import ReferenceClose
    from WffCompiler import Request, start, evaluate
    from WffRound import snapshot
    yes, zero = torch.tensor([True]), torch.tensor([0])
    one = zero + 1
    tree = C.empty(1, 3, 3, nodes=8, percepts=1, order_caps=(4,4))
    value, truth = torch.rand(1,3), torch.rand(1,2)
    tree, _ = C.deposit(tree, value, yes, row=zero, truth=truth)
    bind = Attachment(one, zero, zero, one, yes, yes, zero, one, one, zero-1, one,
                      value, zero + rule_id('bind'))
    tree = tuple(C.apply_choice(tree, bind))
    request = Request(snapshot(tree, None, zero, True, {}), addr(-1), yes, zero-1)
    codes = torch.rand(8,3)
    result = evaluate(request, start(tree, 1), codes, 8)
    assert result.publish.all()
    torch.testing.assert_close(result.idea, value[..., None] * truth[:, None])
    for width, used in ((8, 8), (13, 12)):
        links = BindSymbolLinks(1, bind_slots=width, width=3, where_wires=24)
        pool = open_links(links.initial_loop_carry(1, width=3, device=codes.device, dtype=torch.float32), links)
        pool[2].zero_()
        pool[4][:, :used] = True
        pool[5][:, :used] = True
        pool[6].fill_(2)
        end = evaluate(request, start(tree, 1, pool), codes, 8, pool, ReferenceClose(None))
        assert end.publish.all() and not end.state.overflow.any()
        if used == width:
            torch.testing.assert_close(end.idea, result.idea)
            assert all(torch.equal(a,b) for a,b in zip(end.pool, pool))
        else:
            weights = end.pool[7][0, used]
            assert weights.count_nonzero() == 8
            torch.testing.assert_close(weights.sum(), torch.tensor(1.))


def test_concurrent_commands_share_one_suffix_and_update_critic():
    from types import SimpleNamespace
    from AttentionNetwork import OperatorCritic
    from LocalLearning import LocalTrainingStep
    from credit_reference import Trajectory
    from WffRound import Edits, credit
    grammar = make_tree(2)
    names = ('binary', 'enqueue', 'understand', 'interpret', 'non', 'unused')
    critic = OperatorCritic(names, 8)
    chooser = SimpleNamespace(_rule_menu_columns=torch.tensor([0,3,4]), r_reduce=1, _push_menu_column=1)
    state = torch.ones(1,8)
    tape = Trajectory.empty(state, 2, 1, 8).parallel(2)
    zero = torch.tensor([0])
    yes = zero == 0
    edits = Edits(torch.tensor([[0,1]]), torch.tensor([[1,0]]), zero+1)
    tape = credit(SimpleNamespace(rule_names=names), chooser, tape, zero, state, zero,
                  zero.float(), zero, yes, zero-1, .01, yes, edits, grammar, zero, zero)
    targets = tape.returns(torch.ones(1), 2, .1)
    rows, active, goals = tape.witnesses(targets)
    assert rows[active].tolist() == [0,1,2,3,4]
    assert (goals[active] == targets[0,0]).all()
    learner = LocalTrainingStep(.1)
    learner.cost_credit(SimpleNamespace(critic=critic, write=None), tape, targets)
    learner.publish_offline()
    assert critic.coverage.tolist() == [1,1,1,1,1,0,0]
    assert critic(state)[0,:5].ne(0).all()


def test_attention_idea_coordinates_are_separate_from_lexical_buffer():
    from WffCompiler import start, view
    tree = make_tree()[2][0]
    cache = start(tree, 1).cache
    cache.idea[0, 2, 3] = torch.tensor([.4, .9])
    cache.ready[0, 2] = True
    columns = view(tree, cache)
    assert columns[C.BUFFER] is tree[C.BUFFER]
    assert torch.equal(columns[C.IDEA], cache.idea)
    assert torch.equal(columns[C.READY], cache.ready)


def test_incremental_idle_leaf_and_cached_ports_do_not_extract_scalars():
    from WffFrontier import incremental
    from HostReads import accelerator_rules
    f = formula([(-1,-1), (-1,-1), (0,1), (2,0)])
    cache = understand(f, addr(2), Cache.empty(f)).cache
    values = torch.where(cache.ready[..., None, None], cache.idea, f.values)
    ready = cache.ready | (f.children == -1).all(-1)
    samples = [(addr(i).node.clamp_min(0), addr(i).node >= 0) for i in (-1, 0, 2, 3)]
    with accelerator_rules(), torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
        results = [incremental(f, slot, active, ready, values) for slot, active in samples]
    assert not any(e.key in ('aten::item','aten::_local_scalar_dense') for e in prof.key_averages())
    assert [int(r[2]) for r in results] == [0,0,0,1]
    torch.testing.assert_close(results[-1][1][:, 3], understand(f, addr(3), cache).idea)


def test_forest_snapshot_types_and_reach_match_reference_after_swap():
    from OrderContract import rule_id, tree_types
    from TemporaryPools import BindSymbolLinks
    from WffRound import refresh, replace
    grammar = make_tree(3)
    tree, columns, _ = grammar[2]
    state = list(tree)
    state[C.BLOCK_ENDS] = C.block_ends(1, (3,3,3), 'cpu')
    state[C.ROWS][:, :3] = torch.tensor([0, 3, 1])
    for i, (rule, links) in enumerate((('surface', (0,1)), ('bind', (3,-1)),
                                       ('surface', (4,2)), ('surface', (1,0))), 3):
        seat = i if i < 6 else 3
        state[C.CHILDREN][:,seat] = torch.tensor(links)
        state[C.RULE][:,seat] = rule_id(rule)
        grammar = refresh(replace(grammar, tuple(state), columns))
        state = list(grammar[2][0])
        expected = tree_types(tuple(state[:C.TYPES]))
        assert torch.equal(state[C.TYPES], torch.stack(expected, -1))
        assert torch.equal(state[C.REACH], BindSymbolLinks.closure(state[C.CHILDREN]).bool())


def test_reuse_exported_frontier_across_choices_and_live_weight_updates():
    from HostReads import HostReads, accelerator_rules
    from WffFrontier import Composer, plain_frontier
    f = formula([(-1,-1), (-1,-1), (0,1), (2,-1)])
    layer = Composer(3)
    f = f._replace(weight=layer.weight, identity=torch.zeros_like(f.valid))
    reach = torch.ones_like(f.valid)
    cache = Cache.empty(f)
    with torch.no_grad(), accelerator_rules():
        first = plain_frontier(layer, f, addr(3), cache, reach)
        graph = layer._frontier[1]
        expected = understand(f, addr(3), cache)
        torch.testing.assert_close(first.idea, expected.idea)
        layer.weight[:, 3].zero_()
        swapped = f.children.clone()
        swapped[:, 2] = swapped[:, 2].flip(1)
        f = f._replace(children=swapped)
        for node in (-1, 2, 3):
            address = addr(node)
            with HostReads() as reads:
                actual = plain_frontier(layer, f, address, cache, reach)
            reads.assert_boundary()
            assert layer._frontier[1] is graph
            expected = understand(f, address, cache)
            torch.testing.assert_close(actual.idea, expected.idea)
            assert torch.equal(actual.cache.ready, expected.cache.ready)
        assert first.idea.any() and not actual.idea.any()


def test_plain_export_no_host_predicate_for_mixed_depths_and_invalid_root():
    from WffFrontier import Composer, plain_frontier
    from HostReads import accelerator_rules
    n, width = 256, 7
    # A full-depth chain, a broken link and a cycle share one static signature.
    batch = 3
    links = torch.tensor([[(-1,-1), (-1,-1), (0,1)] + [(i-1,-1) for i in range(3,n)]])
    links = links.repeat(batch,1,1)
    links[1, -1, 0] = n
    links[2, -1, 0] = n-1
    layer = Composer(width)
    mask = torch.zeros(batch,n,dtype=torch.bool)
    negate = mask.clone()
    negate[:,3::2] = True
    identity = mask.clone()
    identity[:,4::2] = True
    version = torch.zeros(batch,dtype=torch.long)
    f = Formula(links, torch.rand(batch,n,width), negate, ~mask,
                torch.rand(batch,n,width,2), version, layer.weight, identity)
    cache = Cache.empty(f)
    samples = [Address(version + i, version) for i in (-1,0,2,n-1)]
    with torch.no_grad(), accelerator_rules():
        direct = plain_frontier(layer, f, samples[2], cache, ~mask)
        requests = [(a, cache) for a in samples] + [(samples[2], direct.cache)]
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
            actual = [plain_frontier(layer, f, a, c, ~mask) for a,c in requests]
        assert not any(e.key in ('aten::item', 'aten::_local_scalar_dense') for e in prof.key_averages())
        for (a,c), result in zip(requests, actual, strict=True):
            reference = understand(f, a, c, reachable=~mask)
            assert torch.equal(result.complete, reference.complete)
            assert torch.equal(result.cache.ready, reference.cache.ready)
            torch.testing.assert_close(result.idea, reference.idea)
            torch.testing.assert_close(result.cache.idea, reference.cache.idea)
        assert actual[3].complete.tolist() == [True, False, False]


def test_native_tail_mixed_binary_unary_and_bfloat16_rounding():
    from WffFrontier import Composer, plain_frontier
    from HostReads import accelerator_rules
    source = formula([(-1,-1), (-1,-1), (0,1), (2,-1), (1,3), (4,-1)], [3])
    layer = Composer(3)
    reach = torch.ones_like(source.valid)
    with torch.no_grad(), accelerator_rules():
        for dtype in (torch.float32, torch.bfloat16):
            f = source._replace(weight=layer.weight, identity=~reach,
                                values=source.values.to(dtype), operator=source.operator.to(dtype))
            cache = Cache.empty(f)
            result = plain_frontier(layer, f, addr(5), cache, reach)
            expected = understand(f, addr(5), cache, reachable=reach)
            torch.testing.assert_close(result.idea, expected.idea)
            torch.testing.assert_close(result.values, expected.values)
            assert result.complete.all() and result.idea.dtype == dtype


@torch.no_grad()
def test_private_pin_reuses_storage_and_matches_functional_history():
    from WffCompiler import _pin
    for dtype in (torch.float32, torch.long, torch.bool):
        bank = torch.zeros(3, 12, 16, 5, dtype=dtype)
        reference = bank.clone()
        for tick in range(14):
            row = torch.tensor([tick, 11-tick, 0])
            publish = torch.tensor([True, True, tick % 2 == 0])
            active = torch.tensor(tick != 4)
            value = torch.full_like(bank[:, 0], tick + 1)
            reference = _pin(reference, value, row, publish & active)
            assert _pin(bank, value, row, publish, active) is bank
            assert torch.equal(bank, reference)


@torch.no_grad()
def test_shared_publication_destination_and_projection():
    from WffCompiler import _publication_address, _write_column, projection
    generation = torch.tensor([0, -1, 2, 3])
    publish = torch.tensor([True, True, False, True])
    banks = [torch.randn(4, 3, 8, 2), torch.randint(8, (4, 3, 5))]
    destination = _publication_address(banks[0], generation, publish, torch.tensor(True))
    for bank in banks:
        expected = bank.clone()
        value = torch.ones_like(bank[:, 0])
        expected[0, 0] = value[0]
        assert _write_column(bank, value, *destination) is bank
        assert torch.equal(bank, expected)
    codes, idea = torch.rand(256, 32), torch.rand(4, 16, 2)
    for dtype in (torch.bfloat16, torch.float32):
        current = torch.zeros(4, 256, 2, dtype=dtype)
        expected = (idea.transpose(1, 2) @ codes[:, :16].T).transpose(1, 2)
        expected = torch.where(publish[:, None, None], expected.to(current), 0.)
        assert torch.equal(projection(None, current, codes, idea, publish), expected)


def test_parallel_wff_conjoins_multiple_remembers_via_s1_conjunction():
    """Multiple remember() calls under parallel_wff link clauses via S1 conjunction nodes in STM."""
    from Memory import STMChunks
    from OrderContract import rule_id

    B, N, D = 1, 8, 4
    stm = STMChunks.empty(B, N, D)
    stm, c1 = STMChunks.allocate_chunk(stm, torch.tensor([True]))
    result = list(stm)
    result[STMChunks.ROOTS] = torch.tensor([[int(c1), -1, -1, -1, -1, -1, -1, -1]])
    result[STMChunks.DEPTH] = torch.tensor([1])
    stm, c2 = STMChunks.allocate_chunk(tuple(result), torch.tensor([True]))
    result = list(stm)
    result[STMChunks.ROOTS] = torch.tensor([[int(c2), int(c1), -1, -1, -1, -1, -1, -1]])
    result[STMChunks.DEPTH] = torch.tensor([2])
    result[STMChunks.BUFFER][0, int(c1)] = torch.tensor([1., 0., 0., 0.])
    result[STMChunks.BUFFER][0, int(c2)] = torch.tensor([0., 1., 0., 0.])
    result[STMChunks.TRUTH][0, int(c1)] = torch.tensor([0.9, 0.1])
    result[STMChunks.TRUTH][0, int(c2)] = torch.tensor([0.8, 0.2])
    stm = STMChunks.mark_remembered(tuple(result), torch.tensor([True]))

    conj_rule = rule_id('conjunction')
    stm, conj_root = STMChunks.conjoin(stm, torch.tensor([True]), c1, c2, op_concept=42, rule=conj_rule, order=1)
    assert int(STMChunks.root(stm)[0]) == int(conj_root[0])
    assert int(stm[STMChunks.DEPTH][0]) == 1
    assert stm[STMChunks.CHILDREN][0, int(conj_root[0])].tolist() == [int(c1), int(c2)]
    assert int(stm[STMChunks.RULE][0, int(conj_root[0])]) == conj_rule
    assert int(stm[STMChunks.OPERATOR][0, int(conj_root[0])]) == 42
    assert torch.allclose(stm[STMChunks.TRUTH][0, int(conj_root[0])], torch.tensor([0.8, 0.2]))
