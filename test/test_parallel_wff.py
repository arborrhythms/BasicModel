"""Parallel construction and closed-root evaluation contracts."""
import torch

from Attention import stage_choices
from Memory import STMChunks as C


def test_parallel_intake_and_motor_do_not_displace_binary():
    # look, done, binary, enqueue, act
    scores = torch.tensor([[0., 0., 2., 4., 1.], [0., 0., 2., -1., 1.]])
    live = torch.ones(2, dtype=torch.bool)
    choice = stage_choices(scores, torch.ones_like(scores, dtype=torch.bool),
                           torch.zeros(2, 3), ~live, live, live, live,
                           2, 3, 4, 5, 4, 0., synchronous=True, single_pump=True, parallel=True)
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
        nominate(model, ('alpha',))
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
                scores[:, model.languageSpace.rule_names.index(op)] = 8.
            return result._replace(scores=scores, idle=torch.zeros_like(result.idle))
        monkeypatch.setattr(AttentionNetwork, 'decide', forced)
        with torch.no_grad(), accelerator_rules():
            model.understand(model.inputSpace.prepInput(['alpha']))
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
    model = NS(languageSpace=language, _concept_owner=lambda: owner)
    chooser = NS(training=False, r_apply=1, r_reduce=1, _bind_rules=torch.tensor([False]),
                 _pair_rewrite_rules=torch.tensor([False]), _rule_menu_columns=torch.arange(2))
    yes = torch.tensor([True])
    zero = torch.tensor([0])
    edits = w.plan(model, chooser, tree, columns, torch.ones(1,3), torch.zeros(1,3),
                   yes, zero, torch.ones(1,2,dtype=torch.bool), yes)
    assert edits.unary.tolist() == [[-1,-1,0,0]]
    assert edits.understand.item() == 3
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
