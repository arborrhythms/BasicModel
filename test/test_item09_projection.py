"""Typed intensions, independent witness fields and simulated surfaces."""
import torch
from IntensionProjection import project, ExtensionCarry, imagine, examine, symbolize


def test_explicit_projection_masks_order_polarity_and_preserves_source():
    from OrderContract import catalog
    assert catalog()['project'].result((3,)) == 3
    codes = torch.eye(4)
    levels = torch.tensor([1, 1, 2, 1])
    occupied = torch.tensor([True, True, True, False])
    idea = torch.tensor([[[.9, 0], [0, .8], [1., 1.], [0., 1.]],
                         [[.9, 0], [0, .8], [0., .1], [0., .2]]])
    before = idea.clone()
    run = torch.compile(project, backend='eager', fullgraph=True)
    field = run(idea, codes, levels, occupied, torch.ones(2, dtype=torch.long), budget=1)
    assert field[:, 0, 0].gt(0).all() and field[:, 1, 1].gt(0).all()
    assert field.nonzero().size(0) == 4
    assert torch.equal(before, idea) and not torch.equal(idea[0], idea[1])
    assert symbolize(field[0], ('cold','wet','other','none')) == (('cold',), ('wet',))
    assert not run(idea, codes, levels, occupied, torch.full((2,), -1)).any()


def test_seated_projection_bypasses_neighbor_search(monkeypatch):
    import IntensionProjection as ip
    def fail(*a, **k):
        raise AssertionError('unnecessary search')
    monkeypatch.setattr(ip, '_neighbors', fail)
    result = project(torch.rand(1, 2, 2), torch.eye(2), torch.ones(2, dtype=torch.long),
                     torch.ones(2, dtype=torch.bool), torch.tensor([1]), seat=torch.tensor([1]),
                     truth=torch.tensor([[0., .75]]))
    assert result.tolist() == [[[0., 0.], [0., .75]]]


def test_two_ticks_preserve_individual_vs_part_identity():
    step = torch.compile(ExtensionCarry.advance, backend='eager', fullgraph=True)
    live = torch.tensor([True, True])
    left = torch.tensor([[[1.,0.],[0.,1.],[0.,0.]], [[1.,0.],[0.,1.],[1.,0.]]])
    right = torch.tensor([[[0.,1.],[1.,0.],[0.,0.]], [[0.,1.],[1.,0.],[1.,0.]]])
    for op in ('intersection', 'union'):
        carry = ExtensionCarry.empty(left)
        carry, answer, ready = step(carry, left, live, op)
        assert not ready.any() and not answer.any()
        carry, answer, ready = step(carry, right, live, op)
        assert ready.all() and not carry.pending.any()
        assert torch.equal(answer[0, :2], torch.tensor([[0.,1.],[0.,1.]]) if op=='intersection'
                           else torch.tensor([[1.,0.],[1.,0.]]))
        assert answer[1, 2].tolist() == [1., 0.]
    # Distinct wholes have disjoint identities. Their parts can overlap.
    carry, _, _ = ExtensionCarry.empty(left).advance(left, live, 'overlap')
    _, answer, _ = carry.advance(right, live, 'overlap')
    assert answer[0, :, 0].sum() == 0 and answer[1, :, 0].sum() == 1


def test_ice_keeps_asserted_solid_without_waking_or_writing_evidence():
    from SensoryField import combine_top_down
    codes = torch.eye(3)
    explicit = torch.tensor([[[1.,0.],[1.,0.],[1.,0.]]])
    basis = project(explicit, codes, torch.ones(3,dtype=torch.long), torch.ones(3,dtype=torch.bool),
                    torch.tensor([1]))
    water_default = torch.zeros_like(explicit)
    water_default[:, 1, 1] = 1
    direct = torch.zeros_like(explicit)
    surface = imagine(basis, direct, lambda x: torch.maximum(x, water_default), explicit)
    result = examine(surface, lambda x: x.clone(), direct)
    assert result.simulated.all() and result.field[0,:,0].gt(0).all()
    assert not result.field[0,1,1] and not direct.any()
    assert not combine_top_down(direct, surface.field).any()
    met = examine(surface, lambda x: x.clone(), explicit)
    assert not met.simulated.any() and torch.equal(met.field, explicit)


def test_live_project_menu_in_serial_and_parallel(tmp_path, monkeypatch):
    from test_item18_expect import lesson
    from test_item17_places import nominate
    from Assessment import begin_echo_lesson
    from HostReads import accelerator_rules
    import IntensionProjection
    from Memory import STMChunks as C
    witness = []
    original = IntensionProjection.request
    ascend = IntensionProjection.Examination.read
    def verify_ascent(page, owner, rows):
        value = ascend(page, owner, rows)
        assert value.field.shape == page.direct.shape
        return value
    monkeypatch.setattr(IntensionProjection.Examination, 'read', verify_ascent)
    def observe(inventory, tree, *args, **kwargs):
        witness.append(tree[C.READY].clone())
        return original(inventory, tree, *args, **kwargs)
    monkeypatch.setattr(IntensionProjection, 'request', observe)
    for parallel in (False, True):
        model = lesson(tmp_path, monkeypatch, 'look enqueue project extend imagine intersection union done' + (' understand' if parallel else ''),
                       dict(singlePump=True, parallelWff=parallel))
        try:
            begin_echo_lesson(model)
            model.eval()
            model.attention.control.make_available('project')
            nominate(model, ('a',))
            with torch.no_grad(), accelerator_rules():
                model.understand(model.inputSpace.prepInput(['a']))
            assert witness
            witness.clear()
        finally:
            model.End()


def test_serial_idea_cache_bridge_invalidation_and_aligned_descent():
    from Memory import STMChunks as C
    from OrderContract import rule_id
    from IntensionProjection import Inventory, Query, request, answer
    from WffCompiler import start, serial, view
    blank = C.empty(2, 2, 4, order_caps=(2, 2), percepts=1)
    tree = C.with_roots(tuple(x.clone() for x in blank), torch.tensor([[2, -1], [2, -1]]))
    tree[C.ROWS][:, :3] = torch.tensor([0, 1, 3])
    tree[C.CHILDREN][:, 2] = torch.tensor([0, 1])
    tree[C.TRUTH][:, :2, 0] = 1.
    tree[C.BUFFER][:, :2] = torch.eye(4)[:2]
    tree[C.INTENSION][..., 0] = tree[C.BUFFER]
    tree[C.RULE][:, 2] = rule_id('conjunction')
    codes = torch.eye(4)
    inv = Inventory(codes, torch.tensor([0, 0, 1, 1]), torch.ones(4, dtype=torch.bool),
                    torch.tensor([2, 3, 2, 3]))
    slot = torch.tensor([2, 2])
    cache = serial(blank, tree, start(blank, 1), slot, codes).cache
    assert cache.ready[:, :3].all()
    live = torch.ones(2, dtype=torch.bool)
    snapshot = view(tree, cache)
    field = torch.zeros(2, 4, 2)
    def tick(q, down, gate):
        read = request(inv, snapshot, -slot, q, gate, ~live)
        next_state, result = answer(inv, read, down, field)
        return read.source, next_state, result
    run = torch.compile(tick, fullgraph=True, backend='eager')
    down = field.clone()
    down[:, 0, 0] = 1
    down[:, 2, 0] = 1
    source, held, result = run(Query.empty(field), down, live)
    assert source[:, 2, 0].eq(1).all() and not result.any()
    assert held.pending.all()
    second = down.clone()
    second[1, 0, 0] = 0
    source, ended, result = run(held, second, ~live)
    assert source[:, 3, 0].eq(1).all() and not ended.pending.any()
    assert result[0, 0, 0] == 1 and result.sum() == 1
    assert not held.reset(live).pending.any()
    edited = tuple(x.clone() for x in tree)
    edited[C.BUFFER][0, 0].zero_()
    edited[C.INTENSION][0, 0].zero_()
    changed = serial(tree, edited, start(tree, 1)._replace(cache=cache), -slot, codes).cache
    assert changed.ready[:, 2].tolist() == [False, True]
    assert torch.equal(changed.idea[1], cache.idea[1])


def test_projected_read_respects_stream_referents_and_negated_property():
    from IntensionProjection import Inventory, Query, request, Examination
    from Memory import STMChunks as C
    from OrderContract import rule_id
    from WffCompiler import start, serial, view
    blank = C.empty(2, 3, 4, order_caps=(2, 2), percepts=1)
    tree = C.with_roots(tuple(x.clone() for x in blank), torch.tensor([[3, -1, -1], [3, -1, -1]]))
    tree[C.ROWS][:, :4] = torch.tensor([0, 1, 1, 1])
    # Negation takes a judgment. Both ports point to the same assertion.
    tree[C.CHILDREN][:, 1] = 0
    tree[C.CHILDREN][:, 2:4, 0] = torch.tensor([1, 2])
    tree[C.TRUTH][:, 0, 0] = 1.
    tree[C.BUFFER][:, 0, 2] = 1.
    tree[C.INTENSION][..., 0] = tree[C.BUFFER]
    tree[C.RULE][:, 1] = rule_id('overlap')
    tree[C.RULE][:, 2] = rule_id('not')
    tree[C.RULE][:, 3] = rule_id('project')
    codes = torch.eye(4)
    inv = Inventory(codes, torch.tensor([0, 0, 1, 1]), torch.ones(4, dtype=torch.bool),
                    torch.tensor([[2, 1, 2, 3], [3, 1, 2, 3]]))
    state = serial(blank, tree, start(blank, 1), torch.tensor([1, 1]), codes)
    state = serial(tree, tree, state, torch.tensor([2, 2]), codes)
    root = torch.tensor([3, 3])
    snapshot = view(tree, serial(tree, tree, state, root, codes).cache)
    field = torch.zeros(2, 4, 2)
    live = root > 0
    read = request(inv, snapshot, root, Query.empty(field), ~live, live)
    assert read.projected.all()
    assert read.source[:, 2, 1].gt(0).all() and not read.source[..., 0].any()
    assert inv.describe(read.source)[:, 0, 1].tolist() == [1., 0.]
    sensory = torch.ones(3, 2, 2)
    page = Examination.open(field, sensory).record(inv, snapshot, read, live, field, sensory)
    assert page.image.simulated.all()
    assert page.asserted[:, :, 1].nonzero().tolist() == [[0, 2], [1, 3]]
    assert not page.asserted[..., 0].any()
    assert not page.reset(live).image.simulated.any()


def test_field_commands_hold_independent_operands_across_ticks():
    from IntensionProjection import Inventory, Query, Read, answer, field_request
    inv = Inventory(torch.eye(2), torch.zeros(2, dtype=torch.long),
                    torch.ones(2, dtype=torch.bool), torch.arange(2))
    left = torch.tensor([[[1., 0.], [0., 1.]]]).expand(2, -1, -1)
    right = left.flip(1)
    q = Query.empty(left)
    off = q.pending
    command = torch.tensor([True, False])
    read = field_request(Read(q.left, off, off, off, off, q), left, right, command, ~command)
    q, result = answer(inv, read, read.source, read.source)
    assert not result.any() and q.pending.all() and torch.equal(q.right, right)
    read = Read(q.right, q.pending, off, off, q.pending, q)
    q, result = answer(inv, read, read.source, read.source)
    assert not q.pending.any()
    assert result.tolist() == [[[0., 1.], [0., 1.]], [[1., 0.], [1., 0.]]]


def test_contact_and_candidate_domains_preserve_opposition():
    from IntensionProjection import Inventory, Query, Read, answer
    from OrderContract import rule_id
    left = torch.tensor([[[1., 0.], [0., 0.], [0., 1.]]])
    right = torch.tensor([[[1., 0.], [0., 1.], [0., 0.]]])
    inv = Inventory(torch.eye(3), torch.zeros(3, dtype=torch.long),
                    torch.ones(3, dtype=torch.bool), torch.arange(3), torch.tensor([[0, 1]]))
    ready = torch.tensor([True])
    for name in ('part', 'whole', 'connected', 'underlap', 'overlap'):
        q = Query(left, right, left.maximum(right), torch.tensor([rule_id(name)]),
                  torch.tensor([0]), ready)
        read = Read(right, ready, ~ready, ~ready, ready, q)
        _, value = answer(inv, read, right, right)
        assert value[0, 0].tolist() == [1., 0.]
        assert value[0, 2].tolist() == [0., 1.]
        assert value[0, 1, 1].item() == int(name not in ('part', 'whole'))


def test_projected_stream_contributes_no_world_error_alongside_waking_stream(monkeypatch):
    from types import SimpleNamespace as NS
    import GraphPump
    import Salience
    from Spaces import ConceptualSpace

    rows = torch.arange(3)
    active = torch.tensor([True, True])
    projected = torch.tensor([True, False])
    source = torch.ones(3, 2, 1, 2)
    source[..., 1] = 0.
    receipts = []
    owner = NS(order_zero=NS(nOutput=3))
    model = NS(training=True, no_backprop=True, attention=NS(control=NS(TREE_OPERATORS=())),
               _inverse_session=NS(active=True, receipts=receipts))
    reader = NS(model=model, _walk_state=NS(owner=owner, bank=NS(row_ids=rows)))
    before = NS(observed=None, current=source.squeeze(2).transpose(0, 1))
    def descend(space, fields, *, learning, **kwargs):
        learning.append((space, 1, (rows, source, rows, source, rows, source, None, None)))
        return fields
    monkeypatch.setattr(Salience, 'imagine', descend)
    monkeypatch.setattr(Salience, 'past', lambda *a, **kw: None)
    monkeypatch.setattr(Salience, 'rows_asked_lanes', lambda *a, **kw: source)
    monkeypatch.setattr(GraphPump, 'advance', lambda *a: None)
    monkeypatch.setattr(GraphPump, 'altered_rows', lambda tick: None)
    tick = GraphPump.Descent(reader, before, before, None, None, active, rows[:2], (),
                             NS(values=source), source=source, query=NS(active=projected))
    with torch.no_grad():
        GraphPump.manifest(ConceptualSpace.descend(owner, tick))
    upper, lower = [r[2] for r in receipts]
    for residual in (upper[1], upper[5], lower[1], lower[3], lower[4]):
        assert not residual[:, 0].any() and residual[:, 1].any()
    assert source[:, 0, :, 0].eq(1).all()


def test_same_stm_idea_and_readiness_for_serial_and_parallel_project():
    from GraphTree import Attachment
    from Memory import STMChunks as C
    from OrderContract import rule_id
    from WffCompiler import Request, evaluate, serial, start, view
    from WffFrontier import Address
    from WffRound import snapshot

    zero = torch.zeros(2, dtype=torch.long)
    one, live = zero + 1, zero == 0
    for rule in ('project', 'symbolize', 'interpret'):
        tree = C.empty(2, 3, 4, nodes=8, percepts=1, order_caps=(4, 4))
        tree, leaf = C.deposit(tree, torch.rand(2, 4), live, row=one,
                               truth=torch.rand(2, 2))
        build = Attachment(one, zero, zero, one, live, live, zero, one, one,
                           zero-1, one, C.gather(tree[C.BUFFER], leaf), zero + rule_id(rule))
        edited = tuple(C.apply_choice(tree, build))
        root = C.at(edited)
        assert (root != leaf).all()
        state, codes = start(tree, 1), torch.rand(8, 4)
        direct = serial(tree, edited, state, root, codes)
        request = Request(snapshot(edited, None, zero, True, {}),
                          Address(root, zero), ~live, zero-1)
        parallel = evaluate(request, state, codes, 2).state
        left, right = view(edited, direct.cache), view(edited, parallel.cache)
        assert C.gather(left[C.READY], root).all()
        assert torch.equal(left[C.READY], right[C.READY])
        assert torch.equal(left[C.IDEA], right[C.IDEA])
        if rule == 'project':
            assert torch.equal(C.gather(left[C.IDEA], root), C.gather(left[C.IDEA], leaf))


def test_two_tick_mixed_mereology_freezes_both_operands():
    from Extension import MEREOLOGICAL
    from IntensionProjection import Inventory, Query, request, answer, combine, field_request
    from Memory import STMChunks as C
    from OrderContract import rule_id
    from WffCompiler import serial, start, view

    names = ('intersection', 'union', *sorted(MEREOLOGICAL))
    b = len(names)
    live = torch.ones(b, dtype=torch.bool)
    levels = torch.zeros(b, dtype=torch.long)
    blank = C.empty(b, 2, 4, order_caps=(4, 4), percepts=1)
    tree = C.with_roots(tuple(x.clone() for x in blank), torch.tensor([[2, -1]]).repeat(b, 1))
    tree[C.ROWS][:, :3] = torch.tensor([0, 1, 3])
    tree[C.CHILDREN][:, 2] = torch.tensor([0, 1])
    tree[C.TRUTH][:, :2, 0] = 1.
    tree[C.BUFFER][:, :2] = torch.eye(4)[:2]
    tree[C.INTENSION][..., 0] = tree[C.BUFFER]
    tree[C.RULE][:, 2] = torch.tensor([rule_id(name) for name in names])
    codes = torch.eye(4)
    inv = Inventory(codes, levels[:4], live[:4], torch.arange(4), torch.tensor([[0, 1]]))
    slot = levels + 2
    snapshot = view(tree, serial(blank, tree, start(blank, 1), slot, codes).cache)
    field = torch.zeros(b, 4, 2)
    first = request(inv, snapshot, -slot, Query.empty(field), live, ~live, witness_order=levels)
    lanes = torch.arange(b)
    first = field_request(first, first.source, first.query.right, lanes == 0, lanes == 1)
    assert first.first.all() and first.source[:, 0, 0].eq(1).all()
    down, up = torch.rand_like(field), torch.rand_like(field)
    held, result = answer(inv, first, down, up)
    assert held.pending.all() and not result.any()
    # Subsequent grammar edits cannot replace the second operand.
    snapshot[C.TRUTH].zero_()
    second = request(inv, snapshot, -slot, held, ~live, ~live)
    assert second.second.all() and second.source[:, 1, 0].eq(1).all()
    down2, up2 = torch.rand_like(field), torch.rand_like(field)
    end, result = answer(inv, second, down2, up2)
    assert not end.pending.any()
    for i, name in enumerate(names):
        lane = slice(i, i+1)
        left, right = (up, up2) if name in ('whole', 'underlap', 'externalIdentity') else (down, down2)
        if name in ('part', 'whole', 'referentialIdentity'):
            left = first.source
        if name == 'referentialIdentity':
            right = second.source
        expected = combine(left[lane], right[lane], name, bearers=held.bearers[lane],
                           boundary=inv.boundary(left, right)[lane])
        if name in ('part', 'whole'):
            expected = expected.masked_fill(~left[lane].ne(0).any(-1, keepdim=True), 0.)
        assert torch.equal(result[lane], expected), name


@torch.no_grad()
def test_learned_compound_round_trip_in_both_directions():
    """Fit shared unary ports, then compile fresh binary expressions without lexical entries."""
    from LocalLearning import LocalTrainingStep
    from Memory import STMChunks as C
    from OrderContract import rule_id
    from WffCompiler import serial, start, view
    from WffFrontier import Composer

    layer = Composer(4)
    codes = torch.rand(5, 4)
    codes[3:] = torch.tensor([[.25], [.75]])
    blank = C.empty(2, 3, 4, nodes=8, order_caps=(4, 4), percepts=1)
    tree = C.with_roots(tuple(x.clone() for x in blank), torch.tensor([[4, -1, -1]]).repeat(2, 1))
    tree[C.ROWS][:, :5] = torch.tensor([[0, 1, 2, 3, 4], [0, 1, 2, 4, 3]])
    tree[C.CHILDREN][:, 2:5] = torch.tensor([[0, 1], [2, -1], [3, -1]])
    tree[C.TRUTH][:, :2] = torch.tensor([[1., 0.], [0., 1.]])
    tree[C.BUFFER][:, :2] = torch.rand(2, 2, 4)
    tree[C.INTENSION][..., 0] = tree[C.BUFFER]
    tree[C.RULE][:, 2] = rule_id('intersection')
    tree[C.RULE][:, 3:5] = torch.tensor([[rule_id(a), rule_id(b)] for a, b in
                                         [('interpret', 'symbolize'), ('symbolize', 'interpret')]])

    def read():
        state = start(blank, 1)
        for node in (2, 3, 4):
            state = serial(blank if node == 2 else tree, tree, state,
                           torch.full((2,), node), codes, layer)
        result = view(tree, state.cache)
        assert result[C.READY][:, 2:5].all()
        return result[C.IDEA][:, 2:5].unbind(1)

    original, _, before = read()
    assert (original > before).all()
    live = torch.ones(16, dtype=torch.bool)
    samples = layer(torch.rand(16, 4, 2), torch.rand(16, 4, 2), codes[2], live, ~live)
    ports = torch.stack((samples, torch.zeros_like(samples)), 1)
    for _ in range(64):
        step = LocalTrainingStep(.5)
        step.composition(layer, ports, codes[3:].repeat(8, 1), ~live, samples, live)
        step.publish_offline()
    compound, middle, after = read()
    assert torch.equal(compound, original)
    torch.testing.assert_close(middle, original)
    torch.testing.assert_close(after, original)
