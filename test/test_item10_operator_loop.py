"""Mixed closing rows, batched grammar faces and static tree typing."""
import pytest
import torch

from Language import (OperationSelectionLayer, OverlapLayer, UnderlapLayer,
                      InternalIdentityLayer, _BinaryGrammarOpAdapter)
from Queries import StructuralGrammarContext, ConceptualSpaceCapability


def test_batched_witness_variants_match_individual_faces_and_gradients():
    layers = [OverlapLayer(), UnderlapLayer(), InternalIdentityLayer()]
    for layer in layers:
        layer.meaning_layout = (4, 12)
        layer.percept_band = (1, 2, 12)
    ops = [_BinaryGrammarOpAdapter(layer) for layer in layers]
    selector = OperationSelectionLayer(d_model=12, ops=ops)
    variants = (2, 0, 1, 0)
    counts = (torch.tensor([[1, 2], [3, 4]]), torch.tensor([[2, 1], [4, 3]]))
    form = torch.rand(2, 2, 4)
    spans = {2: (form, torch.ones(2, 2, 1), form, (counts[0], counts[1])),
             (2, layers[0].predicate_identity): torch.tensor([[0, 1], [1, 0]])}
    ctx = StructuralGrammarContext((), ConceptualSpaceCapability(12), None, 'compose', leaf_counts=counts, form_context=spans)
    x = torch.zeros(2, 3, 12)
    left, right = (torch.rand(2, 2, 4, 12, requires_grad=True) for _ in range(2))
    expected = torch.stack([ops[op].forward_with_grammar_context(
        layers[op].content_operand(left[:, :, i]), layers[op].content_operand(right[:, :, i]),
        x, context=ctx) for i, op in enumerate(variants)], 2)
    def grouped(a, b):
        return selector._stacked_reduced(x, ctx, dict(left=a, right=b, binary_ops=variants))
    dy = torch.randn_like(expected)
    reference = torch.autograd.grad(expected, (left, right), dy)
    for fn in (grouped, torch.compile(grouped, backend='aot_eager', fullgraph=True)):
        actual = fn(left, right)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        actual_grad = torch.autograd.grad(actual, (left, right), dy)
        torch.testing.assert_close(actual_grad, reference, rtol=0, atol=0)


def test_tree_uses_all_node_slots_without_a_host_loop():
    from Memory import STMChunks as C
    from OrderContract import tree_types
    state = C.empty(3, 4, 6, nodes=65, order_caps=(3, 3, 3))
    rows, links = state[C.ROWS], state[C.CHILDREN]
    # Use the entire pool in reverse index order, including the last leaf.
    rows.fill_(4)
    links[:, :-1, 0] = torch.arange(1, rows.shape[1])
    state[C.OPERATOR][:, :-1] = 4
    links[1, -1, 0] = 0
    state[C.OPERATOR][1, -1] = 4
    rows[2, -1] = -1
    graphs = []
    def backend(gm, inputs):
        graphs.append(gm)
        return gm.forward
    result = torch.compile(tree_types, fullgraph=True, backend=backend)(state)
    torch.testing.assert_close(result, tree_types(state), rtol=0, atol=0)
    assert result[0][0].eq(1).all()
    assert result[0][1:].eq(-1).all()
    assert len(graphs) == 1 and 'while_loop' not in graphs[0].code


def test_close_preserves_tensor_evidence_until_telemetry():
    from Thoughts import ThoughtRecord
    from SentenceBoundary import detached
    from bench_sentence_speed import _run_host_read_census
    delta = torch.tensor(.25, requires_grad=True)
    row = ThoughtRecord(1, 0, 'finish', 0, semantic_delta=delta)
    closed, reads = _run_host_read_census(lambda: detached((row,))[0])
    assert reads['total'] == 0, reads
    assert not vars(closed)['semantic_delta'].requires_grad
    assert closed.semantic_delta == .25 and isinstance(closed.semantic_delta, float)


def test_per_row_closing_matches_split_execution_and_gradients(monkeypatch):
    import Language

    class Add(torch.nn.Module):
        def forward(self, a, b):
            return a + b

    grammar = Language.Grammar()
    grammar.configure({'Symbolic': {'compose': {'rule': ['F = sum(F, F)', 'F = null(F)']}}})
    monkeypatch.setattr(Language, 'TheGrammar', grammar)
    layer = OperationSelectionLayer(d_model=4, ops=[Add()], unary_ops=[torch.nn.Identity()])
    x = torch.rand(4, 3, 4, requires_grad=True)
    closing = torch.tensor([False, True, False, True])
    kind = torch.tensor([1, 1, 2, 2])
    depth = torch.tensor([3, 3, 2, 2])
    turns = torch.tensor([1, 1, 2, 2])

    def run(value, end, live):
        room = torch.where(end, 3, 4) if torch.is_tensor(end) else torch.full_like(depth, 3 if end else 4)
        _, path, route = layer(value, depth=depth, active=live, closing=end, slots=room,
                               allowance=room, rounds_left=turns, only_rule=(kind, torch.zeros_like(kind)))
        return path, route['action'], route['kind'], route['probabilities']

    word = run(x, False, ~closing)
    end = run(x, True, closing)
    expected = tuple(torch.where(closing.view(4, *([1] * (a.ndim - 1))), b, a)
                     for a, b in zip(word, end))
    assert expected[2].tolist()[:2] == [1, 0]  # closing at three cannot strand a pair
    dy = torch.randn_like(x)
    grad, = torch.autograd.grad(expected[0], x, dy)
    for fn in (run, torch.compile(run, backend='aot_eager', fullgraph=True)):
        actual = fn(x, closing, torch.ones_like(closing))
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        torch.testing.assert_close(torch.autograd.grad(actual[0], x, dy)[0], grad, rtol=0, atol=0)


def test_packed_close_dispatches_multiple_roots_concurrently(tmp_path, monkeypatch):
    from test_item14_single_output import forced_looks
    from RootExecution import RootExecutor
    from test_item18_expect import lesson, read

    model = lesson(tmp_path, monkeypatch)
    # Supply only a whitespace boundary. Leave executor installation and
    # dispatch entirely to the packed sentence close.
    ws = model.wholeSpace
    with torch.no_grad():
        ws.atom_level[ord(' ')] = 8.
    ws._prime_predicate_masks()
    model._install_unit_span_fn()
    monkeypatch.setattr(model.languageSpace, 'learned_legality', True)
    forced_looks(monkeypatch).update(looks=2, order=(0, 2))
    calls = []
    run = RootExecutor.__call__

    def checked(self, field, tree, **options):
        assert options['concurrent'] and options['settle']
        assert options['selected'].sum() >= 2
        calls.append(True)
        result = run(self, field, tree, **options)
        reference = run(self, field, tree, **dict(options, concurrent=False))
        torch.testing.assert_close(result, reference, rtol=0, atol=0)
        return result

    monkeypatch.setattr(RootExecutor, '__call__', checked)
    try:
        model.eval()
        with torch.no_grad():
            read(model, 'cat dog')
        assert calls
    finally:
        model.End()


def test_measure_preserves_both_lanes_without_scalar_reads():
    from ThoughtFaces import measure
    from bench_sentence_speed import _run_host_read_census

    evidence = (torch.tensor([.5, .25, 1.]), torch.tensor([.25, .5, 1.]))
    result, reads = _run_host_read_census(lambda: measure(None, {'argin1': evidence}))
    assert reads['total'] == 0, reads
    target = torch.tensor([2 / 7, 0., 0.])
    torch.testing.assert_close(result['support_true'], target, rtol=0, atol=0)
    torch.testing.assert_close(result['support_false'], target[[1, 0, 2]], rtol=0, atol=0)


def test_trust_cache_rounds_like_storage_without_tensor_roundtrip():
    from types import SimpleNamespace
    from Memory import Memory
    from bench_sentence_speed import _run_host_read_census

    for dtype in (torch.float16, torch.float32, torch.float64):
        column = torch.tensor([.1], dtype=dtype)
        owner = SimpleNamespace(trust=column)
        def record():
            Memory.Ideas._record_host_scalar(owner, 'trust', '_trust_host_cache', 0, .1)
            return Memory.Ideas._host_scalar_at(owner, 'trust', '_trust_host_cache', 0)
        val, reads = _run_host_read_census(record)
        assert reads['total'] == 0, reads
        assert val == float(column[0])


@pytest.mark.parametrize('backend', ['aot_eager', 'inductor'])
def test_marker_stack_batch_matches_independent_parameters_and_gradients(backend):
    from Language import _MarkerKernel, _UnaryGrammarOpAdapter
    markers = [_MarkerKernel((4, 12), i, 8, 2) for i in range(3)]
    with torch.no_grad():
        for marker in markers:
            marker.stack.stages[-1].sigma.svd.raw_sigma.uniform_(.01, .2)
    ops = [_UnaryGrammarOpAdapter(m) for m in markers]
    layer = OperationSelectionLayer(d_model=12, ops=[], unary_ops=ops)
    x = torch.rand(2, 3, 3, 12, requires_grad=True)
    def run(v):
        return layer._stacked_applied(v[:, :, 0], reference_data=dict(unary=v))
    def independent(v):
        return torch.stack([op(v[:, :, i]) for i, op in enumerate(ops)], 2)
    # Compare the same arithmetic backend on both sides. Near log rails,
    # small changes in compiled elementary functions can amplify gradients.
    if backend == 'inductor':
        independent = torch.compile(independent, backend=backend, fullgraph=True)
    expected = independent(x)
    params = (x, *(p for m in markers for p in m.parameters()))
    dy = torch.randn_like(expected)
    ref = torch.autograd.grad(expected, params, dy, allow_unused=True)
    compiled = torch.compile(run, backend=backend, fullgraph=True)
    for fn in ((run, compiled) if backend == 'aot_eager' else (compiled,)):
        actual = fn(x)
        torch.testing.assert_close(actual, expected)
        assert torch.equal(actual[..., :4], x[..., :4])
        torch.testing.assert_close(torch.autograd.grad(actual, params, dy, allow_unused=True), ref)


def test_only_rule_cpu_never_calls_an_unrequested_face_or_scorer(monkeypatch):
    from test_compose_operations import Add, Negate
    layer = OperationSelectionLayer(d_model=4, ops=[Add()], unary_ops=[Negate()])
    x = torch.rand(2, 3, 4, requires_grad=True)
    kinds = torch.ones(2, dtype=torch.long)
    def run(v):
        _, path, route = layer(v, only_rule=(kinds, kinds - 1))
        return path, route['probabilities'], route['action']
    reference = torch.compile(run, backend='aot_eager', fullgraph=True)(x)
    def forbidden(*args, **kwargs):
        raise AssertionError('a different operator or second chooser ran')
    monkeypatch.setattr(layer.unary_ops[0], 'forward', forbidden)
    monkeypatch.setattr(layer.chooser, 'score_binary', forbidden)
    monkeypatch.setattr(layer.chooser, 'score_unary', forbidden)
    actual = run(x)
    torch.testing.assert_close(actual, reference, rtol=0, atol=0)
    dy = torch.randn_like(x)
    torch.testing.assert_close(torch.autograd.grad(actual[0], x, dy),
                               torch.autograd.grad(reference[0], x, dy), rtol=0, atol=0)


def test_replay_scores_both_variants_like_full_legal_menu():
    from test_compose_operations import Add, Negate
    layer = OperationSelectionLayer(d_model=4, ops=[Add()], unary_ops=[Negate()])
    x = torch.rand(2, 2, 4, requires_grad=True)
    left = torch.rand(2, 1, 2, 4, requires_grad=True)
    cols = torch.zeros(2, 1, 2, 2, dtype=torch.long)
    meta = {kind + '_' + name: value
            for kind, value in [('binary', cols), ('unary', cols.transpose(1, 2))]
            for name in ('refs', 'relations', 'resolved', 'requested_orders', 'choices')}
    def run(v, operands, replay):
        data = dict(meta, binary_ops=(0, 0), unary_ops=(0,), left=operands,
                    right=operands.flip(-1), unary=v.unsqueeze(2),
                    binary_valid=torch.ones(2, 1, 2, dtype=torch.bool),
                    unary_valid=torch.zeros(2, 2, 1, dtype=torch.bool))
        requested = (torch.ones(2, dtype=torch.long), torch.zeros(2, dtype=torch.long))
        _, path, route = layer(v, reference_data=data, only_rule=requested if replay else None)
        return path, route['probabilities']
    expected = run(x, left, False)
    dy = tuple(torch.randn_like(v) for v in expected)
    params = (x, left, *layer.chooser.parameters())
    grads = torch.autograd.grad(expected, params, dy, allow_unused=True)
    for fn in (run, torch.compile(run, fullgraph=True, backend='aot_eager')):
        actual = fn(x, left, True)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        got = torch.autograd.grad(actual, params, dy, allow_unused=True)
        for p, a, b in zip(params, got, grads):
            torch.testing.assert_close(torch.zeros_like(p) if a is None else a,
                                       torch.zeros_like(p) if b is None else b, rtol=0, atol=0)
    # Inductor fuses masked reductions. Keep the exact checks above for
    # eager/AOT and compare separately lowered menus at native precision.
    compiled = torch.compile(run, fullgraph=True, backend='inductor')
    full = compiled(x, left, False)
    replay = compiled(x, left, True)
    torch.testing.assert_close(replay, full)
    for a, b, p in zip(torch.autograd.grad(replay, params, dy, allow_unused=True),
                       torch.autograd.grad(full, params, dy, allow_unused=True), params):
        torch.testing.assert_close(torch.zeros_like(p) if a is None else a,
                                   torch.zeros_like(p) if b is None else b)


def test_marker_batch_preserves_grouped_siblings_and_layout_guards():
    from Language import _MarkerKernel, _UnaryGrammarOpAdapter
    class Double(torch.nn.Module):
        calls = 0
        def forward(self, value):
            self.calls += 1
            return value * 2
    markers = [_MarkerKernel((4, 12), i, 8, 2) for i in range(2)]
    other = Double()
    ops = [other] + [_UnaryGrammarOpAdapter(m) for m in markers]
    layer = OperationSelectionLayer(d_model=12, ops=[], unary_ops=ops)
    values = torch.rand(2, 3, 4, 12, requires_grad=True)
    x = values[:, :, 0]
    layout = (1, 0, 2, 0)
    data = dict(unary=values, unary_ops=layout)
    out = layer._stacked_applied(x, reference_data=data)
    assert other.calls == 1
    expected = torch.stack([ops[k](values[:, :, i]) for i, k in enumerate(layout)], 2)
    torch.testing.assert_close(out, expected)
    torch.testing.assert_close(torch.autograd.grad(out.sum(), values),
                               torch.autograd.grad(expected.sum(), values))
    assert layer._columns([0, 2], x.device) is layer._columns((0, 2), x.device)
    markers[0].stack.stages[0].sigma.nonlinear = not markers[1].stack.stages[0].sigma.nonlinear
    assert not layer._marker_batch(layout, x, data, None)
