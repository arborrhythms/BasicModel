"""CPU tests for the resident page and Metal algebra."""
import torch


def test_window_symbolic_width_uses_only_float32_arithmetic():
    from torch.fx.experimental.proxy_tensor import make_fx
    from SparseGraph import _window_core

    def project(x, y, weights, suffix, other, replace, slots, live):
        return _window_core(x, y, replace, None, weights, other, suffix, slots, live,
                            capture=True, normalized=True)
    for dtype in (torch.float32, torch.bfloat16):
        inputs = (torch.rand(5, 2, 7, 2, dtype=dtype), torch.rand(1, 2, 7, 2, dtype=dtype),
                  torch.rand(4, 5), torch.rand(2, 2, 7, 2), torch.rand(4, 2),
                  torch.tensor([2]), torch.tensor([[1, 2]]), torch.ones(1, 2, dtype=torch.bool))
        graph = make_fx(project, tracing_mode='symbolic')(*inputs)
        for node in graph.graph.nodes:
            for value in torch.utils._pytree.tree_leaves(node.meta.get('val')):
                assert not torch.is_tensor(value) or value.dtype != torch.float64, node
        divisions = [n for n in graph.graph.nodes if n.target == torch.ops.aten.div.Tensor]
        assert any(n.args[1].meta['val'].ndim == 0 and n.args[1].meta['val'].dtype == torch.float32
                   for n in divisions if hasattr(n.args[1], 'meta'))
        torch.testing.assert_close(graph(*inputs), project(*inputs))


def test_equal_support_is_layout_independent_but_one_ulp_is_a_real_lead():
    from Spaces import ConceptualSpace
    reduce = ConceptualSpace.occurrence_support
    x = torch.zeros(55, 2, 2, 2)
    x[:53, :, :, 0] = 1 / 54
    x[:, 1, 1] = x[:, 1, 0]
    expected = reduce(x)
    assert torch.equal(expected[:, 0], expected[:, 1])
    assert torch.equal(reduce(x.transpose(0, 2).contiguous().transpose(0, 2)), expected)
    x.zero_()
    x[0, :, 0, 0] = .9814814925193787
    x[0, :, 1, 0] = .9814815521240234
    votes = reduce(x)
    assert torch.equal(votes, x[0, :, :, 0])
    assert (votes[:, 1] > votes[:, 0]).all()


def test_repeat_describes_round_temporaries_without_allocating_their_storage():
    from MLXTraining import Page
    from torch._subclasses.fake_tensor import FakeTensor
    from types import SimpleNamespace
    observed = []
    def step(state):
        x, = state
        z = x.repeat(4, 1)
        observed.extend((x, z))
        noise = torch.empty_like(x).uniform_()
        return (torch.where(noise > .5, z[:len(x)] + 1, -1.),)
    x = torch.rand(8, 8)
    with Page(SimpleNamespace(backend='mlx-brick')) as page:
        result, = page.repeat(step, (x,), 2, None)
    assert result.device == x.device and result.shape == x.shape
    assert id(observed[0]) not in page.values
    assert all(not isinstance(inp, FakeTensor) for inp in page.inputs.values())
    assert "device(type='meta')" not in repr(page.graph.rounds[0].slots)
    assert all(isinstance(t, FakeTensor) and t.device == x.device for t in observed)
    assert all(t.untyped_storage().device.type == 'meta' for t in observed)


def test_publication_only_journal_chain_does_not_cross_the_scan():
    from torch.fx.experimental.proxy_tensor import make_fx
    from NativeScan import ResidentStages, _rounds
    def page(x):
        scratch = torch.slice_scatter(torch.zeros(128), x, 0, 0, len(x))
        scratch = torch.slice_scatter(scratch, x, 0, len(x), 2 * len(x))
        return _rounds([x + 1], 1)[0], scratch
    x = torch.rand(8)
    graph = make_fx(page, tracing_mode='fake')(x)
    marker, = (n for n in graph.graph.nodes if n.target == torch.ops.basicmodel.native_rounds.default)
    stages = ResidentStages(graph, marker, lambda m: lambda *a: (*m(*a), True), None, 1)
    assert not stages.saved_names
    carry, valid = stages.open(x)
    value, journal, passed = stages.commit((carry,), x)
    assert valid and passed and torch.equal(value, x+1)
    assert torch.equal(journal, torch.cat((x, x, torch.zeros(112))))


def test_static_catalog_inputs_are_real_and_reusable_during_page_recording():
    from MLXTraining import Page
    from RoundTensors import static_indices, _indices
    device = torch.device('cpu')
    _indices.cache_clear()
    with Page(None, resident=True) as page:
        index = static_indices([3, 2, 1], device)
        other = static_indices([3, 2, 1], device)
        page.node(index)
    assert index is other and index.tolist() == [3, 2, 1]
    assert tuple(page.inputs.values()) == (index,)
    assert static_indices([3, 1, 2], device).tolist() == [3, 1, 2]


@torch.no_grad()
def test_motor_journal_packs_only_addressable_fields_and_matches_full_receipt():
    from types import SimpleNamespace
    from LocalLearning import LocalLearningSession, LocalTrainingStep, stroke_target
    from MotorCortex import MotorNetwork, WHERE_WIRES

    for width in (6, 23470):
        encoding = SimpleNamespace(fields_width=width, proprio_width=8, stm_width=2)
        motor = MotorNetwork(4, 8, encoding=encoding)
        session = LocalLearningSession(motor, .01)
        session.clear()
        reference = LocalTrainingStep(.01)
        encoded = SimpleNamespace(fields=torch.rand(4, width), proprio=torch.rand(4, 8))
        code = torch.rand(4, 8)
        feedback = torch.rand(4, WHERE_WIRES + 2)
        feedback[0] = 0
        prediction = motor._query(encoded)
        # Compare with the original journal layout, including its strided
        # reads and the saved forward prediction.
        columns = (encoded.fields, encoded.proprio, code, feedback, *prediction)
        wide = torch.cat(columns, 1).split([t.size(1) for t in columns], 1)
        original = SimpleNamespace(fields=wide[0], proprio=wide[1])
        stroke_target(motor, original, wide[2], wide[3], reference.answer, prediction=wide[4:])
        session.record_stroke(motor, encoded, code, feedback, *prediction)
        assert session.stroke_layout[2][0] == min(width, motor.sparse.field.numel())
        assert session.strokes.size(-1) < 1024
        expected = reference.resolve()
        session.commit()
        names = {id(p): name for name, p in motor.named_parameters()}
        for param, value in expected.items():
            torch.testing.assert_close(param, value, atol=0, rtol=0,
                msg=lambda detail: f"{names[id(param)]} at field width {width} — {detail}")


def test_native_scan_donates_private_carry_only():
    from MLXTraining import Page
    from types import SimpleNamespace

    initial = torch.rand(4, 8)
    before = initial.clone()
    carry = []
    def step(state):
        carry.append(state[0])
        return (state[0] + 1,)
    def scan(graph, inputs, live):
        assert inputs[0].data_ptr() == carry[0].data_ptr()
        assert inputs[0].data_ptr() != initial.data_ptr()
        return (inputs[0].add_(2),)
    page = Page(SimpleNamespace(backend='mlx-native', scan=scan))
    result, = page.repeat(step, (initial,), 2, None, standalone=True)
    assert torch.equal(initial, before)
    assert torch.equal(result, before + 2)


def test_full_overwrite_does_not_save_the_opening_scan_journal():
    from torch.fx.experimental.proxy_tensor import make_fx
    from NativeScan import ResidentStages, _rounds

    def page(x):
        journal = torch.slice_scatter(x.new_zeros(16, 4), x, 0, 0, len(x))
        returned = _rounds([journal], 1)[0]
        return (torch.ops.aten.copy.default(journal, returned),)

    x = torch.rand(2, 4)
    graph = make_fx(page, tracing_mode='fake')(x)
    marker, = (n for n in graph.graph.nodes if n.target == torch.ops.basicmodel.native_rounds.default)
    stages = ResidentStages(graph, marker, lambda m: lambda *a: (*m(*a), True), None, 1)
    assert not stages.saved_names
    journal, valid = stages.open(x)
    assert valid and torch.equal(journal[:2], x)
    updated = torch.rand_like(journal)
    result, passed = stages.commit((updated,))
    assert passed and torch.equal(result, updated) and result.data_ptr() != updated.data_ptr()


@torch.no_grad()
def test_dynamic_window_inherited_bias_has_no_lifted_double():
    """Dynamo lifts module floats before make_fx. Check that boundary too."""
    from SparseGraph import activation_products, window_tensors

    captures = []
    def inspect_graph(graph, args):
        captures.append(graph)
        for node in graph.graph.nodes:
            for v in torch.utils._pytree.tree_leaves(node.meta.get('example_value')):
                assert not isinstance(v, torch.SymFloat), node
                assert getattr(v, 'dtype', None) != torch.float64, node
        return graph.forward

    products = torch.compile(activation_products, backend=inspect_graph, fullgraph=True, dynamic=True)
    window = torch.compile(window_tensors, backend=inspect_graph, fullgraph=True, dynamic=True)
    for dtype in (torch.float32, torch.bfloat16):
        with torch.autocast('cpu', dtype=torch.bfloat16, enabled=dtype == torch.bfloat16):
            for width in (7, 11):
                source = torch.rand(6, 3, width, 2, dtype=dtype)
                addresses = torch.arange(6)[:, None].expand(6, 3)
                y, _, _ = products(source, addresses, torch.rand(4, 6), 0, True)
                args = (torch.rand(10, 3, width, 2, dtype=dtype), y, torch.tensor([0, 1, 6, 6]),
                        torch.rand(2, dtype=dtype), torch.rand(5, 10), torch.rand(5, 4),
                        torch.rand(4, 3, 1, 2), torch.tensor([[1, 2, 3], [3, 4, 1]]),
                        torch.ones(2, 3, dtype=torch.bool))
                kw = dict(capture=True, normalized=True, normalization_bias=True,
                          incoming_bias=torch.rand(1, 3, width - 1, 1))
                actual = window(args[0].clone(), *args[1:], **kw)
                torch.testing.assert_close(actual, window_tensors(*args, **kw), atol=0, rtol=0)
    assert captures


def test_dynamic_attachment_contract_has_no_foreign_table_guard():
    """Exercise GraphTree's typed apply_choice boundary in a foreign frame."""
    from GraphTree import Attachment
    from Memory import STMChunks as C
    from OrderContract import rule_id
    from test_item10_order_contract import tree

    def attach(state, rule):
        one, zero = torch.ones_like(rule), torch.zeros_like(rule)
        active = rule >= 0
        choice = Attachment(one, zero, zero, one + one, active, active, zero,
                            one, one, -one, one, state[C.BUFFER][:, 0], rule)
        return C.apply_choice(state, choice)

    compiled = torch.compile(attach, backend='aot_eager', dynamic=True, fullgraph=True)
    for rows in ([4, 7], [7, 4]):
        state = tree(rows)
        rule = torch.tensor([rule_id('part')])
        expected = attach(state, rule)
        assert expected[C.DEPTH].item() == 1
        torch.testing.assert_close(compiled(state, rule), expected, atol=0, rtol=0)


def test_foreign_contract_graph_uses_only_explicit_tables():
    import OrderContract as contract
    from Memory import STMChunks as C
    from test_item10_order_contract import tree

    def kernel(state, rules, tables):
        left, right = C.at(state, 1), C.at(state)
        return (contract.permits(state, rules, left, right, rules < 0, contracts=tables),
                contract.derive(rules, left, right, 3, contracts=tables))

    def backend(graph, inputs):
        # AOT eager alone accepts the broken graph on CPU. Inductor then
        # guards the synthetic globals in the wrong module on Metal.
        assert not [n.target for n in graph.graph.nodes if n.op == 'get_attr']
        return graph.forward

    compiled = torch.compile(kernel, backend=backend, dynamic=True, fullgraph=True)
    for rows in ([4, 7], [7, 4]):
        state = tree(rows)
        rules = torch.tensor([contract.rule_id('part')])
        tables = contract.attachment_tables(state[C.BLOCK_ENDS])
        torch.testing.assert_close(compiled(state, rules, tables), kernel(state, rules, None),
                                   atol=0, rtol=0)


def test_new_percept_after_drain_is_independent_of_exploration_draws():
    from Layers import RadixLayer
    from check_ring_parity import parameter_errors

    a, b = (RadixLayer(128, initial_cap=4) for _ in range(2))
    for store in (a, b):
        store.insert(b'a')
    a.insert(b'b')
    torch.empty(8, 32, device=b._basis.W.device).exponential_()
    b.insert(b'b')
    left, right = a._basis.W[:2].detach().cpu(), b._basis.W[:2].detach().cpu()
    assert torch.equal(left, right)
    assert not torch.equal(left[0], left[1])
    key = 'perceptualSpace._owned_bases.what.W'
    changed = right.clone()
    changed[1] = 0
    error = parameter_errors({key: left}, {key: changed}, [key])[key]
    assert error['first_rows'] == [1] and error['peak_row'] == 1
    assert error['support_changes'] == int(torch.count_nonzero(left[1]))


def test_native_journal_is_private_but_external_accumulators_remain_isolated():
    from MLXTraining import Page
    from types import SimpleNamespace

    carry = torch.rand(4)
    journal = torch.rand(16, 4)
    accumulator = torch.rand(4)
    expanded = torch.rand(1, 4).expand(2, -1)
    before = accumulator.clone(), expanded.clone()
    def scan(graph, inputs, live):
        assert inputs[1].data_ptr() == journal.data_ptr()
        assert inputs[2].data_ptr() != accumulator.data_ptr()
        return [x + 1 for x in inputs]

    page = Page(SimpleNamespace(backend='mlx-native', scan=scan))
    ports = carry, journal, accumulator, expanded
    (result,), written = page._execute_scan(None, ports, ports, 1, journal)
    assert torch.equal(result, carry + 1)
    assert torch.equal(written, journal + 1)
    assert torch.equal(accumulator, before[0] + 1)
    assert torch.equal(expanded, before[1] + 1)


def test_focus_idea_products_stay_in_the_same_float_chart_under_amp():
    from GraphPump import idea_code
    from torch.fx.experimental.proxy_tensor import make_fx

    # Lane-major storage folds into mm on the recorded page. A contiguous
    # focus may instead lower to a batched product.
    focus = torch.rand(2, 2, 256).transpose(1, 2)
    basis = tuple(torch.rand(n, 6) for n in (32, 128, 64, 16, 16))
    expected = idea_code(focus, basis)
    with torch.autocast(focus.device.type, dtype=torch.bfloat16):
        graph = make_fx(idea_code)(focus, basis)
    products = [n for n in graph.graph.nodes
                if n.target in (torch.ops.aten.mm.default, torch.ops.aten.bmm.default)]
    assert len(products) == len(basis)
    for product in products:
        assert all(arg.meta['val'].dtype == torch.float32 for arg in product.args)
    torch.testing.assert_close(graph(focus, basis), expected, atol=0, rtol=0)


def test_full_trust_projection_matches_indexed_active_rows():
    from types import SimpleNamespace
    from ConceptTrust import ConceptTrust
    from MereologicalCodes import MereologicalCodes

    for tracked in (False, True):
        w = torch.randn(16, 12)
        chart = SimpleNamespace(placement=torch.randn(16, 4),
                                percept_event_width=4, meaning_pairs=4)
        chart.positive_directions = lambda rows: MereologicalCodes.positive_directions(chart, rows)
        bank = SimpleNamespace(W=w, mereology=chart if tracked else None)
        owner = SimpleNamespace(similarity_codebook=bank, _order_caps=lambda: (8, 8))
        trust = SimpleNamespace(owner=owner, allocated=torch.arange(16) % 3 != 0,
                                tracked=tracked, start=4, width=4, lengths=torch.rand(16, 1))
        before = w.clone()
        external = torch.arange(16) % 2 == 0
        ConceptTrust.project(trust, torch.arange(16), active=external & trust.allocated)
        expected = w.clone()
        w.copy_(before)
        ConceptTrust.project(trust, active=external)
        assert torch.equal(w, expected)


def test_dynamic_focus_field_with_scalar_and_tensor_world_weight():
    from ConceptGeometry import Geometry
    from GraphPump import focus_field
    from SensoryField import combine_top_down

    def kernel(field, focus, live, b):
        rows = torch.arange(field.size(0), device=field.device)
        geometry = Geometry(rows, rows >= 0, None, (len(rows),))
        return (*focus_field(field, focus, geometry, live, b),
                combine_top_down(field, focus.transpose(0, 1), b, .25))

    compiled = torch.compile(kernel, backend='aot_eager', dynamic=True, fullgraph=True)
    for n in (5, 8):
        field, focus = torch.rand(n, 3, 2), torch.rand(3, n, 2)
        live = torch.tensor([True, False, True])
        for world in (9., float('inf'), 0.):
            expected = kernel(field, focus, live, world)
            for b in (world, field.new_tensor(world)):
                torch.testing.assert_close(compiled(field, focus, live, b), expected, atol=0, rtol=0)


def test_focus_budget_uses_address_order_only_on_exact_ties():
    from types import SimpleNamespace
    from GraphPump import focus_idea
    geometry = SimpleNamespace(live=torch.ones(6, dtype=torch.bool), order_widths=(1, 5))
    values = torch.full((2, 6, 2), .25)
    values[0, 5, 0] += torch.finfo(values.dtype).eps
    values[1] = 0
    expected = torch.zeros_like(values)
    expected[0, [1, 5]] = values[0, [1, 5]]
    assert torch.equal(focus_idea(values, geometry, budget=2), expected)
    assert not focus_idea(values, geometry, budget=0).any()


def test_lowering_audit_stops_at_the_first_unequal_value():
    import pytest
    from torch.fx.experimental.proxy_tensor import make_fx
    from NativeScan import _check_lowering
    x = torch.ones(2)
    graph = make_fx(torch.neg)(x)
    node = next(n for n in graph.graph.nodes if n.op == 'call_function')
    _check_lowering(node, (x,), {}, -x, lambda v: v)
    changed = -x
    changed[1] += torch.finfo(x.dtype).eps
    with pytest.raises(RuntimeError, match=r'neg.*flat\[1\]'):
        _check_lowering(node, (x,), {}, changed, lambda v: v)


def test_full_slice_elision_preserves_partial_writes_and_checks():
    from torch.fx.experimental.proxy_tensor import make_fx
    from NativeScan import _prune_overwrites

    def body(x, y):
        torch._assert_async((x >= 0).all(), 'negative input')
        z = torch.slice_scatter(x, y, 0, 0, len(x))
        return torch.slice_scatter(z, x[:1], 0, 1, 2)

    x, y = torch.rand(4, 5), torch.rand(4, 5)
    graph = make_fx(body)(x, y)
    _prune_overwrites(graph)
    graph.recompile()
    targets = [n.target for n in graph.graph.nodes]
    assert targets.count(torch.ops.aten.slice_scatter.default) == 1
    assert torch.ops.aten._assert_async.msg in targets
    assert torch.equal(graph(x, y), body(x, y))


def test_dynamic_descent_log_regions_have_no_double_inputs():
    from Salience import inverse_logs, updated_lanes
    captures = []

    def inspect(graph, examples):
        captures.append(graph)
        for value in [*examples, *(n.meta.get('example_value') for n in graph.graph.nodes)]:
            if isinstance(value, torch.Tensor):
                assert value.dtype != torch.float64
        assert not any(n.target == 'item' for n in graph.graph.nodes)
        return graph.forward

    logs, update = (torch.compile(fn, dynamic=True, fullgraph=True, backend=inspect)
                    for fn in (inverse_logs, updated_lanes))
    for dtype in (torch.float32, torch.bfloat16):
        with torch.autocast('cpu', enabled=dtype == torch.bfloat16):
            for size in (3, 5):
                x = torch.rand(size, 4, 7, 2, dtype=dtype)
                delta, valid = x.flip(2), x > .5
                x[:, :, 0] = 0
                expected = inverse_logs(x, delta, valid, torch.float32, 1e-8)
                routed = logs(x, delta, valid, torch.float32, None)
                assert torch.equal(routed, expected)
                assert torch.equal(update(x, routed, torch.float32, None, delta),
                                   updated_lanes(x, expected, torch.float32, 1e-8, delta))
    assert captures


def test_placement_direction_has_a_fixed_reduction_tree():
    from MereologicalCodes import _placement_direction
    from torch.fx.experimental.proxy_tensor import make_fx

    for width in (7, 448):
        x = torch.rand(8, width)
        x[0].zero_()
        graph = make_fx(_placement_direction)(x)
        assert not any('norm' in str(n.target) or 'aten.sum' in str(n.target)
                       for n in graph.graph.nodes)
        actual = graph(x)
        assert torch.equal(actual, torch.cat([_placement_direction(row[None]) for row in x]))
        torch.testing.assert_close(actual.cpu(), torch.nn.functional.normalize(x.cpu().double()).float())


def test_dynamic_sentence_charge_keeps_scale_out_of_tensor_graph():
    from types import SimpleNamespace
    from Layers import Error
    from SentenceField import charge, charge_measure

    class Basis:
        def __init__(self):
            self.data = torch.rand(272, 8)

        def lookup_rows(self, rows):
            return self.data[rows]

    graphs = []

    def inspect(graph, examples):
        graphs.append(graph)
        for value in [*examples, *(node.meta.get('example_value') for node in graph.graph.nodes)]:
            if torch.is_tensor(value):
                assert value.dtype != torch.float64
        assert not any(node.target == 'item' for node in graph.graph.nodes)
        return graph.forward

    measure = torch.compile(charge_measure, dynamic=True, fullgraph=True, backend=inspect)
    space = SimpleNamespace(percept_store=SimpleNamespace(_basis=Basis()))
    model = SimpleNamespace(perceptualSpace=space, loss=SimpleNamespace())
    for batch, width, scale in [(3, 9, .5), (5, 13, 0.)]:
        model.loss.reconstruction_scale = scale
        active = torch.ones(batch, dtype=torch.bool)
        forms = (torch.arange(256), (torch.arange(256, 260), torch.randint(0, 256, (4, 2)),
                 torch.ones(4, dtype=torch.bool), torch.rand(batch, width, 4)), True)
        targets = {'raw': torch.randint(0, 256, (batch, 1, width)),
                   'bytes': torch.zeros(batch, width, dtype=torch.bool)}
        carrier = SimpleNamespace(_radix_activity=SimpleNamespace(amounts=torch.rand(
            batch, width, 256, dtype=torch.float32 if scale else torch.bfloat16)))
        field = SimpleNamespace(where=torch.tensor([0, width]).expand(batch, 1, 2))
        results = []
        for fn in (None, measure):
            errors = Error(row_mask=active)
            wanted = charge(model, errors, 'reconstruction_order_zero', carrier, field, active,
                            hidden=False, prepared_forms=forms, prepared_targets=targets, measure=fn)
            term = errors._terms['reconstruction_order_zero.pyramid']
            assert term['weight'] == scale
            results.append((wanted, errors._value(term)))
        torch.testing.assert_close(*results, rtol=0, atol=0)
    assert graphs


def test_question_phase_is_an_input_not_a_replayed_transcendental():
    from Models import BasicModel
    from MLXTraining import Page
    from Spaces import WhereEncoding
    encoder = WhereEncoding(maxP=128)
    args = ([(0, 2, 3, 0, 0, 0), (1, 4, 5, 0, 0, 0)],
            [(.25,), (.5,)], [(1,), (0,)], [encoder, encoder], torch.device('cpu'), torch.float32)
    expected = BasicModel._question_coordinates(*args)
    with Page(None, resident=True) as page:
        actual = BasicModel._question_coordinates(*args)
        for tensor in actual:
            page.node(tensor)
    assert all(slot is None for slot in page.graph.slots)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_sigma_sample_audit_finds_a_cancelled_change_before_a_flip():
    from check_ring_parity import parameter_errors
    key = 'precommit.sigma.1.steps'
    data = torch.ones(4, 4, 2)
    other = data.clone()
    other[0, 1, 0] += .25
    other[1, 1, 0] -= .25
    other[2, 0, 1] = 0
    diff = parameter_errors({key: data}, {key: other}, [key])[key]
    assert diff['first_change']['index'] == (0, 1, 0)
    assert diff['first_flip']['index'] == (2, 0, 1)
    assert diff['first_flip']['prior_peak'] == .25
    assert diff['first_flip']['prior_same_lane_peak'] == 0.
    assert diff['total_support_flips'] == diff['first_flip']['flips_at_tick'] == 1


def test_reverse_paste_bounds_byte_and_time_products_in_offset_order():
    from torch.utils._python_dispatch import TorchDispatchMode
    from FieldReverse import _paste_tiles

    class Products(TorchDispatchMode):
        def __init__(self):
            self.sizes = []

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            out = func(*args, **(kwargs or {}))
            if func == torch.ops.aten.bmm.default:
                self.sizes.append(out.nbytes)
            return out

    # Exercise a partial final tile with a time code wider than a byte.
    b, e, a, length = 4, 4, 1024, 17
    q = torch.rand(b, e, a, device='cpu').transpose(1, 2)
    offsets = torch.rand(b, e, length, 256, device=q.device)
    codes = torch.rand(b, e, 512, device=q.device)
    idx = torch.arange(length, device=q.device)[:, None] + torch.arange(a, device=q.device)
    def blank(d):
        return q.new_zeros(b, a + length, d)
    def reference(rhs):
        block = (q[:, None] @ rhs).flatten(1, 2)
        return blank(block.size(-1)).index_add_(1, idx.flatten(), block)

    with torch.no_grad(), Products() as audit:
        actual = _paste_tiles(q, offsets, idx, blank(256), blank(512), codes)
    assert len(audit.sizes) == 6 and max(audit.sizes) <= 64 * 2**20
    byte = reference(offsets.transpose(1, 2))
    time = reference(offsets.sum(-1).transpose(1, 2).unsqueeze(-1) * codes[:, None])
    torch.testing.assert_close(actual, (byte, time), atol=0, rtol=0)

    # Inspect the deployment layout without materializing the untiled
    # 192 MiB single byte offset or the full time product.
    def meta(*shape):
        return torch.empty(*shape, device='meta')
    with torch.no_grad(), Products() as audit:
        _paste_tiles(meta(48, 4096, 8), meta(48, 8, 47, 256),
                     torch.empty(47, 4096, device='meta', dtype=torch.long),
                     meta(48, 4143, 256), meta(48, 4143, 10), meta(48, 8, 10))
    assert audit.sizes and max(audit.sizes) <= 64 * 2**20


def test_reverse_paste_preserves_functional_gradients():
    from FieldReverse import _paste_tiles

    def run(q, offsets, code):
        idx = torch.arange(3, device=q.device)[:, None] + torch.arange(8, device=q.device)
        return _paste_tiles(q, offsets, idx, q.new_zeros(2, 11, 256),
                            q.new_zeros(2, 11, 4), code)

    inputs = [torch.rand(*size, device='cpu', requires_grad=True)
              for size in ((2, 8, 5), (2, 5, 3, 256), (2, 5, 4))]
    eager = run(*inputs)
    captured = torch.compile(run, fullgraph=True, backend='aot_eager')(*inputs)
    torch.testing.assert_close(captured, eager, rtol=0, atol=0)
    def grad(pair):
        return torch.autograd.grad(sum(x.sum() for x in pair), inputs)
    torch.testing.assert_close(grad(captured), grad(eager), rtol=0, atol=0)


def test_page_casts_the_operand_autocast_did_not_reach():
    # Autocast casts a real weight but not a recorded placeholder. The
    # product must stay in the reduced dtype, as eager autocast computes it,
    # rather than being promoted to float32 by meta or MLX type promotion.
    from MLXTraining import Page
    x, w = torch.rand(2, 6), torch.rand(6, 3)
    for low in (torch.bfloat16, torch.float16):
        with Page(None) as page:
            y = torch.ops.aten.mm.default(x, w.to(low))
            z = torch.ops.aten.mm.default(x, w)
        assert (y.dtype, z.dtype) == (low, torch.float32)
        casts = [n for n in page.graph.nodes if n.target is torch.ops.aten._to_copy.default]
        assert [n.kwargs['dtype'] for n in casts] == [low, low]


def test_drift_survey_scales_a_product_by_its_terms_and_counts_discrete_changes():
    from types import SimpleNamespace
    from NativeScan import _survey
    drift = {}
    node = SimpleNamespace(name='n')
    a = torch.tensor([[1., -1.]])
    w = torch.tensor([[1.], [1.]])
    exact = a @ w   # cancels to 0; |a| @ |w| is 2
    off = exact + 2 * torch.finfo(torch.float32).eps
    _survey(drift, node, torch.ops.aten.mm.default, exact, off, (a, w))
    _survey(drift, node, torch.ops.aten.mm.default, exact, exact.clone(), (a, w))
    row, = drift.values()
    assert (row['checks'], row['drifted'], row['discrete'], row['nonfinite']) == (2, 1, 0, 0)
    assert row['ulps'] == 1.
    ids = torch.tensor([1, 2, 3])
    _survey(drift, node, torch.ops.aten.add.Tensor, ids, torch.tensor([1, 0, 3]))
    x = torch.tensor([1., 2.])
    _survey(drift, node, torch.ops.aten.add.Tensor, x, torch.tensor([1., float('inf')]))
    rows = {key[2]: row for key, row in drift.items() if key[0] == 'add'}
    assert rows['int64']['discrete'] == 1 and rows['float32']['nonfinite'] == 1
