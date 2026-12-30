"""Directory reuse and publication can be tested on CPU without an MLX runtime."""
import torch
import pytest
from BreakPacket import BreakPacket
from CompiledBrick import Engine
from MLXTraining import Page


def test_directory_reuses_program_with_new_values_weights_and_tick_counts(monkeypatch):
    builds = []
    def compile_page(graph, inputs, *, round_methods):
        builds.append(graph)
        def execute(*inputs, ticks):
            graph.rounds_0.count = ticks
            return (*graph(*inputs), torch.tensor(True))
        execute.timings = {}
        return execute
    monkeypatch.setattr('NativeScan.compile_page', compile_page)
    engine = Engine('mlx-brick')
    packet = BreakPacket()
    weight = torch.rand(4)
    for i, count in enumerate((3, 7, 4)):
        data = torch.rand_like(weight)
        total = torch.zeros_like(weight)
        expected = data + weight
        credit = total.clone()
        for _ in range(count):
            credit += expected
            expected = expected + data
        target = weight + credit / 4

        def advance(state):
            total.add_(state[0])
            return (state[0] + data,)

        with packet.training_brick(1, 'cpu', queued=True):
            with Page(engine) as page:
                packet.mlx_page = page
                try:
                    answer, = page.repeat(advance, (weight + data,), count, None)
                    proposal = weight + total / 4
                    packet.require(answer.isfinite().all(), "bad answer")
                    packet.before_step()
                    page.flush(packet, {weight: proposal})
                    packet.after_checks(lambda: weight.copy_(proposal))
                finally:
                    packet.mlx_page = None
        assert engine.last_call['rebuilt'] is (i == 0)
        assert torch.equal(answer, expected)
        assert torch.equal(weight, target)
        assert torch.equal(total, credit)
    assert len(builds) == 1


def test_literal_and_address_are_distinct_in_directory_key():
    from ResidentMLX import Directory
    def signature(literal):
        d = Directory()
        x = d.source()
        d.output((d.call_function(torch.ops.aten.add.Tensor, (x, 0 if literal else x)),))
        return d.signature()
    assert signature(True) != signature(False)


def test_percept_scale_restores_each_reading_before_spelling():
    from PerceptField import PerceptField
    raw = torch.tensor([[[[1., 0.], [.125, 0.]], [[.5, .5], [0., 0.]]],
                        [[[1., 0.], [.125, 0.]], [[0., 1.], [0., 0.]]]])
    where = torch.zeros(2, 2, 2, dtype=torch.long)
    page = PerceptField((), raw, raw, where, where, where)
    scaled = page.normalized()
    assert scaled.normalized() is scaled
    assert (scaled.values.sum((0, -1)) <= 1).all()
    signed = scaled.values[..., 0] - scaled.values[..., 1]
    torch.testing.assert_close(scaled.restore_presence(signed), raw[..., 0] - raw[..., 1])
    joined = torch.cat((signed, torch.ones_like(signed[:, :, :1])), 2)
    assert torch.equal(scaled.restore_presence(joined)[:, :, -1], joined[:, :, -1])
    assert scaled.gain.shape == (1, 2, 2, 1)
    assert torch.equal(page.values, raw)
    assert torch.equal(scaled.clone().gain, scaled.gain)


def test_equal_concept_distributions_recover_different_strengths():
    from SigmaPiOperator import concept_softmax, restore_concepts
    raw = torch.tensor([[[[.25, .25], [.75, .75], [0., 0.]]],
                        [[[.25, 0.], [.75, 0.], [0., 0.]]]])
    offsets = []
    encoded = concept_softmax(raw, gains=offsets)
    assert torch.equal(encoded[:, :, 0], encoded[:, :, 1])
    assert torch.equal(encoded, concept_softmax(raw))
    torch.testing.assert_close(restore_concepts(encoded, offsets[0]), raw)


def test_symbol_scale_excludes_bias_and_delay():
    from SparseGraph import _window_core
    page = torch.tensor([[[[1., 1.], [1., 1.]]], [[[0., 0.], [.5, .25]]]])
    result = _window_core(page.clone(), page[-1:], torch.tensor([1]), None,
                          torch.eye(2), torch.ones(2, 1), torch.full((1, 1, 1, 2), 4.),
                          torch.arange(2)[:, None], torch.ones(2, 1, dtype=torch.bool),
                          capture=True, normalized=True)
    scaled, total, gain = result[3:]
    torch.testing.assert_close(scaled / gain[:, :, -1:], page[:, :, -1:])
    torch.testing.assert_close(total, scaled + 4.)


def test_opening_motion_matches_reading_strips():
    from ConceptPlacement import _motion
    vectors = torch.rand(13, 9)
    readings = torch.rand(37, 13)
    parent, product = torch.rand(4, 13), torch.rand(13, 5)
    edge = torch.rand(13, 13)
    args = vectors, readings, parent, product, (lambda x: edge @ x,), lambda x: .25 * x
    with torch.enable_grad():
        expected = _motion(*args)
    with torch.no_grad():
        torch.testing.assert_close(_motion(*args), expected)


def test_packed_activation_routes_preserve_products_and_learning_means():
    from SparseGraph import activation_products, product_support
    weights = torch.tensor([[.5, 1., 0.], [0., 2., 0.], [.25, .25, .25]])
    x = torch.rand(3, 2, 4, 2)
    ids = torch.tensor([[1, 0], [0, 2], [-1, 1]])
    support, minimum = product_support(weights, 2)
    for empty in (False, True):
        rf = support, minimum, empty
        start = 2 if empty else 0
        record = torch.stack((weights[start:].T, support[start:].T), 1)
        args = x, ids, weights, 2, True
        reference = activation_products(*args, rf)
        actual = activation_products(*args, (*rf, record))
        for a, b in zip(reference, actual, strict=True):
            assert torch.equal(a, b)


def test_ordered_member_lowering_has_constant_outer_size_and_exact_carry():
    from types import SimpleNamespace
    from torch.fx.experimental.proxy_tensor import make_fx
    from MemberCut import member_scan, observe_ordered
    from NativeScan import split_members

    def opened(*x):
        state = member_scan(list(x), .03, .997)
        return (*state, x[0] + state[0])

    def compiled(fn):
        return lambda *xs: (*fn(*xs), torch.tensor(True))

    depths = []
    for length in (1, 16, 81, 160):
        counts = torch.randint(4, (length, 7)).float()
        args = (torch.rand(7, 4), torch.rand(3, 4), torch.rand(3, 4),
                torch.rand(3), torch.zeros(3, dtype=torch.long), counts,
                counts.sum(1, keepdim=True), counts > 0, torch.rand(length, 3) > .5,
                torch.randint(7, counts.shape))
        plan = make_fx(torch.func.functionalize(opened), tracing_mode='fake')(*args)
        depths.append(len(plan.graph.nodes))
        marker, = [n for n in plan.graph.nodes if n.target == torch.ops.basicmodel.member_scan.default]
        arrays = SimpleNamespace(concatenate=torch.cat, async_eval=lambda *_: None)
        run = split_members(plan, marker, compiled, lambda f, spec: compiled(f), arrays)
        actual = run(*args)
        expected = observe_ordered(args, .03, .997)
        assert actual[-1]
        for a, b in zip(actual[:-1], (*expected, args[0]+expected[0]), strict=True):
            assert torch.equal(a, b)
    assert len(set(depths)) == 1


def test_directory_removes_unused_views_but_retains_writes_and_checks():
    from ResidentMLX import Directory
    def admission(extra, mutate=False):
        d = Directory()
        x = d.source()
        if extra:
            y = d.source()
            d.call_function(torch.ops.aten.detach.default, (y,))
        if mutate:
            d.call_function(torch.ops.aten.add_.Scalar, (x, 1))
        d.call_function(torch.ops.aten._assert_async.default, (x,))
        d.output((d.call_function(torch.ops.aten.relu.default, (x,)),))
        return d.prune()[0]
    clean = admission(False)
    assert len(clean.slots) == 3
    assert clean.signature() == admission(True).signature()
    assert clean.signature() != admission(True, True).signature()


def test_dividing_neuron_is_a_live_reverse_input():
    from SigmaPiOperator import divider
    values = torch.tensor([[[[.75, .25], [0., 0.]]], [[[.25, .75], [0., 0.]]]])
    normalized, channel = divider(values)
    assert channel.shape == (1, 1, 2, 1)
    assert 0 < channel[0, 0, 0] <= .5 and channel[0, 0, 1] == 1.
    torch.testing.assert_close(divider.reverse(normalized, channel), values)
    torch.testing.assert_close(divider.reverse(normalized, channel / 2.), 2. * values)
    # Increasing the unit reference reduces both poles in the same ratio.
    torch.testing.assert_close(divider.reverse(normalized, channel * 2.), .5 * values)


def test_disabled_divider_is_identity_even_outside_the_evidence_interval():
    from SigmaPiOperator import divider
    evidence = torch.tensor([[[[1.,1.], [0.,0.]]], [[[2.,.3], [0.,0.]]]], dtype=torch.float64)
    encoded, gain = divider(evidence, enabled=False)
    assert torch.equal(gain, torch.ones(1,1,2,1))
    assert encoded is evidence
    assert torch.equal(divider.reverse(encoded, gain), evidence)


def test_reference_mass_is_counted_once_and_reverses_all_poles():
    from SigmaPiOperator import concept_softmax, restore_concepts, divider
    values = torch.rand(5, 3, 4, 2)
    values[:, 1, 2] = 0.
    for soft in (False, True):
        if soft:
            gains = []
            x = concept_softmax(values, gains=gains, bias=True)
            g, reverse = gains[0], restore_concepts
        else:
            x, g = divider(values, bias=True)
            reverse = divider.reverse
        assert g.shape == (1, 3, 4, 1)
        assert g[0, 1, 2, 0] == 1.
        torch.testing.assert_close(x.sum((0,-1), keepdim=True) + g, torch.ones_like(g))
        torch.testing.assert_close(reverse(x, g), values)
    # Zero activation does not compete. There is just one shared reference.
    y, gain = divider(torch.ones(1, 1, 1, 2), bias=True)
    assert torch.equal(y, gain.expand_as(y))


def test_round_cache_ignores_outer_page_but_checks_layout_and_arithmetic(monkeypatch):
    from NativeScan import compiled_round

    compiled = []
    def compile_once(step, examples):
        compiled.append(step.code)
        return step

    monkeypatch.setattr('NativeScan.compile_step', compile_once)
    cache = {}
    weights = torch.rand(4, 4)
    sample = torch.rand_like(weights)
    def add(x, w):
        return x + w

    for changed in (weights, weights * 2):
        fn = compiled_round(torch.fx.symbolic_trace(add), (sample, changed), cache)
        assert torch.equal(fn(sample, changed), sample + changed)
    assert len(compiled) == 1
    compiled_round(torch.fx.symbolic_trace(add), (sample, weights.T), cache)
    compiled_round(torch.fx.symbolic_trace(lambda x, w: x - w), (sample, weights), cache)
    assert len(compiled) == 3


@torch.no_grad()
def test_native_variable_bias_ports_and_reversal(monkeypatch):
    from types import SimpleNamespace
    from torch.fx.experimental.proxy_tensor import make_fx
    import BreakPacket
    from NativeScan import _lower
    from SigmaPiOperator import divider, DivisiveState

    x = torch.rand(7, 3, 4, 2)
    bias = torch.rand(1, 3, 4, 1)
    bias[:, 0] = 0
    def forward(x, b):
        y, state = divider(x, bias=True, incoming_bias=b)
        assert isinstance(state, DivisiveState)
        return y, state.gain, state.bias, divider.reverse(y, state)

    expected = forward(x, bias)
    page = SimpleNamespace(execute=Engine('mlx-brick'))
    monkeypatch.setattr(BreakPacket, 'current', lambda: SimpleNamespace(mlx_scan=page))
    graph = make_fx(forward)(x, bias)
    calls = [n for n in graph.graph.nodes if str(n.target) == 'basicmodel.bias_pair.default']
    assert len(calls) == 1
    for got, ref in zip(graph(x, bias), expected, strict=True):
        assert torch.equal(got, ref)
    b = expected[2]
    inv, gain = _lower(torch, 'bias_pair', (b, x.sum((0,-1), keepdim=True)), {}, None, None)
    assert torch.equal(gain, expected[1]) and torch.equal(x * inv, expected[0])
    unit = make_fx(lambda t: divider(t, bias=True))(x)
    assert all(str(n.target) != 'basicmodel.bias_pair.default' for n in unit.graph.nodes)


@torch.no_grad()
def test_pi_published_offset_preserves_zeros_and_learning_means():
    from Layers import EPS_LOG
    from SparseGraph import activation_products, product_support
    weights = torch.rand(11, 29)
    x = torch.rand(6, 3, 4, 2)
    x[0] = 0
    ids = torch.arange(18).reshape(6, 3)
    ids[-1] = -1
    floor = weights.new_tensor(EPS_LOG).log()
    for narrow in (0, 8):
        support, minimum = product_support(weights, narrow)
        packed = torch.stack((weights.T, support.T), 1)
        rf = support, minimum, False, packed
        args = x, ids, weights, narrow, True
        ref = activation_products(*args, rf)
        result = activation_products(*args, (*rf, floor, weights[narrow:].sum(1)*floor))
        for actual, expected in zip(result, ref, strict=True):
            assert torch.equal(actual, expected)
        padded = torch.nn.functional.pad(packed, (0, 0, 0, 0, 0, 1))
        result = activation_products(*args, (*rf[:3], padded, floor, weights[narrow:].sum(1)*floor))
        for actual, expected in zip(result, ref, strict=True):
            assert torch.equal(actual, expected)


def test_native_scan_rebinds_ports_without_warm_fx_construction():
    from NativeScan import NativeRuntime

    class CPUScan(NativeRuntime):
        def _run(self, key, build, args, live, width, count, start):
            if key not in self.methods:
                self.methods[key] = build()
            carry = args[:width]
            for _ in range(count):
                carry = self.methods[key](*carry, *args[width:])
            return [carry[i] for i in live]

    engine = CPUScan()
    for ticks in (3, 5, 2):
        weight = torch.rand(8)
        x = torch.rand_like(weight)
        total = torch.zeros_like(x)
        def advance(state):
            value = state[0] + weight
            total.add_(value)
            return (value,)
        actual, = Page(engine).repeat(advance, (x,), ticks, None, standalone=True)
        expected = torch.zeros_like(x)
        for _ in range(ticks):
            x = x + weight
            expected += x
        assert torch.equal(actual, x) and torch.equal(total, expected)
    assert len(engine.methods) == 1


def test_member_split_preserves_open_and_commit_fake_ports():
    from types import SimpleNamespace
    from torch.fx.experimental.proxy_tensor import make_fx
    from NativeScan import ResidentStages, split_members, _rounds
    from MemberCut import member_scan, observe_ordered

    def program(*xs):
        before = member_scan(list(xs), .03, .997)
        carry = _rounds([before[0]], 1)
        return tuple(member_scan([carry[0], *xs[1:]], .03, .997))

    counts = torch.rand(19, 7)
    args = (torch.rand(7, 4), torch.rand(3, 4), torch.rand(3, 4),
            torch.rand(3), torch.zeros(3, dtype=torch.long), counts,
            counts.sum(1, keepdim=True), counts > 0, torch.rand(19, 3) > .5,
            torch.randint(7, counts.shape))
    plan = make_fx(torch.func.functionalize(program), tracing_mode='fake')(*args)
    marker, = [n for n in plan.graph.nodes if n.target == torch.ops.basicmodel.native_rounds.default]
    arrays = SimpleNamespace(concatenate=torch.cat, async_eval=lambda *_: None)

    def compile_region(module):
        for n in module.graph.nodes:
            if n.target == torch.ops.basicmodel.member_scan.default:
                return split_members(module, n, compile_region,
                                     lambda fn, specs: lambda *x: (*fn(*x), torch.tensor(True)), arrays)
        return lambda *x: (*module(*x), torch.tensor(True))

    stages = ResidentStages(plan, marker, compile_region, None, 1)
    opened = stages.open(*args)
    expected = observe_ordered(args, .03, .997)
    assert torch.equal(opened[0], expected[0])
    closed = stages.commit((opened[0],), *(args[i] for i in stages.pass_through), *opened[1:-1])
    for got, want in zip(closed[:-1], observe_ordered((expected[0], *args[1:]), .03, .997), strict=True):
        assert torch.equal(got, want)


@torch.no_grad()
def test_four_inherited_admissions_share_one_live_signature(monkeypatch):
    from types import SimpleNamespace
    import BreakPacket
    from reference_scan import CPUScan
    from SigmaPiOperator import divider, unexplained_bias

    engine = CPUScan()
    for admission in range(4):
        page = Page(engine)
        packet = SimpleNamespace(mlx_scan=page, _fold=lambda: None, _pending=[])
        monkeypatch.setattr(BreakPacket, 'current', lambda: packet)
        source = torch.rand(5, 2, 3, 2, device='cpu')
        unused = torch.rand(5, device='cpu')
        prior = torch.rand(1, 2, 3, 1, device='cpu')
        if admission == 3:
            prior = prior.expand(4, -1, -1, -1)[:1]
        unused_workspace = torch.rand(admission + 1, device='cpu')

        def tick(carry):
            if admission == 3:
                unused_workspace.square()
            bias = unexplained_bias(carry[0], unused, prev_gain=prior)
            normalized, state = divider(carry[0], bias=True, incoming_bias=bias)
            return normalized, state.gain, state.bias

        initial = (source, torch.ones_like(prior), torch.zeros_like(prior))
        expected = initial
        for _ in range(admission + 1):
            expected = tick(expected)
        actual = page.repeat(tick, initial, admission + 1, None, standalone=True)
        for x, y in zip(expected, actual, strict=True):
            assert torch.equal(x, y)
    assert len(engine.methods) == 1


def test_ring_parameter_diagnostics_preserve_bf16_deltas():
    from check_ring_parity import parameter_errors
    name = 'critic.cost_sigma'
    base = torch.ones(3, dtype=torch.bfloat16, device='cpu')
    changed = base.clone()
    changed[1] += torch.finfo(base.dtype).eps
    errors = parameter_errors({name: base}, {name: changed}, {name})
    assert errors[name]['max_abs'] == torch.finfo(base.dtype).eps
    assert errors[name]['changed'] == 1


def test_member_matmul_in_place_views_lower_without_mutating_input():
    from NativeScan import _lower
    # ATen decomposes weight @ codes into unsqueeze, mm, squeeze_.dim.
    # The result shape comes from the FX node, including no-op squeezes.
    weight = torch.rand(7, device='cpu')
    codes = torch.rand(7, 4, device='cpu')
    mm = weight[None] @ codes
    for op, x, dim, shape in (
        ('squeeze_', mm, 0, (4,)),
        ('squeeze_', mm, -1, (1, 4)),
        ('unsqueeze_', weight, -1, (7, 1)),
    ):
        result = _lower(torch, op, (x, dim), {}, x.dtype, shape)
        expected = x.squeeze(dim) if op == 'squeeze_' else x.unsqueeze(dim)
        assert torch.equal(result, expected)
    assert mm.shape == (1, 4) and weight.shape == (7,)


def test_sigma_audit_attributes_a_delay_support_change_before_accumulation():
    from check_ring_parity import parameter_errors
    key = 'precommit.sigma.1.'
    steps = torch.zeros(4, 3, 2, device='cpu')
    replay = steps.clone()
    replay[2, 2, 1] = .0625
    before = {key + 'steps': steps, key + 'x': steps.sum(0), key + 'bias_column': 1}
    after = {key + 'steps': replay, key + 'x': replay.sum(0)}
    error = parameter_errors(before, after, after.keys())[key + 'x']
    assert (error['source'], error['row'], error['pole']) == ('delay', 2, 1)
    assert error['peak_sample'] == 2 and error['support_flips'] == 1
    assert error['summed_delta'] == .0625 and error['accumulation_delta'] == 0


@torch.no_grad()
def test_staged_identity_pi_and_what_weights_survive_member_tiles(monkeypatch):
    from MemberCut import member_scan, observe_ordered
    from OrderZero import SparsePositivePi
    from reference_scan import staged_page

    monkeypatch.setattr('NativeScan.compile_page', staged_page)
    engine = Engine('mlx-brick')
    packet = BreakPacket()
    pi = SparsePositivePi(8, 32)
    what = torch.rand(7, 4)
    counts = torch.randint(4, (19, 7)).float()
    args = [torch.rand(3, 4), torch.rand(3, 4), torch.rand(3),
            torch.zeros(3, dtype=torch.long), counts, counts.sum(1, keepdim=True),
            counts > 0, torch.rand(19, 3) > .5, torch.randint(7, counts.shape)]
    for rows in (([0, 1], [1, 2, 3]), ([1, 3], [0], [1, 2])):
        expected = SparsePositivePi(8, 32)
        expected.refresh_members(rows)
        codes = observe_ordered([what, *args], .03, .997)[0]
        with packet.training_brick(1, 'cpu', queued=True):
            with Page(engine) as page:
                packet.mlx_page = page
                try:
                    pi.refresh_members(rows)
                    state = member_scan([what, *args], .03, .997)
                    what.copy_(state[0])
                    read, = page.repeat(lambda xs: (xs[0] + pi.raw_values.sum(),),
                                        (what.clone(),), 2, None)
                    packet.require(read.isfinite().all(), 'nonfinite')
                    packet.before_step()
                    page.flush(packet, {})
                finally:
                    packet.mlx_page = None
        assert torch.equal(pi.raw_values, expected.raw_values)
        assert torch.equal(what, codes)
        total = expected.raw_values.sum()
        assert torch.equal(read, (codes + total) + total)


def test_native_place_key_bits_and_batched_member_lookup():
    import numpy as np
    from NativeScan import _lower

    # Places.meet sends IEEE bits through the integer break packet.
    values = torch.tensor([[.125, .75], [1., .25]], device='cpu')
    bits = _lower(torch, 'view', (values, torch.int32), {}, torch.int32, values.shape)
    assert torch.equal(bits, values.view(torch.int32))
    assert torch.equal(_lower(torch, 'view', (bits, torch.float32), {},
                              torch.float32, bits.shape), values)

    boundaries = np.array([[0, 1, 2], [5, 6, 7]])
    queries = np.array([[0, 1, 7], [0, 5, 7]])
    for right in (False, True):
        result = _lower(np, 'searchsorted', (boundaries, queries), {'right': right},
                        np.int64, queries.shape)
        expected = torch.searchsorted(torch.from_numpy(boundaries),
                                      torch.from_numpy(queries), right=right)
        assert np.array_equal(result, expected.numpy())
    assert _lower(np, 'linalg_vector_norm', (np.array([3., 4.]),), {}, np.float32, ()) == 5.


def test_commit_only_fill_does_not_cross_scan():
    from torch.fx.experimental.proxy_tensor import make_fx
    from NativeScan import ResidentStages, _rounds
    def page(x):
        unused_until_commit = torch.full((13,), 2.)
        live = torch.ones(13)
        return (_rounds([x + live], 1)[0] + unused_until_commit,)
    x = torch.rand(13)
    graph = make_fx(page, tracing_mode='fake')(x)
    marker, = (n for n in graph.graph.nodes if n.target == torch.ops.basicmodel.native_rounds.default)
    stages = ResidentStages(graph, marker, lambda m: lambda *a: (*m(*a), True), None, 1)
    carry, valid = stages.open(x)
    assert valid and stages.deferred == 1
    y, valid = stages.commit((carry,))
    assert valid and torch.equal(y, (x + 1) + 2)


def test_inherited_window_compiled_replay_has_live_gain_and_bias():
    from SparseGraph import window_tensors, _window_core
    compiled = torch.compile(window_tensors, backend='eager', fullgraph=True)
    x = torch.rand(3, 2, 4, 2)
    args = (x[-1:], torch.tensor([1]), None, torch.eye(3), torch.ones(3, 1),
            torch.rand(1, 2, 1, 2), torch.tensor([[0, 1]]), torch.ones(1, 2, dtype=torch.bool))
    for _ in range(2):
        options = dict(capture=True, normalized=True, normalization_bias=True,
                       incoming_bias=torch.rand(1, 2, 3, 1))
        *values, receipt = _window_core(x.clone(), *args, **options)
        actual = compiled(x.clone(), *args, **options)
        assert all(torch.equal(a, b) for a, b in
                   zip(actual, (*values, receipt.gain, receipt.bias), strict=True))


def test_logit_lowering_preserves_domain_and_epsilon():
    import numpy as np
    from NativeScan import _lower
    x = torch.tensor([-.01, 0., .01, .48, .5, .99, 1., 1.01])
    for eps in (None, 1.e-6, .1):
        with np.errstate(invalid='ignore', divide='ignore'):
            out = _lower(np, 'logit', (x.numpy(), eps), {}, np.float32, x.shape)
        torch.testing.assert_close(torch.from_numpy(out), torch.logit(x, eps), equal_nan=True)


def test_metal_predicates_keep_mask_dtype_after_fusion():
    from CompiledBrick import metal_predicates
    from torch.fx.experimental.proxy_tensor import make_fx
    def predicate(x):
        return (x.any(-1) & x.all(1), x.any(), x.all((1, 2), keepdim=True))
    for dtype in (torch.bool, torch.uint8, torch.int64):
        x = torch.randint(-1, 2, (4, 3, 3)).to(dtype)
        graph = make_fx(predicate)(x)
        metal_predicates(graph)
        assert 'aten.any' not in graph.code and 'aten.all' not in graph.code
        for a,b in zip(graph(x), predicate(x), strict=True):
            assert a.dtype == b.dtype and torch.equal(a,b)


def test_publication_only_expansion_stays_out_of_saved_ports():
    from torch.fx.experimental.proxy_tensor import make_fx
    from NativeScan import ResidentStages, _rounds
    def page(x):
        table = x.unsqueeze(1).expand(-1, 1024)
        return (_rounds([x + 1], 1)[0][:, None] + table,)
    x = torch.rand(9)
    graph = make_fx(page, tracing_mode='fake')(x)
    marker, = (n for n in graph.graph.nodes if n.target == torch.ops.basicmodel.native_rounds.default)
    stages = ResidentStages(graph, marker, lambda m: lambda *a: (*m(*a), True), None, 1)
    carry, valid = stages.open(x)
    assert valid and stages.deferred_views == 2
    y, valid = stages.commit((carry,), x)
    assert valid and torch.equal(y, (x+1)[:,None] + x[:,None].expand(-1, 1024))


def test_member_rank_has_no_sort_ties(monkeypatch):
    from MemberCut import admission_order
    met = torch.rand(13, 256) > .5
    met[0].fill_(False)
    met[1].fill_(True)
    expected = torch.argsort((~met).int(), stable=True)
    sort = torch.argsort
    def unique(keys, **kw):
        ordered = keys.sort().values
        assert (ordered[:, 1:] > ordered[:, :-1]).all()
        return sort(keys, **kw)
    monkeypatch.setattr(torch, 'argsort', unique)
    assert torch.equal(admission_order(met), expected)


def test_publish_only_clone_and_scatter_do_not_extend_scratch_lifetime():
    from torch.fx.experimental.proxy_tensor import make_fx
    from NativeScan import ResidentStages, _rounds
    def page(x):
        copy = x.clone()
        journal = torch.slice_scatter(torch.zeros(128), x, 0, 0, len(x))
        return _rounds([x + 1], 1)[0], copy, journal
    x = torch.rand(9)
    graph = make_fx(page, tracing_mode='fake')(x)
    marker, = (n for n in graph.graph.nodes if n.target == torch.ops.basicmodel.native_rounds.default)
    stages = ResidentStages(graph, marker, lambda m: lambda *a: (*m(*a), True), None, 1)
    carry, valid = stages.open(x)
    assert valid and stages.deferred_scratch == 2 and not stages.saved_names
    value, copy, journal, valid = stages.commit((carry,), x)
    assert valid and torch.equal(value, x + 1) and torch.equal(copy, x)
    assert torch.equal(journal, torch.cat((x, torch.zeros(119))))


def test_native_frontier_passes_plain_and_bound_layouts_to_one_kernel():
    import numpy as np
    from NativeScan import _lower
    from WffKernel import _mlx_kernel

    class Backend:
        float32, bfloat16, int32, bool_ = np.float32, np.uint16, np.int32, np.bool_

        class fast:
            @staticmethod
            def metal_kernel(**spec):
                assert 'order[256]' in spec['source']
                assert 'narrow_bf' in spec['header']
                assert 'threadgroup_barrier(mem_flags::mem_device)' in spec['source']

                def launch(**kw):
                    ports = dict(zip(spec['input_names'], kw['inputs'], strict=True))
                    assert kw['grid'] == (256, 1, 1)
                    assert dict(kw['template'])['assignments'] == (0 if ports['initial'].ndim == 4 else 3)
                    assert ports['links'].dtype == np.int32
                    return [np.zeros(s, t) for s, t in zip(kw['output_shapes'], kw['output_dtypes'])]
                return launch

    flag = np.zeros((2, 5), bool)
    for op, extra in [('wff_tail', ()), ('bound_tail', (3,))]:
        values = np.zeros((2, 5, *extra, 4, 2), np.float32)
        args = [values, flag, np.zeros((2, 5, 2), int), flag, flag, flag, flag,
                np.zeros((2, 5, 4)), np.zeros((2, 4, 4)), np.zeros(2, int)]
        if extra:
            args.append([np.zeros(s) for s in [(2, 5, 3), (2, 5, 3), (2, 5, 3, 3), (2, 5)]])
        out, ready, steps = _lower(Backend, op, args, {}, None, None)
        assert (out.shape, ready.shape, steps.shape) == (values.shape, flag.shape, (2,))
    _mlx_kernel.cache_clear()


def test_full_directory_slice_shares_commit_port_and_partial_slice_survives():
    from NativeScan import ResidentStages, _rounds
    from torch.fx.experimental.proxy_tensor import make_fx

    def page(x):
        computed = x + 1
        whole = torch.ops.aten.slice.Tensor(computed, 0, 0, x.size(0))
        subset = computed[1:]
        return _rounds([computed], 1)[0], computed, whole, subset

    x = torch.randn(9, 2)
    module = make_fx(page, tracing_mode='fake')(x)
    marker, = (n for n in module.graph.nodes if n.target == torch.ops.basicmodel.native_rounds.default)
    stages = ResidentStages(module, marker, lambda m: lambda *a: (*m(*a), True), None, 1)
    carry, saved, subset, valid = stages.open(x)
    assert valid and carry is saved and len(stages.saved_names) == 2
    value, base, same, part, valid = stages.commit((carry + 1,), saved, subset)
    assert valid and base is same
    assert torch.equal(value, (x + 1) + 1) and torch.equal(part, base[1:])


def test_stable_span_lowering_resists_reversed_ties(monkeypatch):
    import numpy as np
    from NativeScan import _lower
    original = np.argsort
    def reverse_ties(x, axis):
        return x.shape[axis] - 1 - original(np.flip(x, axis), axis=axis, kind='stable')
    monkeypatch.setattr(np, 'argsort', reverse_ties)
    x = torch.tensor([[3, 1, 3, 1], [0, 0, 0, 0], [-1, 1, -1, 1]])
    for dim in (0, -1):
        for descending in (False, True):
            options = dict(stable=True, descending=descending, dim=dim)
            actual = _lower(np, 'sort', (x.numpy(),), options, None, None)
            expected = x.sort(**options)
            for a, b in zip(actual, expected, strict=True):
                assert torch.equal(torch.from_numpy(a), b)


def test_native_ten_history_lengths_share_one_body_and_trim_padding():
    from reference_scan import CPUScan
    engine = CPUScan()
    for n in range(73, 83):
        clock = torch.zeros(1, dtype=torch.long)
        rows = torch.rand(n, 4)
        value = torch.rand(1, 4)
        def advance(pair):
            stamp, cursor = pair
            update = stamp.index_copy(0, cursor, value)
            return torch.where((cursor >= 0).any(), update, stamp), cursor + 1
        result, cursor = Page(engine).repeat(advance, (rows, clock), n, None, standalone=True)
        assert cursor.item() == n
        assert torch.equal(result, value.expand(n, 4))
    assert len(engine.methods) == 1


def test_native_clock_shaped_reductions_keep_logical_width():
    from reference_scan import CPUScan
    engine = CPUScan()
    for n in (73, 81):
        rows = torch.ones(n, 4)
        def advance(pair):
            return (pair[0].mean(0).expand_as(pair[0]).clone(),)
        result, = Page(engine).repeat(advance, (rows,), n, None, standalone=True)
        assert torch.equal(result, rows)
    assert len(engine.methods) == 2


def test_native_ten_distinct_geometry_specializations_stay_warm(monkeypatch):
    from NativeScan import NativeRuntime
    engine = NativeRuntime()
    monkeypatch.setattr('NativeScan.compile_step', lambda body, args, *, compact: body)
    for warm in (False, True):
        for n in range(41, 51):
            geometry = (n, 8100 + n, (4, n, 128))
            method, rebuilt = engine._method(geometry, lambda: object(), ())
            assert rebuilt is (not warm)
            assert method is engine.methods[geometry]
    assert len(engine.methods) == 10


def test_place_trace_names_first_diverging_input():
    from check_ring_parity import parameter_errors
    name = 'place_trace.00005.gathered_wires'
    source = torch.zeros(2, 3, 4)
    observed = source.clone()
    observed[1, 0, 2:] = 1
    delta = parameter_errors({name: source}, {name: observed}, [name])[name]
    assert delta['index'] == (1, 0, 2)
    assert delta['sequential'] == 0 and delta['replay'] == 1


def test_allocator_limits_are_scoped_and_cache_retention_is_explicit(monkeypatch):
    import sys
    from NativeScan import _allocator, NativeRuntime

    class Limits:
        cache, wired = 27, 52

        def set_cache_limit(self, value):
            previous, self.cache = self.cache, value
            return previous

        def set_wired_limit(self, value):
            previous, self.wired = self.wired, value
            return previous

    mx = Limits()
    for suffix in ('CACHE_LIMIT_MIB', 'KEEP_CACHES', 'WIRED_LIMIT_MIB'):
        monkeypatch.delenv('BASICMODEL_MLX_' + suffix, raising=False)
    # A page keeps MLX's own cache limit, as the native scan does: a 128 MiB
    # cap made the resident scan reallocate every step.
    with _allocator(mx, page=True) as keep:
        assert not keep and mx.cache == 27 and mx.wired == 52
    monkeypatch.setenv('BASICMODEL_MLX_CACHE_LIMIT_MIB', '128')
    with _allocator(mx, page=True) as keep:
        assert mx.cache == 128 << 20
    assert mx.cache == 27
    monkeypatch.setenv('BASICMODEL_MLX_CACHE_LIMIT_MIB', '0')
    monkeypatch.setenv('BASICMODEL_MLX_KEEP_CACHES', '1')
    monkeypatch.setenv('BASICMODEL_MLX_WIRED_LIMIT_MIB', '768')
    with _allocator(mx, page=False) as keep:
        assert keep and mx.cache == sys.maxsize and mx.wired == 768 << 20
    assert (mx.cache, mx.wired) == (27, 52)
    monkeypatch.setenv('BASICMODEL_MLX_LAYOUT_CAPACITY', '0')
    engine = NativeRuntime()
    monkeypatch.setattr(engine, '_compile', lambda body, args: body)
    for cold in (True, False):
        for n in range(76):
            assert engine._method((n, 8100 + n), object, ())[1] == cold


def test_indexed_text_grid_to_places_lowering_preserves_both_endpoints():
    import numpy as np
    from NativeScan import _lower
    from WhereRegistry import WhereRegistry, TEXT_ORIGIN
    from BasicPercepts import muxed, where_of
    registry = WhereRegistry([('text', 32, TEXT_ORIGIN)])
    spans = torch.tensor([[[0, 4], [2, 3], [-1, -1]], [[1, 32], [0, 4], [1, 1]]])
    observed = registry.encode_span('text', spans)
    indices = torch.tensor([[[0, 3], [2, 2], [-1, -1]], [[1, 31], [0, 3], [-1, -1]]])
    grid = registry.grid.detach().cpu().numpy()
    points = _lower(np, 'index_select', (grid, 0, indices.clamp_min(0).flatten().numpy()), {}, None, None)
    points = points.reshape(*indices.shape, -1)
    points = np.where(indices.numpy()[..., None] >= 0, points, 0).reshape(*spans.shape[:2], -1)
    assert torch.equal(observed.cpu(), torch.from_numpy(points))
    content = torch.rand(2, 3, 128)
    table = muxed(content, torch.stack((observed, 1 - observed), -1))
    sliced = _lower(np, 'slice', (table.detach().numpy(), -1, 128, 2**63-1), {}, None, None)
    lanes = _lower(np, 'view', (sliced, list(observed.shape) + [2]), {}, None, (*observed.shape, 2))
    first = _lower(np, 'select', (lanes, -1, 0), {}, None, None)
    padded = _lower(np, 'constant_pad_nd', (first, [0, 0, 0, 1]), {}, None, None)
    expected = torch.nn.functional.pad(where_of(table, 128)[..., 0], (0, 0, 0, 1))
    assert torch.equal(torch.from_numpy(padded), expected)


def test_native_index_checks_group_by_shape_and_keep_64_bit_suffix():
    import numpy as np
    from NativeScan import _lower, lowering_counts
    from torch.fx.experimental.proxy_tensor import make_fx
    def update(x, ids, src):
        return x.scatter(0, ids, src).scatter_add(0, ids, src)
    body = make_fx(update)(torch.arange(4), torch.arange(2), torch.arange(2))
    costs = lowering_counts(body)
    assert (costs['narrow'], costs['checks'], costs['grouped_checks']) == (2, 6, 2)
    base = np.array([2**42, 1, 2, -2**42], dtype=np.int64)
    for lo, hi in ((0, 2), (1, 3), (2, 4), (0, 4)):
        src = base[lo:hi] + 1
        out = _lower(np, 'slice_scatter', (base, src, 0, lo, hi), {}, np.int64, base.shape)
        expected = base.copy()
        expected[lo:hi] = src
        assert np.array_equal(out, expected)


def test_registry_reader_never_rebinds_grid_to_deferred_storage():
    from WhereRegistry import WhereRegistry
    registry = WhereRegistry([('text', 64), ('parts', 32)])
    grid = registry.grid
    wires = grid.detach().clone()
    maps = registry.distance_maps
    # Metadata-only transfers stand in for a foreign device at capture.
    points = torch.empty(4, dtype=torch.long, device='meta')
    assert registry.point_band(points).device.type == 'meta'
    assert registry.grid is grid and registry.distance_maps is maps
    assert torch.equal(grid, wires)
    result = registry.point_band(torch.arange(len(grid), device=grid.device))
    assert torch.equal(result, wires)
    result.sum().backward()
    assert torch.equal(grid.grad, torch.ones_like(grid))


def test_independent_allocator_retention(monkeypatch):
    from NativeScan import _keep_cache
    for name in ('MPS', 'MLX'):
        monkeypatch.delenv(f'BASICMODEL_{name}_KEEP_CACHE', raising=False)
        assert _keep_cache(name, True) and not _keep_cache(name, False)
    for name, other in (('MPS', 'MLX'), ('MLX', 'MPS')):
        monkeypatch.setenv(f'BASICMODEL_{name}_KEEP_CACHE', '1')
        monkeypatch.setenv(f'BASICMODEL_{other}_KEEP_CACHE', '0')
        assert _keep_cache(name, False)
        assert not _keep_cache(other, True)


def test_packed_spelling_directory_preserves_offsets_and_collisions(monkeypatch):
    import FieldReverse as reverse
    monkeypatch.setattr(reverse, 'HASH_MODULUS', 1)
    rows, table, groups = reverse.index_spellings([(5, b'a'), (9, b'\x00'), (6, b'ab')], 'cpu')
    assert rows.tolist() == [5, 9, 6]
    assert table.tolist() == [[97, -1], [0, -1], [97, 98]]
    assert [(n, keys.tolist(), ids.tolist()) for n, keys, ids in groups] == [
        (1, [0], [0]), (1, [0], [1]), (2, [0], [2])]
    assert reverse.index_spellings([], 'cpu')[1].shape == (0, 1)


def test_resident_place_receipts_survive_publication(monkeypatch):
    """Model MLX identity lowering for detach/clone on a DLPack source."""
    used = torch.zeros((), dtype=torch.long)
    keys = torch.zeros(2, 2, dtype=torch.long)
    bits = torch.zeros(2, 2, dtype=torch.int32)
    stores = (used, keys, bits)
    updates = (torch.tensor(51), torch.full_like(keys, 549056),
               torch.full((2, 2), .54905629).view(torch.int32))

    def replay(directory, engine, inputs):
        ports = dict(zip(directory.sources, inputs, strict=True))
        # The backend may return the original storage for a functional
        # clone. Only the new table values have independent allocations.
        values = {page.node(dst): src for dst, src in zip(stores, updates)}
        for dst, old in zip(stores, prior):
            values[page.node(old)] = ports[page.node(dst)].view(old.dtype)
        values[page.node(packet._delivery.payload)] = torch.zeros_like(packet._delivery.payload)
        return (*(values[i] for i in directory.results), torch.tensor(True))

    monkeypatch.setattr('ResidentMLX.Directory.run', replay)
    packet = BreakPacket()
    with packet.training_brick(1, 'cpu', queued=True):
        with Page(Engine('mlx-brick')) as page:
            packet.mlx_page = page
            try:
                prior = (used.clone(), keys.clone(), bits.view(torch.float32).clone())
                for dst, src in zip(stores, updates):
                    dst.copy_(src)
                packet.require(used >= 0, 'bad count')
                packet.before_step()
                page.flush(packet, {})
            finally:
                packet.mlx_page = None
    assert all(torch.equal(a, b) for a, b in zip(stores, updates))
    assert all(torch.count_nonzero(x) == 0 for x in prior)


def test_native_scan_retains_only_mps_by_default(monkeypatch):
    from NativeScan import _keep_cache
    for key in ('MPS_KEEP_CACHE', 'MLX_KEEP_CACHE', 'MLX_KEEP_CACHES'):
        monkeypatch.delenv('BASICMODEL_' + key, raising=False)
    assert _keep_cache('MPS', False, native=True)
    assert not _keep_cache('MLX', False, native=True)
    assert not _keep_cache('MPS', False)
    monkeypatch.setenv('BASICMODEL_MLX_KEEP_CACHES', '0')
    assert not _keep_cache('MPS', False, native=True)
    monkeypatch.setenv('BASICMODEL_MPS_KEEP_CACHE', '1')
    assert _keep_cache('MPS', False, native=True)
    monkeypatch.setenv('BASICMODEL_MPS_KEEP_CACHE', '0')
    assert not _keep_cache('MPS', True, native=True)


def test_delimiter_update_keeps_frozen_field_storage():
    from Understanding import HeldField
    evidence = torch.rand(8, 2, 3, 2)
    original = HeldField(torch.arange(8), evidence, torch.zeros(2, 3, 2),
                         None, None, primed=evidence, sums=evidence[..., 0])
    said = torch.ones(2, 1, 2, dtype=torch.long)
    updated = original.with_changes(said=said)
    said.zero_()
    evidence.zero_()
    assert type(updated) is HeldField
    assert original.said is None and updated.said.eq(1).all()
    assert updated.evidence is original.evidence and updated.evidence.any()
    assert updated.primed is original.primed and updated.sums is original.sums


def test_fresh_percept_admission_avoids_host_read_and_preserves_direct_writes():
    from bench_sentence_speed import _run_host_read_census
    from OrderZero import SparsePositivePi
    layer = SparsePositivePi(4, 16)
    _, reads = _run_host_read_census(lambda: layer.append(['a', 'b', 'a'], weights=[.25, -.5]))
    assert reads['total'] == 0
    assert layer.row_members(0) == ['a', 'b']
    assert layer.raw_values[0].tolist() == [.25, 0., 0., 0.]
    layer.admit(1, layer.member('c'), .5)
    layer.append(['d'])
    assert layer.indices[1, :2].tolist() == [layer.member('c'), layer.member('d')]
    assert layer.raw_values[1, :2].tolist() == [.5, 1.]


def test_order_zero_drain_follows_prior_support_without_relaxing_places():
    from check_ring_parity import parameter_errors
    key = 'precommit.sigma.0.'
    steps = torch.zeros(9, 4, 2, device='cpu')
    replay = steps.clone()
    replay[6, 1, 0] = 1/1024
    replay[7, 3, 0] = 1/108
    def snapshot(x, value):
        return {key + 'steps': x, key + 'x': x.sum(0), key + 'delay_base': torch.tensor(2, device='cpu'),
                key + 'bias_column': torch.tensor(-1, device='cpu'),
                'places.grid': value, 'weight': value}
    one = torch.ones(1, device='cpu')
    before, after = snapshot(steps, one), snapshot(replay, one + torch.finfo(one.dtype).eps)
    diff = parameter_errors(before, after, before.keys())
    e = diff[key + 'x']
    assert (e['source'], e['percept'], e['flip_samples']) == ('delayed_percept', 1, [7])
    assert e['prior_current_pairs'] == [[0., 1/1024]]
    assert not e['small_fp32_same_support']
    assert diff['weight']['small_fp32_same_support']
    assert diff['places.grid']['changed'] == 1
    assert 'small_fp32_same_support' not in diff['places.grid']


def test_occurrence_consumption_on_repeated_tokens_and_inactive_drain_lanes():
    from types import SimpleNamespace
    from BasicPercepts import consume
    from Articulation import Temporal
    bank = SimpleNamespace(span=torch.tensor([[[0, 2], [1, 2], [2, 4]]] * 4),
                           token=torch.tensor([[7, 8, 7]] * 4))
    own = torch.ones(4, 3)
    take = torch.tensor([True, True, False, True])
    pick = torch.tensor([0, 2, 1, -1])
    def step(activity, index, pushed):
        return consume(bank, activity, index, pushed)
    compiled = torch.compile(step, backend='aot_eager', fullgraph=True)
    for fn in (step, compiled):
        after, covered = fn(own, pick, take)
        assert torch.equal(after, own.new_tensor([[0, 0, 1], [1, 1, 0], [1, 1, 1], [1, 1, 1]]))
        assert not covered.any()
        scores = torch.tensor([[1., 0.], [1., 1.], [0., 0.], [0., 1.]])
        temporal = Temporal(torch.zeros_like(scores), scores, scores > 0)
        assert torch.equal(temporal.illuminate(bank.span, after), after)
        ended, covered = fn(after, torch.tensor([2, 0, -1, -1]), take)
        assert torch.equal(covered, torch.tensor([True, True, False, False]))
        assert not ended[:2].any() and torch.equal(ended[2:], own[2:])


def test_drain_tiles_keep_full_address_normalization_and_exclude_other_spaces():
    from FieldReverse import where_match
    grid = torch.rand(47, 12)
    wires = torch.cat([torch.zeros(1, 12), grid[:20], grid[-1:]]).view(2, 11, 12)
    axes = [(0, 4), (4, 8), (8, 12)]
    with torch.no_grad():
        full = where_match(wires, grid, axes, 1.)
        nearest = full.argmax(-1)
        mask = (nearest >= 4) & (nearest < 16) & wires.ne(0).any(-1)
        expected = full[..., 4:16] * mask[..., None]
        actual = where_match(wires, grid, axes, 1., tiled=True, tile_elements=2048,
                             text_range=(4, 16), distance_maps=[None] * 3)
    assert torch.equal(actual, expected)
    assert actual.untyped_storage().nbytes() == actual.numel() * actual.element_size()


def test_default_native_geometry_cache_reuses_two_sweeps(monkeypatch):
    from NativeScan import NativeRuntime
    monkeypatch.delenv('BASICMODEL_MLX_LAYOUT_CAPACITY', raising=False)
    engine = NativeRuntime()
    monkeypatch.setattr(engine, '_compile', lambda body, args: body)
    for cold in (True, False):
        for n in range(32):
            assert engine._method((n, n + 512), object, ())[1] == cold


def test_native_superstep_matches_single_tick_and_catches_interior_failure(monkeypatch):
    from types import SimpleNamespace
    import NativeScan

    # Minimal mock matching the subset of mlx.core used by compile_step and NativeRuntime._execute.
    class _FakeArray:
        def __init__(self, t):
            self._t = t.clone() if torch.is_tensor(t) else torch.tensor(t)
        @property
        def dtype(self):
            return self._t.dtype
        @property
        def shape(self):
            return tuple(self._t.shape)
        def __add__(self, other):
            return _FakeArray(self._t + (other._t if isinstance(other, _FakeArray) else other))
        def __lt__(self, other):
            return _FakeArray(self._t < (other._t if isinstance(other, _FakeArray) else other))
        def __and__(self, other):
            return _FakeArray(self._t & (other._t if isinstance(other, _FakeArray) else other))
        def astype(self, dt):
            return _FakeArray(self._t.to(dt))

    def _from_dlpack(x):
        return _FakeArray(torch.from_dlpack(x) if isinstance(x, _FakeArray) else x)

    fake_mx = SimpleNamespace(
        bool_=torch.bool, float32=torch.float32, int64=torch.int64, int32=torch.int32,
        array=lambda v, dt=None: _FakeArray(torch.tensor(v, dtype=dt) if dt is not None else torch.tensor(v)),
        zeros=lambda s, dt: _FakeArray(torch.zeros(s, dtype=dt)),
        all=lambda x: _FakeArray(x._t.all()),
        compile=lambda f: f,
        async_eval=lambda *a: None,
        eval=lambda *a: None,
        from_dlpack=lambda x: _FakeArray(x),
        contiguous=lambda x: x,
        get_peak_memory=lambda: 0,
        clear_cache=lambda: None,
        set_cache_limit=lambda v: v,
        set_wired_limit=lambda v: v,
    )
    monkeypatch.setattr(torch, 'from_dlpack', lambda x: x._t if isinstance(x, _FakeArray) else x)
    # Test superstep execution + interior assertion catch with a tiny runtime call.
    def step(state, limit):
        nxt = state + 1
        torch._assert_async(nxt < limit, 'interior')
        return (nxt,)

    monkeypatch.setitem(__import__('sys').modules, 'mlx', SimpleNamespace(core=fake_mx))
    monkeypatch.setitem(__import__('sys').modules, 'mlx.core', fake_mx)
    monkeypatch.setattr(NativeScan, '_lower', lambda mx, op, args, kw, dt, sh: (
        args[0] + args[1] if op == 'add' else
        args[0] < args[1] if op == 'lt' else
        (_ for _ in ()).throw(AssertionError(op))
    ))
    monkeypatch.setenv('BASICMODEL_MLX_SUPERSTEP', '4')
    monkeypatch.setenv('BASICMODEL_MLX_EVAL_EVERY', '4')
    compiled = NativeScan.compile_step(step, (torch.tensor(0), torch.tensor(100)))
    assert compiled.superstep == 4

    from BreakPacket import BreakPacket
    rt = NativeScan.NativeRuntime(capacity=4)
    rt.methods['k'] = compiled
    # Count=7: 1 superstep of 4 + 3 single-tick tail steps, all valid.
    with BreakPacket().brick(1, torch.device('cpu')):
        out = rt._execute(fake_mx, False, 'k', None, (torch.tensor(0), torch.tensor(100)), [0], 1, 7, 0.0)
    assert int(out[0].item()) == 7

    # Fail strictly on interior tick 2 (value reaches 2 == limit 2 inside the 4-tick superstep).
    import pytest
    with pytest.raises(ValueError, match='MLX scan assertion'):
        with BreakPacket().brick(1, torch.device('cpu')):
            rt._execute(fake_mx, False, 'k', None, (torch.tensor(0), torch.tensor(2)), [0], 1, 4, 0.0)

    # The speed gate's 119 ticks still have a three-tick tail. One
    # pass-through is read by every step, the other never enters MLX.
    def mixed(value, increment, untouched):
        return value + increment, increment, untouched

    monkeypatch.setenv('BASICMODEL_MLX_EVAL_EVERY', '16')
    barriers = []
    fake_mx.async_eval = lambda *xs: barriers.append('async')
    fake_mx.eval = lambda *xs: barriers.append('final')
    inputs = (torch.tensor(0), torch.tensor(2), torch.tensor(7))
    rt.methods['mixed'] = NativeScan.compile_step(mixed, inputs, compact=True)
    with BreakPacket().brick(1, torch.device('cpu')):
        out = rt._execute(fake_mx, False, 'mixed', None, inputs, [2, 0, 1], 3, 119, 0.)
    assert out[0] is inputs[2] and out[2] is inputs[1]
    assert out[1] == 238
    assert barriers == ['async'] * 7 + ['final']
    assert rt.last_call['input_ports'] == 2 and rt.last_call['output_ports'] == 1


def test_silence_append_caches_empty_referent():
    from types import SimpleNamespace
    from Interpret import SilenceLayer
    store = SimpleNamespace(
        slots=torch.zeros(4, 2), trust=torch.zeros(4), referent=torch.full((4, 2), 9, dtype=torch.long),
        activity=torch.zeros(4), activity_config=SimpleNamespace(default=0.0),
        row_names=torch.zeros(4, dtype=torch.long), count=torch.tensor(0), capacity=4,
        episodic_capacity=0, _idea_revision=0, _observation_revision=0,
        _coordinate_counts=[torch.zeros(2)], _coordinate_joint=[torch.zeros(2, 2)],
        names_issued=torch.tensor(0), _append_cache_state=lambda: torch.tensor(True),
    )
    SilenceLayer._append(store, torch.tensor([[True, False]]), torch.zeros(1, 2, 2))
    cached = store.__dict__['_empty_referent']
    assert cached.tolist() == [0, -1]
    assert store.referent[0].tolist() == [0, -1]
    SilenceLayer._append(store, torch.tensor([[True, False]]), torch.zeros(1, 2, 2))
    assert store.__dict__['_empty_referent'] is cached


def test_cold_range_is_a_real_port_in_both_rehearsal_and_replay():
    from RoundTensors import index_range, _range
    _range.cache_clear()
    signatures = []
    for _ in range(2):
        with Page(None, resident=True) as page:
            ids = index_range(17, torch.device('cpu'), 3)
            result = ids + 1
            page.graph.output((page.node(result),))
        assert torch.equal(ids, torch.arange(3, 17))
        assert tuple(page.inputs.values()) == (ids,)
        signatures.append(page.graph.signature())
    assert signatures[0] == signatures[1]


def test_dispatch_metadata_cannot_keep_tensor_ports_alive():
    import weakref
    def capture():
        with Page(None, resident=True) as page:
            x = torch.arange(8.).reshape(2, 4)
            torch.max(x, 1)
        return weakref.ref(page)
    assert capture()() is None


def test_equal_support_consumes_first_live_occurrence_and_no_disjoint_repeat():
    from types import SimpleNamespace
    from BasicPercepts import consume
    from Spaces import ConceptualSpace
    evidence = torch.ones(1, 2, 3, 2)
    support = torch.tensor([[1., 1., 0.], [1., 1., 1.]])
    live = torch.tensor([[True, True, True], [False, True, True]])
    seats = torch.tensor([0])
    def select(x, votes):
        return ConceptualSpace.strongest_concept(x, seats, seats, live, 1, support=votes).place
    bank = SimpleNamespace(span=torch.tensor([[[0, 1], [1, 2], [2, 3]]]).expand(2, -1, -1),
                           token=torch.ones(2, 3, dtype=torch.long))
    for run in (select, torch.compile(select, backend='aot_eager', fullgraph=True)):
        choice = run(evidence, support)
        assert choice.tolist() == [0, 1]
        remaining, covered = consume(bank, torch.ones_like(support), choice, live[:, 1])
        assert remaining.tolist() == [[0, 1, 1], [1, 0, 1]]
        assert not covered.any()
        stronger = evidence.clone()
        stronger[:, :, 2] += .125
        assert run(stronger, support).tolist() == [2, 2]


def test_metal_compiler_cleanup_only_once_after_cold_brick(monkeypatch):
    import gc
    import CompilerEffects as effects
    calls = []
    monkeypatch.setattr(gc, 'collect', lambda: calls.append(True))
    monkeypatch.setattr(effects._compiled, 'metal', True, raising=False)
    effects.release_compiler_cycles()
    effects.release_compiler_cycles()
    assert calls == [True]


def test_batched_catalog_bounds_preserve_runs_missing_caps_and_repeated_rows():
    from types import SimpleNamespace
    from test_item20_round5_percepts import percepts
    basic, _, _ = percepts()
    first = basic.reserve((0,), (0,))
    second = basic.reserve((1,), (1,))
    run = basic.reserve((0, 1), (0, 1))
    basic.runs[run] = b'ab'
    cap = torch.rand(basic.property_width, device='cpu')
    basic.native.identity = SimpleNamespace(
        form=lambda raw: torch.tensor([1., 1., 0.], device='cpu'),
        words={b'ab': ('a', 'b')}, property_width=basic.property_width,
        catalog_code=lambda atom: cap, tightest=lambda parts: cap if parts[0] == 0 else None)
    rows = (run, second, first, run, second)
    for code, row in zip(basic._codes_for(rows), rows, strict=True):
        torch.testing.assert_close(code, basic.code(row), rtol=0, atol=0)


def test_native_warm_admission_rebinds_values_and_invalidates_on_operation_change(monkeypatch):
    from NativeScan import NativeRuntime
    from ResidentMLX import Directory

    class CPUScan(NativeRuntime):
        def _run(self, key, build, args, live, width, count, start):
            step, _ = self._method(key, build, args)
            return step(*args)

        def _compile(self, body, args):
            return body

    admissions = []
    prune = Directory.prune

    def counted(self, *args):
        admissions.append(1)
        return prune(self, *args)

    monkeypatch.setattr(Directory, 'prune', counted)
    monkeypatch.delenv('BASICMODEL_MLX_LAYOUTS', raising=False)
    engine = CPUScan(capacity=2)
    for op in (torch.add, torch.add, torch.sub, torch.sub):
        x, w = torch.rand(8), torch.rand(8)

        def forward(state):
            _ = w.square()  # removable work must not affect rebinding
            return (op(state[0], w),)

        value, = Page(engine).repeat(forward, (x,), 1, None, standalone=True)
        assert torch.equal(value, op(x, w))
    assert len(admissions) == 2
    assert len(engine.methods) == 2


def test_stage_sample_counts_and_cursor_include_opening_once_and_ignore_drain(monkeypatch):
    from reference_scan import staged_page
    from SigmaPiOperator import Operator

    monkeypatch.setattr('NativeScan.compile_page', staged_page)
    values = torch.rand(6, 3, 2)
    # Five Sigma and four Pi banks. Only upper orders see the opening.
    def run(captured):
        banks = [Operator(torch.eye(3), lazy=True, record=True) for _ in range(9)]
        for op in banks:
            op.bounded_samples = True
            op.sample_live = op.sample_mass = None
        cursor = torch.zeros(1, dtype=torch.long)
        steps = torch.zeros_like(values)
        def tick(state):
            t, = state
            x = values.index_select(0, t)[0]
            live = (t < 4).all()
            for op in banks:
                op.sample_live = live
                op.record_sample(x, x)
            steps.index_copy_(0, cursor, torch.where(live, x, 0.)[None])
            cursor.add_(live)
            return (t + 1,)

        def execute(page):
            for op in banks[1:]:
                op.record_sample(values[0], values[0])
            steps[0].copy_(values[0])
            cursor.add_(1)
            state = tick((cursor.clone(),))
            if page is None:
                for _ in range(4):
                    state = tick(state)
            else:
                page.repeat(tick, state, 4, None)

        if captured:
            packet = BreakPacket()
            with packet.training_brick(1, 'cpu', queued=True):
                with Page(Engine('mlx-brick')) as page:
                    packet.mlx_page = page
                    try:
                        execute(page)
                        packet.require((cursor == 4).all(), 'sample cursor')
                        packet.before_step()
                        page.flush(packet, {})
                    finally:
                        packet.mlx_page = None
        else:
            execute(None)
        return [int(op.sample_mass) for op in banks], int(cursor), steps[:int(cursor)]

    eager, replay = run(False), run(True)
    assert eager[:2] == replay[:2] == ([3] + [4] * 8, 4)
    assert eager[2].shape == replay[2].shape == (4, 3, 2)
    assert torch.equal(eager[2], replay[2])


def test_dlpack_contiguous_slice_still_has_offset(monkeypatch):
    from types import SimpleNamespace
    from NativeScan import _from_mlx, _torch_port

    real = torch.from_dlpack
    def strict(x):
        if x.storage_offset():
            raise ValueError("Expected zero byte_offset")
        return real(x)
    monkeypatch.setattr(torch, 'from_dlpack', strict)
    mx = SimpleNamespace(contiguous=lambda x: x.contiguous(), arange=torch.arange,
                         take=lambda x, ids, axis: x.index_select(axis, ids),
                         eval=lambda *args: None)
    x = torch.tensor([1., -0., 3., 4., 5.])[1:].reshape(2, 2)
    assert x.is_contiguous() and x.storage_offset() != 0
    for view in (x, x.T, x[1, 0]):
        for port in (_torch_port(view), _from_mlx(mx, view)):
            assert port.is_contiguous() and port.storage_offset() == 0
            assert torch.equal(port.view(torch.int32), view.contiguous().view(torch.int32))
    plain = x.clone()
    assert _from_mlx(mx, plain).data_ptr() == plain.data_ptr()


@pytest.mark.parametrize('samples,ticks,unroll,shared', [
    (45, 50, 4, False), (45, 74, 4, True), (65, 82, 4, True), (45, 74, 1, True)])
def test_native_clock_ports_keep_opening_counts_across_supersteps(monkeypatch, samples, ticks, unroll, shared):
    """Exercise compile_page, including its MLX lowering and unrolled scan."""
    import sys
    from types import SimpleNamespace
    from SigmaPiOperator import Operator, counted_scan

    class ArrayType(type):
        def __instancecheck__(cls, x):
            return torch.is_tensor(x)

    class Array(metaclass=ArrayType):
        def __new__(cls, value, dtype=None):
            return value.clone() if torch.is_tensor(value) else torch.tensor(value, dtype=dtype)

    mx = SimpleNamespace(
        array=Array, compile=lambda f: f, eval=lambda *args: None, async_eval=lambda *args: None,
        from_dlpack=torch.from_dlpack, contiguous=lambda t: t.contiguous(),
        get_peak_memory=lambda: 0, set_cache_limit=lambda _: 0, clear_cache=lambda: None,
        int64=torch.int64, int32=torch.int32, float32=torch.float32, bool_=torch.bool,
        zeros=lambda shape, dt: torch.zeros(shape, dtype=dt),
        full=lambda shape, x, dt: torch.full(shape, x, dtype=dt),
        take=lambda x, ids, axis: x.index_select(axis, ids), broadcast_to=torch.broadcast_to,
        reshape=torch.reshape, stack=torch.stack, add=torch.add, all=torch.all,
        less=torch.lt, where=torch.where, equal=torch.eq, bitwise_invert=torch.bitwise_not,
        bitwise_or=torch.bitwise_or, bitwise_and=torch.bitwise_and, any=torch.any,
        concatenate=torch.cat, sum=torch.sum, zeros_like=torch.zeros_like,
        left_shift=torch.bitwise_left_shift, multiply=torch.mul, not_equal=torch.ne)
    monkeypatch.setitem(sys.modules, 'mlx', SimpleNamespace(core=mx))
    monkeypatch.setitem(sys.modules, 'mlx.core', mx)
    monkeypatch.setattr(torch.Tensor, 'astype', torch.Tensor.to, raising=False)
    monkeypatch.setenv('BASICMODEL_MLX_SUPERSTEP', str(unroll))
    banks = [Operator(torch.eye(3), lazy=True, record=True) for _ in range(9)]
    for bank in banks:
        bank.bounded_samples = True
        bank.sample_live = bank.sample_mass = None
    x = torch.rand(3, 2)
    cursor = torch.zeros(1, dtype=torch.long)
    def tick(state):
        turn, = state
        live = (turn < samples).all()
        for op in banks:
            op.sample_live = live
            op.record_sample(x, x)
        cursor.copy_(torch.where(live, cursor + 1, cursor))
        return (turn + 1,)

    packet = BreakPacket()
    with packet.training_brick(1, 'cpu', queued=True):
        with Page(Engine('mlx-brick')) as page:
            packet.mlx_page = page
            try:
                for op in banks[1:]:
                    op.record_sample(x, x)
                cursor.add_(1)
                # One located observation plus first contact. Upper banks
                # also own the separate opening observation above.
                first = tick((torch.zeros_like(cursor),))
                if shared:
                    first = tick(first)
                counted_scan(page, banks, tick, first, ticks, None, standalone=False, shared_tick=shared)
                counts = torch.stack([op.sample_mass for op in banks])
                packet.require((cursor == samples + 1).all(), 'sample cursor')
                packet.before_step()
                page.flush(packet, {})
            finally:
                packet.mlx_page = None
    assert counts.tolist() == [samples] + [samples + 1] * 8
    assert cursor.item() == samples + 1


def test_order_zero_records_one_pump_mean_even_in_grad_enabled_trace():
    from types import SimpleNamespace
    from Spaces import ConceptualSpace
    from SigmaPiOperator import Operator
    op = Operator(torch.eye(4), record=True, lazy=True)
    op.bounded_samples = True
    op.sample_live = torch.tensor(True)
    op.scan_events = []
    owner = SimpleNamespace(order_zero=SimpleNamespace(_graph_matrix=SimpleNamespace(op=op)),
                            percept_delay=False, order_zero_field=lambda x, *_: op.forward(x))
    x = torch.rand(4, 2, 1, 2)
    with torch.enable_grad():
        ConceptualSpace._read_percept_lanes(owner, x, range(4), torch.arange(4),
                                            publish=False, keep=False)
    assert len(op.scan_events) == op.sample_count == 1
    assert op.scan_events[0] is op.sample_live
    torch.testing.assert_close(op.samples[0][0], x.mean((1, 2)), atol=0, rtol=0)


def test_place_rows_follow_packed_brackets_without_renumbering():
    from types import SimpleNamespace
    from Places import sentence_rows
    rows = list(range(544))
    index = {i: {(i, i + 1)} for i in range(541)}
    index[540].add((0, 3))
    basic = SimpleNamespace(place_rows=SimpleNamespace(brackets=index))
    delivery = SimpleNamespace(_sentence_slots=(('abc', 'x'), ('y', 'ab')),
                               _unit_span_fn=lambda raw: [(0, len(raw))])
    # Pitch four. The three unindexed rows are always retained.
    assert sentence_rows(basic, rows, delivery) == [0, 4, 540, 541, 542, 543]
    assert sentence_rows(basic, rows, None) == rows
    assert len(index) == 541


def test_empty_tail_cannot_add_a_ninth_bank_clock_tick():
    from types import SimpleNamespace
    from SigmaPiOperator import Operator, counted_scan
    banks = [Operator(torch.eye(2), lazy=True, record=True) for _ in range(9)]
    value = torch.ones(2, 1)
    for i, bank in enumerate(banks):
        bank.bounded_samples = True
        bank.sample_live = bank.sample_mass = None
        if i:
            bank.record_sample(value, value)

    def advance(state):
        turn, = state
        live = turn < 45
        for bank in banks:
            bank.sample_live = live
            bank.record_sample(value, value)
        return (turn + live.long(),)

    def repeat(step, state, count, session, *, standalone):
        for _ in range(count):
            state = step(state)
        return state

    first = advance((torch.zeros((), dtype=torch.long),))
    counted_scan(SimpleNamespace(repeat=repeat), banks, advance, first, 74, None,
                 standalone=False, shared_tick=True)
    for i, bank in enumerate(banks):
        expected = 45 + int(i > 0)
        assert bank.sample_mass.item() == expected
        assert torch.equal(bank.samples[0][0], value * expected)


def test_pump_clock_stops_even_if_only_one_terminal_mask_arrives():
    from SentenceAttends import pump_lanes
    present = torch.tensor([True, True, True, False])
    closed = torch.tensor([True, False, False, False])
    stopped = torch.tensor([False, True, False, False])
    assert pump_lanes(present, closed, (None, None, stopped)).tolist() == [False, False, True, False]
    assert not pump_lanes(present, closed, (None, None, stopped | ~closed)).any()


def test_ring_reuses_bank_without_learning_an_extra_read():
    from types import SimpleNamespace as NS
    from SparseGraph import opening_samples
    from SigmaPiOperator import Operator
    banks = [Operator(torch.eye(2), lazy=True, record=True) for _ in range(9)]
    for op in banks:
        op.bounded_samples = op.pump_only = True
        op.sample_mass = op.sample_live = None
    layers = [NS(_graph_matrix=NS(op=op)) for op in banks]
    store = NS(orders=layers[1:5], field_pi=layers[5:])
    owner = NS(order_zero=layers[0], _concept_allocator=NS(layer=lambda _: store))
    x = torch.ones(2, 2, 2)
    with opening_samples(owner):
        for op in banks:
            op.forward(x)
        for op in banks[1:]:
            op.forward(x)
    for i, op in enumerate(banks):
        op.forward(8 * x)  # auxiliary read between opening and first contact
        op.sample_live = torch.tensor(True)
        op.forward(x)
        op.sample_live = None
        op.forward(4 * x)  # replay materialization before publication
        count = 2 + int(i != 0)
        assert op.sample_mass == count
        assert torch.equal(op.samples[0][0], torch.full((2, 2), float(count)))


def test_recording_collects_only_what_it_made():
    """While a brick is recorded the collector leaves alone what lived
    before it, still frees a cycle the recording made, and is as it was
    afterwards (``MLXTraining.recording_only``)."""
    import gc
    import weakref
    from MLXTraining import recording_only

    class Cell:
        pass

    def cycle():
        a, b = Cell(), Cell()
        a.other, b.other = b, a
        return weakref.ref(a)

    was = gc.isenabled()
    gc.enable()
    try:
        old = cycle()
        with recording_only():
            assert not gc.isenabled() and gc.get_freeze_count() > 0
            new = cycle()
            gc.collect()
            assert new() is None and old() is not None
        assert gc.isenabled() and gc.get_freeze_count() == 0
        gc.collect()
        assert old() is None
        gc.disable()
        with recording_only():
            pass
        assert not gc.isenabled()
    finally:
        gc.enable() if was else gc.disable()


def test_native_identity_ports_are_read_only_or_bypass_dispatch():
    from reference_scan import CPUScan
    from MLXTraining import Page
    engine = CPUScan()
    for ticks in (3, 7):
        left, bias, unused, right = torch.rand(4, 8)
        def step(state):
            a, b, c, d = state
            return a + b, b, c, d - b

        carry = (left, bias, unused, right)
        expected = carry
        for _ in range(ticks):
            expected = step(expected)
        got = Page(engine).repeat(step, carry, ticks, None, standalone=True)
        assert all(torch.equal(x, y) for x, y in zip(got, expected, strict=True))
        assert engine.last_call['carry_ports'] == 2
        assert engine.last_call['input_ports'] == 3
        assert engine.last_call['bypassed_outputs'] == 2
    assert len(engine.methods) == 1


def test_native_shared_index_work_is_exact():
    from torch.fx.experimental.proxy_tensor import make_fx
    from NativeScan import ScanPorts

    def step(total, ids):
        a = ids.clamp_min(0)
        b = ids.clamp_min(0)
        return total + a + b, ids

    args = torch.arange(8), torch.arange(-4, 4)
    graph = make_fx(step)(*args)
    plan = ScanPorts(graph)
    assert plan.shared == 1
    assert torch.equal(graph(*plan.select(args))[0], step(*args)[0])


def test_native_recording_restores_gc_and_drops_directory_on_error():
    import gc
    from types import SimpleNamespace
    from MLXTraining import _record_native
    prior = gc.isenabled()
    try:
        for enabled in (True, False):
            (gc.enable if enabled else gc.disable)()
            page = SimpleNamespace(graph=object())
            with pytest.raises(RuntimeError, match="launch"):
                with _record_native(page):
                    assert not gc.isenabled()
                    raise RuntimeError("launch")
            assert gc.isenabled() == enabled and page.graph is None
    finally:
        (gc.enable if prior else gc.disable)()
