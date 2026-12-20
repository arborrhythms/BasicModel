"""Directory reuse and publication can be tested on CPU without an MLX runtime."""
import torch
from BreakPacket import BreakPacket
from CompiledBrick import Engine
from MLXTraining import Page


def test_directory_reuses_program_with_new_values_weights_and_tick_counts(monkeypatch):
    builds = []
    def compile_page(graph, inputs):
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
    assert scaled.divisor.shape == (1, 2, 2, 1)
    assert torch.equal(page.values, raw)
    assert torch.equal(scaled.clone().divisor, scaled.divisor)


def test_equal_concept_distributions_recover_different_strengths():
    from SigmaPiOperator import concept_softmax, restore_concepts
    raw = torch.tensor([[[[.25, .25], [.75, .75], [0., 0.]]],
                        [[[.25, 0.], [.75, 0.], [0., 0.]]]])
    offsets = []
    encoded = concept_softmax(raw, scales=offsets)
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
    scaled, total, divisor = result[3:]
    torch.testing.assert_close(scaled * divisor[:, :, -1:], page[:, :, -1:])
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
