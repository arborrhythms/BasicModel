"""One training call must include ingress, recurrent state and checked credit."""
import torch
import pytest

from BreakPacket import BreakPacket
from CompiledBrick import Engine
from MLXTraining import Page


def exercise(backend, device):
    engine = Engine(backend)
    packet = BreakPacket()
    weights = torch.rand(4, device=device)
    for reject in (False, True):
        x = torch.rand_like(weights)
        initial = weights.clone()
        total = torch.zeros_like(weights)
        limit = x.new_tensor(0 if reject else 8)
        expected = x + initial
        credit = total.clone()
        for _ in range(5):
            credit += expected
            expected = expected + x
        def step(args):
            total.add_(args[0])
            return (args[0] + x,)
        def run():
            with packet.training_brick(1, device, queued=True):
                with Page(engine) as page:
                    packet.mlx_page = page
                    try:
                        final, = page.repeat(step, (x + weights,), 5, None)
                        update = weights + total * .25
                        packet.require(final.isfinite().all() & (x.sum() < limit),
                                       'rejected brick')
                        packet.before_step()
                        page.flush(packet, {weights: update})
                        packet.after_checks(lambda: weights.copy_(update))
                    finally:
                        packet.mlx_page = None
            return final
        if reject:
            with pytest.raises(ValueError, match='rejected brick'):
                run()
            assert torch.equal(initial, weights)
            assert not total.any()
        else:
            torch.testing.assert_close(run(), expected)
            torch.testing.assert_close(weights, initial + credit * .25)
            torch.testing.assert_close(total, credit)
        assert engine.last_call['unit'] == backend
        assert engine.last_call['ticks'] == 5
        assert engine.last_call['rebuilt'] is (not reject)


def test_inductor_training_transaction():
    exercise('inductor-brick', 'cpu')


def test_inductor_round_reuses_one_graph_across_different_trip_counts():
    engine = Engine('inductor-round')
    for i, count in enumerate((5, 3)):
        page = Page(engine)
        x = torch.rand(3)
        add = torch.rand_like(x)
        total = torch.zeros_like(x)

        def advance(args):
            total.add_(args[0])
            return (args[0] + add,)

        expected, credit = x, total.clone()
        for _ in range(count):
            credit += expected
            expected = expected + add
        result, = page.repeat(advance, (x,), count, None, standalone=True)
        assert engine.last_call['rebuilt'] is (i == 0)
        assert engine.last_call['ticks'] == count
        torch.testing.assert_close(result, expected)
        torch.testing.assert_close(total, credit)


def check_native_wide_payload():
    from NativeScan import compile_step
    import mlx.core as mx

    def replace(x, new):
        return (torch.select_scatter(x, new, 1, -1),)

    full = torch.iinfo(torch.int64)
    inputs = torch.tensor([[full.min, 0], [full.max, 0]]), torch.tensor([full.max, full.min])
    fn = compile_step(replace, inputs)
    result, valid = fn(*(mx.from_dlpack(x) for x in inputs))
    mx.eval(result, valid)
    assert valid.item()
    assert torch.equal(torch.from_dlpack(result).cpu(), replace(*inputs)[0])


if __name__ == '__main__':
    exercise('mlx-brick', 'mps')
    check_native_wide_payload()
