"""On Metal the ordered member recurrence runs on the host and returns to the device."""
import torch

import MemberCut


def tile(units=40, members=12, rows=3, width=4):
    counts = (torch.rand(units, members) > .6).float() * torch.randint(1, 3, (units, members))
    counts[:, 0] = 1.
    held = torch.rand(units, rows) > .4
    return [torch.randn(members, width) * .1, torch.randn(rows, width) * .1, torch.randn(rows, width) * .1,
            torch.rand(rows) * 5, torch.randint(0, 9, (rows,)), counts, counts.sum(-1, keepdim=True),
            counts > 0, held, torch.randint(0, members, (units, members))]


def test_the_cpu_recurrence_is_the_one_function():
    tensors = [x.cpu() for x in tile()]
    for ours, theirs in zip(MemberCut.observe_ordered(tensors, .05, .99), MemberCut._observe_ordered(tensors, .05, .99)):
        assert torch.equal(ours, theirs)


def test_host_result_returns_on_the_training_device():
    from util import TheDevice
    device = torch.device(TheDevice.get())
    tensors = tile()
    expected = MemberCut._observe_ordered([x.cpu() for x in tensors], .05, .99)
    got = MemberCut.observe_ordered([x.to(device) for x in tensors], .05, .99)
    for ours, theirs in zip(got, expected):
        assert ours.device.type == device.type and ours.dtype == theirs.dtype
        assert torch.equal(ours.cpu(), theirs)


def test_ping_pong_host_buffers_alternate_reuse_and_resize():
    bufs = MemberCut._PingPongHostBuffers()
    cpu = torch.device('cpu')
    t0 = tile(units=10, members=8, rows=3, width=4)
    t1 = tile(units=10, members=8, rows=3, width=4)
    t2 = tile(units=10, members=8, rows=3, width=4)
    t3 = tile(units=14, members=8, rows=3, width=4)

    out0 = bufs.run(t0, .05, .99, cpu)
    in0_ptrs = [x.data_ptr() for x in bufs._host_in[0]]
    out0_ptrs = [x.data_ptr() for x in out0]

    out1 = bufs.run(t1, .05, .99, cpu)
    out1_ptrs = [x.data_ptr() for x in out1]
    assert all(a != b for a, b in zip(out0_ptrs, out1_ptrs))

    out2 = bufs.run(t2, .05, .99, cpu)
    assert [x.data_ptr() for x in bufs._host_in[0]] == in0_ptrs
    assert [x.data_ptr() for x in out2] == out0_ptrs
    for ours, theirs in zip(out2, MemberCut._observe_ordered(t2, .05, .99)):
        assert torch.equal(ours, theirs)

    # Shape change resizes cleanly on slot 1 without disturbing exact results.
    out3 = bufs.run(t3, .05, .99, cpu)
    for ours, theirs in zip(out3, MemberCut._observe_ordered(t3, .05, .99)):
        assert ours.shape == theirs.shape
        assert torch.equal(ours, theirs)


def test_prefetched_tiles_keep_private_inputs_and_publish_in_order():
    from concurrent.futures import ThreadPoolExecutor
    buffers = MemberCut._PingPongHostBuffers()
    from util import TheDevice
    device = torch.device(TheDevice.get())
    items = [[x.cpu() for x in tile(units=n)] for n in (9, 12)]
    refs = [MemberCut._observe_ordered(item, .05, .99) for item in items]
    items = [[x.to(device) for x in item] for item in items]
    with ThreadPoolExecutor(max_workers=1) as worker:
        pending = [buffers.submit(item, .05, .99, device, worker) for item in items]
        for item in items:
            item[0].zero_()
        for finish, expected in zip(pending, refs, strict=True):
            actual = finish()
            assert all(a.device.type == device.type and torch.equal(a.cpu(), b) for a, b in zip(actual, expected, strict=True))
