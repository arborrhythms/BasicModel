from threading import Barrier, get_ident

import torch
from ContinuousBrick import (State, Proposal, open_ring, offer, receive,
                             replay, step, stop, checkpoint, restart, acknowledge)
from InputWorkers import InputWorkers
from HostReads import HostReads


def initial(q=2):
    state = State((torch.zeros(2),), (torch.zeros(2, dtype=torch.long),), (torch.ones(()),))
    return open_ring(state, torch.zeros(2, 5, dtype=torch.uint8), torch.zeros(2, q))


def transition(w, state):
    active = w.valid.any(1)
    previous = torch.where(w.reset, 0., state.memory[0])
    y = w.data.sum(1).float() + previous * state.weights[0]
    next_state = State((y,), (state.addresses[0] + active.long(),),
                       (state.weights[0] + y.masked_fill(~active, 0).sum(),))
    return Proposal(next_state, y, active, torch.zeros_like(y, dtype=torch.long))


def preload(q=2):
    r = initial(q)
    return offer(r, torch.tensor([[1,2,3,4],[5,6,7,8]]),
                 torch.tensor([[0,1,0,2],[2,0,1,0]]), torch.tensor([4,4]), r.written)[0]


def test_two_bricks_exact_one_graph():
    r = preload()
    eager = step(step(r, transition), transition)
    captures = []
    def backend(g, args):
        captures.append(g)
        return g.forward
    compiled = torch.compile(lambda x: replay(x, transition, 2), backend=backend, fullgraph=True)
    with HostReads() as reads:
        compiled(r)
        out = compiled(r)
    assert len(captures) == 1 and reads.count() == 0
    torch.testing.assert_close(out, eager, rtol=0, atol=0)
    assert out.read.tolist() == [4, 3]
    assert out.output.tolist() == [[3.,34.],[5.,13.]]
    assert out.state.weights[0] == 56


def test_rejected_shared_version_blocks_next_until_acknowledged():
    r = preload()
    def bad(w, s):
        return transition(w, s)._replace(errors=torch.tensor([0, 7]))
    failed = step(r, bad)
    blocked = replay(failed, transition, 2)
    torch.testing.assert_close(blocked, r._replace(fault=torch.tensor([0,7])), rtol=0, atol=0)
    assert acknowledge(blocked, torch.zeros(2)).fault[1] == 7
    assert step(acknowledge(blocked, blocked.fault), transition).commits == 1


def test_backpressure_wrap_partial_and_restart():
    r = preload(1)
    page = torch.tensor([[9,10],[11,12]])
    ends = torch.tensor([[0,1],[1,0]])
    n = torch.tensor([2,2])
    r, ok = offer(r, page, ends, n, r.written)
    assert not ok.any()
    r = replay(r, transition, 3)
    assert r.commits == 1
    r, ok = offer(r, page, ends, n, r.written)
    assert ok.all()
    r, ok = offer(r, page, ends, n, torch.tensor([4,4]))
    assert not ok.any()
    saved = checkpoint(stop(r))
    r = restart(saved)
    r, first, took = receive(r, torch.tensor([True,False]))
    assert took.tolist() == [True,False] and first.tolist() == [3.,0.]
    r = step(r, transition)
    assert r.read.tolist() == [4,1]
    for _ in range(2):
        r, _, _ = receive(r, torch.tensor([True,True]))
        r = step(r, transition)
    assert r.read.tolist() == [6,5]
    assert r.output.tolist() == [[19.],[19. + 13.*(43+19+13)]]
    r, _, _ = receive(r, torch.tensor([True,True]))
    torch.testing.assert_close(step(r, transition), r, rtol=0, atol=0)


def test_two_cpu_workers_keep_lane_order():
    seen = set()
    wait = Barrier(2, timeout=10)
    def encode(row):
        seen.add(get_ident())
        wait.wait()
        return torch.tensor(list(row.encode()))
    workers = InputWorkers(encode, 2)
    try:
        rows = workers.submit(['a','b','c','d'])
        assert rows.receive()[0].flatten().tolist() == [97,98,99,100]
        assert len(seen) == 2
    finally:
        workers.close()


def test_frame_updates_and_strokes_match_two_unpadded_calls():
    from SigmaPiOperator import advance_frame, materialize
    frame = torch.eye(2), torch.ones(2), torch.eye(2)
    r = preload()
    r = r._replace(state=State((torch.zeros(2, 2),), r.state.addresses, frame))

    def learn(x, weights):
        with torch.autocast(x.device.type, enabled=False):
            y = x @ materialize(weights).T
            return y, advance_frame(weights, .01 * (y.T @ x))

    def train(w, state):
        x = torch.stack((w.data.sum(1), w.valid.sum(1)), -1).float()
        y, weights = learn(x, state.weights)
        return Proposal(State((y,), (state.addresses[0] + w.valid.sum(1),), weights),
                        y[:, 0], w.valid.any(1), torch.zeros_like(state.addresses[0]))

    a, updated = learn(torch.tensor([[3.,2.],[5.,1.]]), frame)
    b, expected = learn(torch.tensor([[7.,2.],[13.,2.]]), updated)
    out = torch.compile(lambda ring: replay(ring, train, 2), backend='eager', fullgraph=True)(r)
    torch.testing.assert_close(out.state.weights, expected, rtol=0, atol=0)
    torch.testing.assert_close(out.state.memory[0], b, rtol=0, atol=0)
    torch.testing.assert_close(out.output, torch.stack((a[:, 0], b[:, 0]), 1), rtol=0, atol=0)
    assert out.state.addresses[0].tolist() == out.read.tolist() == [4,3]


def test_fifo_host_pages_survive_refill_and_shutdown():
    workers = InputWorkers(lambda text: torch.tensor(list(text.encode())), 2)
    try:
        pages = [workers.submit([a, b]) for a, b in [('a','b'), ('c','d'), ('e','f')]]
    finally:
        workers.close()
    for page, expected in zip(pages, [[97,98],[99,100],[101,102]], strict=True):
        host, device = page.receive()
        assert host.flatten().tolist() == expected
        assert torch.equal(host, device)


def test_partial_lane_and_nonfinite_update():
    r = initial()
    r, accepted = offer(r, torch.ones(2, 2), torch.tensor([[0,1],[0,0]]),
                        torch.tensor([2,2]), r.written)
    assert accepted.all()
    out = step(r, transition)
    assert out.sent.tolist() == [1,0]
    assert out.read.tolist() == [2,0]
    assert out.state.addresses[0].tolist() == [1,0]

    def invalid(w, s):
        p = transition(w, s)
        return p._replace(state=p.state._replace(weights=(torch.tensor(float('inf')),)))
    rejected = step(r, invalid)
    assert rejected.fault.tolist() == [1 << 61, 0]
    assert rejected.commits == 0
    assert rejected.state.weights[0] == 1


def test_duplex_reuses_both_slots_and_silent_tick_needs_no_output():
    from ContinuousBrick import exchange
    r = step(preload(1), transition)
    page = torch.tensor([[8,9,10,11],[11,12,13,14]])
    ends = torch.tensor([[0,0,0,1],[0,0,0,1]])
    # Lane zero drains and can reuse space released by this commit.
    # Lane one cannot drain and its four-byte refill does not fit.
    r, old, delivered, accepted = exchange(r, transition, page, ends, torch.tensor([4,4]),
                                            r.written, torch.tensor([True,False]))
    assert old.tolist() == [3.,0.]
    assert accepted.tolist() == delivered.tolist() == [True,False]
    assert r.written.tolist() == [8,4]
    assert r.read.tolist() == [4,1]
    assert r.output.tolist() == [[34.],[5.]]
    r, _, _ = receive(r, torch.tensor([True,True]))
    def silent(window, state):
        return transition(window, state)._replace(emit=torch.zeros_like(window.reset))
    out = step(r, silent)
    assert out.read.tolist() == [8,3]
    assert torch.equal(out.sent, r.sent)
