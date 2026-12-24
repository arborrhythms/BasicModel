"""Check order boundaries, the final attention read and its local writes."""
from types import SimpleNamespace as NS
import torch
from AttentionRF import Cortex


def test_order_patches_match_whole_field_and_credit():
    for caps in ((3, 6, 11, 15), (1, 1, 4), (17, 2, 46)):
        rows = sum(caps)
        cortex = Cortex(NS(rows=rows, order_caps=caps))
        current = torch.rand(4, rows, 2)
        prior = torch.rand_like(current)
        current[0].zero_()
        prior[0].zero_()
        # Equal cross-order winners with different poles.
        current[1].zero_()
        prior[1].zero_()
        current[1, caps[0]-1, 0] = current[1, caps[0], 1] = 1.
        current[2, -1] = 1.
        encoded = NS(stm=torch.rand(4, 19), tail=torch.rand(4, 8))
        live = torch.tensor([True, True, False, True])
        a, b = [], []
        reference = cortex(current, prior, encoded, lambda p,x: a.append((p,x)), live)
        pieces = cortex.ascend(current, prior)
        got = cortex.finish(pieces, encoded, lambda p,x: b.append((p,x)), live)
        assert torch.equal(got, reference)
        assert len(a) == len(b) > 0
        for (p,x), (q,y) in zip(a,b):
            assert p is q and torch.equal(x,y)
        assert not got[0,:128].any()
        for old,new in zip(pieces, torch.compile(cortex.ascend, backend='eager', fullgraph=True)(current,prior)):
            assert torch.equal(old,new)


def test_fine_phase_table_preserves_every_integer_and_fractional_times():
    from RowTime import HORIZON
    from Spaces import WhenEncoding
    from util import TheDevice
    device = TheDevice.get()
    clock = WhenEncoding(n_when=4).set_capacity(HORIZON)
    ticks = torch.arange(round(clock.period_hf), device=device)
    times = torch.stack((ticks, -ticks, HORIZON-ticks))
    half = ticks.float() + .5
    expected, fractional = clock.encode(times), clock.encode(half)
    clock.prepare_fine_phases(times.device)
    assert torch.equal(expected, clock.encode(times))
    assert torch.equal(fractional, clock.encode(half))
    assert torch.equal(expected[0, 0], clock.encode(ticks[0]))
    clock.set_capacity(1000)
    assert clock._fine_phases is None


def test_named_chain_and_contents_survive_expiration_and_reload(tmp_path):
    import weakref
    from Memory import LTM0, OCCURRENCE
    from ReadingMemory import commit
    from SentenceStrata import IdeaStack
    from test_cs_sparse_weights import _D
    from util import TheDevice
    device = TheDevice.get()
    def fresh():
        return LTM0(_D, capacity=8, relation_capacity=16).to(device)
    memory = fresh()
    words = torch.rand(2, _D, device=device)
    first = memory.append_idea(words[0], referent=('sym', 12))
    ref = ('ltm', memory.address_domain, memory.row_name(first))
    source = IdeaStack(_D, capacity=8, relation_capacity=16).to(device)
    source.address_domain = memory.address_domain
    source._external_memory = weakref.ref(memory)
    second = source.append_idea(words[1], referent=ref)
    root, = commit([source], [(OCCURRENCE, source.row_name(second))], memory)
    source.expire()
    path = tmp_path/'retained.pt'
    torch.save(memory.state_dict(), path)
    restored = fresh()
    restored.load_state_dict(torch.load(path, map_location='cpu', weights_only=True), strict=True)
    row = restored.index_of_row(root[1])
    assert restored.slots.device.type == torch.device(device).type
    assert torch.equal(restored.slots[row], words[1])
    assert restored.referent_of(row) == ref
    assert torch.equal(restored.slots[restored.index_of_row(ref[2])], words[0])


def test_member_norm_preserves_small_mps_reduction_order():
    from NativeScan import _lower
    from util import TheDevice
    x = torch.randn(256, 8, device=TheDevice.get())
    a, b, c, d, e, f, g, h = x.square().unbind(-1)
    reference = (((a+b)+(c+d))+((e+f)+(g+h))).sqrt()
    if x.device.type == 'mps':
        import mlx.core as mx
        import numpy as np
        assert torch.equal(torch.linalg.vector_norm(x, dim=-1), reference)
        values = mx.array(x.cpu().numpy())
    else:
        mx, values = torch, x
    for keep in (True, False):
        def norm(v):
            return _lower(mx, 'linalg_vector_norm', (v, 2, [-1], keep), {}, mx.float32, None)
        expected = reference[:, None] if keep else reference
        actual = norm(values)
        if x.device.type == 'mps':
            actual = torch.from_numpy(np.array(actual))
            compiled = torch.from_numpy(np.array(mx.compile(norm)(values)))
            assert torch.equal(compiled, expected.cpu())
        assert torch.equal(actual, expected.cpu())


def test_critic_audit_counts_deltas_and_preserves_durable_names():
    from bench_tree_pump import audit_critic

    class Store:
        row_names = torch.tensor([5, 8])

        def __len__(self):
            return len(self.row_names)

    critic = NS(names=('look', 'bind', 'act'), coverage=torch.tensor([3, 1, 0]))
    model = NS(ltm=Store(), attention=NS(network=NS(critic=critic)))
    previous, _ = audit_critic(model, (0, frozenset()))
    critic.coverage.add_(torch.tensor([2, 0, 0]))
    model.ltm.row_names = torch.tensor([8, 11])
    _, report = audit_critic(model, previous)
    assert report['coverage'] == {'look': 2}
    assert report['unobserved'] == ['act']
    assert (report['retained'], report['admitted'], report['departed']) == (1, 1, 1)


def test_ascend_preserves_learned_slot_order_with_moved_and_vacant_ports(monkeypatch):
    cortex = Cortex(NS(rows=69, order_caps=(17, 0, 5, 47)))
    read = cortex.read
    # Alternating extremes, duplicate locations, and vacant slots.
    read.rf_indices[0].copy_(torch.tensor([137, 0, -1, 33, 34, 137, 44, 43]))
    x = torch.rand(3, 69, 2)
    prior = torch.rand_like(x)
    encoded = NS(stm=None, tail=torch.rand(3, 8))
    live = torch.tensor([True, False, True])
    a, b = [], []
    original = cortex(x, prior, encoded, lambda p, v: a.append(v), live)
    def unexpected(*args):
        raise AssertionError("incremental reader gathered the whole field again")
    monkeypatch.setattr(read, 'gather', unexpected)
    prepared = cortex.ascend(x, prior)
    monkeypatch.setattr(read, 'project', unexpected)
    result = cortex.finish(prepared, encoded, lambda p, v: b.append(v), live)
    assert torch.equal(original, result)
    assert len(a) == len(b) == 2
    assert all(torch.equal(u, v) for u, v in zip(a, b))


@torch.no_grad()
def test_every_summit_bid_can_receive_terminal_credit_once(tmp_path, monkeypatch):
    """Exercise the full named menu, independently of curriculum frequency."""
    from LocalLearning import LocalTrainingStep
    from ViterbiCredit import OnlineCredit
    from test_item18_expect import lesson
    from util import TheDevice
    model = lesson(tmp_path, monkeypatch, 'look enqueue act done',
                   architecture_overrides={'fourCortices': 'true'})
    try:
        critic = model.attention.network.critic
        assert critic.coverage.device.type == torch.device(TheDevice.get()).type
        network = NS(critic=critic, field_width=0, downward=None)
        n = len(critic.names)
        assert {'bind', 'enqueue', 'idle', 'act'} <= set(critic.names)
        before = critic.coverage.clone()
        x = torch.rand(n, critic.inputs, device=before.device)
        actions = torch.arange(n, device=x.device)
        zero = torch.zeros_like(actions)
        step = LocalTrainingStep(.01)
        step.begin_online(network)
        book = OnlineCredit.empty(x, n, critic.inputs, 0)
        book = book.record(zero, x, actions, x[:, 0], zero, zero == 0, zero - 1)
        book.close(step, network, torch.ones_like(before), 0.)
        assert torch.equal(critic.coverage, before)
        step.publish_offline()
        assert torch.equal(critic.coverage, before + 1)
        assert all(torch.isfinite(p).all() for p in critic.parameters())
    finally:
        model.End()


def test_ascend_canopy_slice_matches_forward_when_top_order_differs_from_canopy():
    cortex = Cortex(NS(rows=69, order_caps=(17, 0, 5, 47)))
    cortex.canopy = 12
    x = torch.rand(3, 69, 2)
    prior = torch.rand_like(x)
    encoded = NS(stm=None, tail=torch.rand(3, 8))
    expected = cortex(x, prior, encoded)
    got = cortex.finish(cortex.ascend(x, prior), encoded)
    assert torch.equal(expected, got)


def test_discrepancies_handles_empty_non_leading_order(monkeypatch):
    import GraphPump
    import SensoryField
    observed = [torch.rand(2, 3, 4), torch.empty(0, 3, 4), torch.rand(1, 3, 4)]
    expected = [torch.rand(2, 3, 4), torch.empty(0, 3, 4), torch.rand(1, 3, 4)]
    monkeypatch.setattr(
        SensoryField, 'top_down_errors',
        lambda obs, exp, b: [o - e for o, e in zip(obs, exp)],
    )
    live = torch.tensor([True, False, True])
    values = GraphPump.discrepancies(observed, expected, beta=0.1, live=live)
    assert values.shape == (3, 3)
    assert torch.equal(values[:, 1], torch.zeros(3))
    assert torch.equal(values[1], torch.zeros(3))
    assert (values[[0, 2], 0] > 0).all()
    assert (values[[0, 2], 2] > 0).all()


def test_frozen_ac_routes_reuse_addresses_only():
    cortex = Cortex(NS(rows=19, order_caps=(5, 0, 14)))
    routes = cortex.prepare_routes()
    for _ in range(2):
        current = torch.rand(3, 19, 2)
        prior = torch.rand_like(current)
        expected = cortex.ascend(current, prior)
        actual = cortex.ascend(current, prior, routes=routes)
        for a, b in zip(actual, expected, strict=True):
            assert torch.equal(a, b)


def test_reverse_what_prefix_omits_temporal_and_spatial_entries(monkeypatch):
    from test_item20_round5_percepts import percepts
    basic, native, whole = percepts()
    basic.reserve((0,), (0,))
    basic.reserve((0, 1), (1,))
    expected = basic.kept_percept(range(len(basic.index)))[0]
    def unexpected(*args):
        raise AssertionError('unused where and when gather')
    monkeypatch.setattr(basic, '_entries', unexpected)
    actual = basic.kept_whats()
    assert torch.equal(actual, expected)
    if expected.requires_grad:
        a, = torch.autograd.grad(actual.sum(), native.W, allow_unused=True)
        b, = torch.autograd.grad(expected.sum(), native.W, allow_unused=True)
        assert (a is b is None) or torch.equal(a, b)
