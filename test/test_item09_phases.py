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
