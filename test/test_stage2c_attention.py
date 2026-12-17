"""Stage 2C tests: flat-STM + codebook-geometry LookNetwork and retired answer_attention.scorer."""
from types import SimpleNamespace
import pytest
import torch


def test_look_network_flat_stm_and_geometry():
    from Memory import STMChunks, ShortTermMemory
    from LookNetwork import LookNetwork

    B, V, D, H, C = 2, 10000, 32, 64, 4

    class DummyCodebook:
        def __init__(self, w):
            self.W = w

    codebook = DummyCodebook(torch.randn(V, D, requires_grad=True))
    stm = ShortTermMemory(batch=B, capacity=C, concept_dim=D)
    s = stm.state
    gate = torch.ones(B, dtype=torch.bool)
    s, _ = STMChunks.deposit(s, torch.randn(B, D), gate, order=torch.zeros(B, dtype=torch.long))
    s, _ = STMChunks.deposit(s, torch.randn(B, D), gate, order=torch.full((B,), 2, dtype=torch.long))
    choice = SimpleNamespace(
        applied=gate, kind=torch.ones(B, dtype=torch.long),
        stack_arity=torch.full((B,), 2, dtype=torch.long), position=torch.zeros(B, dtype=torch.long),
        head_role=torch.ones(B, dtype=torch.long), candidate=torch.randn(B, D),
        order=torch.ones(B, dtype=torch.long), operator=torch.full((B,), 7, dtype=torch.long),
        identity=None, chunk=None,
    )
    s = STMChunks.apply_choice(s, choice)

    reader = LookNetwork(V, H, stack=(C, D), concept_dim=D, codebook=codebook, sigma_pi=False)
    assert not tuple(reader.encoding.parameters()) and reader.stm_proj is not None

    opened = torch.rand(B, V, 2)
    memory = torch.rand(B, V, 2)
    tail = torch.randn(B, reader.tail_proj.in_features)

    # First exercise compiled fullgraph parity before mutating parameters/grad.
    if hasattr(torch, 'compile'):
        def fn(o, m, tl, *stm_t):
            u = reader.units(reader.encoding.of(reader.given(o, m), stm_t, tail=tl))
            return reader(u)

        compiled = torch.compile(fn, fullgraph=True, backend='eager')
        eager_out = fn(opened, memory, tail, *s)
        comp_out = compiled(opened, memory, tail, *s)
        torch.testing.assert_close(comp_out, eager_out, atol=0, rtol=0)

    # Make stm_proj non-zero to exercise the tree input.
    with torch.no_grad():
        reader.stm_proj.weight.fill_(0.05)
        reader.ask.weight.normal_(std=0.05)

    x = reader.given(opened, memory)
    from Proprioception import SEATS
    with torch.no_grad():
        reader.proprio_proj.weight.fill_(0.05)
        reader.percept_proj.weight.fill_(0.05)
    u = reader.units(reader.encoding.of(x, s, tail=tail, proprio=torch.rand(B, SEATS),
                                        percepts=torch.rand(B, reader.encoding.percept_width)))
    out = reader(u)
    # A request is over the concepts alone: place and time are asked through
    # their codes, with no rows of their own (7a23c593db).
    assert out.shape == (V, B, 2)
    assert torch.isfinite(out).all()

    loss = out.sum()
    loss.backward()
    assert codebook.W.grad is None
    for pname, param in (*reader.named_parameters(), *reader.encoding.named_parameters()):
        assert param.grad is not None and param.grad.abs().sum() > 0, f'missing grad on {pname}'

    # Cache invalidates when codebook.W changes in place.
    with torch.no_grad():
        out_before = reader.request(reader.units(reader.encoding.of(reader.given(opened, memory), s))).clone()
        codebook.W.mul_(2.0)
        codebook.W[:16].add_(5.0)
        out_after = reader.request(reader.units(reader.encoding.of(reader.given(opened, memory), s)))
        assert not torch.allclose(out_before, out_after)
