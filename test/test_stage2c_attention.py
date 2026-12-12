"""Stage 2C tests: flat-STM + codebook-geometry RequestRead and retired answer_attention.scorer."""
from types import SimpleNamespace
import pytest
import torch


def test_request_read_flat_stm_and_geometry_param_budget():
    from Memory import STMChunks, ShortTermMemory
    from RequestRead import RequestRead
    from BasicPercepts import WHERE_WIRES, WHEN_WIRES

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

    reader = RequestRead(V, H, stack=(C, D), concept_dim=D, codebook=codebook)
    total_params = sum(p.numel() for p in reader.parameters())
    assert total_params < 100_000, f'expected O(D*H) params independent of V={V}, got {total_params}'
    assert not hasattr(reader, 'stack_weight')
    assert reader.stm_node is not None and reader.stm_proj is not None

    opened = torch.rand(B, V, 2)
    memory = torch.rand(B, V, 2)
    found = torch.tensor([True, False])
    loc_state = torch.randn(B, 2 * WHERE_WIRES + WHEN_WIRES)
    tail = torch.randn(B, reader.tail_proj.in_features)

    # First exercise compiled fullgraph parity before mutating parameters/grad.
    if hasattr(torch, 'compile'):
        def fn(o, m, f, st, tl, *stm_t):
            u = reader.units(reader.given(o, m, f), st, stm_t, tail=tl)
            return reader(u)

        compiled = torch.compile(fn, fullgraph=True, backend='eager')
        eager_out = fn(opened, memory, found, loc_state, tail, *s)
        comp_out = compiled(opened, memory, found, loc_state, tail, *s)
        torch.testing.assert_close(comp_out, eager_out, atol=0, rtol=0)

    # Make stm_proj non-zero so gradients flow into stm_node too.
    with torch.no_grad():
        reader.stm_proj.weight.fill_(0.05)
        reader.ask.weight.normal_(std=0.05)

    x = reader.given(opened, memory, found)
    from Proprioception import SEATS
    with torch.no_grad():
        reader.proprio_proj.weight.fill_(0.05)
        reader.percept_proj.weight.fill_(0.05)
    from RequestRead import PERCEPT_SEATS
    u = reader.units(x, loc_state, s, tail=tail, proprio=torch.rand(B, SEATS),
                     percepts=torch.rand(B, 3 * PERCEPT_SEATS))
    out = reader(u)
    assert out.shape == (V + 2 * WHERE_WIRES + WHEN_WIRES, B, 2)
    assert torch.isfinite(out).all()

    loss = (out[:V].sum() + out[V:, :, 0].sum())
    loss.backward()
    assert codebook.W.grad is None
    for pname, param in reader.named_parameters():
        assert param.grad is not None and param.grad.abs().sum() > 0, f'missing grad on {pname}'

    # Cache invalidates when codebook.W changes in place.
    with torch.no_grad():
        out_before = reader.request(reader.units(reader.given(opened, memory, found), loc_state, s)).clone()
        codebook.W.mul_(2.0)
        codebook.W[:16].add_(5.0)
        out_after = reader.request(reader.units(reader.given(opened, memory, found), loc_state, s))
        assert not torch.allclose(out_before, out_after)


def test_basic_model_xml_parameter_hierarchy_and_retired_scorer(tmp_path):
    from Models import BaseModel
    from data import Data
    from Attention import PrimedSymbolReader

    model, _ = BaseModel.from_config('data/BasicModel.xml', data=Data())
    try:
        owner = model._concept_owner()
        chooser_params = sum(p.numel() for p in model._stm_reducer().parameters())
        attention_params = (
            sum(p.numel() for p in model.request_read.parameters())
            + sum(p.numel() for p in model.answer_attention.parameters())
        )
        ce_params = sum(p.numel() for p in owner.concept_expectation.parameters())
        pe_params = sum(p.numel() for p in model.percept_expectation.parameters())
        se_params = sum(p.numel() for p in model.symbolSpace.expectation.parameters())

        assert not hasattr(model.answer_attention, 'scorer')
        assert sum(p.numel() for p in model.answer_attention.parameters()) == PrimedSymbolReader._N_SPACES + 1
        assert attention_params < 2_500_000, f'expected < 2.5M attention params, got {attention_params}'
        assert chooser_params > attention_params > max(ce_params, pe_params, se_params)

        # Legacy checkpoint containing retired answer_attention.scorer & old request_read shapes loads cleanly.
        # Replace the legacy entries in the mapping without copying unrelated tensors.
        legacy = model.state_dict()
        legacy['answer_attention.scorer.0.weight'] = torch.zeros(16, 4)
        legacy['answer_attention.scorer.0.bias'] = torch.zeros(16)
        legacy['request_read.stack_weight'] = torch.zeros(64, 128)
        legacy['request_read.first.weight'] = torch.zeros(64, 999)
        legacy['request_read.ask.weight'] = torch.zeros(123, 64)
        legacy['request_read.ask.bias'] = torch.zeros(123)
        model.load_state_dict(legacy, strict=True)
    finally:
        model.End()
        model.symbolSpace.soft_reset()
