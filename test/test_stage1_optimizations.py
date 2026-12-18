"""Parity tests for Stage 1 optimizations (factored Chooser._score and chunked ConceptSpread._carry_lanes)."""
import torch
import torch.nn.functional as F

from ConceptSpread import _carry_lanes
from Language import MLPTransformChooser


def test_factored_chooser_score_matches_unfactored_and_compiles():
    # The factored score is the linear chooser's (sigmaPiPredictors false).
    B, Npos, R, d_model, embed_dim, pos_dim, hidden = 2, 4, 5, 16, 8, 8, 12
    chooser = MLPTransformChooser(d_model=d_model, n_copy=1, n_op=R - 1,
                                  embed_dim=embed_dim, pos_dim=pos_dim, hidden=hidden, sigma_pi=False)
    tool_rows = torch.randn(R, embed_dim)
    pos = torch.randn(Npos, pos_dim)
    linear0 = chooser.mlp[0]

    for cand_dim in (3, 4):
        slot = torch.randn(B, Npos, d_model, requires_grad=True)
        cand_shape = (B, Npos, R, d_model) if cand_dim == 4 else (B, Npos, d_model)
        cand = torch.randn(cand_shape, requires_grad=True)

        # Unfactored reference
        slot_e = slot.unsqueeze(2).expand(B, Npos, R, d_model)
        cand_e = cand if cand_dim == 4 else cand.unsqueeze(2).expand(B, Npos, R, d_model)
        tool_e = tool_rows.view(1, 1, R, embed_dim).expand(B, Npos, R, embed_dim)
        pos_e = pos.view(1, Npos, 1, pos_dim).expand(B, Npos, R, pos_dim)
        ref_h = linear0(torch.cat([slot_e, cand_e, tool_e, pos_e], dim=-1))
        ref_out = ref_h
        for i, block in enumerate(chooser.mlp):
            if i:
                ref_out = block(ref_out)
        ref_out = ref_out.squeeze(-1)

        out = chooser._score(slot, cand, tool_rows, pos)
        torch.testing.assert_close(out, ref_out, rtol=1e-5, atol=1e-5)

        ref_grads = torch.autograd.grad(ref_out.sum(), (slot, cand, *chooser.parameters()),
                                        retain_graph=True, allow_unused=True)
        got_grads = torch.autograd.grad(out.sum(), (slot, cand, *chooser.parameters()),
                                        allow_unused=True)
        for g_got, g_ref in zip(got_grads, ref_grads):
            assert (g_got is None) == (g_ref is None)
            if g_got is not None:
                torch.testing.assert_close(g_got, g_ref, rtol=1e-4, atol=1e-4)

        compiled = torch.compile(chooser._score, backend="eager", fullgraph=True)
        with torch.no_grad():
            torch.testing.assert_close(compiled(slot, cand, tool_rows, pos), out, rtol=1e-5, atol=1e-5)


def test_chunked_carry_lanes_matches_unchunked_with_and_without_grad():
    torch.manual_seed(11)
    N, C, L = 16, 1025, 2  # E * C > 1 << 22 forces chunking when E = 4200
    E = 4200
    source = torch.randint(0, 2 * N, (E,))
    target = torch.randint(0, 2 * N, (E,))
    share = torch.rand(E)

    def unchunked(values):
        flat = values.transpose(1, 2).flatten(0, 1)
        carried = flat.index_select(0, source) * share[:, None]
        at = target.clamp(0, 2 * N)
        rest = flat.new_ones(2 * N + 1, flat.shape[1]).scatter_reduce(
            0, at[:, None].expand_as(carried), 1. - carried, 'prod')
        return (1. - rest[:-1]).unflatten(0, (-1, 2)).transpose(1, 2)

    base = (torch.rand(N, C, L) * 0.5).requires_grad_(True)
    with torch.no_grad():
        torch.testing.assert_close(_carry_lanes(base.detach(), source, target, share), unchunked(base.detach()),
                                   rtol=1e-5, atol=1e-5)

    out_got = _carry_lanes(base, source, target, share)
    out_ref = unchunked(base)
    torch.testing.assert_close(out_got, out_ref, rtol=1e-5, atol=1e-5)
    g_got = torch.autograd.grad(out_got.sum(), base, retain_graph=True)[0]
    g_ref = torch.autograd.grad(out_ref.sum(), base)[0]
    torch.testing.assert_close(g_got, g_ref, rtol=1e-4, atol=1e-4)
