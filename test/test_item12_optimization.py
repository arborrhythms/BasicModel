"""Regression tests for item 1.2 performance, MPS compatibility, and Inductor fixes."""

from __future__ import annotations

import os
import sys
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F


ROOT = Path(__file__).resolve().parents[1]
BIN = ROOT / "bin"
if str(BIN) not in sys.path:
    sys.path.insert(0, str(BIN))


def _saved_device_and_compile():
    import util

    return (
        torch.get_default_device(),
        str(util.TheDevice.get()),
        util.TheCompileBackend,
        util.TheCompileMode,
    )


def _restore_device_and_compile(saved):
    import util

    default_dev, dev_str, backend, mode = saved
    torch.set_default_device(default_dev)
    util.init_device(dev_str)
    util.init_compile_backend(backend)
    util.init_compile_mode(mode)


def test_member_cut_allocates_with_cpu_generator_under_device():
    from MemberCut import MemberCut

    saved = _saved_device_and_compile()
    try:
        dev = torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")
        with torch.device(dev):
            cut = MemberCut(
                members=8,
                rows=16,
                width=4,
                dimension=8,
                decay=0.1,
                code_rate=0.1,
                min_uses=2,
                device=dev,
            )
        assert cut.codes.device.type == dev.type
        assert cut.codes.shape == (8, 8)
        assert not cut.codes.any()
        cut.admit([2, 5])
        saved_codes = cut.codes.clone()
        assert saved_codes.ne(0).any(-1).nonzero().flatten().tolist() == [2, 5]
        cut.admit([2])
        torch.testing.assert_close(cut.codes, saved_codes)
        assert torch.isfinite(cut.codes).all()
        assert torch.all(cut.codes.norm(dim=-1) <= 1.0 + 1e-6)
    finally:
        _restore_device_and_compile(saved)


def test_identity_eval_evalf_avoids_recursion():
    import sympy
    import torch.utils._sympy.functions as _tsf
    import util

    # util._install_inductor_sympy_patch / util.compile installs the patch.
    # Trigger compile's patch installer via a tiny module even if compile is enabled.
    saved = _saved_device_and_compile()
    try:
        util.init_device("cpu")
        util.init_compile_backend("eager")
        util.compile(torch.nn.Identity(), verbose=False)
        assert getattr(_tsf.Identity._eval_evalf, "_basicmodel_identity_evalf_patch", False)
        expr = sympy.Max(0, _tsf.Identity(-412))
        assert float(expr.evalf(2)) == 0.0
    finally:
        _restore_device_and_compile(saved)


def test_form_links_pull_clamps_to_unit_interval():
    from FormLinks import FormLinks, HALF

    links = FormLinks(capacity=270, longest=4, threshold=1, step=1 / 16, rate=1.0)
    # Row 256 joins bytes 65 ('A') and 66 ('B')
    with torch.no_grad():
        links.left[256] = 65
        links.right[256] = 66
        links.code[65, :HALF].fill_(1.0)
        links.code[66, :HALF].fill_(1.0)
        links.code[256, :HALF].fill_(0.9999)
        rows = torch.tensor([256], dtype=torch.long)
        keep = torch.tensor([True])
        links._pull(rows, keep, rate=1.0)
    updated = links.code[256, :HALF]
    assert torch.all(updated >= 0.0)
    assert torch.all(updated <= 1.0)


def test_field_reverse_said_mask_gradient_parity():
    torch.manual_seed(0)
    B, width = 2, 6
    spellings = torch.tensor([[65, 66, 0], [67, 68, 69]], dtype=torch.long)
    lengths = torch.tensor([2, 3], dtype=torch.long)
    rows = torch.tensor([[0, -1], [1, 0]], dtype=torch.long)
    starts = torch.tensor([[1, 0], [2, 0]], dtype=torch.long)
    base = torch.rand(B, width, 256)
    grad_w = torch.randn(B, width, 256)

    def run_mask(amounts):
        C = spellings.shape[1]
        reach = torch.arange(C, device=amounts.device)
        spelt_rows = rows.clamp_min(0)
        said_in = (
            (rows >= 0)[..., None]
            & (reach < lengths[spelt_rows][..., None])
            & (starts[..., None] + reach < width)
        ).flatten(1)
        said_at = torch.where(said_in, (starts[..., None] + reach).flatten(1), width - 1)
        said_bytes = spellings[spelt_rows].long().flatten(1)
        with torch.no_grad():
            said_mask = torch.zeros(B, width * 256 + 1, dtype=torch.bool, device=amounts.device)
            said_idx = torch.where(said_in, said_at * 256 + said_bytes, width * 256)
            said_mask.scatter_(1, said_idx, said_in)
            said_mask = said_mask[:, : width * 256].reshape(B, width, 256)
        return torch.where(said_mask, amounts.clamp_min(1.0), amounts)

    def run_scatter_ref(amounts):
        C = spellings.shape[1]
        reach = torch.arange(C, device=amounts.device)
        spelt_rows = rows.clamp_min(0)
        said_in = (
            (rows >= 0)[..., None]
            & (reach < lengths[spelt_rows][..., None])
            & (starts[..., None] + reach < width)
        ).flatten(1)
        said_at = torch.where(said_in, (starts[..., None] + reach).flatten(1), 0)
        said_bytes = spellings[spelt_rows].long().flatten(1)
        flat = torch.cat((amounts.reshape(B, -1), amounts.new_zeros(B, 1)), 1)
        said_idx = torch.where(said_in, said_at * 256 + said_bytes, width * 256)
        src = said_in.to(amounts.dtype)
        flat = flat.scatter_reduce(1, said_idx, src, "amax", include_self=True)
        return flat[:, : width * 256].reshape(B, width, 256)

    a1 = base.clone().detach().requires_grad_(True)
    o1 = run_mask(a1)
    (o1 * grad_w).sum().backward()

    a2 = base.clone().detach().requires_grad_(True)
    o2 = run_scatter_ref(a2)
    (o2 * grad_w).sum().backward()

    assert torch.allclose(o1, o2, atol=1e-6, rtol=1e-6)
    assert torch.allclose(a1.grad, a2.grad, atol=1e-6, rtol=1e-6)


def test_mlp_transform_chooser_score_factored_parity():
    from Language import MLPTransformChooser

    def ref_score(c, slot, cand, tool_rows, pos, order_ctx=None, reference_ctx=None, budget=None):
        B, Npos = slot.shape[0], slot.shape[1]
        R = int(tool_rows.shape[0])
        slot_e = slot.unsqueeze(2).expand(B, Npos, R, c.d_model)
        cand_e = cand if cand.dim() == 4 else cand.unsqueeze(2).expand(B, Npos, R, c.d_model)
        tool_e = tool_rows.view(1, 1, R, c.embed_dim).expand(B, Npos, R, c.embed_dim)
        pos_e = pos.view(1, Npos, 1, c.pos_dim).expand(B, Npos, R, c.pos_dim)
        feat = torch.cat([slot_e, cand_e, tool_e, pos_e], dim=-1)
        if (c.operand_order is not None and order_ctx is not None) or reference_ctx is not None or budget is not None:
            hidden = c.mlp[0](feat)
            if budget is not None:
                hidden = hidden + c.budget_projection(budget.to(hidden.dtype))[:, None, None]
            if c.operand_order is not None and order_ctx is not None:
                hidden = hidden + c.operand_order(order_ctx).unsqueeze(2).to(hidden.dtype)
            if reference_ctx is not None:
                if reference_ctx.shape[-1] == 2 * c.d_model:
                    reference_ctx = F.pad(reference_ctx, (0, 2))
                hidden = hidden + c.reference_choice(reference_ctx).to(hidden.dtype)
            for index, block in enumerate(c.mlp):
                if index:
                    hidden = block(hidden)
            return hidden.squeeze(-1).to(slot.dtype)
        return c.mlp(feat).squeeze(-1).to(slot.dtype)

    torch.manual_seed(0)
    for ordered, use_opt in ((False, False), (True, True)):
        chooser = MLPTransformChooser(
            d_model=16,
            n_copy=2,
            n_op=3,
            embed_dim=4,
            pos_dim=4,
            hidden=12,
            depth=2,
            ordered_binary=ordered,
            binding_choices=True,
            n_late=2,
        )
        with torch.no_grad():
            if hasattr(chooser, "reference_choice"):
                chooser.reference_choice.weight.normal_(0, 0.1)
            if chooser.operand_order is not None:
                chooser.operand_order.weight.normal_(0, 0.1)
            chooser.budget_projection.weight.normal_(0, 0.1)

        B, Npos, R = 2, 3, 5
        for ndim in (3, 4):
            slot0 = torch.randn(B, Npos, 16)
            cand0 = torch.randn((B, Npos, 16) if ndim == 3 else (B, Npos, R, 16))
            tool0 = torch.randn(R, 4)
            pos0 = torch.randn(Npos, 4)
            w0 = torch.randn(B, Npos, R)
            order_ctx = torch.randn(B, Npos, 16) if (use_opt and ordered) else None
            ref_ctx = torch.randn(B, Npos, R, 32) if use_opt else None
            budget = torch.randn(B, chooser.budget_projection.in_features) if use_opt else None

            def run(fn):
                s = slot0.clone().detach().requires_grad_(True)
                ca = cand0.clone().detach().requires_grad_(True)
                tr = tool0.clone().detach().requires_grad_(True)
                p = pos0.clone().detach().requires_grad_(True)
                chooser.zero_grad(set_to_none=True)
                out = fn(s, ca, tr, p)
                (out * w0).sum().backward()
                return out.detach(), [
                    s.grad.detach(),
                    ca.grad.detach(),
                    tr.grad.detach(),
                    p.grad.detach(),
                    chooser.mlp[0].weight.grad.detach(),
                ]

            o1, g1 = run(lambda s, ca, tr, p: chooser._score(s, ca, tr, p, order_ctx=order_ctx, reference_ctx=ref_ctx, budget=budget))
            o2, g2 = run(lambda s, ca, tr, p: ref_score(chooser, s, ca, tr, p, order_ctx=order_ctx, reference_ctx=ref_ctx, budget=budget))
            assert (o1 - o2).abs().max().item() < 1e-5
            assert max((a - b).abs().max().item() for a, b in zip(g1, g2)) < 1e-5


def test_selected_sigma_empty_products_sentinel_and_symbol_table_fast_path():
    from Layers import SelectedSigma
    from Symbols import SymbolTable

    # 1. SelectedSigma._products_at caches False sentinel when no products exist.
    sigma_stub = SimpleNamespace(
        UPPER=SelectedSigma.UPPER,
        LOWER=SelectedSigma.LOWER,
        depth_lower=1,
        _products=None,
        nSymbols=2,
        K=2,
        place_kind=torch.tensor([SelectedSigma.LOWER], dtype=torch.long),
        place_source=torch.tensor([0], dtype=torch.long),
        place_target=torch.tensor([2], dtype=torch.long),
        held=torch.tensor([0], dtype=torch.long),
        symbol_list=lambda: torch.full((1, 2), -1, dtype=torch.long),
    )
    assert SelectedSigma._products_at(sigma_stub, torch.device("cpu")) is None
    assert sigma_stub._products is False
    # Calling again with _products == False returns None without touching place_kind.
    sigma_stub.place_kind = None
    assert SelectedSigma._products_at(sigma_stub, torch.device("cpu")) is None

    # 2. SymbolTable.member_rows / members uncovered fast path skips pi entries scan.
    table_stub = SimpleNamespace(
        capacity=4,
        brought=torch.tensor([10, 11, -1, -1], dtype=torch.long),
        _made=[True, True, True, False],
        covered=0,
        pi=None,
    )
    table_stub.is_made = lambda s: SymbolTable.is_made(table_stub, s)
    table_stub.member_rows = lambda s: SymbolTable.member_rows(table_stub, s)
    assert SymbolTable.member_rows(table_stub, 1) == [1]
    assert SymbolTable.member_rows(table_stub, 2) == [2]
    assert SymbolTable.member_rows(table_stub, 3) == []
    assert [int(x) for x in SymbolTable.members(table_stub, 1)] == [11]
    assert SymbolTable.members(table_stub, 2) == []
    assert SymbolTable.members(table_stub, 3) == []


def test_concept_placement_embed_opening_under_bfloat16_autocast():
    from ConceptPlacement import embed_opening

    # Minimal stubs matching ConceptPlacement.embed_opening attribute access.
    dev = torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")
    table = F.normalize(torch.randn(6, 8, device=dev), dim=-1)
    allocator_layer = SimpleNamespace(_tensor_row_keys={0, 1, 2})
    owner = SimpleNamespace(
        _concept_allocator=SimpleNamespace(layer=lambda _: allocator_layer),
        _frozen_rows=lambda: set(),
        similarity_codebook=SimpleNamespace(positions=table, table=table),
        _order_caps=lambda: [6],
    )
    activity = torch.zeros(6, 2, 2, 2, device=dev)
    activity[0, 0, 0, 0] = 1.0
    activity[1, 0, 0, 0] = 0.8
    activity[1, 1, 0, 0] = 1.0
    activity[2, 1, 0, 0] = 0.6
    present = torch.tensor([1.0, 1.0], device=dev)

    with patch("ConceptPlacement.positions", return_value=table):
        with torch.autocast(device_type=dev.type, dtype=torch.bfloat16):
            embed_opening(owner, activity, present)
    assert torch.isfinite(table).all()


def test_sentence_looks_narrow_detaches_reading_and_mps_compiled_finite():
    from dataclasses import dataclass
    import SentenceLooks

    @dataclass
    class DummyField:
        values: torch.Tensor
        events: torch.Tensor
        boundaries: torch.Tensor | None = None
        # The retained percepts' own places (``PerceptField.spans``) and the
        # order they are held in (none: the bank's).
        spans: torch.Tensor | None = None
        index: torch.Tensor | None = None

        @property
        def evidence(self):
            return self.events

        def scaled_at_locations(self, strength):
            return self

    def make_inputs(device):
        B, E, V, K = 1, 2, 4, 2
        values = torch.randn(B, E, V, device=device, requires_grad=True)
        events = torch.randn(B, E, K, device=device, requires_grad=True)
        boundaries = torch.randn(B, E, 2, device=device, requires_grad=True)
        live_pf = DummyField(values, events, boundaries,
                             spans=torch.tensor([[[0, 1], [1, 2]]], device=device))
        out_field = DummyField(values * 1.1, events * 0.9, boundaries)
        bank = SimpleNamespace(
            known=torch.ones(B, E, K, dtype=torch.bool, device=device),
            token=torch.zeros(B, E, dtype=torch.long, device=device),
        )
        model = SimpleNamespace(request_read=SimpleNamespace(rows=1))
        request = torch.zeros(2, 1, 1, device=device)
        own = torch.randn(B, E, K, device=device, requires_grad=True)
        concepts = torch.zeros(B, 1, K, dtype=torch.long, device=device)
        known = torch.ones(B, 1, K, dtype=torch.bool, device=device)
        eligible = torch.ones(B, 1, K, dtype=torch.bool, device=device)
        activity = torch.rand(B, E, device=device) + 0.1
        return model, bank, request, own, concepts, known, eligible, out_field, live_pf, activity

    model, bank, request, own, concepts, known, eligible, out_field, live_pf, activity = make_inputs(torch.device("cpu"))
    reading = (None, live_pf, (None, torch.zeros(1, device="cpu")))
    with patch("SentenceLooks.mapped_look", return_value=(out_field, activity, torch.zeros_like(activity), reading)), \
         patch("SentenceLooks.extent_of", return_value=torch.ones(1, 1, 2, dtype=torch.bool, device="cpu")), \
         patch("SentenceLooks.word_activity", return_value=out_field.events[:, :1, :] * 0.5), \
         patch("RequestRead.spatial_match", return_value=torch.zeros(1, 1, 2, device="cpu")):
        field, extent, scores, act, lit, percept_out, trace_step = SentenceLooks.narrow(
            model, bank, request, own, concepts, known, eligible, field=out_field
        )
    assert not percept_out.values.requires_grad
    assert not percept_out.events.requires_grad
    assert not percept_out.boundaries.requires_grad
    assert scores.requires_grad
    loss = scores.sum() + field.values.sum()
    loss.backward()
    assert torch.isfinite(live_pf.values.grad).all()
    assert torch.isfinite(live_pf.events.grad).all()

    if torch.backends.mps.is_available():
        from torch._dynamo.utils import counters
        import util

        saved = _saved_device_and_compile()
        torch._dynamo.reset()
        counters.clear()
        try:
            mps = torch.device("mps")
            util.init_device("mps")
            util.init_compile_backend("inductor")

            def _tiny_narrow_step(values, events, prior, eligible_t):
                # Mirrors narrow's masked-log-weight scaling + detached auxiliary return under Inductor.
                scores_t = (prior + events).masked_fill(~eligible_t, -torch.inf)
                valid_sup = scores_t.isfinite()
                has_sup = valid_sup.any(1, keepdim=True)
                safe_prior = torch.where(valid_sup, prior, 0.0)
                floor = safe_prior.detach().amin(1, keepdim=True) - 1.0
                best = torch.where(valid_sup, prior, floor).amax(1, keepdim=True)
                best_safe = torch.where(has_sup, best, 0.0)
                strength = torch.where(valid_sup, (safe_prior - best_safe).exp(), 0.0)
                scaled = values * strength[..., None]
                return scaled, scores_t, values.detach()

            compiled_fn = torch.compile(_tiny_narrow_step, backend="inductor", fullgraph=True)
            v0 = torch.randn(1, 2, 4, device=mps)
            e0 = torch.randn(1, 2, 1, device=mps)
            p0 = torch.randn(1, 2, 1, device=mps)
            el0 = torch.tensor([[[True], [False]]], device=mps)

            for call_idx in range(2):
                v = v0.clone().detach().requires_grad_(True)
                e = e0.clone().detach().requires_grad_(True)
                p = p0.clone().detach().requires_grad_(True)
                scaled, sc, det = compiled_fn(v, e, p, el0)
                assert not det.requires_grad
                assert torch.isfinite(scaled).all()
                (scaled.sum() + torch.where(sc.isfinite(), sc, 0.0).sum()).backward()
                torch.mps.synchronize()
                assert torch.isfinite(v.grad).all()
                assert torch.isfinite(e.grad).all()
                assert torch.isfinite(p.grad).all()
                if call_idx == 0:
                    first_graphs = counters["stats"].get("unique_graphs", 0)
                else:
                    assert counters["stats"].get("unique_graphs", 0) == first_graphs
        finally:
            _restore_device_and_compile(saved)


def test_tensor_record_operands_direct_matches_stack_view():
    from Memory import STMChunks
    from Models import BasicModel

    def ref_record_operands(left_slab, right_slab, index, state, valid):
        rows = STMChunks.stack_view(state)[4]
        B, width = int(left_slab.shape[0]), int(left_slab.shape[1])
        active = valid.reshape(B).to(device=left_slab.device, dtype=torch.bool)
        left = torch.where(active, rows[:, 1] if int(rows.shape[1]) > 1 else torch.full_like(rows[:, 0], -1),
                           torch.full_like(rows[:, 0], -1))
        right = torch.where(active, rows[:, 0], torch.full_like(rows[:, 0], -1))
        column = index.clamp(0, width - 1).reshape(-1, 1).expand(B, 1)
        return (left_slab.scatter(1, column, torch.where(active[:, None], left[:, None], left_slab.gather(1, column))),
                right_slab.scatter(1, column, torch.where(active[:, None], right[:, None], right_slab.gather(1, column))))

    B, cap, W = 4, 4, 6
    dev = "cpu"
    base = STMChunks.empty(B, cap, 8, device=dev)
    # Place distinct rows per vine length 0, 1, 2, 4 across streams; the
    # vine counts from the head, so the last slot held is the newest.
    stack = torch.tensor([
        [-1, -1, -1, -1],
        [0, -1, -1, -1],
        [0, 1, -1, -1],
        [0, 1, 2, 3],
    ], dtype=torch.long, device=dev)
    rows = torch.tensor([
        [10, 11, 12, 13],
        [20, 21, 22, 23],
        [30, 31, 32, 33],
        [40, 41, 42, 43],
    ], dtype=torch.long, device=dev)
    depths = torch.tensor([0, 1, 2, 4], dtype=torch.long, device=dev)
    state_list = list(base)
    state_list[STMChunks.DEPTH] = depths
    state_list[STMChunks.ROWS] = rows
    state_list[STMChunks.STACK] = stack
    state = tuple(state_list)

    l0 = torch.full((B, W), -1, dtype=torch.long, device=dev)
    r0 = torch.full((B, W), -1, dtype=torch.long, device=dev)
    idx = torch.tensor(2, dtype=torch.long, device=dev)
    valid = torch.tensor([True, True, True, False], device=dev)
    l1, r1 = BasicModel._tensor_record_operands(l0, r0, idx, state, valid)
    l2, r2 = ref_record_operands(l0, r0, idx, state, valid)
    assert torch.equal(l1, l2)
    assert torch.equal(r1, r2)
    assert l1[:, 2].tolist() == [-1, -1, 30, -1]
    assert r1[:, 2].tolist() == [-1, 20, 31, -1]


def test_deferred_round_log_matches_immediate_recording():
    from Memory import STMChunks
    from Models import BasicModel

    B, trace_w = 2, 8
    dev = "cpu"
    binary_map = torch.tensor([100, 101], dtype=torch.long, device=dev)
    unary_map = torch.tensor([200, 201], dtype=torch.long, device=dev)

    def make_lang(seed_val=-1):
        slabs = [None] * 31
        slabs[1] = torch.full((B, trace_w), seed_val, dtype=torch.long, device=dev)
        slabs[2] = torch.zeros((B, trace_w), dtype=torch.int8, device=dev)
        slabs[3] = torch.zeros((B, trace_w), dtype=torch.bool, device=dev)
        slabs[4] = torch.zeros((B, trace_w), dtype=torch.float32, device=dev)
        slabs[5] = torch.zeros((B, trace_w), dtype=torch.bool, device=dev)
        slabs[12] = torch.full((B, trace_w), seed_val, dtype=torch.long, device=dev)
        slabs[13] = torch.full((B, trace_w), seed_val, dtype=torch.long, device=dev)
        slabs[14] = torch.full((B, trace_w), -1, dtype=torch.long, device=dev)
        slabs[15] = torch.full((B, trace_w), -1, dtype=torch.long, device=dev)
        slabs[16] = torch.zeros((B, trace_w), dtype=torch.bool, device=dev)
        slabs[30] = torch.zeros((B, trace_w), dtype=torch.long, device=dev)
        return tuple(slabs)

    base = STMChunks.empty(B, 4, 6, device=dev)
    b_list = list(base)
    b_list[STMChunks.DEPTH] = torch.tensor([2, 3], device=dev)
    # The vine counts from the head: the last slot held is the newest.
    b_list[STMChunks.STACK] = torch.tensor([[0, 1, -1, -1], [0, 1, 2, -1]], dtype=torch.long, device=dev)
    b_list[STMChunks.ROWS] = torch.tensor([[7, 8, -1, -1], [9, 10, 11, -1]], dtype=torch.long, device=dev)
    before_stm = tuple(b_list)
    after_stm = (before_stm[0], torch.tensor([1, 2], device=dev), *before_stm[2:])

    rounds = [
        (0, SimpleNamespace(valid=torch.tensor([True, True], device=dev), applied=torch.tensor([True, False], device=dev),
                            kind=torch.tensor([1, 2], device=dev), local_op=torch.tensor([0, 1], device=dev),
                            position=torch.tensor([0, 1], device=dev), action=torch.tensor([3, 4], device=dev))),
        (1, SimpleNamespace(valid=torch.tensor([True, True], device=dev), applied=torch.tensor([True, True], device=dev),
                            kind=torch.tensor([2, 3], device=dev), local_op=torch.tensor([1, 0], device=dev),
                            position=torch.tensor([1, 0], device=dev), action=torch.tensor([5, 6], device=dev))),
        (3, SimpleNamespace(valid=torch.tensor([False, True], device=dev), applied=torch.tensor([False, True], device=dev),
                            kind=torch.tensor([1, 1], device=dev), local_op=torch.tensor([1, 1], device=dev),
                            position=torch.tensor([0, 0], device=dev), action=torch.tensor([7, 8], device=dev))),
    ]

    # Immediate reference
    imm_lang = make_lang(seed_val=999)
    trace_state = imm_lang[1:6]
    left_rows, right_rows = imm_lang[12], imm_lang[13]
    pos_slab, act_slab, att_slab, parse_depths = imm_lang[14], imm_lang[15], imm_lang[16], imm_lang[30]
    for col, choice in rounds:
        pair_choice = choice.applied & ((choice.kind == 1) | (choice.kind == 3))
        idx = torch.tensor(col, dtype=torch.long, device=dev)
        parse_depths = STMChunks.write(parse_depths, idx.expand(B), after_stm[STMChunks.DEPTH], choice.applied)
        trace_state, pos_slab, act_slab, att_slab = BasicModel._tensor_record_operation(
            trace_state, pos_slab, act_slab, att_slab, idx, choice, binary_map, unary_map)
        left_rows, right_rows = BasicModel._tensor_record_operands(
            left_rows, right_rows, idx, before_stm, pair_choice)

    # Deferred round_log (exact parity with reset_mask=None)
    init_lang = make_lang(seed_val=999)
    log = BasicModel._init_round_log(init_lang[12], init_lang[13], init_lang[30])
    for col, choice in rounds:
        pair_choice = choice.applied & ((choice.kind == 1) | (choice.kind == 3))
        log = BasicModel._record_round_log(
            log, torch.tensor(col, dtype=torch.long, device=dev), choice, before_stm, after_stm, pair_choice)
    mat_lang = BasicModel._materialize_compose_trace(init_lang, log, binary_map, unary_map)

    for idx_slot, imm_val in ((1, trace_state[0]), (2, trace_state[1]), (3, trace_state[2]),
                              (12, left_rows), (13, right_rows),
                              (14, pos_slab), (15, act_slab), (16, att_slab), (30, parse_depths)):
        assert torch.equal(mat_lang[idx_slot], imm_val), f"mismatch on lang[{idx_slot}]"

    # Also verify reset_mask clears unrecorded stale slots on row 0 only while keeping row 1's seed_val=999
    reset_mask = torch.tensor([True, False], device=dev)
    log_reset = BasicModel._init_round_log(init_lang[12], init_lang[13], init_lang[30], reset_mask=reset_mask)
    for col, choice in rounds:
        pair_choice = choice.applied & ((choice.kind == 1) | (choice.kind == 3))
        log_reset = BasicModel._record_round_log(
            log_reset, torch.tensor(col, dtype=torch.long, device=dev), choice, before_stm, after_stm, pair_choice)
    mat_reset = BasicModel._materialize_compose_trace(
        init_lang, log_reset, binary_map, unary_map, reset_mask=reset_mask)
    assert (mat_reset[1][0, 2:] == -1).all() and (mat_reset[1][1, 4:] == 999).all()
    assert (mat_reset[12][0, 2:] == -1).all() and (mat_reset[12][1, 4:] == 999).all()
    assert (mat_reset[30][0, 2:] == 0).all()
    assert int(mat_reset[12][0, 0]) == 7 and int(mat_reset[12][0, 1]) == -1
    assert torch.equal(mat_reset[12][1], left_rows[1])
    assert torch.equal(mat_reset[13][1], right_rows[1])
    assert torch.equal(mat_reset[30][1], parse_depths[1])


def test_chunk_journal_and_stm_parse_core_parity():
    import ChunkJournal
    from ClauseScope import ClauseScope
    import STMParse
    from Memory import STMChunks

    def _run_case(device):
        binary = [SimpleNamespace(method_name="modifier", head_role=1, clause_form=None,
                                  relation_kind=None, determiner_mode=None,
                                  same_reference_idempotent=False, order_delta=0)]
        unary = [SimpleNamespace(method_name="interpret", head_role=1, clause_form=None,
                                 relation_kind=None, determiner_mode=None,
                                 same_reference_idempotent=False, order_delta=0)]
        scope_mod = ClauseScope(binary, unary).to(device)
        journal = ChunkJournal.ChunkJournal(binary, unary, pool_capacity=4).to(device)

        B, cap, D, W = 2, 4, 6, 4
        stm = STMChunks.empty(B, cap, D, device=device)
        scope = ChunkJournal.empty_scope(stm[0])
        free_ids = torch.tensor([10, 11, 12, 13], dtype=torch.long, device=device)
        records = torch.full((B, W, ChunkJournal.RECORD_WIDTH), -1, dtype=torch.long, device=device)
        full_vals = torch.zeros(B, W, 4 * D + 3, device=device)
        local_vals = torch.zeros(B, 2, 4 * D + 3, device=device)
        local_cols = torch.arange(2, device=device)[None].expand(B, -1)

        stm, scope = ChunkJournal.push(
            stm, scope, torch.tensor([True, True], device=device),
            word=torch.tensor([1, 2], device=device), index=torch.tensor(0, device=device),
            resolved=torch.tensor([True, True], device=device),
            free_ids=free_ids, records=records,
        )
        # Second word so binary compose has two operands
        stm = (stm[0], torch.tensor([2, 2], device=device), *stm[2:])
        stack = stm[STMChunks.STACK].clone()
        stack[:, 0] = 0
        stack[:, 1] = 1
        stm = (*stm[:STMChunks.STACK], stack, *stm[STMChunks.STACK + 1:])

        cand = torch.randn(B, D, device=device, requires_grad=True)
        operands = torch.randn(B, 2, D, device=device, requires_grad=True)
        refs = torch.tensor([[1, 2], [2, 1]], dtype=torch.long, device=device)
        rel = torch.tensor([[False, False], [False, False]], dtype=torch.bool, device=device)
        choice = SimpleNamespace(
            applied=torch.tensor([True, False], device=device),
            valid=torch.tensor([True, True], device=device),
            kind=torch.tensor([1, 2], device=device),
            local_op=torch.tensor([0, 0], device=device),
            position=torch.tensor([0, 0], device=device),
            order=torch.tensor([0, 0], device=device),
            candidate=cand,
            head_role=None, stack_arity=None, identity=None, chunk=None,
            timeline=None, reference_witness=None, held_refresh=None, held_bind=None,
        )
        col = torch.tensor([0, 0], dtype=torch.long, device=device)

        next_stm, next_scope, next_rec, ended = journal.apply(
            stm, scope, choice, operands, refs, records, (full_vals, local_vals, local_cols),
            column=col, free_ids=free_ids, clause_scope=scope_mod,
        )
        pairs = torch.zeros(B, 2 * W, 2, 2, dtype=torch.long, device=device)
        p_order = torch.full((B, W), -1, dtype=torch.long, device=device)
        symbols = torch.tensor([5, 6], dtype=torch.long, device=device)
        b_ops = torch.tensor([0], dtype=torch.long, device=device)
        u_ops = torch.tensor([1], dtype=torch.long, device=device)
        p_stm, p_pairs, p_order = STMParse.apply(
            stm, next_stm, choice, col, pairs, p_order, symbols, b_ops, u_ops)
        (next_stm[0].sum() + cand.sum()).backward()
        return next_stm[0].detach(), next_rec.detach(), ended.detach(), p_pairs.detach(), p_order.detach(), cand.grad.detach()

    ref_out = _run_case(torch.device("cpu"))
    assert all(torch.isfinite(x).all() for x in ref_out)

    if torch.backends.mps.is_available():
        import ChunkJournal
        import STMParse
        from torch._dynamo.utils import counters
        import util

        saved = _saved_device_and_compile()
        torch._dynamo.reset()
        counters.clear()
        try:
            mps = torch.device("mps")
            util.init_device("mps")
            util.init_compile_backend("inductor")
            regions = {
                "chunk_journal_apply": util.compile(ChunkJournal.ChunkJournal._apply_core, verbose=False, fullgraph=True),
                "chunk_journal_push": util.compile(ChunkJournal._push_core, verbose=False, fullgraph=True),
                "stm_parse_apply": util.compile(STMParse._apply_core, verbose=False, fullgraph=True),
            }
            # Exercise two compiled calls via _regions patch on ChunkJournal / STMParse.
            with patch.object(ChunkJournal.ChunkJournal, "apply", autospec=True) if False else nullcontext():
                # Run via real helper calls passing _regions
                binary = [SimpleNamespace(method_name="modifier", head_role=1, clause_form=None,
                                          relation_kind=None, determiner_mode=None,
                                          same_reference_idempotent=False, order_delta=0)]
                unary = [SimpleNamespace(method_name="interpret", head_role=1, clause_form=None,
                                         relation_kind=None, determiner_mode=None,
                                         same_reference_idempotent=False, order_delta=0)]
                from ClauseScope import ClauseScope
                from Memory import STMChunks
                scope_mod = ClauseScope(binary, unary).to(mps)
                journal = ChunkJournal.ChunkJournal(binary, unary, pool_capacity=4).to(mps)
                journal._compiled_regions = regions
                for call_idx in range(2):
                    torch.manual_seed(0)
                    B, cap, D, W = 2, 4, 6, 4
                    stm = STMChunks.empty(B, cap, D, device=mps)
                    scope = ChunkJournal.empty_scope(stm[0])
                    free_ids = torch.tensor([10, 11, 12, 13], dtype=torch.long, device=mps)
                    records = torch.full((B, W, ChunkJournal.RECORD_WIDTH), -1, dtype=torch.long, device=mps)
                    stm, scope = ChunkJournal.push(
                        stm, scope, torch.tensor([True, True], device=mps),
                        word=torch.tensor([1, 2], device=mps), index=torch.tensor(0, device=mps),
                        resolved=torch.tensor([True, True], device=mps),
                        free_ids=free_ids, records=records, _regions=regions,
                    )
                    stm = (stm[0], torch.tensor([2, 2], device=mps), *stm[2:])
                    stack = stm[STMChunks.STACK].clone()
                    stack[:, 0] = 0
                    stack[:, 1] = 1
                    stm = (*stm[:STMChunks.STACK], stack, *stm[STMChunks.STACK + 1:])
                    cand = torch.randn(B, D, device=mps, requires_grad=True)
                    operands = torch.randn(B, 2, D, device=mps, requires_grad=True)
                    refs = torch.tensor([[1, 2], [2, 1]], dtype=torch.long, device=mps)
                    choice = SimpleNamespace(
                        applied=torch.tensor([True, False], device=mps),
                        valid=torch.tensor([True, True], device=mps),
                        kind=torch.tensor([1, 2], device=mps),
                        local_op=torch.tensor([0, 0], device=mps),
                        position=torch.tensor([0, 0], device=mps),
                        order=torch.tensor([0, 0], device=mps),
                        candidate=cand, head_role=None, stack_arity=None, identity=None,
                        chunk=None, timeline=None, reference_witness=None, held_refresh=None, held_bind=None,
                    )
                    col = torch.tensor([0, 0], dtype=torch.long, device=mps)
                    full_vals = torch.zeros(B, W, 4 * D + 3, device=mps)
                    local_vals = torch.zeros(B, 2, 4 * D + 3, device=mps)
                    local_cols = torch.arange(2, device=mps)[None].expand(B, -1)
                    next_stm, _, _, _ = journal.apply(
                        stm, scope, choice, operands, refs, records, (full_vals, local_vals, local_cols),
                        column=col, free_ids=free_ids, clause_scope=scope_mod,
                    )
                    _, p_pairs, p_order = STMParse.apply(
                        stm, next_stm, choice, col,
                        torch.zeros(B, 2 * W, 2, 2, dtype=torch.long, device=mps),
                        torch.full((B, W), -1, dtype=torch.long, device=mps),
                        torch.tensor([5, 6], dtype=torch.long, device=mps),
                        torch.tensor([0], dtype=torch.long, device=mps),
                        torch.tensor([1], dtype=torch.long, device=mps),
                        _regions=regions,
                    )
                    (next_stm[0].sum() + cand.sum()).backward()
                    torch.mps.synchronize()
                    assert torch.isfinite(cand.grad).all()
                    assert p_pairs.device.type == "mps" and p_order.device.type == "mps"
                    if call_idx == 0:
                        first_graphs = counters["stats"].get("unique_graphs", 0)
                    else:
                        assert counters["stats"].get("unique_graphs", 0) == first_graphs
        finally:
            _restore_device_and_compile(saved)


def test_workstream2_language_space_compiled_regions_wiring():
    from Models import BasicModel

    stub_journal = SimpleNamespace(_compiled_regions=None)
    stub_lang_space = SimpleNamespace(chunk_journal=stub_journal)
    class _DummyCS:
        _concept_allocator = None
        @staticmethod
        def _cs_read_bank_impl(*args, **kwargs):
            return None

    stub_cs = _DummyCS()
    model_stub = SimpleNamespace(
        conceptualSpaces=[stub_cs],
        languageSpace=stub_lang_space,
        _compiled_sentence_regions=None,
        _compiled_region_backend=None,
    )
    import util
    saved = _saved_device_and_compile()
    try:
        util.init_device("cpu")
        util.init_compile_backend("eager")
        BasicModel._enable_sentence_regions(model_stub, "eager", "cpu")
        assert model_stub._compiled_sentence_regions is not None
        assert "chunk_journal_apply" in model_stub._compiled_sentence_regions
        assert stub_journal._compiled_regions is model_stub._compiled_sentence_regions
    finally:
        _restore_device_and_compile(saved)


def test_stm_buffer_stack_view_and_round_key_parity():
    from Memory import STMChunks
    import SentenceLooks

    B, cap, D = 3, 4, 6
    dev = "cpu"
    base = STMChunks.empty(B, cap, D, device=dev)
    # A row's tree is stored in 2 * capacity places (STMChunks.nodes).
    places = STMChunks.nodes(cap)
    buf = torch.randn(B, places, D, device=dev)
    stack = F.pad(torch.tensor([
        [-1, -1, -1, -1],
        [-1, 0, -1, -1],
        [2, 0, 1, -1],
    ], dtype=torch.long, device=dev), (0, places - cap), value=-1)
    depths = torch.tensor([0, 1, 3], dtype=torch.long, device=dev)
    state_l = list(base)
    state_l[STMChunks.BUFFER] = buf
    state_l[STMChunks.DEPTH] = depths
    state_l[STMChunks.STACK] = stack
    state = tuple(state_l)

    torch.testing.assert_close(STMChunks.buffer_stack_view(state), STMChunks.stack_view(state)[STMChunks.BUFFER])
    # A round reads the STM tree's read: the end of the vine with the mean of
    # every held node's value (OperationSelectionLayer.tree_read).
    from types import MethodType
    from Language import OperationSelectionLayer
    chooser = SimpleNamespace(d_model=8, _menu_rows=torch.zeros(1, dtype=torch.long))
    chooser.tree_read = MethodType(OperationSelectionLayer.tree_read, chooser)
    chooser._read_tree = MethodType(OperationSelectionLayer._read_tree, chooser)
    rk = SentenceLooks.round_key(chooser, state, buf)
    end = STMChunks.at(state)
    ref_newest = torch.where((end >= 0)[:, None], STMChunks.gather(buf, end.clamp_min(0)), 0.)
    held = STMChunks.held(state)
    ref_mean = (buf * held[..., None]).sum(1) / held.sum(-1, keepdim=True).clamp_min(1)
    ref_rk = F.pad(ref_newest + ref_mean, (0, 2))[:, :8]
    torch.testing.assert_close(rk, ref_rk)


def test_stm_percepts_int32_and_set_state_fast_paths():
    from Memory import STMChunks, ShortTermMemory

    dev = "cpu"
    base = STMChunks.empty(2, 4, 6, percepts=8, device=dev)
    assert base[STMChunks.PERCEPTS].dtype == torch.int32
    percepts = torch.tensor([[1, 3, -1, -1, -1, -1, -1, -1], [0, -1, -1, -1, -1, -1, -1, -1]], dtype=torch.long, device=dev)
    activity = torch.rand(2, 8, device=dev, requires_grad=True)
    gate = torch.tensor([True, True], device=dev)
    held_state, _ = STMChunks.hold(base, percepts, activity, gate, torch.zeros(2, dtype=torch.long, device=dev))
    assert held_state[STMChunks.PERCEPTS].dtype == torch.int32
    p, act, _ = STMChunks.held_percepts(held_state)
    assert p.dtype == torch.int32
    # The chunks that hold percepts stand side by side, the first by place:
    # the readings do not grow with the pool.
    assert p.shape[1] == STMChunks.nodes(4)
    assert p[0, 0, 0].item() == 1 and p[0, 0, 1].item() == 3 and bool((p[0, 1:] == -1).all())
    act.sum().backward()
    assert torch.isfinite(activity.grad).all() and activity.grad.abs().sum() > 0

    stm = ShortTermMemory(batch=4, capacity=4, concept_dim=6).to(dev)
    truth_ptr = stm._live_chunk_truth.data_ptr()
    buf_ptr = stm._live_buffer.data_ptr()
    # Identity slice fast path preserves buffer storage without cat reallocation.
    stm.set_state(stm.state[:0] or tuple(t[:2] for t in stm.state))
    assert stm._live_buffer.data_ptr() == buf_ptr
    assert stm._live_chunk_truth.data_ptr() == truth_ptr
    # Updating chunk_truth with a new tensor writes in place without changing data_ptr.
    s2 = list(t[:2] for t in stm.state)
    s2[STMChunks.TRUTH] = torch.ones_like(s2[STMChunks.TRUTH]) * 0.5
    stm.set_state(tuple(s2))
    assert stm._live_chunk_truth.data_ptr() == truth_ptr
    assert torch.allclose(stm._live_chunk_truth[:2], torch.full((2, stm.nodes, 2), 0.5, device=dev))


def test_chunk_journal_percept_band_single_write_parity():
    import ChunkJournal
    from ClauseScope import ClauseScope
    from Memory import STMChunks

    binary = [SimpleNamespace(method_name="modifier", head_role=1, clause_form=None,
                              relation_kind=None, determiner_mode=None,
                              same_reference_idempotent=False, order_delta=0)]
    unary = [SimpleNamespace(method_name="interpret", head_role=1, clause_form=None,
                             relation_kind=None, determiner_mode=None,
                             same_reference_idempotent=False, order_delta=0)]
    dev = "cpu"
    scope_mod = ClauseScope(binary, unary).to(dev)
    B, cap, D, W = 2, 4, 20, 4
    percept_band = (0, 16, 20)
    journal = ChunkJournal.ChunkJournal(binary, unary, pool_capacity=4, percept_band=percept_band).to(dev)
    stm = STMChunks.empty(B, cap, D, device=dev)
    s_l = list(stm)
    # A row's tree is stored in 2 * capacity places (STMChunks.nodes).
    places = STMChunks.nodes(cap)
    s_l[STMChunks.WHERE] = torch.randn(B, places, 12, device=dev)
    s_l[STMChunks.WHEN] = torch.randn(B, places, 4, device=dev)
    s_l[STMChunks.DEPTH] = torch.tensor([2, 2], device=dev)
    # The vine counts from the head: slot 0 is the older, slot 1 the end.
    s_l[STMChunks.STACK] = F.pad(torch.tensor([[0, 1, -1, -1], [0, 1, -1, -1]], dtype=torch.long, device=dev),
                                 (0, places - cap), value=-1)
    stm = tuple(s_l)

    scope = ChunkJournal.empty_scope(stm[0])
    free_ids = torch.tensor([10, 11, 12, 13], dtype=torch.long, device=dev)
    records = torch.full((B, W, ChunkJournal.RECORD_WIDTH), -1, dtype=torch.long, device=dev)
    full_vals = torch.zeros(B, W, 4 * D + 3, device=dev)
    local_vals = torch.zeros(B, 2, 4 * D + 3, device=dev)
    local_cols = torch.arange(2, device=dev)[None].expand(B, -1)
    cand = torch.randn(B, D, device=dev, requires_grad=True)
    operands = torch.randn(B, 2, D, device=dev, requires_grad=True)
    refs = torch.tensor([[1, 2], [2, 1]], dtype=torch.long, device=dev)
    choice = SimpleNamespace(
        applied=torch.tensor([True, True], device=dev),
        valid=torch.tensor([True, True], device=dev),
        kind=torch.tensor([1, 2], device=dev),
        local_op=torch.tensor([0, 0], device=dev),
        position=torch.tensor([0, 1], device=dev),
        order=torch.tensor([0, 0], device=dev),
        candidate=cand, head_role=None, stack_arity=None, identity=None,
        chunk=None, timeline=None, reference_witness=None, held_refresh=None, held_bind=None,
    )
    next_stm, _, _, _ = journal.apply(
        stm, scope, choice, operands, refs, records, (full_vals, local_vals, local_cols),
        column=torch.tensor([0, 0], dtype=torch.long, device=dev),
        free_ids=free_ids, clause_scope=scope_mod,
    )
    # The head's WHERE[0] + WHEN[0] in [0:16] and cand[:, 16:] in [16:20] are
    # written to the binary rule's new node in row 0 (slot 2, the first free;
    # its head, head_role=1, is the older, slot 0), and in row 1 to the node
    # of the unary at position 1, which read slot 0 and stands in its place
    # with slot 0 under it: the tree is not reduced.
    expected_head_0 = torch.cat((s_l[STMChunks.WHERE][0, 0], s_l[STMChunks.WHEN][0, 0], cand.detach()[0, 16:]), -1)
    expected_head_1 = torch.cat((s_l[STMChunks.WHERE][1, 0], s_l[STMChunks.WHEN][1, 0], cand.detach()[1, 16:]), -1)
    torch.testing.assert_close(next_stm[0][0, 2], expected_head_0)
    unary_node = int(STMChunks.at(next_stm, 1)[1])
    assert next_stm[STMChunks.CHILDREN][1, unary_node].tolist() == [0, -1]
    torch.testing.assert_close(next_stm[0][1, unary_node], expected_head_1)
    next_stm[0].sum().backward()
    # Gradient flows ONLY through tail [16:20] since [0:16] was overwritten by stamped WHERE+WHEN.
    assert cand.grad[:, :16].abs().sum().item() == 0.0
    assert torch.allclose(cand.grad[:, 16:], torch.ones_like(cand.grad[:, 16:]))


def test_suspend_default_device_reentrant_and_optimizer_safe():
    import Models
    import util
    from What import What
    from data import Data

    saved = (torch.get_default_device(), str(util.TheDevice.get()), util.TheCompileBackend, util.TheCompileMode)
    target = "mps" if torch.backends.mps.is_available() and os.environ.get("BASICMODEL_DEVICE") == "mps" else "cpu"
    try:
        util.init_device(target)
        expected_outer = torch.device("cpu") if target == "cpu" else torch.device(target, 0)
        assert torch.get_default_device() == expected_outer

        with util.suspend_default_device():
            assert torch.get_default_device() == torch.device("cpu")
            with util.suspend_default_device():
                util._set_torch_default_device()
                assert torch.get_default_device() == torch.device("cpu")
            assert torch.get_default_device() == torch.device("cpu")
        assert torch.get_default_device() == expected_outer

        util.init_compile_backend("none")
        util.init_config()
        texts = ["hello world hello", "world hello world"]

        def run_with_keep(keep):
            torch.manual_seed(1234)
            util.init_device(target)
            old_keep = os.environ.get("BASICMODEL_KEEP_DEFAULT_DEVICE")
            os.environ["BASICMODEL_KEEP_DEFAULT_DEVICE"] = "1" if keep else "0"
            try:
                model, _ = Models.BaseModel.from_config(str(ROOT / "data/XOR_grammar.xml"), data=Data())
                opt = model.getOptimizer()
                model._optimizer = opt
                model.train()
                data = model.inputSpace.data
                costs = []
                for _ in range(2):
                    with data.runtime_batch(texts):
                        data.has_supervised_outputs = False
                        src = model.inputSpace.prepInput(texts)
                        qs = tuple(What.present(i, split="runtime") for i in range(len(texts)))
                        model.runBatch(
                            train=True, optimizer=opt, batchSize=len(texts), split="runtime",
                            questions=qs, batch_override=(src, torch.empty(len(texts), 0, device=src.device)),
                        )
                    costs.append({k: float(v.detach()) for k, v in model.primary_costs().items()})
                    model.End()
                    model.dispatch_per_row_reset([True] * len(texts))
                return costs
            finally:
                if old_keep is None:
                    os.environ.pop("BASICMODEL_KEEP_DEFAULT_DEVICE", None)
                else:
                    os.environ["BASICMODEL_KEEP_DEFAULT_DEVICE"] = old_keep

        assert run_with_keep(False) == run_with_keep(True)
    finally:
        default_dev, dev_str, backend, mode = saved
        torch.set_default_device(default_dev)
        util.init_device(dev_str)
        util.init_compile_backend(backend)
        util.init_compile_mode(mode)


def test_bounded_seen_rows_keeps_sentence_words_and_top_evidence():
    from SentenceUnderstanding import bounded_seen_rows, primed_selection

    own_rows = torch.tensor([[10, 12, 10, -1], [5, -1, -1, -1]], dtype=torch.long)
    activated = torch.tensor(
        [
            [0, 1, 2, 10, 3, 4, 12, 6, 7, 8],
            [20, 21, 5, 22, 23, 24, 25, -1, -1, -1],
        ],
        dtype=torch.long,
    )
    scores = torch.tensor(
        [
            [0.2, 0.9, 0.4, 9.9, 0.85, 0.1, 8.8, 0.75, 0.3, 0.6],
            [0.5, 0.95, 5.0, 0.2, 0.8, 0.4, 0.7, -torch.inf, -torch.inf, -torch.inf],
        ],
        dtype=torch.float32,
    )
    capacity = 4
    n_rows = 32
    seen = bounded_seen_rows(own_rows, activated, scores, capacity, n_rows)
    assert seen.shape == (2, capacity)
    # Row 0: own distinct rows [10, 12] plus top-2 remaining opened rows by score: 1 (0.9), 3 (0.85).
    assert seen[0].tolist() == [10, 12, 1, 3]
    # Row 1: own row [5] plus top-3 opened rows by score: 21 (0.95), 23 (0.8), 25 (0.7).
    assert seen[1].tolist() == [5, 21, 23, 25]

    heat = torch.zeros((2, n_rows), dtype=torch.float32)
    heat[0, 15] = 4.0
    selected, own = primed_selection(seen, heat, capacity, limit=2)
    assert selected.shape == (2, capacity + 2)
    assert own.shape == (2, capacity + 2)
    assert selected[0, :capacity].tolist() == [10, 12, 1, 3]
    assert selected[0, capacity].item() == 15
    assert selected[0, capacity + 1].item() == -1
    assert own[0].tolist() == [True, True, True, True, False, False]

    # When activated is None or empty, exact fixed width is still returned with -1 padding.
    empty_seen = bounded_seen_rows(own_rows, None, None, capacity, n_rows)
    assert empty_seen.shape == (2, capacity)
    assert empty_seen[0].tolist() == [10, 12, -1, -1]
    assert empty_seen[1].tolist() == [5, -1, -1, -1]


def test_auto_batch_size_scales_with_memory_and_caps_at_one(monkeypatch):
    import xml.etree.ElementTree as ET
    from pathlib import Path
    from BatchSizing import available_device_memory_bytes, resolve_auto_batch_size
    from util import init_config, TheXMLConfig

    init_config(path="data/BasicModel.xml", defaults_path="data/model.xml")
    cfg = TheXMLConfig.data

    # CPU-staged builds under BASICMODEL_DEVICE=mps must still see the MPS limit.
    if torch.backends.mps.is_available():
        monkeypatch.setenv("BASICMODEL_DEVICE", "mps")
        assert available_device_memory_bytes(torch.device("cpu")) == available_device_memory_bytes(torch.device("mps"))
        monkeypatch.delenv("BASICMODEL_DEVICE", raising=False)
    monkeypatch.setenv("BASICMODEL_MEMORY_CAP_BYTES", str(14 * (1024 ** 3)))
    assert resolve_auto_batch_size(cfg, device=torch.device("cpu")) == 1
    monkeypatch.delenv("BASICMODEL_MEMORY_CAP_BYTES", raising=False)

    # Default share=0.5 under 14 GiB cap at W=256 fits only B=1.
    assert resolve_auto_batch_size(cfg, memory_bytes=14 * (1024 ** 3)) == 1
    # Larger 64 GiB memory scales batchSize above 1 proportionally.
    big_bs = resolve_auto_batch_size(cfg, memory_bytes=64 * (1024 ** 3))
    assert big_bs > 1

    # Respects batchMemoryShare and smaller occurrenceCapacity.
    cfg_small_w = {
        **cfg,
        "architecture": {
            **cfg["architecture"],
            "occurrenceCapacity": 16,
            "training": {**cfg["architecture"]["training"], "batchMemoryShare": 0.5},
        },
    }
    assert resolve_auto_batch_size(cfg_small_w, memory_bytes=14 * (1024 ** 3)) > 1

    cfg_quarter = {
        **cfg,
        "architecture": {
            **cfg["architecture"],
            "training": {**cfg["architecture"]["training"], "batchMemoryShare": 0.25},
        },
    }
    assert resolve_auto_batch_size(cfg_quarter, memory_bytes=64 * (1024 ** 3)) < big_bs

    # Explicit positive batchSize passes through untouched.
    cfg_explicit = {
        **cfg,
        "architecture": {
            **cfg["architecture"],
            "training": {**cfg["architecture"]["training"], "batchSize": 12},
        },
    }
    assert resolve_auto_batch_size(cfg_explicit, memory_bytes=14 * (1024 ** 3)) == 12

    # Confirm the large model configs declare <batchSize>0</batchSize>.
    for xml_name in ("BasicModel.xml", "BasicModel_corpus.xml", "BasicModel_answers_tied_benchmark.xml"):
        root = ET.parse(Path("data") / xml_name).getroot()
        assert root.findtext(".//training/batchSize") == "0"


def test_calibrate_batch_size_two_point_slope():
    from BatchSizing import calibrate_batch_size

    fixed = 4 * (1024 ** 3)
    slope = 2 * (1024 ** 3)
    mem_b1 = fixed + slope * 1
    mem_b3 = fixed + slope * 3
    budget = fixed + slope * 6 + 500
    assert calibrate_batch_size(fixed, mem_b1, mem_b3, 1, 3, budget) == 6
    assert calibrate_batch_size(fixed, mem_b1, mem_b3, 1, 3, fixed) == 1


def test_meaning_flags_open_slots_zero_tensor_reads_and_shared_closure_plan(monkeypatch):
    from Meaning import ConceptualMeaning
    from ThoughtReferences import open_slots
    from Layers import SelectedSigma
    from Spaces import ConceptualSpace

    # 1. Constructing ConceptualMeaning from Python mask + reading role_mask_flags / open_slots
    # must perform zero tensor.tolist() / item() / bool() / int() calls on role_mask.
    roles = torch.zeros(3, 4, dtype=torch.float32)
    roles[0] = 1.0
    roles[1] = 0.5
    meaning = ConceptualMeaning(
        roles=roles,
        role_mask=[True, True, False],
        polarity=True,
        role_refs=(('sym', 0), ('sym', 1), None),
        sentence_kind='relation',
    )

    calls = []
    orig_tolist = torch.Tensor.tolist

    def tracked_tolist(self, *a, **kw):
        calls.append(self.shape)
        return orig_tolist(self, *a, **kw)

    monkeypatch.setattr(torch.Tensor, "tolist", tracked_tolist)
    assert meaning.role_mask_flags() == (True, True, False)
    assert open_slots(meaning) == (('referent', 2),)
    # Second call hits cached _open_slots_default without touching role_mask or recomputing.
    assert open_slots(meaning) == (('referent', 2),)
    assert calls == []

    # 2. ConceptualSpace._prepare_closure_plan_host stores the 5-tuple in _closure_plan
    # and eager closure() reuses that exact _closure_plan instead of _closure_plan_cached.
    import Models
    from data import Data
    from Spaces import _concept_alloc_of
    model, _ = Models.BaseModel.from_config(str(ROOT / "data/xor.xml"), data=Data())
    cs = model.conceptualSpaces[0]
    store = _concept_alloc_of(cs).layer()
    cs._prepare_closure_plan_host(torch.device("cpu"))
    first_plan = store.__dict__.get("_closure_plan")
    assert isinstance(first_plan, tuple) and len(first_plan) == 5
    assert "_closure_plan_cached" not in store.__dict__
    rows_t = torch.arange(min(4, int(store.nOutput)), dtype=torch.long)
    active = torch.ones((rows_t.numel(), 1), dtype=torch.bool)
    _ = cs._bind_attended_concepts(active, rows_t)
    assert store.__dict__.get("_closure_plan") is first_plan
    assert "_closure_plan_cached" not in store.__dict__


def test_perceptual_space_owns_sentence_bank_and_lookup_rows():
    import Models
    from BasicPercepts import PerceptBank
    from data import Data

    model, _ = Models.BaseModel.from_config(str(ROOT / "data/xor.xml"), data=Data())
    ps = model.perceptualSpace
    assert ps.sentence_bank() is None
    assert "_sentence_bank" not in model.__dict__
    assert "_sentence_banks" not in model.__dict__

    # Build a synthetic PerceptBank and verify Space lifecycle + PerceptBank.lookup_rows.
    codes = torch.tensor([[1.0, 0.25], [0.5, 0.75]], dtype=torch.float32)
    bank = PerceptBank(
        rows=(2, 5),
        codes=codes,
        span=torch.zeros((1, 2, 2), dtype=torch.long),
        token=torch.zeros((1, 2), dtype=torch.long),
        time=torch.zeros((1, 2), dtype=torch.long),
        table=torch.zeros((1, 2, 4), dtype=torch.float32),
        activity=torch.ones((1, 2), dtype=torch.float32),
        where=torch.zeros((1, 1, 2), dtype=torch.long),
        when=torch.zeros((1, 1, 2), dtype=torch.long),
        width=2,
        identity_width=1,
    )
    ps.set_sentence_bank(bank, sid=3)
    assert ps.sentence_bank() is bank
    assert ps.sentence_bank(3) is bank
    assert "_sentence_bank" not in model.__dict__
    assert "_sentence_banks" not in model.__dict__

    # Direct bank.lookup_rows and BasicPercepts.lookup_rows(..., from_bank=True) read held bank cleanly.
    got = bank.lookup_rows(torch.tensor([5, 2], dtype=torch.long))
    assert torch.allclose(got, torch.tensor([[0.5, 0.75], [1.0, 0.25]], dtype=torch.float32))
    got_bp = ps.basic_percepts.lookup_rows(torch.tensor([5, 2], dtype=torch.long), from_bank=True)
    assert torch.allclose(got_bp, got)

    # Missing row under bank lookup / from_bank=True must fail loudly (no fallback).
    with pytest.raises(ValueError, match="missing basic percept in sentence bank"):
        bank.lookup_rows(torch.tensor([99], dtype=torch.long))
    with pytest.raises(ValueError, match="missing basic percept in sentence bank"):
        ps.basic_percepts.lookup_rows(torch.tensor([99], dtype=torch.long), from_bank=True)

    # Default from_bank=False resolves inventory/dictionary rows outside the held sentence bank.
    if len(ps.basic_percepts.index):
        inv_got = ps.basic_percepts.lookup_rows(torch.tensor([0], dtype=torch.long))
        assert inv_got.shape == (1, ps.basic_percepts.width)

    ps.release_sentence_banks()
    assert ps.sentence_bank() is None
    assert ps.sentence_bank(3) is None
    with pytest.raises(ValueError, match="no active sentence percept bank"):
        ps.basic_percepts.lookup_rows(torch.tensor([2], dtype=torch.long), from_bank=True)


def test_step3_open_look_shared_and_unsupervised_finish_skips_trial_state(tmp_path, monkeypatch):
    import SentenceLooks
    import WalkTrials
    import WholePaths
    import util
    from test_compiled_word_chunk import _tiny_canonical_model

    monkeypatch.setattr(util, 'TheCompileBackend', 'none')
    model = _tiny_canonical_model(
        tmp_path, monkeypatch, word_buckets='8', input_width=32,
        concept_rows=32, training_overrides={'reconstructionPlacement': 'eager'},
        architecture_overrides={'explorePaths': 1, 'omissionTarget': 1},
    )
    model._tensor_peer_while_eager = True
    model.inputSpace.data.has_supervised_outputs = False

    open_mapped_calls = []
    orig_mapped_look = SentenceLooks.mapped_look

    def tracked_mapped_look(*args, **kwargs):
        if kwargs.get('open', False):
            open_mapped_calls.append(True)
        return orig_mapped_look(*args, **kwargs)

    in_finish = [0]
    finished_paths = []
    orig_finish = WholePaths.finish

    def tracked_finish(*args, **kwargs):
        in_finish[0] += 1
        try:
            result = orig_finish(*args, **kwargs)
            finished_paths.append(result)
            return result
        finally:
            in_finish[0] -= 1

    trial_state_inits_in_finish = []
    orig_trial_init = WalkTrials.ThoughtTrialState.__init__

    def tracked_trial_init(self, *args, **kwargs):
        if in_finish[0] > 0:
            trial_state_inits_in_finish.append(True)
        return orig_trial_init(self, *args, **kwargs)

    monkeypatch.setattr(SentenceLooks, 'mapped_look', tracked_mapped_look)
    monkeypatch.setattr(WholePaths, 'finish', tracked_finish)
    monkeypatch.setattr(WalkTrials.ThoughtTrialState, '__init__', tracked_trial_init)
    try:
        source = model.inputSpace.prepInput(['alpha gamma'])
        model.runBatch(
            train=True, optimizer=model.getOptimizer(lr=.003), batchSize=1,
            batch_override=(source, torch.empty(1, 0)),
        )
        # Look zero mapped_look(open=True) runs at most once per sentence (shared via prior.open_look).
        assert len(open_mapped_calls) <= 1
        # Unsupervised sentence paths skip ThoughtTrialState snapshots inside WholePaths.finish.
        assert trial_state_inits_in_finish == []
        assert finished_paths and all(path.effects is None for path in finished_paths)
    finally:
        model.End()
        model.symbolSpace.soft_reset()


def test_step3_output_only_walks_each_explore_path_as_the_first(monkeypatch):
    from types import SimpleNamespace
    import SentenceCredit
    import WalkTrials
    import WholePaths
    from Output import AnswerConstruction, AnswerDerivation

    class FakeModel:
        def __init__(self):
            self.explore_paths = 2
            self.training = True
            self.when_time = torch.tensor(1, dtype=torch.long)
            self._kept_path_output = None
            self._kept_path_output_actions = None
            self._last_output_walk_trace = None
            self.languageSpace = SimpleNamespace(
                _tree_layer=lambda _i: SimpleNamespace(exploration_fraction=0.5, exploration_temperature=1.0),
                _generate_binary_ops=(),
                _generate_unary_ops=(),
                generate_policy_logits=lambda top, features=None: torch.zeros((top.shape[0], 3), requires_grad=True),
                choose_generate=lambda logits, return_logits=True: (logits.argmax(-1), logits),
            )
            self.errors = SimpleNamespace(added=[], add=lambda *a, **kw: self.errors.added.append((a, kw)))
            self.symbolSpace = SimpleNamespace(ltm_store=None)
            self.conceptualSpace = None
            self._when_calls = []
            self.reverse_batches = []

        def _what_memory(self):
            return None

        def present(self):
            return int(self.when_time)

        def set_present(self, clock):
            self.when_time.copy_(clock)

        def _concept_owner(self):
            return None

        def resolveAnswer(self, understanding, questions):
            return AnswerDerivation(
                answer_symbol=torch.zeros(2, 4),
                questions=tuple(questions),
                row_sources=('identity', 'identity'),
                sentence_states=(None, None),
                answer_meanings=((), ()),
            )

        def reverseOutput(self, understanding, derivation, *, score=None, _walk_options=None, field=None):
            B = len(derivation.questions)
            self.reverse_batches.append(B)
            self.when_time = self.when_time + 1
            actual = torch.arange(B, dtype=torch.float32, requires_grad=True)[:, None] + (
                0.0 if _walk_options and 'departure' not in _walk_options else 0.5
            )
            # 3-step trace, all active and eligible on steps 0..1
            actions = torch.zeros(B, 3, dtype=torch.long)
            eligible = torch.ones(B, 3, dtype=torch.bool)
            tops = torch.zeros(B, 3, 4)
            features = torch.zeros(B, 3, 3, 9)
            features[..., -1] = 1.0
            self._last_output_walk_trace = (
                actions, eligible, torch.zeros(B, dtype=torch.bool),
                torch.zeros(B, 3), features, None, features, tops,
            )
            return AnswerConstruction(
                actual=actual,
                derivation=derivation,
                concepts=torch.zeros(B, 2, 4),
                percepts=torch.zeros(B, 2, 4),
                surface=actual,
                texts=tuple(f't{i}' for i in range(B)),
            )

    from Understanding import Understanding
    model = FakeModel()
    understanding = Understanding(
        conceptual_state=torch.zeros(2, 4),
        sentence_states=(),
        sentence_records=(),
        perceptual_context=None,
    )
    monkeypatch.setattr(WalkTrials, 'ThoughtTrialState', type(
        'StubTrialState', (), {
            '__init__': lambda self, m: setattr(self, 'clock', m.when_time.clone()) or setattr(self, 'saved', [(m, {}, ())]),
            'restore': lambda self, **kw: None,
            'keep': classmethod(lambda cls, states, winners: None),
        },
    ))
    monkeypatch.setattr(WholePaths, 'keep_output', lambda m, paths, winner, sid: setattr(m, '_kept_path_output', paths[int(winner[0])].construction))
    monkeypatch.setattr(SentenceCredit, 'policy_objective', lambda *a, **kw: 'output', raising=False)
    import ObjectiveOwnership
    monkeypatch.setattr(ObjectiveOwnership, 'policy_objective', lambda *a, **kw: 'output')

    res = WholePaths.output_only(model, understanding, (0, 1), score=lambda c: c.actual.sum(-1))
    assert res is not None
    # Every path is walked by the same process, each its own walk of the
    # batch's rows from the entry state; its effects are the state it left.
    assert model.reverse_batches == [2, 2, 2]
    added_names = [a[0] for a, _ in model.errors.added]
    assert added_names.count('answer') >= 1
    assert added_names.count('output.walk_credit') == 2


@pytest.mark.usefixtures('taught_models')
def test_step4_cross_brick_memory_carries_across_successive_bricks(tmp_path, monkeypatch, eager_reading):
    """Across single-sentence bricks with hard_eos=[False], MTM, LTM, STM, and
    discourse situation_references update at brick end and carry into Brick 2's
    reference bank until hard_eos=[True].
    """
    from test_meronomy_ladder import _build_ladder_variant
    from reading_fixtures import force_absolute_reading, read_in_source_order
    from nomination_fixtures import nominated_sentences
    from data import SentenceStreamDataset
    import util

    monkeypatch.setattr(util, 'TheCompileBackend', 'none')
    # Take sum on the two numerical bricks. On this ladder an untaught
    # chooser can spend its rounds on non or null after the first word.
    model = _build_ladder_variant(tmp_path, 'step4_cross_brick', [
        ('</grammar>', '</grammar><rulesAvailable>attend push symbolize interpret sum</rulesAvailable>'),
        ('<architecture>', '<architecture><ltmConsolidation>true</ltmConsolidation>'),
        ('<occurrenceCapacity>8</occurrenceCapacity>', '<occurrenceCapacity>16</occurrenceCapacity>'),
    ])
    model._tensor_peer_while_eager = True
    model._chart_compose_per_word = lambda: None
    model._install_unit_span_fn()
    model.inputSpace.data.has_supervised_outputs = False
    read_in_source_order(model, monkeypatch)
    # The loop takes the grammar's rounds (item 1.4, step 4 iii): each is
    # supplied, one rule after each look and one at the close, so that the
    # sentence composes whatever the untaught chooser's scores.
    from reading_fixtures import take_offered_rules
    take_offered_rules(model, monkeypatch)
    force_absolute_reading(model)
    try:
        nominated_sentences(model, ['1 plus 2', '3 plus 4'])
        optimizer = model.getOptimizer(lr=1e-4)
        discourse = model.symbolSpace.expectation
        store = model.symbolSpace.ltm_store
        ltm_before = len(store)

        observed_refs = []
        orig_bank = model._sentence_reference_bank

        def spy_bank(active, like):
            bank = orig_bank(active, like)
            observed_refs.append(int(bank.valid[0].sum().item()))
            return bank

        monkeypatch.setattr(model, '_sentence_reference_bank', spy_bank)

        # Brick 1: non-final sentence (hard_eos=[False])
        raw1 = model.inputSpace.prepInput(['1 plus 2'])
        model.runBatch(
            train=True, batchSize=1, optimizer=optimizer, split='runtime',
            source_rows=[[0]], batch_override=(raw1, torch.zeros(1, 1, 0)),
        )
        refs_after_brick1 = len(discourse.situation_references(0))
        ltm_after_brick1 = len(store)
        stm_norm_after_brick1 = float(model.conceptualSpace.stm._live_buffer[0].abs().sum().item())
        assert refs_after_brick1 == 1
        assert ltm_after_brick1 > ltm_before
        assert stm_norm_after_brick1 > 0.0

        model.flush_word_buffers()
        model.dispatch_sentence_soft_reset([False])
        model.dispatch_per_row_reset([False])
        model.dispatch_soft_reset()
        model.post_tick_compact()
        assert len(discourse.situation_references(0)) == 1
        assert len(store) == ltm_after_brick1

        # Brick 2: sees Brick 1's referent in _sentence_reference_bank
        observed_refs.clear()
        raw2 = model.inputSpace.prepInput(['3 plus 4'])
        model.runBatch(
            train=True, batchSize=1, optimizer=optimizer, split='runtime',
            source_rows=[[1]], batch_override=(raw2, torch.zeros(1, 1, 0)),
        )
        assert len(discourse.situation_references(0)) == 2
        assert len(store) > ltm_after_brick1
        assert any(count >= 1 for count in observed_refs), f"Brick 2 bank never saw Brick 1 referent: {observed_refs}"

        # Hard EOS at document end clears discourse chain
        model.flush_word_buffers()
        model.dispatch_sentence_soft_reset([True])
        model.dispatch_per_row_reset([True])
        model.dispatch_soft_reset()
        model.post_tick_compact()
        assert len(discourse.situation_references(0)) == 0

        # Also verify runEpoch on a 2-sentence 1-document stream runs 2 bricks without hard reset in between
        soft_calls = []
        orig_soft = model.dispatch_sentence_soft_reset

        def spy_soft(hard_eos=None):
            soft_calls.append(list(hard_eos) if hard_eos is not None else None)
            return orig_soft(hard_eos)

        monkeypatch.setattr(model, 'dispatch_sentence_soft_reset', spy_soft)
        stream = SentenceStreamDataset(['1 plus 2', '3 plus 4'], 1, document_ids=[0, 0])
        monkeypatch.setattr(model.inputSpace.data, 'data_loader', lambda **_kw: SimpleNamespace(dataset=stream))
        model.runEpoch(optimizer, batchSize=1, split='train')
        assert soft_calls == [[False], [True]], f"unexpected hard_eos sequence: {soft_calls}"
        assert len(discourse.situation_references(0)) == 0
    finally:
        model.End()
        model.symbolSpace.soft_reset()
        torch._dynamo.reset()


def test_step4_no_packed_sentence_or_saved_hooks():
    """Verify packSentences, packed cursor/masks, and saved_tensors_hooks are removed."""
    import inspect
    import SentenceCompose
    from Models import BasicModel
    from Spaces import InputSpace
    from data import SentenceStreamDataset

    for rel in ('data/model.xml', 'data/model.xsd', 'data/BasicModel.xml'):
        text = (ROOT / rel).read_text(encoding='utf-8')
        assert 'packSentences' not in text, f'packSentences found in {rel}'

    assert not hasattr(SentenceCompose, 'saved_sentence_values')
    assert not hasattr(InputSpace, 'prepPackedInput')
    assert not hasattr(SentenceStreamDataset, 'next_packed_tick')
    assert not hasattr(SentenceStreamDataset, 'packed_done')
    assert not hasattr(BasicModel, 'dispatch_packed_soft_reset')
    src = inspect.getsource(BasicModel._choose_selected_thought_action)
    assert 'saved_tensors_hooks' not in src


def test_step4_sentence_boundary_detached_avoids_conceptual_field_clone():
    """SentenceBoundary.detached and released must not re-clone ConceptualField tensors."""
    import SentenceBoundary
    from Understanding import ConceptualField

    ids = torch.tensor([1, 2])
    base_evidence = torch.randn(2, 1, 4, 2, requires_grad=True)
    base_primed = torch.randn(2, 1, 4, 2, requires_grad=True)
    cf = ConceptualField(
        ids,
        base_evidence * 1.0,
        torch.zeros(1, 2, 2),
        torch.zeros(1, 2, 2),
        None,
        primed=base_primed * 1.0,
    )
    assert cf.evidence.grad_fn is not None and cf.primed.grad_fn is not None

    d_cf = SentenceBoundary.detached(cf)
    assert d_cf.evidence.grad_fn is None and d_cf.primed.grad_fn is None
    assert d_cf.evidence.data_ptr() == cf.evidence.data_ptr()
    assert d_cf.primed.data_ptr() == cf.primed.data_ptr()

    r_cf = SentenceBoundary.released(cf)
    assert r_cf.evidence.grad_fn is None and r_cf.primed.grad_fn is None
    assert r_cf.evidence.data_ptr() == cf.evidence.data_ptr()
    assert r_cf.primed.data_ptr() == cf.primed.data_ptr()

    # Already detached ConceptualField is returned unchanged by released().
    assert SentenceBoundary.released(r_cf) is r_cf


def test_step5_runtime_brick_width_varies_with_longest_row(tmp_path, monkeypatch):
    """Step 5: brick width W matches longest row at runtime, not occurrenceCapacity."""
    from PrependedSymbols import lookup_view
    from taught_cut import taught
    from test_meronomy_ladder import _build_ladder_variant
    import util

    monkeypatch.setattr(util, 'TheCompileBackend', 'none')
    model = taught(lambda: _build_ladder_variant(tmp_path, 'step5_runtime_w', [
        ('<occurrenceCapacity>8</occurrenceCapacity>', '<occurrenceCapacity>16</occurrenceCapacity>'),
    ]))
    model._install_unit_span_fn()
    optimizer = model.getOptimizer(lr=1e-4)

    for text, expected_w in (('one two', 3), ('one two three four five', 9)):
        sub = model.inputSpace.prepInput([text])
        model.runBatch(train=True, optimizer=optimizer, batchSize=1,
                       batch_override=(sub, torch.empty(1, 0)))
        assert int(model.inputSpace._occurrence_width) == expected_w
        assert tuple(model.inputSpace._ar_embedded_N.shape[:2]) == (1, expected_w)
        assert tuple(model.inputSpace._word_active_mask.shape) == (1, expected_w)
        assert tuple(lookup_view(model.inputSpace, 'lookup_rows').shape) == (1, 2 * expected_w)
        model.flush_word_buffers()
        model.dispatch_sentence_soft_reset([True])
        model.dispatch_per_row_reset([True])
        model.dispatch_soft_reset()
        model.post_tick_compact()
    model.End()


def test_step5_occurrence_capacity_power_of_two_and_over_capacity(tmp_path, monkeypatch):
    """Step 5: occurrenceCapacity must be a power of two and rejects words+pixels > cap."""
    import xml.etree.ElementTree as ET
    import Models
    from Spaces import SentenceTooLong
    from data import TheData
    from test_meronomy_ladder import _build_ladder_variant

    # Non-power-of-two occurrenceCapacity is rejected at construction.
    tree = ET.parse(ROOT / 'data' / 'MM_ladder.xml')
    tree.getroot().find('./architecture/occurrenceCapacity').text = '12'
    bad_cfg = tmp_path / 'bad_occ.xml'
    tree.write(bad_cfg, encoding='unicode')
    Models.init_config(path=str(bad_cfg), defaults_path=str(ROOT / 'data' / 'model.xml'))
    TheData.load('math', dat=Models.BaseModel.load_config(str(bad_cfg))['architecture']['data'])
    with pytest.raises(ValueError, match='power of two'):
        Models.BaseModel.from_config(str(bad_cfg), data=TheData)

    # Words + scene pixels exceeding occurrenceCapacity raise SentenceTooLong.
    model = _build_ladder_variant(tmp_path, 'step5_over_cap', [])
    assert int(model.occurrence_capacity) == 8
    sub = model.inputSpace.prepInput(['one two three'])
    in_sub, _ = model.inputSpace.forward(sub)
    saved_scenes = model.inputSpace._scenes
    try:
        model.inputSpace._scenes = [[(0, 0, 0, 1.0)] * 8]  # >= 1 word unit + 8 pixels >= 9 > 8
        with pytest.raises(SentenceTooLong, match='rather than clipping'):
            model.inputSpace.select_occurrence_width(in_sub, int(model.occurrence_capacity))
    finally:
        model.inputSpace._scenes = saved_scenes
    model.End()


def test_step5_unified_percept_bank_holds_text_and_scene(tmp_path, monkeypatch):
    """Step 5: scene occurrences join the one sentence PerceptBank in perceptualSpace."""
    import ImagePercepts
    from test_item16_scene_field import Opening, scene_model, present
    from reading_fixtures import use_eager_reading

    assert not hasattr(ImagePercepts, 'image_bank')
    assert not hasattr(ImagePercepts, 'joined')
    model = scene_model(tmp_path, monkeypatch)
    use_eager_reading(monkeypatch)
    try:
        scene = [[1, 2, 0, 200], [2, 2, 0, 200]]
        row = dict(text='three is black', scene=scene)
        for _ in range(model._concept_owner().concept_mint_count + 1):
            present(model, [row])
        captured = []
        Opening(monkeypatch, during=lambda m, e, f, r: captured.append(m.perceptualSpace.sentence_bank(0)))
        present(model, [row], train=False)
        assert len(captured) == 1
        bank = captured[0]
        assert bank is not None
        assert bank.image_offset is not None
        O_text, K_text, R_text = bank.image_offset
        assert O_text > 0 and bank.token.shape[1] > O_text
        assert bank.where.shape[1] > K_text
        assert bank.values is not None and (bank.values[:, :O_text] == 0).all()
        assert (bank.values[:, O_text:] > 0).any()
        from RequestRead import place_axes
        from SentenceLooks import look_place
        basic = model._concept_owner().basic_percepts
        focus = torch.tensor([O_text], device=bank.span.device)
        at_pixel = torch.zeros_like(bank.activity)
        at_pixel[:, O_text] = 1.
        wide = basic.read_bank(bank, at_pixel)
        narrow = basic.read_bank(bank, at_pixel, fixation=focus)
        torch.testing.assert_close(narrow.where, bank.span[:, O_text:O_text+1])
        torch.testing.assert_close(narrow.values[:, 0, 0], wide.events[:, 0, O_text])
        assert narrow.values[..., 0].amax() > 0
        assert place_axes(bank)[0][0][:, O_text:].abs().any()
        torch.testing.assert_close(model.where_registry.decode(look_place(bank, at_pixel)),
                                   bank.span[:, O_text, 0])
        occ, lanes = ImagePercepts.relations(bank)
        assert occ.shape[1] >= 2 and lanes.numel() > 0
    finally:
        model.End()


def test_step5_selected_sigma_compact_matches_dense_and_gradients():
    """Step 5: compact SelectedSigma forward and gradients match dense LDU reference."""
    from Layers import NotLayer, SelectedSigma, lane_coefficients, counted_lanes, signed_lanes

    def _dense_ref(sigma, values, inputs, rows, *, stream_rows=False, paired=False, reduce_lanes=False, piles=False):
        device = values.device
        ins_t = torch.as_tensor(inputs, dtype=torch.long, device=device).reshape(-1)
        P = values.shape[0]
        at = torch.where((ins_t >= 0) & (ins_t < sigma.nInput), ins_t, sigma.nInput)
        found = ins_t.new_full((sigma.nInput + 1,), P).scatter_reduce(
            0, at, torch.arange(P, device=device), 'amin')[:sigma.nInput]
        x = values.index_select(0, found.clamp(max=P - 1))
        x = torch.where((found < P).reshape(-1, *([1] * (values.ndim - 1))), x, x.new_zeros(()))
        if sigma.floating:
            owners = sigma.owners().to(device)
            s = x.index_select(0, owners.clamp(0, sigma.nInput - 1))
            s = torch.where((owners >= 0).reshape(-1, *([1] * (x.ndim - 1))), s, s.new_zeros(()))
        else:
            s = x
        trailing = x.shape[1:]
        if piles:
            direct, lower, upper, diagonal, pairs, group, *_ = sigma._pile_layout()
            factors = sigma._factors()
            terms = torch.cat(((factors * sigma._scales(factors))[direct],
                               factors[lower] * sigma._every_d(factors)[diagonal - sigma.nSymbols] * factors[upper]))
            zero = factors.new_zeros(len(pairs))
            positive = zero.index_add(0, group, terms)
            adjustment = zero.index_add(0, group[:len(direct)], sigma.contrary_adjustment()[direct])
            read = s.index_select(0, pairs[:, 0])
            weights = lane_coefficients(positive, adjustment).to(read).reshape(
                len(pairs), *([1] * (read.ndim - 2)), 2)
            y = s.new_zeros(sigma.nOutput, *s.shape[1:]).index_add(0, pairs[:, 1], counted_lanes(read, weights))
        else:
            signed = NotLayer.difference(s) if reduce_lanes else s
            against = s[..., 1] if reduce_lanes else (-s).clamp_min(0)
            reduced = sigma.up(signed.reshape(sigma.nSymbols, -1)).reshape(sigma.nOutput, *signed.shape[1:])
            sources = sigma.symbol_list().flatten()
            contrary = against.index_select(0, sources.clamp_min(0))
            weight = torch.where(sources >= 0, sigma.contrary_adjustment(), 0.).to(against)
            y = reduced.index_add(0, sigma.entry_row, contrary * weight.reshape(-1, *([1] * (contrary.ndim - 1))))
        rows_t = torch.as_tensor(rows, dtype=torch.long)
        live = (rows_t >= 0) & (rows_t < sigma.nOutput)
        r = rows_t.clamp(0, sigma.nOutput - 1)
        sums = y[r, torch.arange(rows_t.shape[1])[None]] if stream_rows else y.index_select(0, r)
        sums = torch.where(live.reshape(*live.shape, *([1] * (sums.ndim - live.ndim))), sums, sums.new_zeros(()))
        if piles:
            out = sigma.negation.from_sums(sums, nonlinear=sigma.nonlinear)
            return out if paired else out[..., 0]
        act = torch.tanh(sums) if sigma.nonlinear else sums.clamp(-1., 1.)
        return signed_lanes(act) if reduce_lanes else act

    for floating in (False, True):
        n_sym, n_in, n_out, K = 12, 6, 4, 3
        sigma = SelectedSigma(n_in, n_out, K, nonlinear=True, symbols=(n_sym if floating else None))
        if floating:
            owners = torch.tensor([0, 1, 2, 3, 4, 5, 0, -1, 2, 1, 5, 4], dtype=torch.long)
            sigma.owners = lambda o=owners: o
        # Configure table/held to hit DIAGONAL, TWIN, UPPER, LOWER, and NONE together.
        # Row 2 holds sym 0; row 0 holds sym 1; row 1 & 3 hold -1.
        table = torch.tensor([
            [1, 0, n_sym + 0],   # LOWER on sym 0 (slot 12+2=14 > target 12+0=12)
            [-1, -1, -1],
            [0, 1, n_sym + 0],   # DIAGONAL on sym 0, TWIN on n_sym + 0
            [0, n_sym + 1, 2],   # UPPER on sym 0 (14 < 15) and sym 1 (12 < 15)
        ], dtype=torch.long)
        held = torch.tensor([1, -1, 0, -1], dtype=torch.long)
        with torch.no_grad():
            sigma.load_lists(
                table,
                torch.linspace(1.1, 2.3, n_out * K),
                held,
                torch.linspace(0.05, 0.45, n_out * K * 2).reshape(n_out * K, 2),
            )
        assert sigma.depth_lower > 0 and sigma.depth_upper > 0 and sigma._twins

        for scale in (1.0, 0.0):
            sigma.negation.scale = scale
            # Non-streamed paired [P, 2, 2] on [0, 3, -1, 1]
            v1 = torch.rand(4, 3, 2, requires_grad=True)
            v1_ref = v1.detach().clone().requires_grad_(True)
            ins = torch.tensor([2, 0, 5, 1])
            rows_1 = torch.tensor([0, 3, -1, 1])
            got1 = sigma(v1, ins, rows_1, paired=True)
            ref1 = _dense_ref(sigma, v1_ref, ins, rows_1, paired=True,
                              reduce_lanes=bool(scale), piles=(not scale))
            torch.testing.assert_close(got1, ref1, atol=1e-5, rtol=1e-5)
            g_got = torch.autograd.grad(got1.sum(), (v1, sigma.value, sigma.contrary), allow_unused=True)
            g_ref = torch.autograd.grad(ref1.sum(), (v1_ref, sigma.value, sigma.contrary), allow_unused=True)
            for a, b in zip(g_got, g_ref, strict=True):
                torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-5)

            # Streamed paired [P, B, L, 2] on rows[R, B]
            v2 = torch.rand(5, 2, 3, 2, requires_grad=True)
            v2_ref = v2.detach().clone().requires_grad_(True)
            ins2 = torch.tensor([1, 0, 4, 2, 5])
            rows_2 = torch.tensor([[3, 0], [-1, 2]])
            got2 = sigma(v2, ins2, rows_2, stream_rows=True, paired=True)
            ref2 = _dense_ref(sigma, v2_ref, ins2, rows_2, stream_rows=True, paired=True,
                              reduce_lanes=bool(scale), piles=(not scale))
            torch.testing.assert_close(got2, ref2, atol=1e-5, rtol=1e-5)
            g_got2 = torch.autograd.grad(got2.sum(), (v2, sigma.value, sigma.contrary), allow_unused=True)
            g_ref2 = torch.autograd.grad(ref2.sum(), (v2_ref, sigma.value, sigma.contrary), allow_unused=True)
            for a, b in zip(g_got2, g_ref2, strict=True):
                torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-5)


def test_step5_concept_store_observe_and_column_lanes_at_parity():
    """Step 5: column_lanes_at, column_magnitudes, and sparse ConceptStore._observe match dense."""
    from Layers import NotLayer
    from test_cs_sparse_weights import _cs, _mint_row
    from symbol_fixtures import weigh

    cs = _cs(nS=16, order=3)
    store = cs._concept_allocator.layer(0)
    ids = [cs.new_concept() for _ in range(5)]
    rows = [_mint_row(cs, order, cid) for order, cid in zip((0, 1, 1, 2, 2), ids)]
    word, cats, dogs, green, other = rows
    weigh(cs, cs.add_concept_edge(cats, word), 0.7, negated=True)
    weigh(cs, cs.add_concept_edge(green, cats), 0.6)
    store.symbol_table.admit(cats, ids[2], 1.0)
    store._delayed_columns = True

    addresses = torch.tensor([[word, cats, dogs, green, other],
                              [cats, word, -1, green, other]]).T.contiguous()
    S, B = addresses.shape
    field = torch.rand(S, B, 4, 2, requires_grad=True)
    delayed = torch.rand(store.nOutput, B, 2, requires_grad=True)

    # 1. column_lanes_at parity with dense _field_by_row + column_lanes.
    lanes_dense = cs._field_by_row(field, addresses, int(store.nOutput))
    dense_cols = store.column_lanes(lanes_dense, delayed)
    cols = torch.tensor([word, cats, dogs, store.bias_column(), store.delayed_column(cats)], dtype=torch.long)
    sub_cols = store.column_lanes_at(cols, field, addresses, delayed)
    torch.testing.assert_close(sub_cols, dense_cols.index_select(0, cols), atol=1e-6, rtol=1e-6)
    g_sub = torch.autograd.grad(sub_cols.sum(), (field, delayed), allow_unused=True)
    g_den = torch.autograd.grad(dense_cols.index_select(0, cols).sum(), (field, delayed), allow_unused=True)
    for a, b in zip(g_sub, g_den, strict=True):
        torch.testing.assert_close(a, b, atol=1e-6, rtol=1e-6)

    # 2. column_magnitudes parity for both reduce_lanes=True and reduce_lanes=False.
    for reduce_lanes in (False, True):
        expected_v = NotLayer.difference(dense_cols.detach()) if reduce_lanes else dense_cols.detach()
        expected_mag = expected_v.abs().reshape(store.nInput, B, -1).sum(-1)
        got_mag = store.column_magnitudes(field, addresses, delayed, reduce_lanes=reduce_lanes)
        torch.testing.assert_close(got_mag, expected_mag, atol=1e-5, rtol=1e-5)

    # 3. Sparse ConceptStore._observe matches dense tensor inputs and skips sizes == 0.
    order = 1
    sigma = store.order_sigma(order)
    local_rows = torch.tensor([[cats - store.order_start(order), 0], [0, -1]], dtype=torch.long)
    sums = torch.tensor([[[0.5]], [[0.0]], [[0.0]], [[0.0]]])[:2].expand(2, B, 1).clone()
    sums[0, 1] = 0.0
    sums[1, :] = 0.0
    ev_before = store.evidence.clone()
    store.wiring._reads.clear()

    # Zero-sum call must be a fast no-op.
    store._observe(order, sigma, lambda: dense_cols.detach().abs().reshape(store.nInput, B, -1).sum(-1),
                   None, local_rows, torch.zeros_like(sums))
    assert torch.equal(store.evidence, ev_before)
    assert not store.wiring._reads

    # Nonzero call: callable(values) + symbols=None vs dense (values, symbols).
    store.evidence.copy_(ev_before)
    dense_v = NotLayer.difference(dense_cols.detach())
    dense_s = NotLayer.difference(sigma._observed(dense_cols.detach(), torch.arange(sigma.nInput))[1])
    store._observe(order, sigma, dense_v, dense_s, local_rows, sums)
    ev_dense = store.evidence.clone()
    reads_dense = [(c.clone(), s.clone(), w.clone()) for c, s, w in store.wiring._reads]

    store.evidence.copy_(ev_before)
    store.wiring._reads.clear()
    store._observe(
        order, sigma,
        lambda: store.column_magnitudes(field, addresses, delayed, reduce_lanes=True),
        None, local_rows, sums,
    )
    ev_sparse = store.evidence.clone()
    reads_sparse = store.wiring._reads
    torch.testing.assert_close(ev_sparse, ev_dense, atol=1e-5, rtol=1e-5)
    assert len(reads_sparse) == len(reads_dense) == 1
    for a, b in zip(reads_sparse[0], reads_dense[0], strict=True):
        torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-5)

    # 4. Unmade delayed columns stay -1 in column_concepts (nan owner position); made ones resolve.
    from Layers import ConceptStore
    sq = ConceptStore.square(8, symbols=8, delayed=True, blocks=(4, 4))
    sq.symbol_table.principal(0, 10)
    col_c = sq.column_concepts()
    col_o = sq.column_orders()
    pos = sq.owner_positions()
    assert int(col_c[0]) == 0 and int(col_c[sq.delayed_column(0)]) == 0
    assert int(col_c[5]) == -1 and int(col_c[sq.delayed_column(5)]) == -1
    assert bool(torch.isnan(pos[sq.delayed_column(5)]).all())
    assert int(col_o[0]) == sq.row_order(0) and int(col_o[5]) == -1


def test_step5_compact_back_rows_and_salience_above_parity():
    """Step 5: compact SelectedSigma.back_rows and Salience.above match dense reference."""
    import Salience
    from Layers import SelectedSigma, NotLayer, signed_lanes, bounded_atanh, EPS_LOG
    from test_cs_sparse_weights import _cs, _mint_row
    from symbol_fixtures import weigh

    torch.manual_seed(0)

    # 1. SelectedSigma.back_rows parity (forward + gradients, with and without known + duplicates)
    for floating in (False, True):
        n_sym, n_in, n_out, K = 12, 6, 4, 3
        sigma = SelectedSigma(n_in, n_out, K, nonlinear=True, symbols=(n_sym if floating else None))
        if floating:
            owners = torch.tensor([0, 1, 2, 3, 4, 5, 0, -1, 2, 1, 5, 4], dtype=torch.long)
            sigma.owners = lambda o=owners: o
        table = torch.tensor([
            [1, 0, n_sym + 0],   # LOWER on sym 0
            [-1, -1, -1],
            [0, 1, n_sym + 0],   # DIAGONAL on sym 0, TWIN on n_sym + 0
            [0, n_sym + 1, 2],   # UPPER on sym 0 & sym 1
        ], dtype=torch.long)
        held = torch.tensor([1, -1, 0, -1], dtype=torch.long)
        with torch.no_grad():
            sigma.load_lists(
                table,
                torch.linspace(1.1, 2.3, n_out * K),
                held,
                torch.zeros(n_out * K, 2),
            )

        def _dense_back_rows(a, ins, known=None):
            A = a.reshape(sigma.nOutput, -1)
            if known is not None:
                vals, at = known
                at_t = torch.as_tensor(at, dtype=torch.long, device=A.device).reshape(-1)
                A = A - sigma._read(vals.reshape(len(at_t), -1).to(A), at_t, torch.arange(sigma.nOutput, device=A.device))
            return sigma.to_inputs(sigma.back(A), ins).reshape(len(ins), *a.shape[1:])

        a = torch.rand(n_out, 2, 3, requires_grad=True)
        a_ref = a.detach().clone().requires_grad_(True)
        ins = torch.tensor([5, 0, -1, 1, 2])
        kv = torch.rand(3, 2, 3, requires_grad=True)
        kv_ref = kv.detach().clone().requires_grad_(True)
        kat = torch.tensor([0, 0, 2], dtype=torch.long)  # duplicate index 0 takes first place (matches _read)

        got = sigma.back_rows(a, ins, known=(kv, kat))
        ref = _dense_back_rows(a_ref, ins, known=(kv_ref, kat))
        torch.testing.assert_close(got, ref, atol=1e-5, rtol=1e-5)
        for g1, g2 in zip(
            torch.autograd.grad(got.sum(), (a, kv, sigma.value), allow_unused=True),
            torch.autograd.grad(ref.sum(), (a_ref, kv_ref, sigma.value), allow_unused=True),
            strict=True,
        ):
            torch.testing.assert_close(g1, g2, atol=1e-5, rtol=1e-5)

    # 2. Salience.above parity with dense loop (covered=True and charted=False/True)
    cs = _cs(nS=16, order=3)
    store = cs._concept_allocator.layer(0)
    ids = [cs.new_concept() for _ in range(5)]
    word, cats, dogs, green, other = [_mint_row(cs, order, cid) for order, cid in zip((0, 1, 1, 2, 2), ids)]
    weigh(cs, cs.add_concept_edge(cats, word), 0.7, negated=True)
    weigh(cs, cs.add_concept_edge(green, cats), 0.6)
    store.symbol_table.admit(cats, ids[2], 1.0)

    def _dense_above(owner, concepts, *, charted=False):
        st = owner._concept_allocator.layer(0)
        values = torch.where(concepts >= 0, concepts, 0.)
        B = values.shape[1]
        N = st.nOutput
        columns = torch.arange(st.nInput)
        room = st._room
        symbols = torch.arange(room)
        pi = st.symbol_table.pi
        tiny = torch.finfo(values.dtype).tiny
        for order, sig in reversed(list(zip(st._order_of_sigma, st.orders))):
            lo = st.order_start(order)
            n = sig.nOutput
            target = values[lo:lo + n]
            lanes = st.column_lanes(values)
            stand = sig.sums(lanes, columns, torch.arange(n), reduce_lanes=True)
            wanted = target[..., 0] - target[..., 1]
            if charted and not sig.negation.scale:
                diff = sig.negation.unchart(target, nonlinear=sig.nonlinear) - stand
            elif charted and sig.nonlinear:
                diff = bounded_atanh(wanted, EPS_LOG) - bounded_atanh(torch.tanh(stand), EPS_LOG)
            elif charted:
                diff = wanted - stand.clamp(-1., 1.)
            else:
                diff = wanted - stand
            diff = torch.where(target.detach().amax(-1) > 0, diff, 0.)
            change = sig.back_rows(diff, columns)[:room]
            held = lanes[:room]
            given = held + signed_lanes(change)
            logs = torch.log(given.clamp_min(tiny)) - torch.log(held.clamp_min(tiny))
            moved = pi.back_logs(logs, symbols)
            own = values[:room]
            updated = torch.where(moved == 0, own, torch.exp(torch.log(own.clamp_min(tiny)) + moved))
            values = torch.cat((updated, values[room:]))
        return values

    for charted in (False, True):
        concepts = torch.rand(store.nOutput, 2, 1, 2) * 0.4
        concepts.requires_grad_(True)
        got_a = Salience.above(cs, concepts, charted=charted)
        ref_a = _dense_above(cs, concepts, charted=charted)
        torch.testing.assert_close(got_a, ref_a, atol=1e-5, rtol=1e-5)
        g_got = torch.autograd.grad(got_a.sum(), concepts)[0]
        g_ref = torch.autograd.grad(ref_a.sum(), concepts)[0]
        torch.testing.assert_close(g_got, g_ref, atol=1e-5, rtol=1e-5)


def test_step6_batch_memory_share_power_of_two_and_runner_cap():
    """Step 6: batchMemoryShare must be a power of two and test runner exports its cap."""
    from BatchSizing import validate_batch_memory_share, available_device_memory_bytes

    for valid in (1.0, 0.5, 0.25, 0.125, 0.0625):
        assert validate_batch_memory_share(valid) == valid
    for bad in (0.0, -0.5, 1.5, 0.3, 0.6, 0.75):
        with pytest.raises(ValueError):
            validate_batch_memory_share(bad)

    source = (ROOT / 'test' / 'bounded_tests.py').read_text(encoding='utf-8')
    assert 'BASICMODEL_MEMORY_CAP_BYTES' in source

    # Config validation rejects non-power-of-two batchMemoryShare.
    import Models
    from data import TheData
    cfg = Models.BaseModel.load_config(str(ROOT / 'data' / 'MM_ladder.xml'))
    bad_cfg = {
        **cfg,
        'architecture': {
            **cfg['architecture'],
            'training': {**cfg['architecture']['training'], 'batchMemoryShare': 0.6},
        },
    }
    TheData.load('math', dat=bad_cfg['architecture']['data'])
    with pytest.raises(ValueError, match='power of two'):
        Models.ModelFactory.validate_config(bad_cfg)


def test_step6_resize_streams_and_runtime_calibration(tmp_path, monkeypatch):
    """Step 6: 2-point runtime calibration preserves state/weights and sizes streams."""
    import BatchSizing
    import util
    from data import TheData
    from test_compiled_word_chunk import _tiny_canonical_model

    monkeypatch.setattr(util, 'TheCompileBackend', 'none')
    TheData.processLM({
        split: dict(
            text=['.' for _ in range(8)] if split == 'train' else [],
            label=[],
        )
        for split in ('train', 'validation', 'test')
    })
    model = _tiny_canonical_model(
        tmp_path,
        monkeypatch,
        training_overrides={'batchSize': '0', 'reconstructionPlacement': 'eager'},
    )
    optimizer = model.getOptimizer(lr=1e-3)
    try:
        param_snap = [p.detach().clone() for p in model.parameters()]
        fixed = 100 * (1024 ** 2)
        per_row = 50 * (1024 ** 2)
        readings = [fixed, fixed + per_row, fixed + 2 * per_row]
        idx = [0]

        def fake_mem(device=None):
            val = readings[min(idx[0], len(readings) - 1)]
            idx[0] += 1
            return val

        monkeypatch.setattr(BatchSizing, 'process_memory_bytes', fake_mem)
        # Share 0.5 of 700 MiB -> 350 MiB budget -> (350 - 100) // 50 = 5 streams.
        bs = BatchSizing.calibrate_model_batch_size(
            model, optimizer, split='train', memory_bytes=700 * (1024 ** 2),
        )
        assert bs == 5
        assert model._batch_size_calibrated is True
        assert model._batch_calibration['batch_size'] == 5
        assert model._concept_owner().nStreams == 5
        assert model.conceptualSpace.stm._init_batch == 5
        assert model.conceptualSpace.stm.strata.n_streams == 5 if hasattr(model.conceptualSpace.stm.strata, 'n_streams') else True
        assert int(model.cfg['architecture']['training']['batchSize']) == 5
        assert not model._preflight_active
        assert int(getattr(model, '_train_batches_seen', 0)) == 0
        for p, orig in zip(model.parameters(), param_snap, strict=True):
            assert torch.equal(p.detach(), orig)

        # Now run a real training brick at the calibrated B=5.
        model.runEpoch(optimizer=optimizer, batchSize=bs, split='train', max_batches=1)
        assert int(model._train_batches_seen) == 1
    finally:
        model.End()
