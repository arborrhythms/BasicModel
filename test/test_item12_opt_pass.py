"""Parity, gradient, and cache-invalidation tests for the Item 1.2 optimization pass."""
from types import SimpleNamespace
import os
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
BIN = ROOT / "bin"
if str(BIN) not in sys.path:
    sys.path.insert(0, str(BIN))


def test_codebook_normalized_linear_parity_and_inplace_safety():
    from RequestRead import RequestRead, _CodebookNormalizedLinear

    torch.manual_seed(0)
    B, V, D, H = 3, 256, 16, 24

    class DummyCodebook:
        def __init__(self, w):
            self.W = w

    W_orig = torch.randn(V, D)
    cb = DummyCodebook(W_orig.clone())
    q = torch.randn(B, D, requires_grad=True)
    inv_norm = W_orig.square().sum(-1).sqrt().clamp_min(1e-12).reciprocal()

    # Compare _CodebookNormalizedLinear forward/backward against exact F.linear reference.
    q_ref = q.detach().clone().requires_grad_(True)
    ref_out = F.linear(q_ref, W_orig) * inv_norm[None, :]
    ref_grad = torch.autograd.grad(ref_out.sum(), q_ref)[0]

    got_out = _CodebookNormalizedLinear.apply(q, cb, V, inv_norm)
    torch.testing.assert_close(got_out, ref_out, rtol=1e-5, atol=1e-6)
    got_grad = torch.autograd.grad(got_out.sum(), q)[0]
    torch.testing.assert_close(got_grad, ref_grad, rtol=1e-5, atol=1e-6)

    # Small codebook (cloned in _inv_norm_cache) survives in-place W mutation before backward.
    reader_small = RequestRead(V, H, stack=(0, 0), concept_dim=D, codebook=cb)
    with torch.no_grad():
        reader_small.ask.weight.normal_(std=0.1)
    units = torch.randn(B, H, requires_grad=True)
    req = reader_small.request(units)
    cb.W[:10].add_(3.5)
    loss = req.sum()
    loss.backward()
    assert units.grad is not None and torch.isfinite(units.grad).all()

    # Large codebook bypasses cloning via _CodebookNormalizedLinear (still no in-place crash).
    big_V, big_D = 16000, 256  # > 4_000_000 elements -> uses _CodebookNormalizedLinear
    cb_big = DummyCodebook(torch.randn(big_V, big_D))
    reader_big = RequestRead(big_V, H, stack=(0, 0), concept_dim=big_D, codebook=cb_big)
    with torch.no_grad():
        reader_big.ask.weight.normal_(std=0.1)
    units_big = torch.randn(2, H, requires_grad=True)
    req_big = reader_big.request(units_big)
    cb_big.W[big_V - 10:].add_(2.0)
    req_big.sum().backward()
    assert units_big.grad is not None and torch.isfinite(units_big.grad).all()


def test_request_read_given_opened_cache_parity_and_invalidation():
    from RequestRead import RequestRead

    torch.manual_seed(1)
    B, V, D, H = 2, 128, 16, 24

    class DummyCodebook:
        def __init__(self, w):
            self.W = w

    cb = DummyCodebook(torch.randn(V, D))
    reader = RequestRead(V, H, stack=(0, 0), concept_dim=D, codebook=cb)
    opened = torch.rand(B, V, 2)
    memory = torch.rand(B, V, 2)
    found = torch.tensor([True, False])

    # Uncached grad-enabled reference vs cached no-grad path must match bit-for-bit.
    ref = reader.given(opened.clone().requires_grad_(True), memory, found)
    out1 = reader.given(opened, memory, found)
    assert reader._opened_given_cache is not None
    torch.testing.assert_close(out1, ref, rtol=1e-6, atol=1e-6)

    # Cache hit on same opened/W with new memory.
    cached_entry = reader._opened_given_cache
    memory2 = torch.rand(B, V, 2)
    out2 = reader.given(opened, memory2, found)
    assert reader._opened_given_cache is cached_entry
    ref2 = reader.given(opened.clone().requires_grad_(True), memory2, found)
    torch.testing.assert_close(out2, ref2, rtol=1e-6, atol=1e-6)

    # Mutating opened invalidates the cache.
    opened[:1, :4, 0] += 0.5
    out3 = reader.given(opened, memory2, found)
    assert reader._opened_given_cache is not cached_entry
    ref3 = reader.given(opened.clone().requires_grad_(True), memory2, found)
    torch.testing.assert_close(out3, ref3, rtol=1e-6, atol=1e-6)

    # Mutating codebook W also invalidates both _inv_norm_cache and _opened_given_cache.
    cached_entry2 = reader._opened_given_cache
    cb.W[:8].add_(1.5)
    out4 = reader.given(opened, memory2, found)
    assert reader._opened_given_cache is not cached_entry2
    ref4 = reader.given(opened.clone().requires_grad_(True), memory2, found)
    torch.testing.assert_close(out4, ref4, rtol=1e-6, atol=1e-6)


def test_occurrence_credit_forecast_checkpoint_grad_parity():
    from test_open_attend import _cs, _mint_row, wire_percepts
    from LookForecast import OccurrenceCredit
    import torch.utils.checkpoint as cp

    cs = _cs(nS=64, order=2)
    field = torch.zeros(cs.nVectors, 1, 1, 2)
    for percept in (0, 1):
        row = _mint_row(cs, 0, 9001 + percept)
        sigma = wire_percepts(cs, row, percept)
        sigma.set_w(sigma.find(row, percept), 1.)
        field[row, 0, 0, 0] = 0.25 + 0.15 * percept
    credit = OccurrenceCredit.__new__(OccurrenceCredit)
    credit.owner = cs
    credit.choose_extent = False
    credit.bank = SimpleNamespace(rows=(0, 1), row_ids=torch.arange(2),
                                span=torch.zeros(1, 1, 2), registry=None, place_axes=None, table=None)

    request1 = torch.rand(cs.nVectors, 1, 2, requires_grad=True)
    previous1 = torch.rand(cs.nVectors, 1, 2)
    called = [0]
    orig_ckpt = cp.checkpoint
    def wrap_ckpt(fn, *args, **kwargs):
        called[0] += 1
        return orig_ckpt(fn, *args, **kwargs)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(cp, "checkpoint", wrap_ckpt)
        # Default (ckpt_flag is None) skips checkpointing when B <= 4.
        g_default = torch.autograd.grad(credit.forecast(request1, field, previous1).sum(), request1)[0]
        assert called[0] == 0

        # Forced override True checkpoints B=1 and matches default grad.
        cs._checkpoint_occurrence_credit = True
        try:
            g_forced = torch.autograd.grad(credit.forecast(request1, field, previous1).sum(), request1)[0]
        finally:
            cs._checkpoint_occurrence_credit = None
        assert called[0] == 1
        torch.testing.assert_close(g_forced, g_default, rtol=1e-5, atol=1e-5)

        # Default (ckpt_flag is None) checkpoints B=5 and matches uncheckpointed grad.
        req5 = torch.rand(cs.nVectors, 5, 2, requires_grad=True)
        field5 = field.expand(-1, 5, -1, -1)
        prev5 = previous1.expand(-1, 5, -1)
        g5 = torch.autograd.grad(credit.forecast(req5, field5, prev5).sum(), req5)[0]
        assert called[0] == 2
        assert torch.isfinite(g5).all()
        cs._checkpoint_occurrence_credit = False
        try:
            g5_nockpt = torch.autograd.grad(credit.forecast(req5, field5, prev5).sum(), req5)[0]
        finally:
            cs._checkpoint_occurrence_credit = None
        assert called[0] == 2
        torch.testing.assert_close(g5, g5_nockpt, rtol=1e-5, atol=1e-5)


def test_looks_narrow_checkpoint_forward_and_grad_parity(tmp_path):
    from test_explore_prefix_skip import _build_pair_model
    import torch.utils.checkpoint as cp
    import util

    def run_once(sub, flag):
        with pytest.MonkeyPatch.context() as mp:
            sub.mkdir(parents=True, exist_ok=True)
            torch.manual_seed(17)
            util.init_device("cpu")
            model = _build_pair_model(sub, mp, explore_paths=1)
            chooser = model._stm_reducer()
            orig_menu = chooser.menu_scores
            def biased_menu(key, prefix=None):
                scores = orig_menu(key, prefix)
                attend_col = chooser._look_menu_columns[0]
                mask = torch.zeros(scores.shape[-1], device=scores.device, dtype=scores.dtype)
                mask[attend_col] = 20.0
                return scores + mask
            mp.setattr(chooser, "menu_scores", biased_menu)
            model._checkpoint_narrow = flag
            model._concept_owner()._checkpoint_occurrence_credit = False
            ckpt_calls = [0]
            orig_ckpt = cp.checkpoint
            def spy_ckpt(fn, *args, **kwargs):
                ckpt_calls[0] += 1
                return orig_ckpt(fn, *args, **kwargs)
            mp.setattr(cp, "checkpoint", spy_ckpt)
            grads = {}
            try:
                source = model.inputSpace.prepInput(["alpha gamma alpha gamma", "beta delta beta delta"])
                optimizer = model.getOptimizer(lr=0.003)
                orig_step = optimizer.step
                def capture_step(*args, **kwargs):
                    for name, p in model.named_parameters():
                        if p.grad is not None:
                            grads[name] = p.grad.detach().clone()
                    return orig_step(*args, **kwargs)
                mp.setattr(optimizer, "step", capture_step)
                model.runBatch(
                    train=True,
                    optimizer=optimizer,
                    batchSize=2,
                    batch_override=(source, torch.empty(2, 0)),
                )
                costs = model._last_path_comparison["costs"].detach().clone()
                return costs, grads, ckpt_calls[0]
            finally:
                model._checkpoint_narrow = None
                model._concept_owner()._checkpoint_occurrence_credit = None
                model.End()
                model.symbolSpace.soft_reset()

    c_off, g_off, calls_off = run_once(tmp_path / "off", False)
    c_on, g_on, calls_on = run_once(tmp_path / "on", True)
    assert calls_off == 0 and calls_on > 0
    torch.testing.assert_close(c_on, c_off, rtol=0, atol=0)
    assert set(g_on) == set(g_off) and len(g_on) > 0
    for k in g_on:
        torch.testing.assert_close(g_on[k], g_off[k], rtol=1e-5, atol=1e-5, msg=f"request_read.{k}")


def test_record_look_requests_training_vs_eval():
    from SentenceAttends import Attends

    class DummyModel:
        def __init__(self, training, sentence_training):
            self.training = training
            self._sentence_training = sentence_training

    assert Attends(DummyModel(True, True), None, 0, torch.tensor([True]))._record_look_requests() is False
    assert Attends(DummyModel(True, False), None, 0, torch.tensor([True]))._record_look_requests() is True
    assert Attends(DummyModel(False, True), None, 0, torch.tensor([True]))._record_look_requests() is True
    assert Attends(DummyModel(False, False), None, 0, torch.tensor([True]))._record_look_requests() is True


def test_round_options_eager_meta_exact_parity():
    from SentenceAttends import Attends

    T, B = 6, 3
    actions = torch.randint(0, 5, (T, B))
    prior_turn = torch.tensor([5, 3, 6])
    prior_cr = SimpleNamespace(turn=prior_turn, history=SimpleNamespace(action=actions))
    prior = SimpleNamespace(_compose_rounds=prior_cr, _round_count=6)
    draw = dict(
        attention_round=torch.tensor([2, -1, 4]),
        close_round=torch.tensor([3, 1, -1]),
    )
    looks = Attends(SimpleNamespace(), None, 0, torch.tensor([True, True, True]), prior=prior, draw=draw)

    prior_turn_m1 = prior_cr.turn - 1
    at_att = draw["attention_round"]
    at_close_t = draw["close_round"]
    max_t = torch.where(at_att >= 0, prior_turn_m1.minimum(at_att), prior_turn_m1)
    max_t = torch.where(at_close_t >= 0, max_t.minimum(at_close_t - 1), max_t)
    meta_vals = torch.cat((max_t.amax().reshape(1), at_close_t.reshape(-1))).tolist()
    looks._eager_round_meta = (
        int(prior._round_count),
        frozenset(int(v) for v in meta_vals[1:] if v >= 0),
        int(meta_vals[0]),
    )

    for t in range(T + 1):
        turn = torch.tensor(t)
        fast = looks._round_options(turn, turn_int=t)
        looks._eager_turn_int = None
        ref = looks._round_options(turn)
        if not ref:
            assert not fast
            continue
        fast_replay = fast.get("replay_action", torch.full((B,), -1))
        fast_masked = fast.get("masked_action", torch.full((B,), -1))
        torch.testing.assert_close(fast_replay, ref["replay_action"])
        torch.testing.assert_close(fast_masked, ref["masked_action"])


def test_parts_of_speech_argument_scores_vectorized_parity_and_invalidation(tmp_path, monkeypatch):
    from test_item18_expect import lesson, read

    model = lesson(tmp_path, monkeypatch)
    try:
        read(model, "alpha gamma")
        pos = model.languageSpace.parts_of_speech
        owner = pos.owner
        # Include valid concept IDs, -1 sentinel, and unseated/unknown IDs.
        store_rows = getattr(owner._concept_allocator.layer(0), "_tensor_rows", None) or owner._concept_allocator.layer(0)._rows
        cids = [k[1] for k in store_rows if isinstance(k, tuple) and k[:1] == ("concept",)]
        if not cids:
            cids = list(pos.concepts.values())
        assert cids
        words = torch.tensor([[cids[0], -1, 999999], [cids[-1], cids[0], -5]])
        like = torch.empty(1, dtype=torch.float32, device=owner.similarity_codebook.W.device)

        expected = torch.stack([pos.similarities(int(w)).to(like) for w in words.flatten().tolist()]).reshape(*words.shape, len(pos.arguments))
        got = pos.argument_scores(words, like)
        torch.testing.assert_close(got, expected, rtol=1e-5, atol=1e-6)

        # Cache hit on repeat call, invalidation when adding a member.
        cached = pos._argument_fit_dev_cache
        got2 = pos.argument_scores(words, like)
        assert pos._argument_fit_dev_cache is cached
        torch.testing.assert_close(got2, expected, rtol=1e-5, atol=1e-6)

        if pos.arguments and cids:
            # Find a word concept at order 0 if argument order is 1, else test add()-based revision bump.
            arg = pos.arguments[0]
            target_order = pos.order_of(pos.concepts[arg])
            member = next((cid for cid in cids if pos.order_of(cid) + 1 == target_order), None)
            if member is not None:
                pos.add(member, arg)
                expected3 = torch.stack([pos.similarities(int(w)).to(like) for w in words.flatten().tolist()]).reshape(*words.shape, len(pos.arguments))
                got3 = pos.argument_scores(words, like)
                assert pos._argument_fit_dev_cache is not cached
                torch.testing.assert_close(got3, expected3, rtol=1e-5, atol=1e-6)
    finally:
        model.End()
        model.symbolSpace.soft_reset()


def test_concept_spread_structure_cache_and_grad_preservation():
    from test_open_attend import _cs, _mint_row, wire_percepts
    import ConceptSpread

    owner = _cs(nS=64, order=2)
    row = _mint_row(owner, 0, 9100)
    sigma = wire_percepts(owner, row, 0)
    sigma.set_w(sigma.find(row, 0), 0.75)
    owner.__dict__.pop("_structure_cache", None)

    with torch.no_grad():
        g1 = ConceptSpread.structure(owner)
        g2 = ConceptSpread.structure(owner)
        assert g2 is g1
        assert owner.__dict__.get("_structure_cache") is not None
        assert len(g1.parent) > 0

        # Running _flow via spread populates _flow_share_cache cleanly.
        obs = torch.rand(int(owner.nVectors), 2, 2)
        val1, _ = ConceptSpread.spread(owner, obs, structure_=g1, native=True)
        assert hasattr(g1, "_flow_share_cache")
        val2, _ = ConceptSpread.spread(owner, obs, structure_=g1, native=True)
        torch.testing.assert_close(val2, val1, rtol=0, atol=0)

        # Mutating order_zero value invalidates _structure_cache.
        sigma.value.add_(0.01)
        g3 = ConceptSpread.structure(owner)
        assert g3 is not g1

    # Inside grad-enabled mode, structure() bypasses cache and keeps live grad_fn.
    g_grad = ConceptSpread.structure(owner)
    assert g_grad is not g3
    assert g_grad.weight.requires_grad


def test_sigmapi4_consolidate_svd_stamp_cache_and_cpu_parity():
    from SigmaPi4 import SparsePi4, SparseSigma4

    torch.manual_seed(3)
    pi = SparsePi4(4, 4, 8)
    pi.add(0, 0, 1.0)
    pi.add(1, 0, 0.8)
    assert pi.consolidate_svd() is True
    stamp1 = pi._svd_consolidate_stamp
    factors1 = pi._svd_factors
    assert pi.consolidate_svd() is True
    assert pi._svd_factors is factors1  # cache hit
    with torch.no_grad():
        pi.value[:pi._n].mul_(0.9)
    assert pi.consolidate_svd() is True
    assert pi._svd_consolidate_stamp != stamp1  # cache invalidated

    sig = SparseSigma4(4, 4, 4, symbols=None, nonlinear=False)
    assert sig.consolidate_svd() is False  # fast host skip on nnz == 0
    p0 = sig.add_read(0, 0)
    sig.set_w(p0, 0.7)
    assert sig.consolidate_svd() is True
    s_stamp = sig._svd_consolidate_stamp
    s_comp = sig._svd_compact
    assert sig.consolidate_svd() is True
    assert sig._svd_compact is s_comp
    with torch.no_grad():
        sig.value[p0].mul_(0.8)
    assert sig.consolidate_svd() is True
    assert sig._svd_consolidate_stamp != s_stamp

    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        from SigmaPi4 import _build_svd_cache
        mat_cpu = torch.randn(40, 40)
        mat_mps = mat_cpu.to("mps")
        # > 32768 bytes would fail MPS threadgroup memory if not offloaded; verify clean offload & parity.
        res_mps = _build_svd_cache(40, lambda eye: eye @ mat_mps, torch.ones(40, dtype=torch.bool, device="mps"), 64, 2.0 ** -12, torch.device("mps"), torch.float32)
        res_cpu = _build_svd_cache(40, lambda eye: eye @ mat_cpu, torch.ones(40, dtype=torch.bool), 64, 2.0 ** -12, torch.device("cpu"), torch.float32)
        assert res_mps is not None and res_cpu is not None
        assert res_mps[0].device.type == "mps"
        torch.testing.assert_close(res_mps[1].cpu(), res_cpu[1], rtol=1e-4, atol=1e-4)


def test_places_meet_incremental_key_upload_parity(tmp_path, monkeypatch):
    from test_item18_expect import lesson, read
    import Places

    model = lesson(tmp_path, monkeypatch)
    try:
        owner = model._concept_owner()
        basic = owner.basic_percepts
        read(model, "alpha")
        used1 = int(basic._place_cone_used)
        reg1 = len(basic._place_cone_rows)
        keys1 = basic._place_cone_keys[:used1].clone()
        assert used1 == reg1 and reg1 > 0

        read(model, "alpha gamma beta")
        used2 = int(basic._place_cone_used)
        reg2 = len(basic._place_cone_rows)
        assert used2 == reg2 >= used1
        torch.testing.assert_close(basic._place_cone_keys[:used1], keys1)
        expected_rows = torch.tensor([[round(v * 1e6) for v in k] for k in basic._place_cone_rows],
                                     dtype=torch.int64, device=basic._place_cone_keys.device)
        torch.testing.assert_close(basic._place_cone_keys[:reg2], expected_rows)

        # External clear bumps version -> next meet re-uploads cleanly.
        basic._place_cone_keys.zero_()
        basic._place_cone_rows.clear()
        basic._place_cone_used.zero_()
        read(model, "alpha")
        assert int(basic._place_cone_used) == len(basic._place_cone_rows) > 0
    finally:
        model.End()
        model.symbolSpace.soft_reset()


def test_selected_sigma_host_topology_under_mps_default_device():
    if not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
        pytest.skip("MPS not available")
    from Layers import SelectedSigma

    prev_dev = torch.get_default_device()
    torch.set_default_device("mps")
    try:
        layer = SelectedSigma(4, 4, 4, symbols=None, nonlinear=False)
        p0 = layer.add_read(0, 0)
        p1 = layer.add_read(1, 1)
        layer.set_w(p0, 0.7)
        layer.set_w(p1, 0.5)
        layer._place()
        assert layer._cpu_buf("held").device.type == "cpu"
        assert layer._pile_layout()[0].device == layer.value.device
        assert layer._back_lanes_layout(layer.value.device)[0].device == layer.value.device
    finally:
        torch.set_default_device(prev_dev)


def test_live_modules_gate_linalg_solves_behind_naive():
    """Item 1.2 Step 4 guard: live solver modules must gate torch.linalg solves behind naive=True."""
    import ast
    from pathlib import Path

    root = Path(__file__).resolve().parent.parent
    guarded_ops = {"solve", "solve_ex", "solve_triangular", "pinv", "lstsq"}
    modules = (
        "bin/PositiveEvidence.py",
        "bin/IndependentComponents.py",
        "bin/Language.py",
        "bin/Layers.py",
        "bin/MeaningKernels.py",
        "bin/SigmaPi4.py",
    )

    def walk(node, in_naive):
        if isinstance(node, ast.If):
            test_src = ast.unparse(node.test)
            branch_naive = in_naive or ("naive" in test_src and not test_src.strip().startswith("not "))
            for child in node.body:
                walk(child, branch_naive)
            for child in node.orelse:
                walk(child, in_naive)
            return
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            fn = node.func
            if (isinstance(fn.value, ast.Attribute) and fn.value.attr == "linalg"
                    and isinstance(fn.value.value, ast.Name) and fn.value.value.id == "torch"
                    and fn.attr in guarded_ops and not in_naive):
                violations.append(f"{rel}:{node.lineno}: torch.linalg.{fn.attr}")
        for child in ast.iter_child_nodes(node):
            walk(child, in_naive)

    violations = []
    for rel in modules:
        tree = ast.parse((root / rel).read_text(encoding="utf-8"), filename=rel)
        walk(tree, False)
    assert not violations, f"Unguarded torch.linalg solve calls found: {violations}"
