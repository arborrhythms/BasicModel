"""Tests for unified single-location attention and parallel .state superposition."""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("BASICMODEL_DEVICE", "cpu")

import pytest
import torch

_ROOT = Path(__file__).resolve().parent.parent
_BIN = _ROOT / "bin"
if str(_BIN) not in sys.path:
    sys.path.insert(0, str(_BIN))

import BasicPercepts  # noqa: E402
from Memory import STMChunks  # noqa: E402
from Spaces import StateEncoding  # noqa: E402
from architecture import STATE_WIRES, WHEN_WIRES, WHERE_WIRES  # noqa: E402
from test_compiled_word_chunk import _tiny_canonical_model  # noqa: E402
from reading_fixtures import use_eager_reading  # noqa: E402


def _small_model(tmp_path, monkeypatch, *, batch_size=1, architecture_overrides=None):
    tmp_path.mkdir(parents=True, exist_ok=True)
    use_eager_reading(monkeypatch)
    return _tiny_canonical_model(
        tmp_path,
        monkeypatch,
        batch_size=batch_size,
        concept_rows=64,
        dimension=16,
        ltm_capacity=32,
        architecture_overrides=architecture_overrides,
    )


def test_close_alias_and_intuit_sensory_from_sensory_cortex(tmp_path, monkeypatch):
    model = _small_model(tmp_path, monkeypatch, batch_size=1)
    try:
        lang = model.attention.control
        op_layer = lang.language_layer.operation_layer
        assert lang.writes("close") == lang.writes("done")
        assert torch.equal(op_layer.operator_runs("close"), op_layer.operator_runs("done"))

        owner = model._concept_owner()
        p0 = owner.basic_percepts.reserve((1,), ())
        sigma = owner.install_order_zero()
        assert len(owner.basic_percepts.index) > 0
        row = owner._declare_concept_row(0, owner._mint_concept_id(0) if hasattr(owner, "_mint_concept_id") else 501)
        from symbol_fixtures import wire_percepts, write_place
        wire_percepts(owner, row, p0)
        write_place(sigma, row, p0, 0.9)

        before_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
        percepts = torch.tensor([[p0, -1, -1]], dtype=torch.long)
        activity = torch.tensor([[0.85, 0.0, 0.0]], dtype=torch.float32)
        out = model.intuit_sensory(percepts, activity)

        assert bool(out["valid"][0].item()) is True
        assert int(out["row"][0].item()) == int(row)
        assert float(out["activation"][0].item()) > 0.0
        assert out["value"].shape[0] == 1 and torch.isfinite(out["value"]).all()
        for k, prev in before_sd.items():
            assert torch.equal(model.state_dict()[k], prev)
    finally:
        model.End()


def test_parallel_state_superposition_preserves_colocated_readings_and_ltm(tmp_path, monkeypatch):
    model = _small_model(tmp_path, monkeypatch, batch_size=1)
    try:
        D = int(model._concept_owner().stm._live_buffer.shape[-1])
        v_table = torch.zeros(D); v_table[0] = 1.0
        v_cup = torch.zeros(D); v_cup[1] = 1.0
        v_drink = torch.zeros(D); v_drink[2] = 1.0

        same_where = (2, 7)
        same_when = (0, 1)
        readings = (
            dict(label="table", what=v_table, where=same_where, when=same_when,
                 support_true=0.60, support_false=0.10, concept_row=1),
            dict(label="cup", what=v_cup, where=same_where, when=same_when,
                 support_true=0.90, support_false=0.05, concept_row=2),
            dict(label="drink_coffee", what=v_drink, where=same_where, when=same_when,
                 support_true=0.75, support_false=0.05, concept_row=3),
        )

        ltm_before = len(model.ltm)
        res = model.comprehend_superposition(readings, commit_ltm=True)
        sup = res["superposition"]

        assert res["parallel_count"] == 3
        assert float(sup.probabilities.sum().item()) == pytest.approx(1.0)
        # Cup (margin 0.85) > drink_coffee (0.70) > table (0.50)
        assert sup.probabilities[1] > sup.probabilities[2] > sup.probabilities[0]

        stm_states = res["stm_state"][STMChunks.STATE]
        expected = stm_states.new_tensor([(r.support_true, r.support_false) for r in sup.readings])
        torch.testing.assert_close(stm_states[:, 0, :2], expected)
        enc = StateEncoding()
        decoded = enc.decode(sup.state_codes)
        torch.testing.assert_close(decoded, sup.ordinates, atol=1e-4, rtol=1e-4)

        w_cup = sup.slice_at(sup.readings[1].state, sharpness=4.0)
        assert int(w_cup.argmax().item()) == 1
        near_cup = sup.expected_what(sup.readings[1].state, sharpness=4.0)
        assert float(near_cup[1]) > float(near_cup[0]) and float(near_cup[1]) > float(near_cup[2])

        assert len(set(res["ltm_rows"])) == 3
        assert len(model.ltm) == ltm_before + 3

        # A second presentation keeps three new occurrences with the same
        # evidence. Sharing content does not reuse an earlier occurrence.
        res_repeat = model.comprehend_superposition(readings, commit_ltm=True)
        assert len(set((*res["ltm_rows"], *res_repeat["ltm_rows"]))) == 6
        assert len(model.ltm) == ltm_before + 6
        for first, second in zip(res["ltm_rows"], res_repeat["ltm_rows"], strict=True):
            torch.testing.assert_close(model.ltm.trust[first], model.ltm.trust[second], rtol=0, atol=0)

        collapsed = model.comprehend_superposition(readings, collapse=True, commit_ltm=False)
        assert collapsed["parallel_count"] == 1
        assert collapsed["measured"][0]["surviving_index"] == 1
    finally:
        model.End()


def test_basic_percepts_muxed_with_state_roundtrip():
    what = torch.randn(2, 4, 16)
    wires = torch.rand(2, 4, WHERE_WIRES + WHEN_WIRES, 2)
    state_wires = torch.rand(2, 4, STATE_WIRES, 2)

    plain = BasicPercepts.muxed(what, wires)
    with pytest.raises(ValueError, match=".state"):
        BasicPercepts.state_of(plain, 16)

    full = BasicPercepts.muxed_with_state(what, wires, state_wires)
    torch.testing.assert_close(BasicPercepts.what_of(full, 16), what)
    torch.testing.assert_close(BasicPercepts.where_of(full, 16), wires[..., :WHERE_WIRES, :])
    torch.testing.assert_close(BasicPercepts.when_of(full, 16), wires[..., WHERE_WIRES:, :])
    torch.testing.assert_close(BasicPercepts.state_of(full, 16), state_wires)


def test_the_shared_encoding_is_computed_once_a_round(tmp_path, monkeypatch):
    """Each round the cognitive state and STM are encoded once, by
    Attention; ``look`` reads that encoding and forms no second one."""
    model = _small_model(tmp_path, monkeypatch, batch_size=1)
    try:
        counts = {}

        def spy(holder, name):
            original = getattr(holder, name)
            counts[name] = 0

            def counted(*args, **kwargs):
                counts[name] += 1
                return original(*args, **kwargs)

            monkeypatch.setattr(holder, name, counted)

        spy(model.shared_encoding, "forward")
        spy(model.shared_encoding, "stm")
        # What reads that encoding: the Summit's cortex by default, else the units.
        cortex = model.attention.network.cortex
        reader = "units" if cortex is None else "finish"
        spy(model.attention.network if cortex is None else cortex, reader)
        for training in (False, True):
            model.train(training)
            for name in counts:
                counts[name] = 0
            model.understand(model.inputSpace.prepInput(["alpha beta"]))
            assert counts[reader] >= 1
            assert counts["forward"] == counts[reader]
            # The pump reads STM as the tree's own nodes, with no encoding of it.
            assert counts["stm"] == 0
    finally:
        model.eval()
        model.End()


def test_parallel_state_default_off_and_enabled_modal_disambiguation(tmp_path, monkeypatch):
    default_model = _small_model(tmp_path / "off", monkeypatch, batch_size=2)
    try:
        owner = default_model._concept_owner()
        basic = owner.basic_percepts
        assert default_model.parallel_state is False
        assert default_model.state_encoding is None
        assert basic.parallel_state is False
        # Open attention also reads state. Its seats exist in the default
        # model even though ordinary lookup has one bank entry per percept.
        assert basic.open_state_attention
        assert basic.state_entries.shape == (basic.capacity, 2 * STATE_WIRES)

        captured_off = []
        orig_lookup_off = owner.cs_lookup
        monkeypatch.setattr(owner, "cs_lookup", lambda *a, **kw: captured_off.append(orig_lookup_off(*a, **kw)) or captured_off[-1])

        batch = default_model.inputSpace.prepInput(["alpha beta", "gamma"])
        with torch.no_grad():
            default_model.understand(batch)
        bank_off = captured_off[-1]
        assert bank_off.table.shape[0] == 2
        assert not BasicPercepts.has_state(bank_off.table, bank_off.width)
    finally:
        default_model.End()

    model = _small_model(
        tmp_path / "on",
        monkeypatch,
        batch_size=2,
        architecture_overrides={"parallelState": True, "parallelStateWidth": 3},
    )
    try:
        owner = model._concept_owner()
        basic = owner.basic_percepts
        assert model.parallel_state is True
        assert model.parallel_state_width == 3
        assert model.state_encoding is not None
        assert basic.parallel_state is True
        assert basic.state_entries is not None

        captured_on = []
        orig_lookup_on = owner.cs_lookup
        monkeypatch.setattr(owner, "cs_lookup", lambda *a, **kw: captured_on.append(orig_lookup_on(*a, **kw)) or captured_on[-1])

        # Run a real batched training step and verify B is strictly preserved at every stage.
        batch = model.inputSpace.prepInput(["alpha beta", "gamma"])
        opt = model.getOptimizer()
        loss = model.runBatch(batchSize=2, train=True, optimizer=opt, batch_override=(batch, torch.empty(2, 0)))
        assert loss is not None

        bank = captured_on[-1]
        assert bank.table.shape[0] == 2
        assert bank.where.shape[0] == 2
        assert BasicPercepts.has_state(bank.table, bank.width)
        state_wires = BasicPercepts.state_of(bank.table, bank.width)
        assert state_wires.shape[0] == 2
        assert state_wires.shape[1] % 3 == 0
        assert state_wires.shape[-2:] == (STATE_WIRES, 2)

        # Subset via attended/table_of keeps .state wires intact.
        att = BasicPercepts.attended(bank)
        assert BasicPercepts.has_state(att.table, bank.width)
        torch.testing.assert_close(BasicPercepts.state_of(att.table, bank.width), state_wires)
    finally:
        model.End()


def test_parallel_state_first_pi_selectivity_grad_and_compile():
    from types import SimpleNamespace

    basis_w = torch.eye(8)
    basis = SimpleNamespace(lookup_rows=lambda rows: basis_w[rows.long()])
    basic = BasicPercepts.BasicPercepts(
        SimpleNamespace(_basis=basis), 4, 4, 16, parallel_state=True, parallel_state_width=2
    )
    r0 = basic.reserve([0], [])
    r1 = basic.reserve([1], [])
    r2 = basic.reserve([2], [])
    # Bind r0 to state=0.0, r1 to state=1.0, leave r2 unbound (all zeros -> 1.0 everywhere).
    basic.set_state_entry(r0, 0.0)
    basic.set_state_entry(r1, 1.0)
    for r in (r0, r1, r2):
        basic.promote(r)

    B = 2
    part_ids = torch.tensor([[0, 1, 2], [0, 1, 2]], dtype=torch.long)
    part_spans = torch.tensor([[[0, 1], [1, 2], [2, 3]], [[0, 1], [1, 2], [2, 3]]], dtype=torch.long)
    raw = torch.tensor([[ord("a"), ord("b"), ord("c"), ord(" ")], [ord("a"), ord("b"), ord("c"), ord(" ")]], dtype=torch.long)
    brackets = torch.tensor([[[0, 3]], [[0, 3]]], dtype=torch.long)
    whole_spans = part_spans[:, :0]
    percepts = (part_ids, part_spans, None, raw, whole_spans)

    bank = basic.lookup(percepts, brackets, [r0, r1, r2])
    assert bank.table.shape[0] == B
    # 4 distinct spans ([0,1],[1,2],[2,3],[0,3]) x W=2 states = 8 occurrences, B unchanged.
    assert bank.token.shape == (B, 8)
    assert BasicPercepts.has_state(bank.table, bank.width)

    field = basic.read_bank(bank)
    assert field.values.shape == (3, B, 1, 2)
    # Part 0 lives at occurrences 0 (state=0.0) and 1 (state=1.0);
    # Part 1 lives at occurrences 2 (state=0.0) and 3 (state=1.0).
    assert field.events[r0, 0, 0, 0] > 0.99
    assert field.events[r0, 0, 1, 0] < field.events[r0, 0, 0, 0]
    assert field.events[r1, 0, 3, 0] > 0.99
    assert field.events[r1, 0, 2, 0] < field.events[r1, 0, 3, 0]
    # Unbound row r2 reads 1.0 on its matching occurrences (occ 4, 5) across all states.
    torch.testing.assert_close(field.events[r2, :, 4:6, 0], torch.ones(B, 2))

    # Gradient reaches basic.state_entries cleanly on mismatched modal states.
    basic.zero_grad(set_to_none=True)
    field_grad = basic.read_bank(bank)
    field_grad.events[:, :, :4, 0].sum().backward()
    assert basic.state_entries.grad is not None
    assert float(basic.state_entries.grad[[r0, r1]].abs().sum()) > 0.0

    # Eager vs compiled place_factor parity on table carrying .state wires.
    row_t = torch.tensor([r0, r1, r2], dtype=torch.long)
    eager = basic.place_factor(bank.table, row_t).detach()
    compiled_fn = torch.compile(lambda tbl, rw: basic.place_factor(tbl, rw), fullgraph=True)
    compiled = compiled_fn(bank.table, row_t).detach()
    torch.testing.assert_close(compiled, eager)
