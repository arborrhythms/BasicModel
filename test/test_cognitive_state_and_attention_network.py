"""Tests for unified symbolic CognitiveState, subjective +z operation coordinates,
and single-MLP AttentionNetwork with .where single-dispatch."""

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

from AttentionNetwork import AttentionNetwork  # noqa: E402
from CognitiveState import CognitiveState, NON_MIGRATABLE_AUDIT  # noqa: E402
from Memory import ModelState, STMChunks, ShortTermMemory  # noqa: E402
from SentenceAttends import LookInputs  # noqa: E402
from TreeRead import node_rows  # noqa: E402
from reading_fixtures import use_eager_reading  # noqa: E402
from test_compiled_word_chunk import _tiny_canonical_model  # noqa: E402


def _small_model(tmp_path, monkeypatch, *, batch_size=1):
    tmp_path.mkdir(parents=True, exist_ok=True)
    use_eager_reading(monkeypatch)
    return _tiny_canonical_model(
        tmp_path,
        monkeypatch,
        batch_size=batch_size,
        concept_rows=64,
        dimension=16,
        ltm_capacity=32,
    )


def test_cognitive_state_and_legacy_look_inputs_sync():
    opened = torch.rand(2, 8, 2, requires_grad=True)
    cog = CognitiveState.from_open(opened)
    assert cog.symbols is opened
    assert cog.opened is opened
    assert torch.equal(cog.primed, torch.zeros_like(opened))
    assert cog.observed is None and cog.previous is None

    updated = torch.rand(2, 8, 2)
    cog2 = cog.with_symbols(updated)
    assert cog2.symbols is updated and cog2.opened is opened

    primed = torch.rand(2, 8, 2)
    obs = torch.rand(2, 8, 2)
    prev = torch.rand(2, 8, 2)
    cog3 = cog2.advance_look(updated, primed, obs, prev)
    assert cog3.primed is primed and cog3.observed is obs and cog3.previous is prev
    assert cog3.opened is opened

    det = cog3.detached()
    assert not det.opened.requires_grad

    # The inputs are built from their parts, and the state holds them.
    li = LookInputs.of(None, torch.zeros(2, 8, 2), None, opened, None, None, None, None, None)
    li_cog = li.cognitive_state()
    assert li_cog.symbols is opened and li_cog.opened is opened
    li2 = li.with_cognitive(cog3)
    assert torch.equal(li2.current, updated) and torch.equal(li2.memory, primed)
    assert torch.equal(li2.observed, obs) and torch.equal(li2.previous, prev)
    # With a bank, each occurrence's own activity is carried in the state.
    own = torch.rand(2, 5)
    held = LookInputs.of(own, torch.zeros(2, 8, 2), None, opened, None, None, None, None, None)
    seated = held.cognitive_state()
    assert seated is held.state and seated.percept_slots == 5 and torch.equal(held.own, own)
    assert torch.equal(held.current, opened)
    # The binding seats and proprioception's record are the round's: the
    # path carries the state without them.
    full = held.cognitive_state(tail_seats=torch.rand(2, 3, 2), bind_slots=3).with_proprioception(torch.rand(2, 4, 2))
    assert full.percept_range == slice(8 + 3, 8 + 3 + 5) and torch.equal(full.percept_own, own)
    lowered = own * 0.5
    back = held.with_cognitive(full.with_own(lowered).light(lowered, torch.tensor([[1., 0.], [1., 1.]])))
    assert back.state.bind_slots == 0 and back.state.proprio_slots == 0 and back.state.total_symbols == 8 + 5
    assert torch.equal(back.own, lowered) and torch.equal(back.current, opened)
    activity, lanes = back.state.lit_percepts()
    torch.testing.assert_close(activity, lowered)
    assert not lanes[0, :, 1].any() and bool((lanes[1][lowered[1] > 0] == 1).all())

    ms = ModelState()
    ms.set_cognitive_state(cog3)
    assert ms.cognitive_state is not None
    assert torch.equal(ms.field_activation, updated)
    ms.set_cognitive_state(None)
    assert ms.cognitive_state is None and ms.field_activation is None

    assert len(NON_MIGRATABLE_AUDIT) == 4
    names = {name for name, _ in NON_MIGRATABLE_AUDIT}
    assert any("PerceptBank" in n for n in names)
    assert any("AttendBuffer" in n for n in names)
    assert any("STMChunks" in n for n in names)
    assert any("ConceptualField" in n for n in names)


def test_proprioception_has_a_range_of_places_of_its_own(tmp_path, monkeypatch):
    """Proprioception is a modality of the registry: its rows lie on the
    subjective axis beyond the symbols, each at a place no other range
    holds, and the operations lie beyond them."""
    from Proprioception import SEATS
    model = _small_model(tmp_path, monkeypatch)
    try:
        reg = model.where_registry
        lo, hi = reg.slices["proprioception"]
        assert hi - lo == SEATS
        origin, shape = reg.boxes["proprioception"]
        sym_origin, sym_shape = reg.boxes["symbols"]
        assert origin[:2] == (0, 0) and shape == (1, 1, SEATS)
        assert origin[2] == sym_origin[2] + sym_shape[2]
        assert reg.operations_origin == (0, 0, origin[2] + SEATS)
        addresses = torch.arange(lo, hi)
        places = reg.place(addresses)
        assert torch.equal(reg.address(places), addresses)
        for name, (start, end) in reg.slices.items():
            if name != "proprioception" and end > start:
                other = reg.place(torch.arange(start, end))
                assert not (places[:, None] == other[None]).all(-1).any()
    finally:
        model.End()


def test_where_registry_operation_places_on_subjective_z_axis(tmp_path, monkeypatch):
    model = _small_model(tmp_path, monkeypatch)
    try:
        reg = model.where_registry
        assert reg.operations_origin is not None
        assert reg.operations_origin[:2] == (0, 0)
        sym_origin, sym_shape = reg.boxes["symbols"]
        assert reg.operations_origin[2] >= sym_origin[2] + sym_shape[2]

        op_layer = model._stm_reducer()
        R = int(op_layer._menu_rows.shape[0])
        places = reg.operation_places(R)
        assert places.shape == (R, 3)
        assert bool((places[:, :2] == 0).all())
        assert bool((places[:, 2] >= sym_origin[2] + sym_shape[2]).all())
        # Operation places are disjoint from all other registry boxes.
        assert bool((reg.address(places) < 0).all())

        codes = reg.operation_where_codes(R)
        assert codes.shape == (R, model.request_read.where.out_features)
        assert not codes.requires_grad
        assert torch.isfinite(codes).all()
        assert torch.unique(codes, dim=0).shape[0] == R
    finally:
        model.End()


def test_attention_network_single_mlp_where_dispatch_and_separation(tmp_path, monkeypatch):
    model = _small_model(tmp_path, monkeypatch)
    try:
        att_net = model.attention_network
        assert isinstance(att_net, AttentionNetwork)
        rr = model.request_read
        op_layer = model._stm_reducer()

        # Non-owning references do not duplicate RequestRead or chooser parameters.
        rr_ids = {id(p) for p in rr.parameters()}
        op_ids = {id(p) for p in op_layer.parameters()}
        net_ids = {id(p) for p in att_net.parameters()}
        assert rr_ids.isdisjoint(net_ids)
        assert op_ids.isdisjoint(net_ids)

        B = 2
        V = int(rr.rows)
        D = int(op_layer.d_model)
        opened = torch.rand(B, V, 2)
        cog = CognitiveState.from_open(opened, primed=torch.rand(B, V, 2))
        found = torch.ones(B, dtype=torch.bool)
        stm = ShortTermMemory(batch=B, capacity=model.conceptualSpace.stm.capacity, concept_dim=D)
        s, _ = STMChunks.deposit(stm.state, torch.randn(B, D), found, order=torch.zeros(B, dtype=torch.long))
        prefix = node_rows(model.languageSpace, s)
        tree_key = op_layer.tree_read(s)

        # Fullgraph compile parity on encode_round + dispatch_scores + sensory_request.
        if hasattr(torch, "compile"):
            def fn(op_t, mem_t, f_t, tk_t, *st):
                c = CognitiveState.from_open(op_t, primed=mem_t)
                h = att_net.encode_round(c, f_t, None, st)
                sc = att_net.dispatch_scores(h, tk_t)
                rq = att_net.sensory_request(h)
                return h, sc, rq

            compiled = torch.compile(fn, fullgraph=True, backend="eager")
            e_h, e_sc, e_rq = fn(cog.opened, cog.primed, found, tree_key, *s)
            c_h, c_sc, c_rq = compiled(cog.opened, cog.primed, found, tree_key, *s)
            torch.testing.assert_close(c_h, e_h, atol=1e-6, rtol=1e-5)
            torch.testing.assert_close(c_sc, e_sc, atol=1e-6, rtol=1e-5)
            torch.testing.assert_close(c_rq, e_rq, atol=1e-6, rtol=1e-5)

        # Make where / tree_proj non-zero to verify unified gradient flow across all paths.
        with torch.no_grad():
            rr.where.weight.normal_(std=0.05)
            att_net.tree_proj.weight.normal_(std=0.05)

        model.zero_grad(set_to_none=True)
        h, scores, req = att_net.step(cog, found, tree_key, stack=s, prefix=prefix)
        assert h.shape == (B, att_net.width)
        assert scores.shape == (B, int(op_layer._menu_rows.shape[0]))
        assert req.shape[1] == B
        loss = scores.sum() + req.sum()
        loss.backward()
        assert rr.first.weight.grad is not None and float(rr.first.weight.grad.abs().sum()) > 0
        assert rr.where.weight.grad is not None and float(rr.where.weight.grad.abs().sum()) > 0
        assert att_net.op_where_scale.grad is not None and float(att_net.op_where_scale.grad.abs().sum()) > 0
        assert att_net.op_head.grad is not None and float(att_net.op_head.grad.abs().sum()) > 0
        assert att_net.tree_proj.weight.grad is not None and float(att_net.tree_proj.weight.grad.abs().sum()) > 0
    finally:
        model.End()


def test_sentence_loop_runs_only_single_attention_mlp_and_populates_cognitive_state(tmp_path, monkeypatch):
    model = _small_model(tmp_path, monkeypatch)
    try:
        rr = model.request_read
        op_layer = model._stm_reducer()
        counts = {"rr_units": 0, "chooser_score_menu": 0}
        orig_units = rr.units
        orig_score_menu = op_layer.chooser.score_menu

        def _spy_units(*args, **kwargs):
            counts["rr_units"] += 1
            return orig_units(*args, **kwargs)

        def _spy_score_menu(*args, **kwargs):
            counts["chooser_score_menu"] += 1
            return orig_score_menu(*args, **kwargs)

        monkeypatch.setattr(rr, "units", _spy_units)
        monkeypatch.setattr(op_layer.chooser, "score_menu", _spy_score_menu)

        model.understand(model.inputSpace.prepInput(["alpha beta"]))
        assert counts["rr_units"] >= 1
        assert counts["chooser_score_menu"] == 0
        cog = model.conceptualSpace.stm.model_state.cognitive_state
        assert isinstance(cog, CognitiveState)
        assert torch.equal(model.conceptualSpace.stm.model_state.field_activation, cog.symbols)
    finally:
        model.End()


def test_basic_model_xml_ownership_and_legacy_checkpoint_with_attention_network():
    from Models import BaseModel
    from data import Data

    model, _ = BaseModel.from_config("data/BasicModel.xml", data=Data())
    try:
        assert isinstance(model.attention_network, AttentionNetwork)
        reg = model.where_registry
        assert reg.operations_origin is not None and reg.operations_origin[:2] == (0, 0)

        optimizer = model.getOptimizer(lr=0.001)
        owners = model.objective_parameter_groups(optimizer)
        rr_params = {id(p): p for p in model.request_read.parameters()}
        assert id(model.request_read.tail_proj.weight) in rr_params
        dispatch_params = {id(p): p for p in model.attention_network.parameters()}
        assert dispatch_params
        assert not any(
            n.startswith(("mtm_slot.", "mtm_proj.", "mtm_obj_proj."))
            for n, _ in model.attention_network.named_parameters()
        )
        assert set(dispatch_params) <= {id(p) for p in owners["compose_lesson"]}
        assert set(dispatch_params) <= {id(p) for p in owners["reconstruction"]}
        assert set(dispatch_params).isdisjoint({id(p) for p in owners["attention"]})
        assert set(rr_params) <= {id(p) for p in owners["attention"]}
        assert set(rr_params).isdisjoint({id(p) for p in owners["reconstruction"]})
        assert len({id(p) for p in owners["attention"]} & {id(p) for p in owners["reconstruction"]}) == 0

        # Legacy checkpoints lacking attention_network.* OR carrying retired mtm_* keys load cleanly.
        # This migration changes checkpoint keys only. Keep tensor storage shared.
        legacy = {
            k: v
            for k, v in model.state_dict().items()
            if not k.startswith("attention_network.")
        }
        model.load_state_dict(legacy, strict=True)
        with_retired_mtm = dict(model.state_dict())
        with_retired_mtm["attention_network.mtm_slot.weight"] = torch.zeros(1, 1)
        with_retired_mtm["attention_network.mtm_proj.weight"] = torch.zeros(1, 1)
        with_retired_mtm["attention_network.mtm_obj_proj.weight"] = torch.zeros(1, 1)
        model.load_state_dict(with_retired_mtm, strict=True)
    finally:
        model.End()
        model.symbolSpace.soft_reset()


def test_proprioception_takes_rows_of_the_field_and_the_trunk_reads_them():
    """The record sits on rows of the cognitive state after every other, on
    the for lane, and only in the present field. With the trunk's read of
    them at its start the units are those of a state without the record;
    once it is not, lighting one row changes the units, and a row past the
    record does not exist to be lit."""
    from RequestRead import RequestRead
    from Proprioception import OWN, SEATS, seated
    B, V = 2, 6
    opened = torch.rand(B, V, 2)
    for bind in (0, 3):
        cog = CognitiveState.from_open(opened, primed=torch.rand(B, V, 2), bind_slots=bind)
        record = torch.zeros(B, 9)
        record[0, 2] = record[1, 5] = 1.
        with_record = cog.with_proprioception(seated(record))
        assert with_record.effective_base == V and with_record.bind_slots == bind
        assert with_record.symbols.shape[1] == V + bind + SEATS
        assert torch.equal(with_record.symbols[:, :V + bind], cog.symbols)
        assert torch.equal(with_record.proprio_slice[:, :9, 0], record)
        assert not bool(with_record.proprio_slice[..., 1].any()) and not bool(with_record.proprio_slice[:, 9:].any())
        for name in ('primed', 'opened'):
            assert not bool(getattr(with_record, name)[:, V + bind:][:, bind:].any())
        assert torch.equal(with_record.bind_slice, cog.bind_slice)
        assert torch.equal(with_record.detached().proprio_slice, with_record.proprio_slice)
        with pytest.raises(ValueError):
            with_record.with_proprioception(seated(record))
        rr = RequestRead(rows=V, width=8, concept_dim=0, stack=(0, 0), codebook=None)
        found = torch.ones(B, dtype=torch.bool)
        plain = rr.encode_cognitive_state(cog, found)
        torch.testing.assert_close(rr.encode_cognitive_state(with_record, found), plain, rtol=0, atol=0)
        with torch.no_grad():
            rr.proprio_proj.weight.copy_(torch.rand_like(rr.proprio_proj.weight) + .5)
            rr.first.bias.fill_(1.)        # keep the units off the rectifier's floor
        lit = rr.encode_cognitive_state(with_record, found)
        base = rr.encode_cognitive_state(cog, found)
        assert bool((lit - base).abs().gt(0).any(-1).all())
        other = torch.zeros(B, 9)
        other[0, 3] = other[1, 5] = 1.
        moved = rr.encode_cognitive_state(cog.with_proprioception(seated(other)), found)
        assert not torch.equal(moved[0], lit[0]) and torch.equal(moved[1], lit[1])
    with pytest.raises(ValueError):
        seated(torch.zeros(B, SEATS - OWN + 1))


def test_attention_writes_its_own_percepts_and_reads_them_the_next_round():
    """Attention's own percepts are the last rows of proprioception. They
    start silent; the write carries a gradient to the head, and what one
    round writes moves the units of the next."""
    import math
    from CognitiveState import CognitiveState
    from Proprioception import OWN, SEATS, seated
    from RequestRead import RequestRead
    from util import TheXMLConfig
    B, V = 2, 6
    assert OWN == int(TheXMLConfig.get('architecture.attentionPercepts'))
    rr = RequestRead(rows=V, width=8, concept_dim=0, stack=(0, 0), codebook=None)
    cog = CognitiveState.from_open(torch.rand(B, V, 2), primed=torch.rand(B, V, 2))
    found = torch.ones(B, dtype=torch.bool)
    record = torch.zeros(B, 9)
    start = float(TheXMLConfig.get('architecture.requestReadStart'))
    with torch.no_grad():
        rr.first.bias.fill_(1.)            # keep the units off the rectifier's floor
    first = rr.encode_cognitive_state(cog.with_proprioception(seated(record, torch.zeros(B, OWN))), found)
    written = rr.own_percepts(first)
    assert written.shape == (B, OWN) and written.requires_grad
    torch.testing.assert_close(written, torch.full((B, OWN), 1 / (1 + math.exp(-start))))
    rows = seated(record, written)
    assert rows.shape == (B, SEATS, 2)
    assert torch.equal(rows[:, SEATS - OWN:, 0], written) and not bool(rows[..., 1].any())
    # With weights on the head and on the rows, the next round's units
    # depend on the write, and the gradient reaches the head through them.
    with torch.no_grad():
        rr.own_head.weight.copy_(torch.rand_like(rr.own_head.weight))
        rr.own_head.bias.zero_()
        rr.proprio_proj.weight.copy_(torch.rand_like(rr.proprio_proj.weight) + .5)
    silent = rr.encode_cognitive_state(cog.with_proprioception(seated(record, torch.zeros(B, OWN))), found)
    written = rr.own_percepts(silent)
    second = rr.encode_cognitive_state(cog.with_proprioception(seated(record, written)), found)
    assert bool((second - silent).abs().gt(0).any(-1).all())
    second.sum().backward()
    assert rr.own_head.weight.grad is not None and bool(rr.own_head.weight.grad.abs().gt(0).any())


def test_percepts_are_rows_of_the_state_and_everything_and_nothing_light_them():
    """Each occurrence of the sentence has a row after the binding seats.
    ``everything`` lights every percept at its own activity, sought and
    avoided alike; ``nothing`` lights no percept and no concept, and leaves
    the binding seats and the occurrences' own activity as they were."""
    B, V, O = 2, 8, 5
    opened = torch.rand(B, V, 2)
    own = torch.tensor([[1., 0.5, 0., 0.25, 1.], [0., 1., 1., 0.125, 0.5]])
    state = CognitiveState.from_open(opened, bind_slots=2).with_percepts(own)
    assert state.percept_slots == O and state.total_symbols == V + 2 + O
    assert state.percept_range == slice(V + 2, V + 2 + O)
    torch.testing.assert_close(state.percept_own, own)
    # Seated, no percept is lit.
    activity, lanes = state.lit_percepts()
    assert not activity.any() and not lanes.any()
    wide = state.everything()
    activity, lanes = wide.lit_percepts()
    torch.testing.assert_close(activity, own)
    assert bool((lanes[own > 0] == 1).all()) and not lanes[own == 0].any()
    torch.testing.assert_close(wide.symbols[:, :V], opened)
    seats = torch.rand(B, 2, 2)
    closed = wide.write_bind_seats(seats).nothing()
    assert not closed.symbols[:, :V].any() and not closed.lit_percepts()[0].any()
    torch.testing.assert_close(closed.bind_slice, seats)
    torch.testing.assert_close(closed.percept_own, own)
    # Proprioception's rows come after the percepts, and the base rows can
    # be replaced alone.
    record = torch.rand(B, 3, 2)
    full = wide.with_proprioception(record)
    torch.testing.assert_close(full.proprio_slice, record)
    torch.testing.assert_close(full.lit_percepts()[0], own)
    fresh = torch.rand(B, V, 2)
    replaced = full.with_symbols(fresh)
    torch.testing.assert_close(replaced.symbols[:, :V], fresh)
    torch.testing.assert_close(replaced.proprio_slice, record)
    with pytest.raises(ValueError):
        full.with_percepts(own)
