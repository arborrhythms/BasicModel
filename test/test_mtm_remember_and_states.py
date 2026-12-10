"""Tests for maxStates, MTM multi-.state remembered trees, remember(), and LTM close flush."""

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

from CognitiveState import CognitiveState  # noqa: E402
from Language import LanguageSpace  # noqa: E402
from Memory import MTMRememberedBuffer, STMChunks  # noqa: E402
from reading_fixtures import push_action, pushing, use_eager_reading  # noqa: E402
from test_compiled_word_chunk import _tiny_canonical_model  # noqa: E402


def _small_model(
    tmp_path,
    monkeypatch,
    *,
    batch_size=1,
    rules_available="attend done enqueue remember",
    architecture_overrides=None,
):
    tmp_path.mkdir(parents=True, exist_ok=True)
    use_eager_reading(monkeypatch)
    return _tiny_canonical_model(
        tmp_path,
        monkeypatch,
        batch_size=batch_size,
        concept_rows=64,
        dimension=16,
        ltm_capacity=64,
        language_overrides={"rulesAvailable": rules_available},
        architecture_overrides=architecture_overrides,
    )


def test_max_states_default_and_xml_override(tmp_path, monkeypatch):
    from util import TheXMLConfig

    xsd_text = (_ROOT / "data" / "model.xsd").read_text()
    assert '<xs:element name="maxStates" type="xs:positiveInteger" minOccurs="0"/>' in xsd_text
    assert "<maxStates>4</maxStates>" in (_ROOT / "data" / "model.xml").read_text()

    m_default = _small_model(tmp_path / "dflt", monkeypatch)
    try:
        assert not m_default.single_pass_explore
        assert m_default.max_states == 4
        assert m_default.attention_network.max_states == 4
    finally:
        m_default.End()

    m_custom = _small_model(
        tmp_path / "custom",
        monkeypatch,
        architecture_overrides={"maxStates": 3, "singlePassExplore": True},
    )
    try:
        assert m_custom.single_pass_explore
        assert m_custom.max_states == 3
        assert m_custom.attention_network.max_states == 3
        assert int(TheXMLConfig.get("architecture.maxStates")) == 3
    finally:
        m_custom.End()


def test_single_pass_without_remember_offers_downstream_departures(tmp_path, monkeypatch):
    from SentenceAttends import Attends
    import SentenceCredit
    from test_item18_expect import read

    model = _small_model(
        tmp_path,
        monkeypatch,
        rules_available="attend done enqueue",
        architecture_overrides={"singlePassExplore": True},
    )
    passes, menus = [], []
    run, depart = Attends.run, SentenceCredit.departure

    def counted(self, *args, **kwargs):
        passes.append(self)
        return run(self, *args, **kwargs)

    def observed(attention, compose, **options):
        assert attention is None and compose.shape[1] == 0
        assert options.get("binds") is None and options.get("closings") is None
        menus.append((options["thought"], options["output"]))
        return depart(attention, compose, **options)

    monkeypatch.setattr(Attends, "run", counted)
    monkeypatch.setattr(SentenceCredit, "departure", observed)
    try:
        read(model, "a b", training=True)
        assert model._last_exploratory_mode == "single_pass"
        assert len(passes) == 1 and len(menus) == model.explore_paths
    finally:
        model.End()


def test_mtm_remembered_buffer_snapshots_clears_advances_and_caps():
    B, S, E, D = 2, 3, 4, 8
    stm = STMChunks.empty(B, E, D, percepts=2)
    buf = MTMRememberedBuffer.empty(B, S, stm)
    table = MTMRememberedBuffer.state_table(S, device=stm[0].device, dtype=stm[0].dtype)

    v0 = torch.tensor([[1.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0],
                       [0.0, 1.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.0]])
    stm, _ = STMChunks.deposit(
        stm,
        v0,
        torch.tensor([True, True]),
        order=torch.tensor([0, 0]),
        truth=torch.tensor([[0.9, 0.1], [0.8, 0.2]]),
        chunk_state=MTMRememberedBuffer.current_state_code(buf, table),
    )
    assert STMChunks.root(stm).tolist() == [0, 0]

    # Remember stream 0 only; stream 1 stays in STM and MTM slot_valid remains False.
    buf, stm = MTMRememberedBuffer.remember(buf, stm, torch.tensor([True, False]), state_table=table)
    assert buf.state_index.tolist() == [1, 0]
    assert buf.slot_valid[0].tolist() == [True, False, False]
    assert buf.slot_valid[1].tolist() == [False, False, False]
    assert STMChunks.root(stm)[0].item() < 0
    assert int(stm[STMChunks.DEPTH][0].item()) == 0
    assert STMChunks.root(stm)[1].item() >= 0
    torch.testing.assert_close(buf.state_code[0, 0], table[0])

    # Deposit and remember two more states on stream 0 (filling S=3), then verify cap.
    for slot in (1, 2):
        vec = torch.full((B, D), float(slot + 1))
        stm, _ = STMChunks.deposit(
            stm,
            vec,
            torch.tensor([True, False]),
            order=torch.tensor([slot, 0]),
            truth=torch.tensor([[0.7, 0.1], [0.0, 0.0]]),
            chunk_state=MTMRememberedBuffer.current_state_code(buf, table),
        )
        buf, stm = MTMRememberedBuffer.remember(buf, stm, torch.tensor([True, False]), state_table=table)
        torch.testing.assert_close(buf.state_code[0, slot], table[slot])

    assert buf.state_index.tolist() == [3, 0]
    assert buf.slot_valid[0].tolist() == [True, True, True]

    # 4th remember on stream 0 at capacity must not overwrite or advance state_index past S=3.
    before_intension = buf.intension.clone()
    stm, _ = STMChunks.deposit(
        stm,
        torch.full((B, D), 9.0),
        torch.tensor([True, False]),
        order=torch.tensor([0, 0]),
    )
    buf, stm = MTMRememberedBuffer.remember(buf, stm, torch.tensor([True, False]), state_table=table)
    assert buf.state_index.tolist() == [3, 0]
    assert STMChunks.root(stm)[0].item() >= 0
    torch.testing.assert_close(buf.intension, before_intension)

    slot_feats, slot_valid, state_frac = MTMRememberedBuffer.attention_features(buf)
    assert slot_feats.shape == (B, S, D + 5)
    assert slot_valid.shape == (B, S)
    assert state_frac.shape == (B, 1)
    assert float(slot_feats[1].abs().sum()) == 0.0
    assert float(slot_feats[0].abs().sum()) > 0.0
    assert pytest.approx(float(state_frac[0, 0])) == 1.0


def test_remember_snapshots_stm_to_mtm_advances_state_and_flushes_to_ltm(tmp_path, monkeypatch):
    from SentenceAttends import Attends
    from taught_cut import install as install_cut, taught_cut
    from test_item17_places import nominate
    from test_item18_expect import read

    model = install_cut(
        _small_model(
            tmp_path,
            monkeypatch,
            rules_available="attend done enqueue remember",
            architecture_overrides={"maxStates": 4, "stmSentenceReset": True, "explorePaths": 1},
        ),
        taught_cut(),
    )
    try:
        nominate(model, ("alpha", "beta", "gamma"))
        chooser = model._stm_reducer()
        choose_look = chooser.choose_look
        names = LanguageSpace.TREE_OPERATORS
        remember_idx = names.index("remember")

        remember_after_pushes = [1, 2]
        pushed_count = 0
        remembers_done = 0
        depths_after_remember = []
        observed_states = []
        attends_calls = 0
        choose_round = Attends._choose_round
        orig_attends_run = Attends.run

        def scripted_choice(key, can_attend, **options):
            nonlocal pushed_count, remembers_done
            push = pushing(chooser, options, can_attend)
            push_col = int(push_action(chooser, options))
            if remembers_done < len(remember_after_pushes) and pushed_count == remember_after_pushes[remembers_done]:
                assert bool(options["tree_open"][0, remember_idx]), "remember must be legal when rooted and below maxStates"
                remembers_done += 1
                action = can_attend.long().new_full(can_attend.shape, push_col + 1 + remember_idx)
            elif bool(push.any()):
                pushed_count += 1
                action = can_attend.long().new_full(can_attend.shape, push_col)
            elif bool(can_attend.any()):
                action = torch.zeros_like(can_attend, dtype=torch.long)
            else:
                action = torch.ones_like(can_attend, dtype=torch.long)
            options["replay_action"] = action
            return choose_look(key, can_attend, **options)

        def inspect_round(self, state, rounds, inputs, held_stack, slots, grammar, buffer, mtm_buf=None):
            if mtm_buf is not None:
                observed_states.append((
                    int(mtm_buf.state_index[0].item()),
                    int(held_stack[STMChunks.DEPTH][0].item()),
                    tuple(bool(x) for x in mtm_buf.slot_valid[0].tolist()),
                ))
                if int(mtm_buf.state_index[0].item()) > len(depths_after_remember):
                    depths_after_remember.append(int(held_stack[STMChunks.DEPTH][0].item()))
            return choose_round(self, state, rounds, inputs, held_stack, slots, grammar, buffer, mtm_buf=mtm_buf)

        def spy_run(self, *args, **kwargs):
            nonlocal attends_calls
            attends_calls += 1
            return orig_attends_run(self, *args, **kwargs)

        monkeypatch.setattr(chooser, "choose_look", scripted_choice)
        monkeypatch.setattr(Attends, "_choose_round", inspect_round)
        monkeypatch.setattr(Attends, "run", spy_run)

        with torch.no_grad():
            read(model, "alpha beta gamma")

        assert attends_calls == 1
        assert getattr(model, "_last_exploratory_mode", None) == "mtm_single_pass"
        assert remembers_done == 2
        assert depths_after_remember == [0, 0]
        assert any(s == 1 and slots[:2] == (True, False) for s, _, slots in observed_states)
        assert any(s == 2 and slots[:3] == (True, True, False) for s, _, slots in observed_states)

        event_rows = model.ltm.rows_for_source_event((("sentence", 0), 0))
        assert len(event_rows) == 1
        win_row = event_rows[0]
        win_state = model.ltm._state_codes[win_row]
        table = MTMRememberedBuffer.state_table(4, device=win_state.device, dtype=win_state.dtype)
        assert any(torch.allclose(win_state, table[i], rtol=1e-4, atol=1e-4) for i in range(3))
        assert len(model._concept_owner().mtm.retrieved(0)) >= 1
        assert model._concept_owner().mtm.remembered_buffer() is None
        assert getattr(model, "_last_mtm_flushed_rows", None) is None
    finally:
        model.End()


def test_remember_legality_empty_stm_and_max_states_cap(tmp_path, monkeypatch):
    from taught_cut import install as install_cut, taught_cut
    from test_item17_places import nominate
    from test_item18_expect import read

    model = install_cut(
        _small_model(
            tmp_path,
            monkeypatch,
            rules_available="attend done enqueue remember",
            architecture_overrides={"maxStates": 1, "stmSentenceReset": True},
        ),
        taught_cut(),
    )
    try:
        nominate(model, ("alpha", "gamma"))
        chooser = model._stm_reducer()
        choose_look = chooser.choose_look
        remember_idx = LanguageSpace.TREE_OPERATORS.index("remember")
        saw_empty_illegal = False
        saw_cap_illegal = False
        did_remember = False

        def check_legality(key, can_attend, **options):
            nonlocal saw_empty_illegal, saw_cap_illegal, did_remember
            tree_open = options["tree_open"]
            push = pushing(chooser, options, can_attend)
            push_col = int(push_action(chooser, options))
            if not saw_empty_illegal and not did_remember:
                assert not bool(tree_open[0, remember_idx])
                saw_empty_illegal = True
                action = torch.zeros_like(can_attend, dtype=torch.long)
            elif bool(tree_open[0, remember_idx]) and not did_remember:
                did_remember = True
                action = can_attend.long().new_full(can_attend.shape, push_col + 1 + remember_idx)
            elif bool(push.any()):
                if did_remember:
                    assert not bool(tree_open[0, remember_idx])
                    saw_cap_illegal = True
                action = can_attend.long().new_full(can_attend.shape, push_col)
            elif bool(can_attend.any()):
                action = torch.zeros_like(can_attend, dtype=torch.long)
            else:
                assert not bool(tree_open[0, remember_idx])
                saw_cap_illegal = True
                action = torch.ones_like(can_attend, dtype=torch.long)
            options["replay_action"] = action
            return choose_look(key, can_attend, **options)

        monkeypatch.setattr(chooser, "choose_look", check_legality)
        with torch.no_grad():
            read(model, "alpha beta gamma")

        assert saw_empty_illegal and did_remember and saw_cap_illegal
    finally:
        model.End()


def test_attention_network_sees_mtm_states_and_owns_params_cleanly(tmp_path, monkeypatch):
    for sep in (False, True):
        model = _small_model(
            tmp_path / f"sep_{int(sep)}",
            monkeypatch,
            rules_available="attend done enqueue remember",
            architecture_overrides={"maxStates": 4, "separateChooser": sep},
        )
        try:
            att_net = model.attention_network
            groups = model.objective_parameter_groups(model.getOptimizer())
            att_ids = {id(p) for p in groups["attention"]}
            assert id(att_net.mtm_slot.weight) in att_ids
            assert id(att_net.mtm_slot.bias) in att_ids
            assert id(att_net.mtm_proj.weight) in att_ids

            V = int(model._concept_owner().nVectors)
            D = int(model.conceptualSpace.concept_dim)
            cog = CognitiveState.from_open(torch.zeros((1, V, 2)))
            found = torch.ones(1, dtype=torch.bool)
            stm = STMChunks.empty(1, model.conceptualSpace.stm.capacity, D, percepts=2)
            buf_empty = MTMRememberedBuffer.empty(1, model.max_states, stm)
            stm_a, _ = STMChunks.deposit(stm, torch.full((1, D), 1.0), torch.tensor([True]))
            buf_a, _ = MTMRememberedBuffer.remember(buf_empty, stm_a, torch.tensor([True]))
            stm_b, _ = STMChunks.deposit(stm, torch.full((1, D), -1.0), torch.tensor([True]))
            buf_b, _ = MTMRememberedBuffer.remember(buf_empty, stm_b, torch.tensor([True]))

            # Zero-init parity: MTM weights start at zero so initial round output matches mtm_state=None.
            h_none = att_net.encode_round(cog, found, stack=stm, mtm_state=None)
            h_zero = att_net.encode_round(cog, found, stack=stm, mtm_state=buf_a)
            torch.testing.assert_close(h_none, h_zero)

            with torch.no_grad():
                att_net.mtm_proj.weight.fill_(0.05)
                att_net.mtm_slot.bias.fill_(0.1)
            h_a = att_net.encode_round(cog, found, stack=stm, mtm_state=buf_a)
            h_b = att_net.encode_round(cog, found, stack=stm, mtm_state=buf_b)
            assert not torch.allclose(h_a, h_b)

            R = int(model._stm_reducer()._menu_rows.shape[0])
            codes = model.where_registry.operation_where_codes(R)
            assert torch.unique(codes, dim=0).shape[0] == R
        finally:
            model.End()


def test_remember_and_attention_mtm_fullgraph_compile():
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    B, S, E, D = 2, 4, 4, 8
    stm = STMChunks.empty(B, E, D, percepts=2, device=device)
    stm, _ = STMChunks.deposit(
        stm,
        torch.ones((B, D), device=device),
        torch.tensor([True, True], device=device),
        order=torch.zeros(B, dtype=torch.long, device=device),
    )
    buf = MTMRememberedBuffer.empty(B, S, stm)
    table = MTMRememberedBuffer.state_table(S, device=device, dtype=torch.float32)
    gate = torch.tensor([True, False], device=device)

    slot_lin = torch.nn.Linear(D + 5, 16, device=device)
    proj_lin = torch.nn.Linear(S * 16 + 1, 32, bias=False, device=device)

    def fn(b_tup, s_tup, g, t):
        nb, ns = MTMRememberedBuffer.remember(MTMRememberedBuffer(*b_tup), s_tup, g, state_table=t)
        feats, valid, frac = MTMRememberedBuffer.attention_features(nb)
        emb = torch.relu(slot_lin(feats)) * valid.to(feats)[..., None]
        h = proj_lin(torch.cat((emb.flatten(1), frac), dim=-1))
        return h, nb.state_index, STMChunks.root(ns)

    eager_h, eager_idx, eager_root = fn(tuple(buf), stm, gate, table)
    compiled = torch.compile(fn, fullgraph=True)
    comp_h, comp_idx, comp_root = compiled(tuple(buf), stm, gate, table)
    torch.testing.assert_close(comp_h, eager_h, rtol=1e-4, atol=1e-4)
    assert torch.equal(comp_idx, eager_idx)
    assert torch.equal(comp_root, eager_root)


def test_attention_network_sees_mtm_object_store_and_remembered_trees(tmp_path, monkeypatch):
    for sep in (False, True):
        model = _small_model(
            tmp_path / f"obj_{int(sep)}",
            monkeypatch,
            rules_available="attend done enqueue remember",
            architecture_overrides={"maxStates": 4, "separateChooser": sep},
        )
        try:
            att_net = model.attention_network
            groups = model.objective_parameter_groups(model.getOptimizer())
            att_ids = {id(p) for p in groups["attention"]}
            assert id(att_net.mtm_obj_proj.weight) in att_ids

            owner = model._concept_owner()
            obj_store = owner.mtm.objects
            V = int(owner.nVectors)
            D = int(model.conceptualSpace.concept_dim)
            cog = CognitiveState.from_open(torch.zeros((1, V, 2)))
            found = torch.ones(1, dtype=torch.bool)
            stm = STMChunks.empty(1, model.conceptualSpace.stm.capacity, D, percepts=2)

            obj_store.reset()
            obj_store.valid[0, 0] = True
            obj_store.object_ids[0, 0] = 1
            obj_store.profile[0, 0] = 1.0
            obj_store.activity[0, 0] = 0.8
            obj_store.timeline_len[0, 0] = 2
            sum_a = obj_store.attention_summary(1, width=D)
            assert sum_a.shape == (1, D + 3)

            obj_store.profile[0, 0] = -1.0
            sum_b = obj_store.attention_summary(1, width=D)

            h_none = att_net.encode_round(cog, found, stack=stm)
            h_zero = att_net.encode_round(cog, found, stack=stm, mtm_objects=sum_a)
            torch.testing.assert_close(h_none, h_zero)

            with torch.no_grad():
                att_net.mtm_obj_proj.weight.fill_(0.05)
            h_a = att_net.encode_round(cog, found, stack=stm, mtm_objects=sum_a)
            h_b = att_net.encode_round(cog, found, stack=stm, mtm_objects=sum_b)
            assert not torch.allclose(h_a, h_b)

            # Verify materialize_slot reconstructs STMChunks faithfully for downstream single-pass scoring.
            buf_e = MTMRememberedBuffer.empty(1, model.max_states, stm)
            stm_dep, _ = STMChunks.deposit(
                stm,
                torch.full((1, D), 0.75),
                torch.tensor([True]),
                order=torch.tensor([0]),
                chunk_state=MTMRememberedBuffer.current_state_code(buf_e),
            )
            buf_r, stm_clr = MTMRememberedBuffer.remember(buf_e, stm_dep, torch.tensor([True]))
            assert int(stm_clr[STMChunks.DEPTH][0].item()) == 0
            restored = MTMRememberedBuffer.materialize_slot(buf_r, 0, stm_clr)
            assert int(restored[STMChunks.DEPTH][0].item()) == 1
            root_idx = int(STMChunks.root(restored)[0].item())
            assert root_idx >= 0
            torch.testing.assert_close(restored[STMChunks.BUFFER][0, root_idx], torch.full((D,), 0.75))
            torch.testing.assert_close(restored[STMChunks.STATE][0, root_idx], buf_r.state_code[0, 0])
        finally:
            model.End()


def test_ltm_compaction_and_long_run_scratch_cleanup(tmp_path, monkeypatch):
    model = _small_model(tmp_path, monkeypatch)
    try:
        ltm = model.ltm
        table = MTMRememberedBuffer.state_table(3)
        r0 = ltm.append_idea(torch.ones(ltm.nDim), trust=0.8, state_code=table[0], source_event_id=("s", 0))
        r1 = ltm.append_idea(-torch.ones(ltm.nDim), trust=0.6, state_code=table[1], source_event_id=("s", 1))
        assert r0 == 0 and r1 == 1
        ltm.compact_rows([r1])
        assert len(ltm) == 1
        torch.testing.assert_close(ltm._state_codes[0], table[1])
        assert float(ltm._state_codes[1].abs().sum()) == 0.0
        assert ltm.rows_for_source_event(("s", 0)) == ()
        assert ltm.rows_for_source_event(("s", 1)) == (0,)

        model.request_read.clear_caches()
        assert model.request_read._opened_given_cache is None
        assert model.request_read._memory_given_cache is None
        assert model.request_read._inv_norm_cache is None
    finally:
        model.End()
