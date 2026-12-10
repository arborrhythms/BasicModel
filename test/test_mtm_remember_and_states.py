"""Tests for direct-to-LTM remember(), conceptual-field reconstruction loss, maxStates cap,
and unified CognitiveState reserved-tail perception."""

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
from Memory import LTM0, STMChunks  # noqa: E402
from ValueOps import remember_to_ltm, state_code_table  # noqa: E402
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


def test_remember_to_ltm_tags_state_and_charges_field_reconstruction_loss():
    B, V, D = 2, 12, 8
    ltm = LTM0(D + 16, capacity=32, percept_width=16, content_width=D)
    table = state_code_table(4, dtype=torch.float32)
    decoder = torch.randn(V, D)
    idea = torch.randn(B, D, requires_grad=True)
    field = torch.randn(B, V, 2)
    gate = torch.tensor([True, False])

    res = remember_to_ltm(
        ltm,
        idea,
        field,
        state_code=torch.stack((table[0], table[1])),
        symbol_decoder=decoder,
        evidence=torch.tensor([[0.9, 0.1], [0.8, 0.2]]),
        order=torch.tensor([0, 1]),
        gate=gate,
        source_event_id=("s", 0),
    )
    assert res["rows"] == (0,) and len(ltm) >= 1
    assert ltm.rows_for_source_event((("s", 0), 0)) == (0,)
    torch.testing.assert_close(ltm._state_codes[res["rows"][0]], table[0])
    res["reconstruction_loss"].backward()
    assert idea.grad is not None and float(idea.grad[0].abs().sum()) > 0.0
    assert float(idea.grad[1].abs().sum()) == 0.0


def test_remember_writes_directly_to_ltm_with_state_and_recon_loss(tmp_path, monkeypatch):
    from SentenceAttends import Attends
    from taught_cut import install as install_cut, taught_cut
    from test_item17_places import nominate
    from test_item18_expect import read

    model = install_cut(
        _small_model(
            tmp_path,
            monkeypatch,
            rules_available="attend done enqueue remember",
            architecture_overrides={
                "maxStates": 4,
                "stmSentenceReset": True,
                "singlePassExplore": True,
                "explorePaths": 1,
            },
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

        def inspect_round(self, state, rounds, inputs, held_stack, slots, grammar, buffer,
                          pool_carry=None, rem_carry=None):
            if rem_carry is not None:
                s_idx, _v, _t, _o, s_valid, _ls, lc = rem_carry
                observed_states.append((
                    int(s_idx[0].item()),
                    int(held_stack[STMChunks.DEPTH][0].item()),
                    tuple(bool(x) for x in s_valid[0].tolist()),
                    int(lc[0].item()),
                ))
                if int(s_idx[0].item()) > len(depths_after_remember):
                    depths_after_remember.append(int(held_stack[STMChunks.DEPTH][0].item()))
            return choose_round(
                self, state, rounds, inputs, held_stack, slots, grammar, buffer,
                pool_carry=pool_carry, rem_carry=rem_carry,
            )

        def spy_run(self, *args, **kwargs):
            nonlocal attends_calls
            attends_calls += 1
            return orig_attends_run(self, *args, **kwargs)

        monkeypatch.setattr(chooser, "choose_look", scripted_choice)
        monkeypatch.setattr(Attends, "_choose_round", inspect_round)
        monkeypatch.setattr(Attends, "run", spy_run)

        read(model, "alpha beta gamma", training=True)

        assert attends_calls == 1
        assert remembers_done == 2
        assert depths_after_remember == [0, 0]
        assert any(s == 1 and slots[:2] == (True, False) and lc == 1 for s, _, slots, lc in observed_states)
        assert any(s == 2 and slots[:3] == (True, True, False) and lc == 2 for s, _, slots, lc in observed_states)

        event_rows = model.ltm.rows_for_source_event((("sentence", 0), 0))
        assert len(event_rows) == 2
        table = state_code_table(4, device=model.ltm._state_codes.device, dtype=model.ltm._state_codes.dtype)
        torch.testing.assert_close(model.ltm._state_codes[event_rows[0]], table[0], rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(model.ltm._state_codes[event_rows[1]], table[1], rtol=1e-4, atol=1e-4)
        assert not hasattr(model._concept_owner().mtm, "retrieved")
        assert not hasattr(model._concept_owner().mtm, "_retrieved_meta")
        assert not hasattr(model._concept_owner().mtm, "remembered_buffer")
        assert not hasattr(model._concept_owner().mtm, "objects")
        assert getattr(model, "_pending_direct_remembers", None) is None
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


def test_attention_network_reads_reserved_tail_uniformly_and_owns_params_cleanly(tmp_path, monkeypatch):
    for sep in (False, True):
        model = _small_model(
            tmp_path / f"tail_{int(sep)}",
            monkeypatch,
            rules_available="attend done enqueue remember",
            architecture_overrides={"maxStates": 4, "separateChooser": sep},
        )
        try:
            att_net = model.attention_network
            rr = model.request_read
            groups = model.objective_parameter_groups(model.getOptimizer())
            att_ids = {id(p) for p in groups["attention"]}
            assert id(rr.tail_proj.weight) in att_ids

            V = int(model._concept_owner().nVectors)
            D = int(model.conceptualSpace.concept_dim)
            cog_base = CognitiveState.from_open(torch.zeros((1, V, 2)))
            cog_a = CognitiveState.from_open(torch.zeros((1, V, 2)), bind_slots=4)
            cog_a = cog_a.write_bind_seats(torch.ones((1, 4, 2)))
            cog_b = cog_a.write_bind_seats(torch.tensor([[[1.0, 0.0], [0.0, 1.0], [0.0, 0.0], [0.0, 0.0]]]))
            found = torch.ones(1, dtype=torch.bool)
            stm = STMChunks.empty(1, model.conceptualSpace.stm.capacity, D, percepts=2)

            # Zero-init parity: tail_proj starts at zero so reserved tail preserves parity.
            h_base = att_net.encode_round(cog_base, found, stack=stm)
            h_zero = att_net.encode_round(cog_a, found, stack=stm)
            torch.testing.assert_close(h_base, h_zero)

            with torch.no_grad():
                rr.tail_proj.weight.fill_(0.15)
            h_a = att_net.encode_round(cog_a, found, stack=stm)
            h_b = att_net.encode_round(cog_b, found, stack=stm)
            assert not torch.allclose(h_a, h_base)
            assert not torch.allclose(h_a, h_b)

            R = int(model._stm_reducer()._menu_rows.shape[0])
            codes = model.where_registry.operation_where_codes(R)
            assert torch.unique(codes, dim=0).shape[0] == R
        finally:
            model.End()


def test_remember_and_tail_fullgraph_compile():
    device = torch.device("mps" if os.environ.get("BASICMODEL_DEVICE", "cpu") == "mps" and torch.backends.mps.is_available() else "cpu")
    B, V, D = 2, 16, 8
    ltm = LTM0(D + 16, capacity=32, percept_width=16, content_width=D)
    del ltm
    decoder = torch.randn(V, D, device=device)

    def fn(idea, field, dec, gate):
        res = remember_to_ltm(None, idea, field, symbol_decoder=dec, gate=gate)
        return res["reconstruction_loss"], res["per_item_loss"]

    idea = torch.ones((B, D), device=device)
    field = torch.zeros((B, V, 2), device=device)
    gate = torch.tensor([True, False], device=device)
    eager_l, eager_pi = fn(idea, field, decoder, gate)
    backend = "inductor" if device.type == "mps" else "eager"
    compiled = torch.compile(fn, backend=backend, fullgraph=True)
    comp_l, comp_pi = compiled(idea, field, decoder, gate)
    torch.testing.assert_close(comp_l, eager_l, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(comp_pi, eager_pi, rtol=1e-4, atol=1e-4)


def test_ltm_compaction_and_long_run_scratch_cleanup(tmp_path, monkeypatch):
    model = _small_model(tmp_path, monkeypatch)
    try:
        ltm = model.ltm
        table = state_code_table(3)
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
