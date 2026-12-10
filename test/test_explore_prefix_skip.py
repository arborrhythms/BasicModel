"""Exact equivalence and fallback tests for no-prefix-replay explore resume."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest
import torch
from torch.utils._pytree import tree_flatten

os.environ.setdefault("BASICMODEL_DEVICE", "cpu")

ROOT = Path(__file__).resolve().parents[1]
BIN = ROOT / "bin"
if str(BIN) not in sys.path:
    sys.path.insert(0, str(BIN))


def _build_pair_model(tmp_path, monkeypatch, *, explore_paths=1):
    import util
    from test_compiled_word_chunk import _tiny_canonical_model

    monkeypatch.setattr(util, "TheCompileBackend", "none")
    model = _tiny_canonical_model(
        tmp_path,
        monkeypatch,
        batch_size=2,
        word_buckets="8",
        input_width=32,
        concept_rows=32,
        training_overrides={"reconstructionPlacement": "eager"},
        architecture_overrides={"singlePassExplore": False, "explorePaths": explore_paths, "omissionTarget": 1},
    )
    model._tensor_peer_while_eager = True
    model.inputSpace.data.has_supervised_outputs = False
    return model


def _compare_trees(actual, expected, *, label):
    a_leaves, a_spec = tree_flatten(actual)
    e_leaves, e_spec = tree_flatten(expected)
    assert a_spec == e_spec, f"{label} pytree mismatch"
    assert len(a_leaves) == len(e_leaves)
    for idx, (a_val, e_val) in enumerate(zip(a_leaves, e_leaves, strict=True)):
        if torch.is_tensor(a_val) and torch.is_tensor(e_val):
            torch.testing.assert_close(a_val, e_val, rtol=0, atol=0, msg=f"{label}[{idx}]")
        else:
            assert a_val == e_val, f"{label}[{idx}] mismatch: {a_val!r} != {e_val!r}"


def _compare_observations(actual, expected):
    assert set(actual) == set(expected)
    seats_a = actual["seats"].long().tolist()
    seats_e = expected["seats"].long().tolist()
    assert seats_a == seats_e
    for key in sorted(actual):
        if key in ("ids", "evidence"):
            for turn, seats in enumerate(seats_a):
                if seats > 0:
                    torch.testing.assert_close(
                        actual[key][turn, :seats],
                        expected[key][turn, :seats],
                        rtol=0,
                        atol=0,
                        msg=f"observations[{key}][turn={turn}]",
                    )
        else:
            torch.testing.assert_close(actual[key], expected[key], rtol=0, atol=0, msg=f"observations[{key}]")


def _run_case(
    tmp_path,
    *,
    allow_prefix_resume,
    departure_builder,
    texts,
    read_source_order=False,
    encourage_looks=False,
):
    import SentenceCredit
    import util
    from SentenceAttends import Attends

    with pytest.MonkeyPatch.context() as mp:
        sub_dir = tmp_path / f"run_{'on' if allow_prefix_resume else 'off'}"
        sub_dir.mkdir(parents=True, exist_ok=True)
        util.init_device("cpu")
        model = _build_pair_model(sub_dir, mp, explore_paths=1)
        if encourage_looks:
            chooser = model._stm_reducer()
            orig_menu = chooser.menu_scores

            def biased_menu(key, prefix=None):
                scores = orig_menu(key, prefix)
                attend_col = chooser._look_menu_columns[0]
                mask = torch.zeros(scores.shape[-1], device=scores.device, dtype=scores.dtype)
                mask[attend_col] = 20.0
                return scores + mask

            mp.setattr(chooser, "menu_scores", biased_menu)
        if read_source_order:
            from reading_fixtures import read_in_source_order

            read_in_source_order(model, mp)
        model._allow_prefix_resume = allow_prefix_resume

        records = {
            "explore_reading": None,
            "explore_observations": None,
            "explore_decisions": None,
            "explore_receipts": None,
            "explore_choose_calls": 0,
            "explore_read_calls": 0,
            "exploit_choose_calls": 0,
            "exploit_read_calls": 0,
            "start_round": None,
            "draw": None,
            "grads": None,
            "leaked_checkpoints": False,
        }

        orig_choose = Attends._choose_round
        orig_read = Attends._read_round
        orig_run_loop = Attends._run_compose_loop
        orig_run = Attends.run

        def wrapped_choose(self, state, rounds, inputs, held_stack, slots, grammar, pending, **carry):
            if self.prior is None:
                records["exploit_choose_calls"] += 1
            else:
                records["explore_choose_calls"] += 1
            return orig_choose(self, state, rounds, inputs, held_stack, slots, grammar, pending, **carry)

        def wrapped_read(self, state, rounds, inputs, held_stack, scheduled, pushed, *args, **kwargs):
            if self.prior is None:
                records["exploit_read_calls"] += 1
            else:
                records["explore_read_calls"] += 1
            return orig_read(self, state, rounds, inputs, held_stack, scheduled, pushed, *args, **kwargs)

        def wrapped_run_loop(self):
            if self.prior is not None:
                budget = self.walk.history.actions.shape[1]
                records["start_round"] = self._prefix_resume_round(budget)
            result = orig_run_loop(self)
            if self.prior is not None:
                records["explore_observations"] = {
                    k: v.detach().clone() for k, v in self._look_inputs.history.observations.items()
                }
                records["explore_decisions"] = {
                    k: v.detach().clone() for k, v in self._look_inputs.history.decisions.items()
                }
                records["explore_reading"] = self.walk.reading()
            return result

        def wrapped_run(self, stack=None):
            if self.prior is not None and self.compose_state is not None:
                open_state, arrive, close_state, record, take_round, closing_cap, rules_open = self.compose_state
                captured_receipts = []

                def wrapped_record(turn, rows, res):
                    captured_receipts.append((int(turn), rows.detach().clone(), res))
                    return record(turn, rows, res)

                self.compose_state = (open_state, arrive, close_state, wrapped_record, take_round, closing_cap, rules_open)
                ret = orig_run(self, stack=stack)
                records["explore_receipts"] = captured_receipts
                return ret
            return orig_run(self, stack=stack)

        def wrapped_departure(narrowing, compose, *, active, sentence_ids=None, sentence=0,
                              compose_round=None, closings=None, binds=None,
                              thought=None, output=None, used=()):
            draw = departure_builder(
                narrowing,
                compose,
                active=active,
                sentence_ids=sentence_ids,
                sentence=sentence,
                compose_round=compose_round,
                closings=closings,
                binds=binds,
                thought=thought,
                output=output,
                used=used,
            )
            records["draw"] = {k: v.detach().clone() if torch.is_tensor(v) else v for k, v in draw.items()}
            return draw

        mp.setattr(Attends, "_choose_round", wrapped_choose)
        mp.setattr(Attends, "_read_round", wrapped_read)
        mp.setattr(Attends, "_run_compose_loop", wrapped_run_loop)
        mp.setattr(Attends, "run", wrapped_run)
        mp.setattr(SentenceCredit, "departure", wrapped_departure)

        # Verify exploit checkpoints are cleared on `look_trials[0]` right after explore loop.
        orig_path_comparison = SentenceCredit.path_comparison

        def wrapped_path_comparison(parts, active):
            import gc

            for obj in gc.get_objects():
                if isinstance(obj, Attends) and obj.prior is None and obj.model is model:
                    if getattr(obj, "_prefix_checkpoints", None) is not None:
                        records["leaked_checkpoints"] = True
            return orig_path_comparison(parts, active)

        mp.setattr(SentenceCredit, "path_comparison", wrapped_path_comparison)

        try:
            source = model.inputSpace.prepInput(texts)
            optimizer = model.getOptimizer(lr=0.003)
            orig_step = optimizer.step

            def wrapped_step(*args, **kwargs):
                records["grads"] = {
                    name: param.grad.detach().clone()
                    for name, param in model.named_parameters()
                    if param.grad is not None
                }
                return orig_step(*args, **kwargs)

            mp.setattr(optimizer, "step", wrapped_step)
            model.runBatch(
                train=True,
                optimizer=optimizer,
                batchSize=len(texts),
                batch_override=(source, torch.empty(len(texts), 0)),
            )
            records["primary_costs"] = model._last_path_comparison["components"].detach().clone()
            records["audit_costs"] = model._last_path_comparison["costs"].detach().clone()
        finally:
            model.End()
            model.symbolSpace.soft_reset()

        return records


def _make_close_departure(*, pick_last=False):
    import SentenceCredit

    def builder(narrowing, compose, *, active, closings, **kwargs):
        B = len(active)
        c0 = [r for r in closings[0].nonzero().flatten().tolist() if r >= 1]
        c1 = [r for r in closings[1].nonzero().flatten().tolist() if r >= 1]
        assert len(c0) >= 1 and len(c1) >= 2, f"need >=2 close rounds >=1: {(c0, c1)}"
        if pick_last:
            r0 = c0[-1]
            r1 = c1[-2] if c1[-1] == r0 else c1[-1]
        else:
            r0, r1 = c0[0], c1[1] if c1[1] != c0[0] else c1[0]
        assert r0 != r1
        at = torch.tensor([r0, r1], device=active.device, dtype=torch.long)
        result = {name + "_round": torch.full((B,), -1, device=active.device, dtype=torch.long)
                  for name in SentenceCredit.WALKS}
        result.update(
            walk=torch.full((B,), SentenceCredit.WALKS.index("compose"), device=active.device, dtype=torch.long),
            rounds=closings.sum(-1),
            walk_count=torch.ones(B, device=active.device, dtype=torch.long),
            walk_rounds=closings.sum(-1),
            narrowing=torch.zeros(B, device=active.device, dtype=torch.bool),
            close_round=at,
            round=torch.full((B,), -1, device=active.device, dtype=torch.long),
        )
        return result

    return builder


def _make_attention_departure(*, start_at_zero=False):
    import SentenceCredit

    def builder(narrowing, compose, *, active, **kwargs):
        B = len(active)
        a0 = narrowing.alternatives[0].nonzero().flatten().tolist()
        a1 = narrowing.alternatives[1].nonzero().flatten().tolist()
        if start_at_zero:
            assert 0 in a0 and any(r >= 1 for r in a1), f"need 0 and >=1 in {(a0, a1)}"
            r0 = 0
            r1 = next(r for r in a1 if r >= 1)
        else:
            g0 = [r for r in a0 if r >= 1]
            g1 = [r for r in a1 if r >= 1]
            assert len(g0) >= 1 and len(g1) >= 2, f"need >=2 attention rounds >=1: {(g0, g1)}"
            r0 = g0[0]
            r1 = next(r for r in g1 if r != r0)
        at = torch.tensor([r0, r1], device=active.device, dtype=torch.long)
        result = {name + "_round": torch.full((B,), -1, device=active.device, dtype=torch.long)
                  for name in SentenceCredit.WALKS}
        result.update(
            walk=torch.zeros(B, device=active.device, dtype=torch.long),
            rounds=narrowing.alternatives.sum(-1),
            walk_count=torch.ones(B, device=active.device, dtype=torch.long),
            walk_rounds=narrowing.alternatives.sum(-1),
            narrowing=torch.ones(B, device=active.device, dtype=torch.bool),
            attention_round=at,
            round=at,
        )
        return result

    return builder


def _run_pair(tmp_path, *, departure_builder, texts, read_source_order=False, encourage_looks=False):
    """Run replay-off and resume-on from the same live RNG snapshot without pinning a fixed seed."""
    rng_state = torch.get_rng_state()
    off = _run_case(
        tmp_path,
        allow_prefix_resume=False,
        departure_builder=departure_builder,
        texts=texts,
        read_source_order=read_source_order,
        encourage_looks=encourage_looks,
    )
    torch.set_rng_state(rng_state)
    on = _run_case(
        tmp_path,
        allow_prefix_resume=True,
        departure_builder=departure_builder,
        texts=texts,
        read_source_order=read_source_order,
        encourage_looks=encourage_looks,
    )
    return off, on


@pytest.mark.usefixtures("taught_models")
@pytest.mark.parametrize("amp", ["off", "bf16"])
def test_prefix_skip_close_round_asymmetric_exact_equivalence(tmp_path, monkeypatch, amp):
    import util
    monkeypatch.setattr(util, "MODEL_AMP", amp)
    texts = ["alpha gamma alpha gamma", "beta delta beta delta"]
    off, on = _run_pair(
        tmp_path,
        departure_builder=_make_close_departure(),
        texts=texts,
        read_source_order=True,
    )

    expected_start = int(on["draw"]["close_round"].min().item())
    assert expected_start >= 1
    expected_start = expected_start if amp == "off" else 0
    assert on["start_round"] == expected_start
    assert not on["leaked_checkpoints"]
    assert on["explore_choose_calls"] == off["explore_choose_calls"] - expected_start
    assert on["explore_read_calls"] <= off["explore_read_calls"]

    _compare_trees(on["explore_reading"], off["explore_reading"], label="reading")
    _compare_observations(on["explore_observations"], off["explore_observations"])
    _compare_trees(on["explore_decisions"], off["explore_decisions"], label="decisions")
    _compare_trees(on["explore_receipts"], off["explore_receipts"], label="receipts")
    torch.testing.assert_close(on["primary_costs"], off["primary_costs"], rtol=0, atol=0)
    torch.testing.assert_close(on["audit_costs"], off["audit_costs"], rtol=0, atol=0)
    assert set(on["grads"]) == set(off["grads"])
    assert len(on["grads"]) > 0
    for name in sorted(on["grads"]):
        torch.testing.assert_close(on["grads"][name], off["grads"][name], rtol=1e-6, atol=1e-7, msg=f"grad[{name}]")


@pytest.mark.usefixtures("taught_models")
def test_prefix_skip_late_departure_preserves_exact_rng_stream(tmp_path, monkeypatch):
    import util
    monkeypatch.setattr(util, "MODEL_AMP", "off")
    texts = ["alpha gamma alpha beta", "beta delta beta alpha"]
    off, on = _run_pair(
        tmp_path,
        departure_builder=_make_close_departure(pick_last=True),
        texts=texts,
        read_source_order=True,
    )

    expected_start = int(on["draw"]["close_round"].min().item())
    assert on["start_round"] == expected_start >= 2
    assert on["explore_choose_calls"] == off["explore_choose_calls"] - expected_start
    _compare_trees(on["explore_reading"], off["explore_reading"], label="reading")
    _compare_trees(on["explore_decisions"], off["explore_decisions"], label="decisions")
    _compare_trees(on["explore_receipts"], off["explore_receipts"], label="receipts")
    torch.testing.assert_close(on["primary_costs"], off["primary_costs"], rtol=0, atol=0)
    torch.testing.assert_close(on["audit_costs"], off["audit_costs"], rtol=0, atol=0)
    for name in sorted(on["grads"]):
        torch.testing.assert_close(on["grads"][name], off["grads"][name], rtol=1e-6, atol=1e-7, msg=f"grad[{name}]")


@pytest.mark.usefixtures("taught_models")
def test_prefix_skip_attention_round_asymmetric_exact_equivalence(tmp_path, monkeypatch):
    import util
    monkeypatch.setattr(util, "MODEL_AMP", "off")
    texts = ["alpha gamma alpha gamma", "beta delta beta delta"]
    off, on = _run_pair(
        tmp_path,
        departure_builder=_make_attention_departure(),
        texts=texts,
        read_source_order=False,
        encourage_looks=True,
    )

    expected_start = int(on["draw"]["attention_round"].min().item())
    assert on["start_round"] == expected_start >= 1
    assert not on["leaked_checkpoints"]
    assert on["explore_choose_calls"] == off["explore_choose_calls"] - expected_start
    assert on["explore_read_calls"] < off["explore_read_calls"]

    _compare_trees(on["explore_reading"], off["explore_reading"], label="reading")
    _compare_observations(on["explore_observations"], off["explore_observations"])
    _compare_trees(on["explore_decisions"], off["explore_decisions"], label="decisions")
    _compare_trees(on["explore_receipts"], off["explore_receipts"], label="receipts")
    torch.testing.assert_close(on["primary_costs"], off["primary_costs"], rtol=0, atol=0)
    torch.testing.assert_close(on["audit_costs"], off["audit_costs"], rtol=0, atol=0)
    assert set(on["grads"]) == set(off["grads"])
    assert len(on["grads"]) > 0
    for name in sorted(on["grads"]):
        torch.testing.assert_close(on["grads"][name], off["grads"][name], rtol=1e-6, atol=1e-7, msg=f"grad[{name}]")


@pytest.mark.usefixtures("taught_models")
def test_prefix_skip_fallback_compose_round_and_start_zero(tmp_path):
    from types import SimpleNamespace
    from SentenceAttends import Attends

    prior = SimpleNamespace(_prefix_checkpoints=[None, "ckpt1", "ckpt2"], _round_count=3)
    present = torch.tensor([True, True])
    model = SimpleNamespace(_allow_prefix_resume=True)

    # Fallback when any active row has compose_round >= 0.
    draw_compose = dict(
        compose_round=torch.tensor([1, -1]),
        attention_round=torch.tensor([-1, 1]),
        close_round=torch.tensor([-1, -1]),
    )
    looks_compose = Attends(model, None, 0, present, prior=prior, draw=draw_compose)
    assert looks_compose._prefix_resume_round(budget=4) == 0

    # Active-only mask: compose_round >= 0 on an inactive row does NOT block resume.
    present_one = torch.tensor([False, True])
    looks_inactive_compose = Attends(model, None, 0, present_one, prior=prior, draw=draw_compose)
    assert looks_inactive_compose._prefix_resume_round(budget=4) == 1

    # Fallback when _allow_prefix_resume is False.
    draw_attn = dict(
        compose_round=torch.tensor([-1, -1]),
        attention_round=torch.tensor([1, 2]),
        close_round=torch.tensor([-1, -1]),
    )
    looks_disabled = Attends(model, None, 0, present, prior=prior, draw=draw_attn)
    looks_disabled._allow_prefix_resume = False
    assert looks_disabled._prefix_resume_round(budget=4) == 0

    # End-to-end fallback when start_round == 0.
    texts = ["alpha gamma alpha gamma", "beta delta beta delta"]
    off_zero, on_zero = _run_pair(
        tmp_path,
        departure_builder=_make_attention_departure(start_at_zero=True),
        texts=texts,
        read_source_order=False,
        encourage_looks=True,
    )
    assert on_zero["start_round"] == 0
    assert on_zero["explore_choose_calls"] == off_zero["explore_choose_calls"]
    torch.testing.assert_close(on_zero["primary_costs"], off_zero["primary_costs"], rtol=0, atol=0)
