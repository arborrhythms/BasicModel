"""Offline Sleep() consolidation with Wikipedia trust-set ingestion and luminosity verification."""

from pathlib import Path
import sys
import warnings

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
BIN = ROOT / "bin"
if str(BIN) not in sys.path:
    sys.path.insert(0, str(BIN))
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))


WIKIPEDIA_FIXTURE = (
    {"title": "Mercury (planet)", "content": "hello world", "trust": 0.90},
    {"title": "Paris", "content": "loving there", "trust": 0.85},
    # Conflicting vandalism edit against the trusted "hello world" claim:
    {"title": "Mercury (vandalism)", "content": "hello world", "trust": -0.75},
)


def _wikipedia_model():
    from test_ltm_consolidation import _SERIAL_CONFIG, _make_model

    model = _make_model(_SERIAL_CONFIG)
    model._ltm_provisioned = True
    return model


@pytest.mark.usefixtures("eager_reading")
@pytest.mark.usefixtures('property_wholes')
def test_sleep_wikipedia_trust_set_rejects_contradiction_and_preserves_trust():

    model = _wikipedia_model()
    cs = model._concept_owner()
    ss = model.symbolSpace
    ltm = ss.ltm_store
    truth_layer = ss.truth_layer
    try:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore")
            model.store_truths([
                {"content": item["content"], "trust": item["trust"]}
                for item in WIKIPEDIA_FIXTURE
            ])

        assert truth_layer is not None
        assert len(ltm) >= 3
        trust_after_ingest = ltm.trust[: len(ltm)].clone()

        # Find a verified positive-trust row and a contradicting negative-trust row.
        trusted_idx = max(
            (i for i in range(len(ltm)) if float(ltm.trust[i]) > 0.0),
            key=lambda i: float(ltm.trust[i]),
        )
        bad_idx = min(
            (i for i in range(len(ltm)) if float(ltm.trust[i]) < 0.0),
            key=lambda i: float(ltm.trust[i]),
        )
        trusted_handle = int(ltm.row_name(trusted_idx))
        bad_handle = int(ltm.row_name(bad_idx))

        # LTM1 handles are independent of the positive and negative M0 names.
        c0 = cs.new_concept(order=0)
        c1 = cs.new_concept(order=0)
        c2 = cs.new_concept(order=0)
        store0 = cs._concept_allocator.layer(0)
        rows0 = store0.concept_rows(torch.tensor([c0, c1, c2])).tolist()
        for cid, row in zip((c0, c1, c2), rows0):
            store0.symbol_table.principal(int(row), int(cid))

        ltm.parts.add(c0, c1, truth_plus=.8)
        ltm.parts.add(c2, c1, truth_minus=.8)

        report1 = model.sleep(max_repeats=8, consolidate=True)
        assert not cs.pending_relations()
        assert report1["consolidation"]["admitted"] >= 1 or report1["consolidation"]["replayed"] >= 1
        assert report1["clarifications"], "contradictory vandalism claim must surface clarification prompts"
        assert model._last_clarifications == report1["clarifications"]
        assert isinstance(report1["truth_assessment"], dict)
        assert report1["consistency"] < 1.0
        assert cs.consolidation.verified(bad_handle) is False
        assert cs.consolidation.verified(trusted_handle) is True

        # Repeated offline sleep must strictly preserve LTM0.trust (no evidential inflation).
        torch.testing.assert_close(ltm.trust[: len(ltm)], trust_after_ingest, atol=0.0, rtol=0.0)
        report2 = model.sleep(max_repeats=8, consolidate=True)
        torch.testing.assert_close(ltm.trust[: len(ltm)], trust_after_ingest, atol=0.0, rtol=0.0)
        assert report1["clarifications"][0] in report2["clarifications"]
        assert model._last_clarifications == report2["clarifications"]
    finally:
        model.End()


@pytest.mark.usefixtures("eager_reading")
def test_sleep_rehearses_explicit_transitions_without_fabricating_missing_endpoints():
    from Layers import SymbolExpectation
    from part_fixtures import native_store
    from architecture import WHEN_WIRES, WHERE_WIRES
    from SymbolField import replay_transitions

    model = _wikipedia_model()
    try:
        width = WHERE_WIRES + WHEN_WIRES + 4
        keys = torch.eye(width)[:3]
        store, symbols = native_store(width=width, percept_width=width, points=keys, capacity=4)
        predictor = SymbolExpectation(3, 4, width, hidden_dim=12)
        predictor.set_symbol_bank(keys, identities=torch.tensor(symbols))

        # Bind store + predictor onto the model's symbolSpace for offline sleep rehearsal.
        saved_ltm, saved_exp = model.symbolSpace.ltm_store, model.symbolSpace.expectation
        model.symbolSpace.ltm_store = store
        model.symbolSpace.expectation = predictor
        model.symbolSpace.truth_layer.attach_ltm(store)
        try:
            r0 = store.append_idea(keys[0], trust=1.0, referent=("sym", symbols[0]))
            r1 = store.append_idea(keys[1], trust=1.0, referent=("sym", symbols[1]))
            # Third row has trust=0 and no referent: must not fabricate a transition target.
            r2 = store.append_idea(keys[2], trust=0.0, referent=None)
            store.parts.add_transition(store.row_name(r0), store.row_name(r1))
            store.parts.add_transition(store.row_name(r1), store.row_name(r2))

            trust_before = store.trust.clone()
            initial_loss = float(replay_transitions(predictor, store, 2).detach())
            rep = model.sleep(transition_steps=25, batch_size=2)
            assert rep["transitions_replayed"] == 25
            final_loss = float(replay_transitions(predictor, store, 2).detach())
            assert final_loss < initial_loss
            torch.testing.assert_close(store.trust, trust_before, atol=0.0, rtol=0.0)
        finally:
            model.symbolSpace.ltm_store = saved_ltm
            model.symbolSpace.expectation = saved_exp
            model.symbolSpace.truth_layer.attach_ltm(saved_ltm)
    finally:
        model.End()


def test_sleep_gates_consolidation_by_developmental_age(monkeypatch):
    from types import SimpleNamespace
    import Consolidation as consolidation_mod
    import Sleep

    calls = []
    monkeypatch.setattr(
        consolidation_mod.Consolidation,
        "present_ltm",
        staticmethod(lambda *a, **kw: calls.append("present") or 1),
    )

    class FakeCons:
        conflict_threshold = 0.5
        last_clarifications = ()

        def set_verification_context(self, **kw):
            pass

        def run_on_space(self, *a, **kw):
            calls.append("run")
            return {"replayed": 1, "rejected": 0, "admitted": 1, "forgotten": 0}

    cs = SimpleNamespace(consolidation=FakeCons())
    young = SimpleNamespace(age=torch.tensor(0.54), _concept_owner=lambda: cs)
    young_report = Sleep.sleep(young)
    assert calls == []
    assert young_report["consolidation"]["replayed"] == 0

    mature = SimpleNamespace(age=torch.tensor(1.0), _concept_owner=lambda: cs)
    mature_report = Sleep.sleep(mature)
    assert calls == ["present", "run"]
    assert mature_report["consolidation"]["replayed"] == 1
