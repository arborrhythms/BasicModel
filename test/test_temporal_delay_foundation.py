"""Foundation checks for 1A (delayed scalar reads), 1B (32x32x1 scene), and operator unlocking."""
from pathlib import Path
from unittest.mock import patch

import torch

from data import Data
from Models import BaseModel

ROOT = Path(__file__).resolve().parents[1]
CONFIG = str(ROOT / "data" / "MM_early.xml")


def _load_early():
    with patch.dict("os.environ", BASIC_AUTOLOAD="0"):
        model, _ = BaseModel.from_config(CONFIG, data=Data())
    return model


def test_scalar_percepts_join_uses_delayed_columns_and_concept_delay(monkeypatch):
    model = _load_early()
    try:
        owner = model._concept_owner()
        assert owner.percept_delay is True
        cap = int(owner.basic_percepts.capacity)

        seen_delay_calls = []
        seen_o0_inputs = []
        orig_delay = owner.delayed_percepts
        orig_o0 = owner.order_zero_field

        def spy_delay(values, inputs, **kwargs):
            seen_delay_calls.append(kwargs.get("present_only"))
            return orig_delay(values, inputs, **kwargs)

        def spy_o0(lanes, inputs, rows, **kwargs):
            vals = inputs.tolist() if torch.is_tensor(inputs) else list(inputs)
            seen_o0_inputs.append(vals)
            return orig_o0(lanes, inputs, rows, **kwargs)

        monkeypatch.setattr(owner, "delayed_percepts", spy_delay)
        monkeypatch.setattr(owner, "order_zero_field", spy_o0)

        with torch.no_grad():
            for level in (0.2, 0.6):
                model.understand(model.inputSpace.prepInput([dict(text="", scalar=level)]))
                model.End()
                model.flush_word_buffers()
                model.dispatch_soft_reset()
                model.post_tick_compact()

        assert False in seen_delay_calls
        assert any(any(int(r) >= cap for r in cols) for cols in seen_o0_inputs)
        pf = getattr(owner, "_percept_field", None)
        if pf is not None and pf.row_tensor is not None and pf.row_tensor.numel():
            assert bool((pf.row_tensor < cap).all())
    finally:
        model.End()


def test_mm_early_32x32x1_two_actor_scene_runs_two_ticks():
    model = _load_early()
    try:
        assert tuple(model.inputSpace.scene_shape) == (32, 32, 1)
        assert model._concept_owner().percept_delay is True

        t0 = dict(text="pixel one here, pixel two here.", scene=[[10, 12, 0, 80], [24, 20, 0, 200]])
        t1 = dict(text="pixel one moved three spaces to the right, pixel two stayed.",
                  scene=[[13, 12, 0, 80], [24, 20, 0, 200]])
        with torch.no_grad():
            for frame in (t0, t1):
                model.understand(model.inputSpace.prepInput([frame]))
                model.End()
                model.flush_word_buffers()
                model.dispatch_soft_reset()
                model.post_tick_compact()
    finally:
        model.End()


def test_open_assessed_operators_unlocks_age_175_and_200_on_mm_early():
    from Assessment import open_assessed_operators

    model = _load_early()
    try:
        language = model.attention.control
        open_assessed_operators(language, 1.75)
        for name in ("symbolize", "interpret", "bind", "noun", "verb"):
            assert bool(language.runs(name)), f"{name} should be open at 1.75"
        assert not bool(language.runs("recall"))

        open_assessed_operators(language, 2.0)
        for name in ("not", "recall", "imagine"):
            assert bool(language.runs(name)), f"{name} should be open at 2.0"

        snapshot = {k: v.detach().clone() for k, v in model.state_dict().items()}
        reloaded = _load_early()
        try:
            reloaded.load_state_dict(snapshot, strict=True)
            reloaded_lang = reloaded.attention.control
            for name in ("symbolize", "interpret", "bind", "noun", "verb", "not", "recall", "imagine"):
                assert bool(reloaded_lang.runs(name)), f"{name} should stay open after reload"
        finally:
            reloaded.End()
    finally:
        model.End()
