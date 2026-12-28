"""Implicit enqueue: salient sensory intake stages into STM without an enqueue menu choice."""
from pathlib import Path
from unittest.mock import patch

import torch

from AgeChart import early_lessons
from Assessment import assess_age, open_assessed_operators
from data import Data
from Models import BaseModel
from Teacher import Teacher

ROOT = Path(__file__).resolve().parents[1]
CONFIG = str(ROOT / "data" / "MM_early.xml")


def _load_early():
    with patch.dict("os.environ", BASIC_AUTOLOAD="0"):
        model, _ = BaseModel.from_config(CONFIG, data=Data())
    model._tensor_peer_while_eager = True
    return model


def test_mm_early_stages_salient_intake_without_enqueue_enabled():
    model = _load_early()
    try:
        language = model.attention.control
        assert "enqueue" not in language.rule_names
        for name in ("look", "act", "done"):
            assert bool(language.runs(name))

        pushed = []
        from Attention import ComposeRounds
        orig_choose = ComposeRounds.choose

        def spy_choose(self, chooser, scores, left, **kwargs):
            out = orig_choose(self, chooser, scores, left, **kwargs)
            rounds, op, rows, rule, push, tree = out
            pushed.append((bool(push.any()), int(op["action"][0]), int(chooser._push_menu_column[0])
                           if chooser._push_menu_column.numel() else -1))
            return out

        with patch.object(ComposeRounds, "choose", spy_choose):
            with torch.no_grad():
                model.understand(model.inputSpace.prepInput(["Felix"]))

        assert any(did_push for did_push, _, _ in pushed), f"expected implicit push, saw {pushed}"
        # The grammar draw itself never selects the enqueue menu column.
        assert all(action != push_col for _, action, push_col in pushed)
    finally:
        model.End()


def test_one_word_recall_with_system1_050_070_open_emits_nonempty_output():
    model = _load_early()
    try:
        open_assessed_operators(model.attention.control, 0.70)
        opt = model.getOptimizer()
        model._optimizer = opt
        Teacher.teach(model, early_lessons("train")["one word"], opt, previous_input=True)
        report = assess_age(model, all_rows=False, through_age=0.70)
        row = report["rows"][0]
        assert row["measure"] == "one word"
        # Previously 0/8 empty ('') because untaught tree ops stole rounds before enqueue.
        assert any(case.get("returned") for case in row["cases"]), row["cases"]
    finally:
        model.End()
