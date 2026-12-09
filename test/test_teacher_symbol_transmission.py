"""Tests for 1-symbol-1-word Teacher probing and direct symbol transmission."""

from __future__ import annotations

import copy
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

from Teacher import SymbolProbe, Teacher  # noqa: E402
from test_compiled_word_chunk import _tiny_canonical_model  # noqa: E402
from reading_fixtures import use_eager_reading  # noqa: E402


def _make_student_and_teacher(tmp_path, monkeypatch, *, batch_size=1):
    use_eager_reading(monkeypatch)
    student = _tiny_canonical_model(
        tmp_path,
        monkeypatch,
        batch_size=batch_size,
        concept_rows=64,
        dimension=16,
        ltm_capacity=32,
    )
    teacher = Teacher(student.inputSpace.data, enabled=True, errors=student.errors)
    return student, teacher


def test_probe_word_symbol_is_non_mutating_and_learns_isolated_symbol(tmp_path, monkeypatch):
    student, teacher = _make_student_and_teacher(tmp_path, monkeypatch, batch_size=1)
    student.train()
    before_state = {k: v.detach().clone() for k, v in student.state_dict().items()}
    before_ltm = len(student.ltm)
    before_mtm = len(student.mtm.entries)
    before_training = student.training

    real_probe = teacher.probe_word_symbol(student, "alpha", learn=False)
    assert real_probe.word == "alpha"
    assert student.training is before_training
    assert len(student.ltm) == before_ltm
    assert len(student.mtm.entries) == before_mtm
    for k, prev in before_state.items():
        assert torch.equal(student.state_dict()[k], prev), f"state_dict key {k} mutated"

    owner = student._concept_owner()
    n_rows = int(owner.nVectors)
    last_cs = student.conceptualSpaces[-1]

    def _mock_understand_with_scores(scores):
        def _understand(_source, *, executor=None):
            del executor
            acts = torch.zeros(n_rows, 1, 1, 2)
            for r, val in scores.items():
                acts[r, 0, 0, 0] = val
            inv = torch.arange(n_rows, dtype=torch.long)
            student._sentence_open_fields = {}
            last_cs._concept_activations = acts
            last_cs._concept_inventory_rows = inv
            return None

        return _understand

    monkeypatch.setattr(student, "understand", _mock_understand_with_scores({3: 0.90, 4: 0.05}))
    sharp = teacher.probe_word_symbol(student, "sharpword", min_purity=0.8, min_margin_ratio=2.0)
    assert sharp.isolated is True
    assert sharp.row == 3
    assert sharp.activation == pytest.approx(0.90)
    assert sharp.runner_up == pytest.approx(0.05)
    assert sharp.purity == pytest.approx(0.90 / 0.95)
    assert sharp.code is not None
    assert "sharpword" in teacher.symbol_lexicon
    assert teacher.symbol_lexicon["sharpword"].row == 3

    monkeypatch.setattr(student, "understand", _mock_understand_with_scores({5: 0.40, 6: 0.35, 7: 0.25}))
    diffuse = teacher.probe_word_symbol(student, "diffuseword", min_purity=0.6, min_margin_ratio=1.5)
    assert diffuse.isolated is False
    assert "diffuseword" not in teacher.symbol_lexicon


def test_probe_vocabulary_reports_one_to_one_and_collisions(tmp_path, monkeypatch):
    student, teacher = _make_student_and_teacher(tmp_path, monkeypatch, batch_size=1)
    owner = student._concept_owner()
    n_rows = int(owner.nVectors)
    last_cs = student.conceptualSpaces[-1]

    mapping = {
        "alpha": {1: 0.95},
        "beta": {2: 0.92},
        "gamma": {3: 0.90},
    }
    state = {"word": None}

    def _prep(words):
        state["word"] = words[0]
        return words

    def _understand(words, *, executor=None):
        del executor
        acts = torch.zeros(n_rows, 1, 1, 2)
        for r, val in mapping[words[0]].items():
            acts[r, 0, 0, 0] = val
        student._sentence_open_fields = {}
        last_cs._concept_activations = acts
        last_cs._concept_inventory_rows = torch.arange(n_rows, dtype=torch.long)
        return None

    monkeypatch.setattr(student.inputSpace, "prepInput", _prep)
    monkeypatch.setattr(student, "understand", _understand)

    clean = teacher.probe_vocabulary(student, ["alpha", "beta", "gamma"])
    assert clean["one_to_one"] is True
    assert clean["collisions"] == {}
    assert clean["isolated"] == ["alpha", "beta", "gamma"]
    assert clean["unisolated"] == []
    assert clean["mean_purity"] == pytest.approx(1.0)
    assert clean["basic_full_l1"] == pytest.approx(float(student.basic_full_l1))

    mapping["beta"] = {1: 0.92}
    collided = teacher.probe_vocabulary(student, ["alpha", "beta", "gamma"])
    assert collided["one_to_one"] is False
    assert collided["collisions"] == {1: ["alpha", "beta"]}


def test_teacher_transmit_symbols_bypasses_sensory_and_parses_in_language_space(tmp_path, monkeypatch):
    student, teacher = _make_student_and_teacher(tmp_path, monkeypatch, batch_size=1)
    owner = student._concept_owner()
    stm_width = int(owner.stm._live_buffer.shape[-1])

    calls = {"prep": 0, "percept": 0, "understand": 0}
    orig_prep = student.inputSpace.prepInput
    orig_percept = student.perceptualSpace.forward
    orig_understand = student.understand

    def _spy_prep(*args, **kwargs):
        calls["prep"] += 1
        return orig_prep(*args, **kwargs)

    def _spy_percept(*args, **kwargs):
        calls["percept"] += 1
        return orig_percept(*args, **kwargs)

    def _spy_understand(*args, **kwargs):
        calls["understand"] += 1
        return orig_understand(*args, **kwargs)

    monkeypatch.setattr(student.inputSpace, "prepInput", _spy_prep)
    monkeypatch.setattr(student.perceptualSpace, "forward", _spy_percept)
    monkeypatch.setattr(student, "understand", _spy_understand)

    teacher.symbol_lexicon["alpha"] = SymbolProbe(
        word="alpha", symbol_id=101, row=1, order=0,
        activation=0.95, runner_up=0.0, l1_mass=0.95, purity=1.0, isolated=True,
    )
    teacher.symbol_lexicon["beta"] = SymbolProbe(
        word="beta", symbol_id=102, row=2, order=0,
        activation=0.93, runner_up=0.0, l1_mass=0.93, purity=1.0, isolated=True,
    )

    ltm_before = len(student.ltm)
    receipt = teacher.transmit_symbols(student, "alpha beta", commit_ltm=True)

    assert calls == {"prep": 0, "percept": 0, "understand": 0}
    assert receipt["sensory_bypassed"] is True
    assert receipt["parsed"] is True
    assert receipt["words"] == ("alpha", "beta")
    assert receipt["symbol_rows"] == (1, 2)
    assert receipt["round_count"] >= 1
    assert receipt["root"].shape == (stm_width,)
    assert torch.isfinite(receipt["root"]).all()
    assert receipt["ltm_row"] is not None
    assert len(student.ltm) == ltm_before + 1

    with pytest.raises(ValueError, match="no isolated symbol mapping"):
        teacher.transmit_symbols(student, "unknown", probe_missing=False, require_isolated=True)


def test_teacher_deepcopy_preserves_symbol_lexicon(tmp_path, monkeypatch):
    student, teacher = _make_student_and_teacher(tmp_path, monkeypatch, batch_size=1)
    code = torch.tensor([0.25, -0.5, 0.75, 1.0])
    teacher.symbol_lexicon["token"] = SymbolProbe(
        word="token", symbol_id=7, row=2, order=0,
        activation=0.9, runner_up=0.0, l1_mass=0.9, purity=1.0, isolated=True,
        code=code, source="field_concepts",
    )

    cloned = copy.deepcopy(teacher)
    assert set(cloned.symbol_lexicon) == {"token"}
    assert cloned.symbol_lexicon is not teacher.symbol_lexicon
    cloned_probe = cloned.symbol_lexicon["token"]
    assert cloned_probe.row == 2
    assert torch.equal(cloned_probe.code, code)
    cloned_probe.code.zero_()
    assert torch.equal(teacher.symbol_lexicon["token"].code, code)
