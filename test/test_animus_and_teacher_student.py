"""Early Animus (single-order animal mind) tests and Teacher.student(personality, age)."""
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from Models import BaseModel
from Teacher import Teacher

ROOT = Path(__file__).resolve().parents[1]


def test_teacher_personality_config_resolves_all_personalities():
    for name, filename in Teacher.PERSONALITIES.items():
        assert Teacher.personality_config(name) == ROOT / "data" / filename
        assert Teacher.personality_config(name.upper()) == ROOT / "data" / filename
    assert Teacher.personality_config(None) == ROOT / "data" / "MM_early.xml"
    with pytest.raises(ValueError, match="unknown personality"):
        Teacher.personality_config("not_a_personality")


def test_animus_builds_as_single_order_animal_mind_and_reads_early_stimuli():
    model = Teacher.student(personality="Animus")
    try:
        owner = model._concept_owner()
        assert len(owner._order_caps()) == 1
        with torch.no_grad():
            for stimulus in ("Felix", dict(text="", scalar=0.3), dict(text="", scalar=0.7)):
                model.understand(model.inputSpace.prepInput([stimulus]))
                model.End()
                model.flush_word_buffers()
                model.dispatch_soft_reset()
                model.post_tick_compact()
    finally:
        model.End()


def test_teacher_student_requests_personality_and_age(tmp_path, monkeypatch):
    calls = []

    class FakeStudent:
        def __init__(self, age_val):
            self.age = torch.tensor(age_val)
            self.attention = SimpleNamespace(control=object())

        def load_weights(self, path, require_match=True):
            assert require_match
            calls.append(("load", Path(path)))
            return True

        def End(self):
            calls.append(("end",))

    def fake_from_config(cfg, data=None):
        calls.append(("build", Path(cfg)))
        return FakeStudent(0.75), {}

    def fake_educate(cfg, out_dir, target, epochs, *, batch_size=1):
        calls.append(("educate", Path(cfg), target, epochs, batch_size))
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "age-0.75.ckpt").write_text("stub")
        return {"status": "passed", "checkpoints": ["age-0.75.ckpt"]}

    opened = []
    import Assessment
    monkeypatch.setattr(BaseModel, "from_config", fake_from_config)
    monkeypatch.setattr(Teacher, "educate_to_age", staticmethod(fake_educate))
    monkeypatch.setattr(Assessment, "open_assessed_operators",
                        lambda lang, age: opened.append(age) or ())

    out = tmp_path / "animus-run"
    student = Teacher.student(personality="Animus", age=0.75, output=out, epochs=3,
                              batch_size=2, open_operators=True)
    assert float(student.age.item()) == 0.75
    assert ("educate", ROOT / "data" / "Animus.xml", 0.75, 3, 2) in calls
    assert ("build", ROOT / "data" / "Animus.xml") in calls
    assert ("load", out / "age-0.75.ckpt") in calls
    assert opened == [0.75]

    with pytest.raises(ValueError, match="below requested age"):
        Teacher.student(personality="Animus", age=2.0, checkpoint=out / "age-0.75.ckpt")
