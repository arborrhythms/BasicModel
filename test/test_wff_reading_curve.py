"""Progress is measured on held-out occurrences without teaching to the probe."""
from types import SimpleNamespace

import pytest
import torch

import Assessment
from Memory import STMChunks as C
from Teacher import Teacher


def report(words, seconds, lanes, scheduled):
    return dict(words=words, seconds=seconds, process_cpu_s=seconds,
                lane_rounds=lanes, scheduled=scheduled, wff_published=1, completed=2)


def test_window_rates_are_weighted_by_actual_work():
    rows = [report(4, 1., [3, 2], 4), report(8, 5., [5, 6], 8)]
    window = Assessment.reading_window(rows)
    assert window['words_s'] == 2.
    assert window['words_per_active_pump'] == .75
    assert window['idle_fraction'] == 1 - 16/24
    assert window['scheduled_lane_rounds'] == 24
    assert window['all_stopped_lane_rounds'] == 6
    assert window['waiting_lane_rounds'] == 2
    assert window['completed'] == 4 and window['published'] == 2
    assert Assessment.reading_window([])['words_s'] is None


def test_held_out_two_forms_preserve_subwords_and_operand_order():
    text = 'go go'
    tree = list(C.empty(1, 2, 3, nodes=8, percepts=1))
    tree[C.DEPTH][0] = 1
    tree[C.ROOTS][0, 0] = 4
    tree[C.CHILDREN][0, 4] = torch.tensor([3, 2])
    tree[C.CHILDREN][0, 3] = torch.tensor([0, 1])
    tree[C.REGION][0, :3] = torch.tensor([[0, 1], [1, 2], [3, 5]])
    def score():
        return Assessment.reading_regions(text, Assessment.ordered_regions(tree, 0))
    assert score() == dict(ordered=False, ordered_content=True)
    tree[C.CHILDREN][0, 3] = -1
    tree[C.REGION][0, 3] = torch.tensor([0, 2])
    assert score() == dict(ordered=True, ordered_content=True)
    for malformed in ([2, 3], [3, 3], [3, 4], [3, -1]):
        tree[C.CHILDREN][0, 4] = torch.tensor(malformed)
        assert score() == dict(ordered=False, ordered_content=False)


def test_teacher_uses_one_cursor_and_keeps_partial_window(monkeypatch):
    student = SimpleNamespace(parallel_wff=True, sentences_per_brick=2,
                              inputSpace=SimpleNamespace(data=SimpleNamespace(train_input=['train'])))
    reports, checks, emitted = [], [], []
    def assess(model, texts, size):
        assert model is student and size == 2
        checks.append(texts)
        return {}
    def train():
        for _ in range(5):
            reports.append(report(2, 1., [2, 2], 2))
            student._reading_boundary()
    monkeypatch.setattr(Assessment, 'assess_ordered_wff', assess)
    def run():
        Teacher.track_reading(student, train, reports, every=2, size=2, emit=emitted.append)
    run()
    assert [row['after_bricks'] for row in emitted] == [0, 2, 4, 5]
    assert [row['training']['words'] for row in emitted] == [0, 4, 4, 2]
    assert len(set(checks)) == 1 and len(checks[0]) > 0
    assert not hasattr(student, '_reading_boundary')
    student.inputSpace.data.train_input.append(checks[0][0])
    with pytest.raises(ValueError, match='disjoint'):
        run()
