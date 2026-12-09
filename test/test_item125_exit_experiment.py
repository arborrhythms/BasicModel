"""Item 1.25 Exit Experiment: strictly within-wordline measure() vs opt-in cross-wordline collapse."""
from pathlib import Path
import sys
import pytest

ROOT = Path(__file__).resolve().parents[1]
BIN = ROOT / 'bin'
if str(BIN) not in sys.path:
    sys.path.insert(0, str(BIN))
if str(ROOT / 'test') not in sys.path:
    sys.path.insert(0, str(ROOT / 'test'))

from test_item17_places import model_for


def test_item125_exit_experiment_within_wordline_vs_collapse_ab(tmp_path, monkeypatch):
    from ThoughtFaces import measure_select

    # Two competing wordlines for an ambiguous reading (state 0.0 vs state 1.0).
    wordlines = (
        dict(state=0.0, support_true=0.65, support_false=0.15, value='reading_A'),
        dict(state=1.0, support_true=0.80, support_false=0.05, value='reading_B'),
    )

    within = measure_select(wordlines, collapse=False)
    assert len(within) == 2
    assert {item['value'] for item in within} == {'reading_A', 'reading_B'}
    assert within[0]['support_true'] == pytest.approx((0.65 - 0.15) / (1.0 - 0.65 * 0.15))
    assert within[1]['support_true'] == pytest.approx((0.80 - 0.05) / (1.0 - 0.80 * 0.05))

    collapsed = measure_select(wordlines, collapse=True)
    assert len(collapsed) == 1
    assert collapsed[0]['value'] == 'reading_B'
    assert collapsed[0]['collapsed'] is True

    # Verify model config plumbing defaults to strictly within-wordline (measureCollapseWordlines=False).
    default_model = model_for(tmp_path, monkeypatch)
    try:
        assert default_model.measure_collapse_wordlines is False
        assert len(default_model.measure_wordlines(wordlines)) == 2
        assert len(default_model.measure_wordlines(wordlines, collapse=True)) == 1
    finally:
        default_model.End()

    collapse_model = model_for(tmp_path, monkeypatch, architecture_overrides={'measureCollapseWordlines': True})
    try:
        assert collapse_model.measure_collapse_wordlines is True
        res = collapse_model.measure_wordlines(wordlines)
        assert len(res) == 1 and res[0]['value'] == 'reading_B'
    finally:
        collapse_model.End()
