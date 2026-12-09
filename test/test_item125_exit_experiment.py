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


def test_personality_eval_separates_prefix_ties_early_selection_and_late_evidence(tmp_path, monkeypatch):
    from item125_personality_eval import compare

    model = model_for(tmp_path, monkeypatch)
    try:
        prefix = [dict(state=float(i), value=v, support_true=.75, support_false=.75)
                  for i, v in enumerate(("Alec helps Bea", "Bea helps Alec"))]
        for winner in (0, 1):
            continuation = [dict(row, support_false=1.) if i == winner else dict(row)
                            for i, row in enumerate(prefix)]
            report = compare(model, prefix, continuation)
            assert report["decisive_winner"] == winner
            assert len(report["prefix"]) == len(report["within"]) == 2
            assert report["late_select"][0]["support_false"] == 1.
            assert report["early_select"][0]["state"] == report["one_ordinate"][0]["state"] == 0.
        compatible = [dict(row, support_true=.9, support_false=0.) for row in prefix]
        report = compare(model, compatible, compatible)
        assert report["decisive_winner"] is None
        assert [row["support_true"] for row in report["within"]] == [.9, .9]
        assert len(report["late_select"]) == 1
    finally:
        model.End()
