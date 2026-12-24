"""Unit tests for the public-debug aging harness."""
from aging_harness import analyze_reading, classify_case, compare_readings, format_markdown_report


def test_classify_case_categories():
    assert classify_case({"input": "a", "expected": "a", "returned": "a"}) == "passed"
    assert classify_case({"input": "a", "expected": "a", "unavailable": "too long"}) == "unavailable"
    assert classify_case({"input": "This is.", "expected": "This is.", "returned": "This\x00is."}) == "nul_separator"
    assert classify_case(
        {"input": "This is Felix.", "prompt": "What is this?", "expected": "Felix", "returned": "This\x00is"},
        unprompted_outputs={"This is Felix.": "This\x00is"},
    ) == "prompt_ignored"
    assert classify_case({"input": "green gold", "expected": "green gold", "returned": "gree"}) == "truncated_echo"
    assert classify_case({"input": "not true", "expected": "false", "returned": "yes"}) == "other_mismatch"


def test_analyze_reading_and_compare_readings():
    before = {
        "age": 1.0,
        "rows": [
            {
                "age": 1.5,
                "measure": "Felix",
                "status": "failed",
                "passed": 1,
                "total": 2,
                "cases": [
                    {"input": "Felix", "expected": "Felix", "returned": "Felix"},
                    {"input": "This is Felix.", "prompt": "What is this?", "expected": "Felix", "returned": "This\x00is"},
                ],
            },
            {
                "age": 1.75,
                "measure": "two_words",
                "status": "failed",
                "passed": 0,
                "total": 1,
                "cases": [
                    {"input": "This is.", "expected": "This is.", "returned": "This\x00is."},
                ],
            },
            {
                "age": 2.5,
                "measure": "three_words",
                "status": "failed",
                "passed": 0,
                "total": 1,
                "cases": [
                    {"input": "This is Felix.", "expected": "This is Felix.", "returned": "This\x00is"},
                ],
            },
        ],
    }
    rows = analyze_reading(before)
    assert rows[0]["failure_counts"] == {"prompt_ignored": 1}
    assert rows[1]["failure_counts"] == {"nul_separator": 1}
    assert rows[2]["failure_counts"] == {"truncated_echo": 1}

    diff_same = compare_readings(before, before)
    assert diff_same["Felix"]["unchanged_after_practice"] is True
    assert diff_same["Felix"]["changed_cases"] == 0

    report = {
        "target": 2.75,
        "epochs": 2,
        "educate_status": "exhausted",
        "certified_age": 1.0,
        "first_unmet": "Felix",
        "attempts": {"Felix": 2},
        "rows": rows,
        "practice_probes": [{
            "lesson": "Felix",
            "epochs": 2,
            "before_score": "1/2",
            "after_score": "1/2",
            "diff": diff_same,
        }],
    }
    md = format_markdown_report(report)
    assert "Aging Harness Report" in md
    assert "`Felix`" in md
    assert "prompt_ignored:1" in md
    assert "unchanged=`True`" in md
