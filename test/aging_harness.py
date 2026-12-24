"""Public-debug aging harness for Teacher and Assessment.

Uses ONLY public ``Teacher``, ``Assessment``, ``AgeChart``, and ``BaseModel``
APIs and their returned debug dictionaries. Never inspects model internals,
private attributes, or weights.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
BIN = ROOT / "bin"
if str(BIN) not in sys.path:
    sys.path.insert(0, str(BIN))


def classify_case(case: dict, *, unprompted_outputs: dict[str, str] | None = None) -> str:
    """Classify one failing Assessment case strictly from its public debug dict."""
    if case.get("unavailable"):
        return "unavailable"
    expected = str(case.get("expected", ""))
    returned = str(case.get("returned", ""))
    if returned == expected:
        return "passed"
    if "\x00" in returned and returned.replace("\x00", " ") == expected:
        return "nul_separator"
    prompt = case.get("prompt")
    if prompt and unprompted_outputs is not None:
        key = str(case.get("input", ""))
        if key in unprompted_outputs and unprompted_outputs[key] == returned:
            return "prompt_ignored"
    source = str(case.get("input", ""))
    cleaned = returned.replace("\x00", " ").strip()
    if cleaned and (source.startswith(cleaned) or expected.startswith(cleaned)) and len(cleaned) < max(len(source), len(expected)):
        return "truncated_echo"
    return "other_mismatch"


def analyze_reading(reading: dict, *, max_samples: int = 4) -> list[dict]:
    """Summarize every row of an ``Assessment.assess_age`` reading."""
    unprompted = {}
    for row in reading.get("rows", ()):
        for case in row.get("cases", ()):
            if not case.get("prompt") and "returned" in case:
                unprompted.setdefault(str(case.get("input", "")), str(case["returned"]))

    summary = []
    for row in reading.get("rows", ()):
        counts = Counter()
        samples = []
        for case in row.get("cases", ()):
            kind = classify_case(case, unprompted_outputs=unprompted)
            if kind != "passed":
                counts[kind] += 1
                if len(samples) < max_samples:
                    samples.append({
                        "kind": kind,
                        "input": case.get("input"),
                        "prompt": case.get("prompt"),
                        "context": list(case.get("context") or ()),
                        "expected": case.get("expected"),
                        "returned": case.get("returned"),
                        "unavailable": case.get("unavailable"),
                    })
        summary.append({
            "age": row.get("age"),
            "measure": row.get("measure"),
            "status": row.get("status"),
            "passed": row.get("passed", 0),
            "total": row.get("total", 0),
            "unavailable": row.get("unavailable", 0),
            "failure_counts": dict(sorted(counts.items())),
            "samples": samples,
        })
    return summary


def compare_readings(before: dict, after: dict) -> dict[str, dict]:
    """Compare before/after ``returned`` strings strictly from public debug dicts."""
    def by_measure(reading):
        out = {}
        for row in reading.get("rows", ()):
            out[row["measure"]] = [
                (c.get("input"), c.get("prompt"), tuple(c.get("context") or ()), c.get("returned"))
                for c in row.get("cases", ())
            ]
        return out

    b_map = by_measure(before)
    a_map = by_measure(after)
    diffs = {}
    for measure, a_cases in a_map.items():
        b_cases = b_map.get(measure, [])
        changed = sum(1 for x, y in zip(b_cases, a_cases) if x != y)
        total = max(len(b_cases), len(a_cases))
        diffs[measure] = {
            "changed_cases": changed,
            "total_cases": total,
            "unchanged_after_practice": changed == 0,
        }
    return diffs


def format_markdown_report(report: dict) -> str:
    """Render a concise Markdown stall report from ``run_aging_harness`` output."""
    lines = [
        f"## Aging Harness Report (`target={report['target']}`, `epochs={report['epochs']}`)",
        "",
        f"- **Educate status:** `{report['educate_status']}`",
        f"- **Certified age:** `{report['certified_age']}`",
        f"- **First unmet row:** `{report.get('first_unmet')}`",
        f"- **Attempts:** `{report.get('attempts')}`",
        "",
        "| Age | Measure | Status | Score | Failure Categories |",
        "|---|---|---|---|---|",
    ]
    for row in report["rows"]:
        cats = ", ".join(f"{k}:{v}" for k, v in row["failure_counts"].items()) or "—"
        lines.append(
            f"| {row['age']:.2f} | `{row['measure']}` | {row['status']} "
            f"| {row['passed']}/{row['total']} | {cats} |"
        )
    probes = report.get("practice_probes") or []
    if probes:
        lines.extend(["", "### Practice Probes", ""])
        for probe in probes:
            diff = probe["diff"].get(probe["lesson"], {})
            lines.append(
                f"- **`{probe['lesson']}`** (+{probe['epochs']} epochs): "
                f"`{probe['before_score']}` → `{probe['after_score']}` "
                f"(changed `{diff.get('changed_cases', 0)}/{diff.get('total_cases', 0)}`, "
                f"unchanged=`{diff.get('unchanged_after_practice', True)}`)"
            )
    return "\n".join(lines)


def run_aging_harness(
    config: str | Path,
    output_dir: str | Path,
    *,
    target: float = 2.75,
    epochs: int = 2,
    probe_beyond: bool = True,
) -> dict:
    """Run Teacher through ``target`` and summarize stalls via public APIs only."""
    from Assessment import assess_age, begin_echo_lesson
    from Models import BaseModel
    from Teacher import Teacher
    from data import Data

    config = Path(config)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    course_dir = output_dir / "course"

    educate_report = Teacher.educate_to_age(config, course_dir, target, epochs=epochs, gate=False)
    checkpoints = educate_report.get("checkpoints") or []
    certified_age = float((educate_report.get("certified") or {}).get("age", 0.0))

    result = {
        "config": str(config.resolve()),
        "target": float(target),
        "epochs": int(epochs),
        "educate_status": educate_report.get("status"),
        "certified_age": certified_age,
        "first_unmet": educate_report.get("first_unmet"),
        "attempts": educate_report.get("attempts") or {},
        "rows": [],
        "practice_probes": [],
    }
    if not checkpoints:
        (output_dir / "aging_report.json").write_text(json.dumps(result, indent=2) + "\n")
        return result

    ckpt = course_dir / checkpoints[-1]
    student_cfg = Path(educate_report["config"])
    model, _ = BaseModel.from_config(str(student_cfg), data=Data())
    try:
        if not model.load_weights(str(ckpt), require_match=True):
            raise RuntimeError(f"failed to reload certified checkpoint {ckpt}")
        baseline = assess_age(model, all_rows=True, through_age=target)
        result["rows"] = analyze_reading(baseline)

        if probe_beyond:
            lessons = Teacher.practice()
            optimizer = model.getOptimizer()
            previous = baseline
            for row in result["rows"]:
                name = row["measure"]
                if row["status"] == "passed" or name not in lessons:
                    continue
                begin_echo_lesson(model, include_act=True)
                for _ in range(epochs):
                    Teacher.teach(model, lessons[name], optimizer)
                after = assess_age(model, all_rows=True, through_age=target)
                after_row = next((r for r in after["rows"] if r["measure"] == name), {})
                result["practice_probes"].append({
                    "lesson": name,
                    "epochs": int(epochs),
                    "before_score": f"{row['passed']}/{row['total']}",
                    "after_score": f"{after_row.get('passed', 0)}/{after_row.get('total', 0)}",
                    "diff": compare_readings(previous, after),
                })
                previous = after
    finally:
        model.End()

    (output_dir / "aging_report.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def main(argv=None) -> int:
    os.environ.setdefault("BASIC_AUTOLOAD", "0")
    os.environ.setdefault("MODEL_COMPILE", "none")
    parser = argparse.ArgumentParser(description="Public-debug Teacher/Assessment aging harness.")
    parser.add_argument("--model", default=str(ROOT / "data/MM_early.xml"))
    parser.add_argument("--target", type=float, default=2.75)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--probe-beyond", action="store_true")
    parser.add_argument("--out", default=None)
    args = parser.parse_args(argv)

    if args.out is None:
        with tempfile.TemporaryDirectory(prefix="aging-harness-") as tmp:
            report = run_aging_harness(
                args.model, tmp, target=args.target, epochs=args.epochs, probe_beyond=args.probe_beyond
            )
            print(format_markdown_report(report))
    else:
        report = run_aging_harness(
            args.model, args.out, target=args.target, epochs=args.epochs, probe_beyond=args.probe_beyond
        )
        print(format_markdown_report(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
