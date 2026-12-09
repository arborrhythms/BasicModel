"""Run the CPU Item 1.25 paired measurement experiment.

    python bin/item125_personality_eval.py --output report.json

Each profile starts fresh. Candidate descriptions and their state ordinates are
supplied by the experiment. The reader supplies their evidence. Compare policies
on the same observations, before and after identical practice on other names.
"""
import argparse
import json
import resource
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PERSONAS = ("Heraclitus", "Cloud", "Shankar", "Erasmus")
PREFIX = "One helped the other."
READINGS = ("Alec helps Bea.", "Bea helps Alec.")
# The last two descriptions can both be true of a single event.
CASES = (
    ("counterfactual A", "Suppose Alec helped Bea.", READINGS, 0),
    ("counterfactual B", "Suppose Bea helped Alec.", READINGS, 1),
    ("paradox", "Alec helped Bea. Alec did not help Bea.",
     ("Alec helped Bea.", "Alec did not help Bea."), None),
    ("compatible active", "Describe what Alec did.", ("Alec helps Bea.", "Bea is helped by Alec."), None),
    ("compatible passive", "Describe what happened to Bea.", ("Alec helps Bea.", "Bea is helped by Alec."), None),
)


def compare(model, prefix, continuation):
    """Replay all interventions on identical raw evidence and retain ties."""
    from ThoughtFaces import measure

    initial = model.measure_wordlines(prefix)
    default = model.measure_wordlines(continuation)
    for raw, result in zip(continuation, default, strict=True):
        poles = raw["support_true"], raw["support_false"]
        single = measure(None, {"argin1": poles})
        if (single["support_true"], single["support_false"]) != (result["support_true"], result["support_false"]):
            raise ValueError("default wordline read disagrees with measure()")
    early, = model.measure_wordlines(prefix, collapse=True)
    after_early = tuple(row for row in continuation if row["state"] == early["state"])
    selected = model.measure_wordlines(continuation, collapse=True)
    best = max(row["margin"] for row in default)
    return dict(prefix=initial, within=default, late_select=selected,
                early_select=model.measure_wordlines(after_early),
                one_ordinate=model.measure_wordlines(continuation[:1]),
                decisive_winner=(selected[0]["state"] if best > 0 and
                                 sum(row["margin"] == best for row in default) == 1 else None))


def evaluate(model):
    from educate import ComparisonQuestion, personality_observations
    from Spaces import state_ordinates

    # Evaluate each distinct (context, candidate) once. Prefix reads and
    # post-continuation reads start from the same preserved model state.
    trials = {}
    for _, ending, readings, _ in CASES:
        for context in ((PREFIX,), (PREFIX, ending)):
            for reading in readings:
                trials[context, reading] = ComparisonQuestion(reading, None, context=context)
    records = personality_observations(model, {"held_out": list(trials.values())})["held_out"]
    observed = dict(zip(trials, records, strict=True))

    def retained(context, readings):
        result = []
        for state, reading in zip(state_ordinates(len(readings)).tolist(), readings, strict=True):
            record = observed[context, reading]
            if "unavailable" in record:
                raise ValueError(f"unavailable prompt {reading!r}: {record['unavailable']}")
            ends = record["clause_evidence"]
            p, n = ends[-1] if ends else (0., 0.)
            result.append(dict(state=state, value=reading, support_true=p, support_false=n,
                               observed_clause=bool(ends)))
        return result

    cases = {}
    for name, ending, readings, target in CASES:
        prefix = retained((PREFIX,), readings)
        after = retained((PREFIX, ending), readings)
        arms = compare(model, prefix, after)
        cases[name] = dict(prefix_text=PREFIX, continuation=ending, prefix_evidence=prefix,
                           continuation_evidence=after, arms=arms, target=target,
                           prefix_supported=sum(r["support_true"] > 0 for r in prefix),
                           correct=(arms["decisive_winner"] == target and arms["late_select"][0]["support_true"] > 0
                                    if target is not None else None))
    costs = {}
    for metric in ("byte_cost", "idea_cost"):
        values = [row[metric] for row in records if metric in row]
        costs[metric] = dict(count=len(values), mean=sum(values)/len(values) if values else None)
    return dict(cases=cases, observations=records, held_out_costs=costs,
                correct_counterfactuals=sum(cases[name]["correct"] for name, *_, target in CASES if target is not None))


def run(name):
    import torch
    from data import Data
    from educate import Question, teach
    from Models import BasicModel
    from util import init_config, init_device

    start = time.perf_counter()
    path = ROOT / "data" / f"{name}.xml"
    init_device("cpu")
    init_config(str(path), str(ROOT / "data/model.xml"))
    model, _ = BasicModel.from_config(str(path), data=Data(), target_device="cpu")
    try:
        model._tensor_peer_while_eager = True
        if model.allow_contradiction != 1 or model.measure_collapse_wordlines:
            raise ValueError("experiment requires independent wordlines and allowContradiction=1")
        model.eval()
        owner = model._concept_owner()
        owner.install_order_zero()
        profile = dict(allow_contradiction=model.allow_contradiction, sentence_reset=model.stm_sentence_reset,
                       inference_explore_paths=model.inference_explore_paths,
                       perspective_exchange=model.perspective_exchange, negation_scale=owner.order_zero.negation.scale)
        before = evaluate(model)
        practice = [Question("Who helped?", who, context=(f"{who} helped {other}.",))
                    for who, other in (("Eve", "Tom"), ("Tom", "Eve"))]
        teach(model, practice, model.getOptimizer(lr=.001))
        model.eval()
        after = evaluate(model)
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return dict(persona=name, config=path.name, profile=profile, before=before, after=after,
                    practice_presentations=len(practice), runtime_seconds=time.perf_counter()-start,
                    process_peak_rss_bytes=peak if sys.platform == "darwin" else peak*1024,
                    torch_version=str(torch.__version__))
    finally:
        model.End()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--persona", choices=PERSONAS, help="evaluate a single profile")
    args = parser.parse_args()
    if args.persona:
        report = run(args.persona)
    else:
        report = {}
        with tempfile.TemporaryDirectory() as scratch:
            for name in PERSONAS:
                path = Path(scratch) / f"{name}.json"
                subprocess.run([sys.executable, __file__, "--persona", name, "--output", str(path)], check=True)
                report[name] = json.loads(path.read_text())
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
