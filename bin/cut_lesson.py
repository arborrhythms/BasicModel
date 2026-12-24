"""Teach the frozen cut phases and sample the reader's own byte spans."""
from collections import defaultdict
import json

import torch

from graded_lessons import cut_probes


# These are complete reserved presentations from A2 clause, A3 identity and
# A3 fractions. The labels here are only read by the measurement.
STAGE_PROBES = {
    'A2': ('Felix', ' ', 'rests', '.'),
    'A3': ('x', ' ', 'is', ' ', 'five', '.'),
    'A3-numeric': ('Add', ' ', '1', '/', '8', ' ', 'and', ' ', '1', '/', '4',
                   '.', ' ', 'Simplify', '.'),
}


def present_cut(model, texts):
    # The reader accumulates candidate tilings in stage_analysis_spans
    # and applies its update at a hard boundary. The pre-A1 lesson
    # trains that perception stage before running any sentence grammar.
    with torch.no_grad():
        for start in range(0, len(texts), 16):
            batch = texts[start:start + 16]
            try:
                _, raw = model.inputSpace.forward(model.inputSpace.prepInput(batch))
                # Preserve the same two padding positions as the model's stem.
                extent = max(len(text.encode()) for text in batch)
                width = 1 << (extent + 1).bit_length()
                window = raw[..., :width]
                if model.propertySpace is not None:
                    model.propertySpace.stage_analysis_spans(window, padded=model.word_brackets)
                model.wholeSpace.observe_boundaries(window)
                model.wholeSpace.Reset()
            finally:
                model.End()


def measure(parts, spans):
    raw = ''.join(parts).encode()
    observed = [raw[a:b].decode() for a, b in spans(raw)]
    return dict(input=raw.decode(), expected=list(parts), observed=observed,
                passed=observed == list(parts))


def teach_cut(rows, *, present, spans, repetitions, blocks, report_path):
    """Present 32 contrastive pairs per block. Count each delimiter separately."""
    groups = defaultdict(list)
    contrasts = defaultdict(list)
    for row in rows:
        if row['stage'] == 'delimiter':
            contrasts[row['mark']].append(row['text'])
        else:
            groups[row['stage']].append(row['text'])
    probes = cut_probes(rows)
    initial = {name: measure(parts, spans) for name, parts in STAGE_PROBES.items()}
    report = dict(initial=initial, phases=[], delimiters={})
    def save():
        pending = report_path.with_suffix('.tmp')
        pending.write_text(json.dumps(report, indent=2) + '\n')
        pending.replace(report_path)
    def phase(name, count):
        report['phases'].append(dict(stage=name, presentations=count, cuts={
            name: measure(parts, spans) for name, parts in STAGE_PROBES.items()}))
        save()

    save()
    for stage in ('single', 'space'):
        count = repetitions if stage == 'single' else 1
        for _ in range(count):
            present(groups[stage])
        phase(stage, count * len(groups[stage]))
    total = 0
    for mark, pairs in contrasts.items():
        cases = probes[mark]
        readings = [measure(parts, spans) for parts in cases]
        start_passed = all(r['passed'] for r in readings)
        seen = 0
        first_pass = 0 if start_passed else None
        for start in range(0, min(len(pairs), 64 * blocks), 64):
            if seen and all(r['passed'] for r in readings):
                break
            block = pairs[start:start + 64]
            present(block)
            seen += len(block)
            readings = [measure(parts, spans) for parts in cases]
            if first_pass is None and all(r['passed'] for r in readings):
                first_pass = seen
        report['delimiters'][mark] = dict(passed_before_contrasts=start_passed,
            presentations=seen, first_observed_pass=first_pass, cases=readings)
        total += seen
        save()
    phase('delimiter', total)
    for stage in ('digits', 'number-word'):
        present(groups[stage])
        phase(stage, len(groups[stage]))
    retained = {mark: [measure(parts, spans) for parts in cases] for mark, cases in probes.items()}
    report['retained_delimiters'] = retained
    passed = (all(r['passed'] for cases in retained.values() for r in cases)
              and all(r['passed'] for r in report['phases'][-1]['cuts'].values()))
    report['status'] = 'passed' if passed else 'unmet'
    save()
    return report
