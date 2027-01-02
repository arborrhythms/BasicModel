"""Summarize a completed school's report and optional valuation events."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
from statistics import fmean
from xml.etree import ElementTree as ET


def accuracy(row):
    return {k: row[k] for k in ('stage', 'passed', 'total', 'qualified', 'per_class',
                               'collapsed', 'max_predicted_share', 'operators')} | {
        'exercised': row['operator_check']['exercised']}


def distribution(samples):
    if not samples:
        return None
    return dict(min=min(samples), mean=fmean(samples), max=max(samples))


def summarize(events, automatic):
    rows = defaultdict(list)
    for e in events:
        rows[e['event']].append(e)
    actions = rows['action']
    last = {e['episode']: e['w'] for e in rows['intake']}
    summary = dict(episodes=len(last), intakes=len(rows['intake']), rounds=len(actions),
                   peak_depth=max((a.get('depth',0) for a in actions),default=0),
                   timeouts=sum(a.get('timeout',0) for a in actions),
                   evictions=sum(bool(a.get('evicted')) for a in actions),
                   operators=dict(Counter(a.get('operator') or a.get('tree') or 'other' for a in actions)))
    if not all('timeout' in a for a in actions):
        for k in ('peak_depth','timeouts','evictions'):
            summary[k] = None
    writes, reads = Counter(), Counter()
    commits, hits, probe = set(), set(), set()
    for e in actions:
        code, source = map(int, e['memory'])
        writes[code] += 1
        if source:
            reads['hit' if source > 0 else 'miss'] += 1
        if automatic:
            identity = e['episode'], e['w']
            if code == 1:
                if identity in commits:
                    raise ValueError('duplicate write')
                commits.add(identity)
            if source > 0:
                if source >= e['w'] or (e['episode'],source) not in commits:
                    raise ValueError('unavailable source')
                if source == 2:
                    hits.add(e['episode'])
                    if last[e['episode']] == e['w']:
                        probe.add(e['episode'])
    summary.update(writes=dict(writes), reads=dict(reads))
    if automatic:
        summary.update(cue_writes=sum(w == 2 for _,w in commits), cue_hits=len(hits),
                       cue_hits_at_probe=len(probe))
    for channel in 'UI':
        samples = rows[channel]
        if any(not math.isclose(e['net'],e['assigned']+e['unassigned'],abs_tol=1.e-9) for e in samples):
            raise ValueError('unbalanced credit')
        ready = [e for e in samples if e['factor']]
        summary[channel] = dict(n=len(samples), ready=len(ready),
                                clipped=sum(e['factor']<1 for e in ready),
                                raw=distribution([e['raw'] for e in samples]),
                                z=distribution([e['z'] for e in ready]))
    summary['joint'] = distribution([e['net'] for e in rows['encounter']])
    for kind in ('answer','next'):
        predictions = [e['probabilities'] for e in rows['forecast'] if e['kind']==kind]
        available = [p for p in predictions if p]
        if available:
            summary[kind] = dict(available=len(available), missing=len(predictions)-len(available),
                                 opening_bits=fmean(-math.log2(p[0]) for p in available),
                                 closing_bits=fmean(-math.log2(p[-1]) for p in available))
    return summary


def report(folder):
    school = json.loads((folder/'report.json').read_text())
    recipe = ET.parse(folder/'config.xml')
    policy = recipe.findtext('architecture/storagePolicy','assisted')
    stages = [accuracy(row) | dict(trials=row['trials'], sentences=row['sentences'],
        retention=[accuracy(r) for r in row['retention']],
        sha256={split:hashlib.sha256(Path(row[split]).read_bytes()).hexdigest()
                for split in ('train','test')}) for row in school['stages']]
    result = dict(achieved_age=school['achieved_age'], storage=policy,
                  valuation=recipe.findtext('architecture/valuationMode','baseline'),
                  dual_clock=recipe.findtext('architecture/dualClock','false')=='true', stages=stages)
    trace = folder/'events.jsonl'
    if trace.exists():
        with trace.open() as stream:
            events = [json.loads(line) for line in stream]
        memory = policy=='automatic' and len(stages)==1 and stages[0]['stage']=='s1_store_recall'
        for mode in (True,False):
            result['training' if mode else 'evaluation'] = summarize(
                (e for e in events if e['training']==mode), memory)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folders', nargs='+', type=Path)
    args = parser.parse_args()
    print(json.dumps({str(folder):report(folder) for folder in args.folders},indent=2))
