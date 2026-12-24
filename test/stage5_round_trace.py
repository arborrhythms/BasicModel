"""Run the unchanged Stage 5 measurement and record every compose round.

A read-only wrapper around ``identity_measurement.run``: it adds a tap on
``Attends._run_compose_loop`` that writes, for each live lane of each call in
training and held out, the actions taken, whether each ran, and the policy
logits of the round. Nothing is supplied to the model. ``--summarize`` reads
such traces back and prints, per run, the logit of ``bind`` at the round that
decides the measurement: the second round after a held-out sentence's last
``enqueue``.

    python test/stage5_round_trace.py --trace <new file> --out <new dir> --stage5 bind --seed <trial> ...
    python test/stage5_round_trace.py --summarize <trace> [<trace> ...]
"""
import argparse
import collections, json
from pathlib import Path
import sys


def install(path):
    from SentenceAttends import Attends
    sink = open(path, 'x')
    inner = Attends._run_compose_loop
    named = []

    def traced(reader):
        result = inner(reader)
        history = reader._compose_rounds.history
        model = reader.model
        if not named:
            language = model.attention.control
            layout = (['look', 'done'] + [kind for kind, _ in language._fragment_kinds]
                      + [rule.method_name for rule in language._compose_binary_rules]
                      + [rule.method_name for rule in language._compose_unary_rules]
                      + [language.ENQUEUE_OPERATOR] + list(language.TREE_OPERATORS))
            sink.write(json.dumps(dict(actions=layout)) + '\n')
            named.append(True)
        actions, failed = history.action.T.tolist(), history.failed.T.tolist()
        logits = history.logits.transpose(0, 1).detach().float().cpu()
        lanes = []
        for lane, live in enumerate(reader.present.tolist()):
            if not live:
                continue
            count = 0
            for action in actions[lane]:
                if action < 0:
                    break
                count += 1
                if action == 1:
                    break
            lanes.append(dict(lane=lane, actions=actions[lane][:count],
                              failed=[int(f) for f in failed[lane][:count]],
                              logits=[[float('%.6g' % v) for v in row] for row in logits[lane, :count].tolist()]))
        sink.write(json.dumps(dict(train=bool(model.training), lanes=lanes)) + '\n')
        sink.flush()
        return result
    Attends._run_compose_loop = traced


def load(path):
    layout, calls = None, []
    for line in open(path):
        record = json.loads(line)
        if 'actions' in record:
            layout = record['actions']
        else:
            calls.append(record)
    return layout, calls


def bind_choice_lead(calls, bind):
    """Measure actual decisions separately from the fixed post-intake probe."""
    leads = []
    for call in calls:
        for lane in call['lanes']:
            for action, row in zip(lane['actions'], lane['logits'], strict=True):
                if action != bind:
                    continue
                alternatives = [v for j, v in enumerate(row) if j != bind and v > float('-inf')]
                if alternatives:
                    leads.append(row[bind] - max(alternatives))
    return [min(leads), max(leads)] if leads else None


def action_budget(layout, held):
    """Account for held-out work through done, including refused actions.

    Column numbers distinguish the marker variants. A trace ending without
    done need not have exhausted its budget, so report that fact directly.
    """
    bind, done = layout.index('bind'), layout.index('done')
    labels = {i: f'{i}:{name}' for i, name in enumerate(layout)}
    columns, tail = collections.Counter(), collections.Counter()
    finished = unfinished = bound = failed = failed_tail = 0
    for call in held:
        for lane in call['lanes']:
            seen = ended = False
            for action, refused in zip(lane['actions'], lane['failed'], strict=True):
                if action < 0:
                    break
                # Older files omit auxiliary menu columns from the header.
                label = labels.get(action, f'{action}:unlabelled')
                columns[label] += 1
                failed += bool(refused)
                if seen:
                    tail[label] += 1
                    failed_tail += bool(refused)
                if action == bind and not refused:
                    seen = True
                if action == done:
                    ended = True
                    break
            bound += seen
            if ended:
                finished += 1
            else:
                unfinished += 1
    return dict(turns=sum(columns.values()), done=finished, without_done=unfinished,
                successful_bind_lanes=bound, after_successful_bind=sum(tail.values()),
                failed=failed, failed_after_successful_bind=failed_tail,
                columns=dict(columns), tail_columns=dict(tail))


#: The roots STM holds (``stmCapacity``); a longer sentence read whole overflows it.
STM_ROOTS = 8


def resolution_by_length(trace):
    """Resolution and accuracy of the trial whose trace is ``trace``, by the
    length of each evaluated document's longest sentence, or ``None`` when
    its ``results.json`` is not beside the trace (``X.trace.jsonl`` with
    ``--out X``, or ``--out`` the trace's own stem)."""
    from identity_corpus import reading_units
    from identity_measurement import load_split
    trace = Path(trace)
    for directory in (trace.with_name(trace.name.removesuffix('.jsonl').removesuffix('.trace')), trace.with_suffix('')):
        if (directory / 'results.json').is_file():
            break
    else:
        return None
    report = json.loads((directory / 'results.json').read_text())
    texts, _ = load_split(report['split'])
    longest = {doc['id']: max(map(reading_units, doc['sentences'])) for doc in texts}
    cells = {name: dict(documents=0, cases=0, resolved=0, correct=0) for name in ('< 8', '>= 8')}
    for result in report['results']:
        cell = cells['< 8' if longest[result['id']] < STM_ROOTS else '>= 8']
        cell['documents'] += 1
        binding = result.get('binding')
        if binding and binding.get('informative'):
            cell['cases'] += 1
            cell['resolved'] += bool(binding['resolved'])
            cell['correct'] += bool(binding['correct'])
    return cells


def summarize(paths):
    floor = float('-inf')
    for path in paths:
        layout, calls = load(path)
        bind, push = layout.index('bind'), layout.index('enqueue')
        train = [c for c in calls if c['train']]
        held = [c for c in calls if not c['train']]
        binds = sum(a == bind for c in train for lane in c['lanes'] for a in lane['actions'])
        values, leads, ranks, taken = [], [], [], 0
        for call in held:
            for lane in call['lanes']:
                taken += bind in lane['actions']
                pushes = [i for i, a in enumerate(lane['actions']) if a == push]
                if not pushes or pushes[-1] + 2 >= len(lane['logits']):
                    continue
                row = lane['logits'][pushes[-1] + 2]
                others = [v for j, v in enumerate(row) if j != bind and v > floor]
                if row[bind] == floor or not others:
                    continue
                values.append(row[bind])
                leads.append(row[bind] - max(others))
                ranks.append(1 + sum(v > row[bind] for v in others))
        # The order of a held-out reading: the most roots it holds at once
        # (its arrivals less its joins so far; over ``stmCapacity`` the
        # least recent root is discarded), whether a join precedes the last
        # arrival, and what it takes after its ``bind`` (``!``: refused).
        joins = range(layout.index('part'), layout.index('referentialIdentity') + 1)
        most, order, after = 0, collections.Counter(), collections.Counter()
        for call in held:
            for lane in call['lanes']:
                actions, failed = lane['actions'], lane['failed']
                roots = joined = first_join = 0
                last_push = max((i for i, a in enumerate(actions) if a == push), default=-1)
                end = actions.index(bind) if bind in actions else len(actions)
                for i, (a, f) in enumerate(zip(actions[:end], failed)):
                    if a == push:
                        roots += 1
                    elif a in joins and not f:
                        roots -= 1
                        joined += 1
                        first_join = first_join or i
                    most = max(most, roots)
                order['joins as it reads' if joined and first_join < last_push else
                      'reads everything first' if joined else 'no join'] += 1
                for a, f in zip(actions[end + 1:], failed[end + 1:]):
                    after[layout[a] + ('!' if f else '')] += 1
        # The same reading facts by sentence length: a held-out sentence is
        # as long as the units it took in; under ``STM_ROOTS`` it fits whole.
        buckets = {}
        for call in held:
            for lane in call['lanes']:
                actions, failed = lane['actions'], lane['failed']
                units = sum(a == push for a in actions)
                cell = buckets.setdefault('< 8' if units < STM_ROOTS else '>= 8', dict(
                    sentences=0, with_bind=0, joins_as_it_reads=0, most_roots=0))
                roots = joined = first_join = 0
                last_push = max((i for i, a in enumerate(actions) if a == push), default=-1)
                end = actions.index(bind) if bind in actions else len(actions)
                for i, (a, f) in enumerate(zip(actions[:end], failed)):
                    if a == push:
                        roots += 1
                    elif a in joins and not f:
                        roots -= 1
                        joined += 1
                        first_join = first_join or i
                    cell['most_roots'] = max(cell['most_roots'], roots)
                cell['sentences'] += 1
                cell['with_bind'] += bind in actions
                cell['joins_as_it_reads'] += bool(joined and first_join < last_push)
        resolution = resolution_by_length(path)
        spread = [max(v for v in row if v > floor) - min(v for v in row if v > floor)
                  for call in held for lane in call['lanes'] for row in lane['logits'][1:]]
        print(json.dumps(dict(trace=str(path), work=action_budget(layout, held), training_calls=len(train), held_out_sentences=sum(len(c['lanes']) for c in held),
                              binds_in_training=binds, held_out_sentences_with_bind=taken,
                              bind_choice_lead=bind_choice_lead(held, bind),
                              bind_logit=[min(values), max(values)] if values else None,
                              bind_lead=[min(leads), max(leads)] if leads else None,
                              bind_rank=[min(ranks), max(ranks)] if ranks else None,
                              widest_legal_logit_range=max(spread) if spread else None,
                              held_out_most_roots=most, held_out_order=dict(order),
                              held_out_after_bind=dict(after.most_common(3)),
                              held_out_by_units=buckets, resolution_by_units=resolution)))


if __name__ == '__main__':
    if '--summarize' in sys.argv:
        summarize(sys.argv[sys.argv.index('--summarize') + 1:])
        raise SystemExit
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--trace', type=Path, required=True)
    parser.add_argument('--split', choices=('eval', 'reversed_eval'), default='eval')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--unexplained-mass', action='store_true')
    parser.add_argument('--stage5', choices=('cost', 'bind'), required=True)
    parser.add_argument('--two-way-pump', action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument('--four-cortices', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--attention-heads', type=int, default=None)
    parser.add_argument('--normalize-concepts', action='store_true')
    parser.add_argument('--seed', type=int)
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--limit', type=int)
    parser.add_argument('--epochs', type=int, default=0)
    parser.add_argument('--train-split', choices=('train', 'biased_train'), default='train')
    parser.add_argument('--train-limit', type=int)
    parser.add_argument('--length-order', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--supervise-answers', action='store_true',
                        help='output-supervised experiment: training pronoun sentences are given their referent word as the answer')
    args = parser.parse_args()
    if args.seed is None:
        import secrets
        args.seed = secrets.randbits(32)
    install(args.trace)
    import identity_measurement
    identity_measurement.run(args)
