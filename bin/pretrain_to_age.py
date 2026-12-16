"""Teach the first unmet assessed task and certify each advance after reload."""
import argparse
import json
import os
from pathlib import Path
from unittest.mock import patch

import torch
from AgeChart import Question, chart, early_lessons, echo_lesson
from Assessment import assess_age, begin_echo_lesson


def save_checkpoint(model, path):
    # Loading reconstructs this materialized view from the retained claims.
    # Write the same view the next reader will see, including empty rows.
    truth = getattr(getattr(model, 'symbolSpace', None), 'truth_layer', None)
    if truth is not None:
        with torch.no_grad():
            truth.sync_from_ltm()
    model.save_weights(str(path))


def teach(model, cases, optimizer, *, previous_input=False):
    # Explicit definitions have two witnessed premises, not a question
    # with its answer already in the input. Publish them between sentences.
    paired = [c for c in cases if getattr(c, 'task', None) == 'paired word and feeling']
    if paired:
        from GroundedSequence import teach_definitions
        teach_definitions(model, [(c.text['text'], c.text['scalar']) for c in paired])
        cases = [c for c in cases if getattr(c, 'task', None) != 'paired word and feeling']
        if not cases:
            return
    teacher = model.environment.teacher
    if teacher is not None and hasattr(teacher, 'teach_stage'):
        return teacher.teach_stage(model, cases, optimizer, previous_input=previous_input)
    # Small students without a Teacher use the identical staging contract.
    from Teacher import Teacher
    return Teacher.teach_stage(model, cases, optimizer, previous_input=previous_input)


@torch.no_grad()
def begin_review(model, optimizer):
    """Warm-start the independent gates once when reviewing older lessons.

    Before the split the positive request opened both percept poles. Start
    the newly independent negative gate with the same learned aperture.
    No parameters are tied and loading for inference never rewrites a head.
    """
    if not getattr(model, '_legacy_state_gate', False):
        return
    reader = model.inputSpace.look_network
    reader.ask_against.load_state_dict(reader.ask.state_dict())
    reset = list(reader.ask_against.parameters())
    if reader.ask_against_bias is not None:
        reset.extend((reader.ask_bias, reader.ask_against_bias))
    else:
        reset.append(reader.ask.bias)
    # Reopen both gates at neutral odds before independent practice.
    reader.set_ask_start(0.)
    for opt in getattr(optimizer, 'optimizers', (optimizer,)):
        for param in reset:
            opt.state.pop(param, None)
    model._legacy_state_gate = False


def review_batch(model, lessons, earlier, optimizer, start):
    """Review a rotating group of prior training examples under their own questions."""
    for prior in earlier:
        group = lessons[prior]
        offset = start % len(group)
        teach(model, group[offset:offset+4], optimizer, previous_input=prior == 'one word')


def review_context(model, lessons, optimizer):
    """Teach contextual reference, then restore delayed and local reading.

    Only the training cast supplies labelled clauses. The echo vocabulary
    comes from marked training presentations, never the assessment table.
    """
    import secrets
    from Corpus import admit_training_forms
    from SyntheticMath import ECHO_LEARNING_RATE, lexical_practice, prepare_word_boundaries
    cuts = prepare_word_boundaries(model, secrets.randbits(64), 2)
    if cuts['passed'] != cuts['total']:
        return
    owner = model._concept_owner()
    echo = lessons['test_echo_a_word_with_its_own_look']
    clauses = lessons['Felix']
    for raw, parts in admit_training_forms(model, [q.text for q in (*echo, *clauses)]):
        owner.interpret.declare_word(parts, model.wholeSpace.property_rows_for_bytes(raw), form=raw)
    owner.admit_pending()
    rates = [(group, group['lr']) for group in optimizer.param_groups]
    try:
        for group, rate in rates:
            group['lr'] = min(rate, ECHO_LEARNING_RATE)
        with lexical_practice(model, optimizer):
            teach(model, clauses, optimizer)
        # Segmentation changes the delayed question as well as the clause.
        # Its motor projection needs practice outside the lexical-only step.
        for start in range(0, 16, 4):
            review_batch(model, lessons, ('one word', 'recognise a form'), optimizer, start)
        with lexical_practice(model, optimizer):
            teach(model, echo, optimizer)
    finally:
        for group, rate in rates:
            group['lr'] = rate


def rehearse(model, lessons, name, optimizer):
    """Mix in earlier training cases only. Each presentation keeps its own
    source and What relation. The held-out cast never enters the optimizer.
    """
    stages = ('one word', 'recognise a form', 'test_echo_a_word_with_its_own_look')
    if name == 'Felix':
        review_context(model, lessons, optimizer)
        return
    if name not in stages[1:]:
        teach(model, lessons[name], optimizer, previous_input=name == stages[0])
        return
    earlier = stages[:stages.index(name)]
    # Work in small groups so that the learner does not see a long block
    # of current-input answers before the next delayed retrieval.
    for start in range(0, len(lessons[name]), 4):
        teach(model, lessons[name][start:start+4], optimizer)
        review_batch(model, lessons, earlier, optimizer, start)


def recall_diagnostics(model):
    """Compare the earlier identity proxy with immediate and delayed answers."""
    from Assessment import _text_row, preserved
    from AssessmentProbe import known_probe
    result = {}
    for part in ('train', 'heldout'):
        cases = early_lessons(part)['one word']
        name = cases[0].answer
        identity = known_probe(model, {'word': name}, source='recall diagnosis')['rungs'][0]
        with preserved(model):
            model.dispatch_per_row_reset([True])
            u = model.understand(model.inputSpace.prepInput([name]))
            admitted = any(field is not None for field in (u.sentence_states or ()))
            retained = len(model._recall_sentence_history(batch=1).get(0, ()))
            model.End()
        result[part] = dict(native_memory=dict(name=name, completed_field=admitted,
                                               retained_fields=retained),
            identity=dict(name=name, status=identity['status'], reasons=identity['reasons']),
            immediate=_text_row(model, [Question(name, name)]),
            delayed=_text_row(model, [cases[0]], previous_input=True))
    return result


def run(config, output, target, epochs, *, prepare=None, resume=None, baseline=None, vocabulary=False,
        reinforce=None, guide_recall=None, prior_attempts=None, review=False):
    from Models import BaseModel
    from data import Data
    if target not in {age for age, _, _ in chart()} or epochs < 1:
        raise ValueError('choose a measured target age and a positive epoch limit')
    output.mkdir(parents=True, exist_ok=False)
    from age_practice import practice
    lessons = {**early_lessons('train'), **practice()}
    echo = 'test_echo_a_word_with_its_own_look'
    lessons[echo] = echo_lesson()
    history = []
    vocabulary_readings = {}
    from util import TheDevice
    report = dict(target=target, config=str(config.resolve()), device=str(TheDevice.get()), epochs_per_task=epochs,
                  history=history, checkpoints=[], review=review)
    def record(status):
        report['status'] = status
        pending = output / 'report.tmp'
        pending.write_text(json.dumps(report, indent=2) + '\n')
        pending.replace(output / 'report.json')
    def fresh():
        with patch.dict(os.environ, BASIC_AUTOLOAD='0'):
            model, _ = BaseModel.from_config(str(config), data=Data())
        model._tensor_peer_while_eager = True
        return model
    model = fresh()
    try:
        if model.inputSpace.model_type != 'embedding' or not model.answer_synthesis:
            raise ValueError('the early text lessons require an embedding model with answer synthesis enabled')
        if baseline is not None and resume is None:
            save_checkpoint(model, baseline)
        if resume is not None:
            if not model.load_weights(str(resume),require_match=True):
                raise ValueError('unable to restore early training checkpoint')
            report['resumed_from'] = str(Path(resume).resolve())
        optimizer = model.getOptimizer()
        model._optimizer = optimizer
        if review:
            begin_review(model, optimizer)
        attempts = dict(prior_attempts or {})
        previous_attempts = attempts.copy()
        if previous_attempts:
            report['attempts'] = dict(attempts)
            report['resumed_attempts'] = previous_attempts
        best = 0.
        while True:
            reading = assess_age(model, all_rows=False)
            age = reading['age']
            history.append(reading)
            if vocabulary and age not in vocabulary_readings:
                from vocabulary_reference import compare
                vocabulary_readings[age] = compare(model, age)
                report['vocabulary_reference'] = list(vocabulary_readings.values())
            unmet = next((r for r in reading['rows'] if r['status'] != 'passed'), None)
            if unmet:
                report['first_unmet'] = unmet['measure']
            record('assessed')
            if age < best:
                record('regressed')
                break
            if age > best:
                candidate = output / 'candidate.ckpt'
                save_checkpoint(model, candidate)
                model.End()
                model = fresh()
                if not model.load_weights(str(candidate), require_match=True):
                    raise ValueError('checkpoint could not be restored')
                if model.age.item() != model.age.new_tensor(age).item():
                    raise ValueError('restored age differs from the assessed age')
                verified = assess_age(model, all_rows=False)
                history.append(verified)
                if verified['age'] != age:
                    record('failed reload assessment')
                    break
                path = output / f'age-{age:.2f}.ckpt'
                candidate.rename(path)
                report['checkpoints'].append(path.name)
                best = age
                optimizer = model.getOptimizer()
                model._optimizer = optimizer
                if age < target:
                    report['first_unmet'] = next(row['measure'] for row in verified['rows']
                                                 if row['status'] != 'passed')
            if age >= target:
                report.pop('first_unmet', None)
                record('passed')
                break
            name = report['first_unmet']
            if name not in lessons:
                record('missing lesson')
                break
            if attempts.get(name, 0) - previous_attempts.get(name, 0) >= epochs:
                if prepare is not None:
                    if name == 'one word':
                        report['recall_diagnostics'] = recall_diagnostics(model)
                record('exhausted')
                break
            if name in (echo, 'one word', 'recognise a form'):
                begin_echo_lesson(model, include_act=True)
            if prepare is not None and resume is None and not attempts:
                if prepare(model, optimizer) is False:
                    report['first_unmet'] = 'held-out cut'
                    record('unmet')
                    break
                save_checkpoint(model, output/'working.ckpt')
            if name == 'one word' and guide_recall is not None:
                attempt = attempts.get(name, 0) + 1
                guided = guide_recall(model, optimizer, attempt)
                report.setdefault('recall_practice', []).append(dict(attempt=attempt, skills=guided))
            if review:
                rehearse(model, lessons, name, optimizer)
            else:
                teach(model, lessons[name], optimizer, previous_input=name == 'one word')
            attempt = attempts.get(name, 0) + 1
            if reinforce is not None:
                check = reinforce(model, optimizer, name, attempt)
                report.setdefault('reinforcement', []).append(dict(task=name, attempt=attempt,
                    target_child_year_band=[0, 1], validation=check))
            if prepare is not None or resume is not None:
                save_checkpoint(model, output/'working.ckpt')
            attempts[name] = attempt
            report['attempts'] = dict(attempts)
            record('trained')
    except Exception as error:
        report['error'] = str(error)
        record('error')
        raise
    finally:
        model.End()
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--resume', type=Path, help='Continue from a previously trained reader')
    parser.add_argument('--target', type=float, required=True)
    parser.add_argument('--epochs', type=int, default=1)
    parser.add_argument('--review', action='store_true', help='Interleave earlier training cases during form and echo practice')
    args = parser.parse_args()
    result = run(args.config, args.output, args.target, args.epochs, resume=args.resume, review=args.review)
    print(result['status'], result.get('first_unmet', ''), flush=True)
    raise SystemExit(0 if result['status'] == 'passed' else 1)
