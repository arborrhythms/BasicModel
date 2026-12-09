"""Teach the first unmet assessed task and certify each advance after reload."""
import argparse
import json
import os
from pathlib import Path
from unittest.mock import patch

import torch
from AgeChart import Question, chart, early_lessons, echo_lesson
from Assessment import assess_age, begin_echo_lesson, present_context
from What import What


def save_checkpoint(model, path):
    # Loading reconstructs this materialized view from the retained claims.
    # Write the same view the next reader will see, including empty rows.
    truth = getattr(getattr(model, 'symbolSpace', None), 'truth_layer', None)
    if truth is not None:
        with torch.no_grad():
            truth.sync_from_ltm()
    model.save_weights(str(path))


def teach(model, cases, optimizer, *, previous_input=False):
    teacher = getattr(model, 'teacher', None)
    if teacher is not None and hasattr(teacher, 'teach_stage'):
        return teacher.teach_stage(model, cases, optimizer, previous_input=previous_input)
    data = model.inputSpace.data
    previous = data.train_input, data.text_answers, data.has_supervised_outputs, data.source_addresses
    try:
        model.train()
        if previous_input:
            if any(len(q.context) != 1 or q.context[0] != q.answer for q in cases):
                raise ValueError('temporal practice requires one preceding answer presentation')
            data.train_input = [text for q in cases for text in (*q.context, q.text)]
            data.source_addresses = {'train': [dict(document=i // 2, sentence=i % 2)
                                                for i in range(len(data.train_input))]}
        else:
            data.train_input = [case.text for case in cases]
            data.source_addresses = {'train': [dict(document=i, sentence=0)
                                                for i in range(len(cases))]}
        data.text_answers = None if previous_input else {'train': [case.answer for case in cases]}
        for index, case in enumerate(cases):
            try:
                model.begin_presentation()
                data.has_supervised_outputs = not previous_input and case.answer is not None
                present_context(model, case.context)
                source = model.inputSpace.prepInput([case.text])
                if previous_input:
                    question = What.past(2 * index + 1)
                elif case.answer is None:
                    question = What.present(index)
                else:
                    question = What.supervised(index, prompt=case.prompt)
                model._thought_document_ends = (True,)
                batch, _ = model.runBatch(train=True, optimizer=optimizer, batchSize=1,
                    split='train', questions=(question,),
                    batch_override=(source, torch.empty(1, 0, device=source.device)))
                if batch is None:
                    raise RuntimeError(f'no training result for presentation {index}')
                del batch
            finally:
                model._thought_document_ends = ()
                model.End()
                model.flush_word_buffers()
                model.dispatch_per_row_reset([True])
                model.dispatch_soft_reset()
                model.post_tick_compact()
    finally:
        data.train_input, data.text_answers, data.has_supervised_outputs, data.source_addresses = previous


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
            delayed=_text_row(model, [cases[0]]))
    return result


def run(config, output, target, epochs, *, prepare=None, resume=None, baseline=None, vocabulary=False,
        reinforce=None, guide_recall=None, prior_attempts=None):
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
                  history=history, checkpoints=[])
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
            if name == echo:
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
            teach(model, lessons[name], optimizer)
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
    parser.add_argument('--target', type=float, required=True)
    parser.add_argument('--epochs', type=int, default=1)
    args = parser.parse_args()
    result = run(args.config, args.output, args.target, args.epochs)
    print(result['status'], result.get('first_unmet', ''), flush=True)
    raise SystemExit(0 if result['status'] == 'passed' else 1)
