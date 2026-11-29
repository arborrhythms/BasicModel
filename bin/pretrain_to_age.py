"""Teach the first unmet assessed task and certify each advance after reload."""
import argparse
import json
import os
from pathlib import Path
from unittest.mock import patch

import torch
from AgeChart import chart, early_lessons, echo_lesson
from Assessment import assess_age, begin_echo_lesson
from What import What


def teach(model, cases, optimizer):
    data = model.inputSpace.data
    previous = data.text_answers, data.has_supervised_outputs
    try:
        model.train()
        data.has_supervised_outputs = True
        data.text_answers = {'train': [case.answer for case in cases]}
        for index, case in enumerate(cases):
            try:
                data.has_supervised_outputs = case.answer is not None
                for prior in case.context:
                    with torch.no_grad():
                        model.understand(model.inputSpace.prepInput([prior]))
                    model.End()
                source = model.inputSpace.prepInput([case.text])
                batch, _ = model.runBatch(train=True, optimizer=optimizer, batchSize=1,
                    split='train', questions=((What.present(index) if case.answer is None else
                                                What.supervised(index, prompt=case.prompt)),),
                    batch_override=(source, torch.empty(1, 0, device=source.device)))
                if batch is None:
                    raise RuntimeError(f'no training result for presentation {index}')
            finally:
                model.End()
                model.dispatch_per_row_reset([True])
    finally:
        data.text_answers, data.has_supervised_outputs = previous


def run(config, output, target, epochs, *, prepare=None, resume=None):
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
    report = dict(target=target, config=str(config.resolve()), epochs_per_task=epochs,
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
        if resume is not None:
            if not model.load_weights(str(resume),require_match=True):
                raise ValueError('unable to restore early training checkpoint')
            report['resumed_from'] = str(resume)
        optimizer = model.getOptimizer()
        model._optimizer = optimizer
        attempts = {}
        best = 0.
        while True:
            reading = assess_age(model, all_rows=False)
            age = reading['age']
            history.append(reading)
            unmet = next((r for r in reading['rows'] if r['status'] != 'passed'), None)
            if unmet:
                report['first_unmet'] = unmet['measure']
            record('assessed')
            if age < best:
                record('regressed')
                break
            if age > best:
                candidate = output / 'candidate.ckpt'
                model.save_weights(str(candidate))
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
            if attempts.get(name, 0) >= epochs:
                if prepare is not None:
                    model.save_weights(str(output/'working.ckpt'))
                record('exhausted')
                break
            if name == echo:
                begin_echo_lesson(model)
            if prepare is not None and resume is None and not attempts:
                prepare(model, optimizer)
            teach(model, lessons[name], optimizer)
            attempts[name] = attempts.get(name, 0) + 1
            report['attempts'] = attempts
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
