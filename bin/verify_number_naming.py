"""Measure both naming directions before and after an actual checkpoint reload."""
import argparse
import json
from pathlib import Path
import secrets


from Assessment import assess_age, assess_math_examples
from Models import BaseModel
from SyntheticMath import ECHO_LEARNING_RATE, Example, examples, teach_examples, lexical_practice
from data import Data
from pretrain_to_age import save_checkpoint, review_batch, begin_review
from AgeChart import early_lessons


def measure(model):
    """Use all eleven isolated cues, shuffled independently in each direction."""
    result = {}
    for stage in ('number names', 'feelings'):
        cases = examples(stage, 'test', secrets.randbits(63), 11, model.inputSpace.scene_shape)
        checks = assess_math_examples(model, cases)
        result[stage] = dict(passed=sum(row['correct'] for row in checks),
                             total=len(checks), checks=checks)
    return result


def novel_cues(model):
    """Negative control: no exposure to these arbitrary names or intermediate levels."""
    pairs = [('dax', 12), ('wug', 87), ('kiv', 162), ('zef', 237)]
    interpret = model._concept_owner().interpret
    admitted = [name for name, _ in pairs if interpret.word_for_form(name) is not None]
    result = dict(admitted=admitted)
    for direction in ('feeling to word', 'word to feeling'):
        secrets.SystemRandom().shuffle(pairs)
        cases = [Example(direction, dict(text='', scalar=level / 255.), name)
                 if direction == 'feeling to word' else Example(direction, name, level / 255.)
                 for name, level in pairs]
        checks = assess_math_examples(model, cases)
        result[direction] = dict(passed=sum(row['correct'] for row in checks),
                                 total=len(checks), checks=checks)
    result['admitted_after'] = [name for name, _ in pairs if interpret.word_for_form(name) is not None]
    return result


def retained(model):
    """Report the early skills independently even if the chart stops at recall."""
    from Assessment import _text_row, assess_word_echo
    chart = assess_age(model, all_rows=False)
    rows = {row['measure']: row for row in chart['rows']}
    early = early_lessons('heldout')
    for name, cases in early.items():
        if name not in rows:
            rows[name] = _text_row(model, cases, previous_input=name == 'one word')
    echo = 'test_echo_a_word_with_its_own_look'
    if echo not in rows:
        rows[echo] = assess_word_echo(model)
    return chart['age'], {key: rows[key]['passed'] for key in (*early, echo)}


def clean_controls(report):
    return not (report['admitted'] or report['admitted_after']
                or report['feeling to word']['passed'] or report['word to feeling']['passed'])


def run(config, resume, save, rounds, *, review=False, novel=False):
    if rounds < 1 or resume.resolve() == save.resolve():
        raise ValueError('choose positive practice rounds and a distinct output checkpoint')

    def restore(path):
        model, _ = BaseModel.from_config(str(config), data=Data())
        model._tensor_peer_while_eager = True
        if not model.load_weights(str(path), require_match=True):
            model.End()
            raise ValueError(f'failed to reload {path}')
        return model

    model = restore(resume)
    try:
        starting_age = model.age.item()
        initial = measure(model)
        optimizer = model.getOptimizer()
        model._optimizer = optimizer
        if review:
            begin_review(model, optimizer)
            earlier = early_lessons('train')
            for group in optimizer.param_groups:
                group['lr'] = min(group['lr'], ECHO_LEARNING_RATE)
        draws = []
        from contextlib import nullcontext
        with lexical_practice(model, optimizer) if review and starting_age >= 1 else nullcontext():
            for _ in range(rounds):
                for stage in ('number names', 'feelings'):
                    draw = secrets.randbits(63)
                    draws.append(draw)
                    cases = examples(stage, 'train', draw, 11, model.inputSpace.scene_shape)
                    teach_examples(model, cases, optimizer)
                    if review:
                        review_batch(model, earlier, ('recognise a form', 'one word'), optimizer, 4 * (len(draws)-1))
        trained = measure(model)
        trained_age, trained_skills = retained(model)
        controls = novel_cues(model) if novel else None
        save_checkpoint(model, save)
    finally:
        model.End()
    fresh = restore(save)
    try:
        restored = measure(fresh)
        age, restored_skills = retained(fresh)
        reloaded_controls = novel_cues(fresh) if novel else None
        same_age = trained_age == age and fresh.age.item() >= starting_age
        passed = all(row['passed'] == row['total']
                     for result in (trained, restored) for row in result.values())
        return dict(draws=draws, initial=initial, trained=trained, restored=restored,
                    starting_age=starting_age, trained_age=trained_age, age=age,
                    trained_skills=trained_skills, restored_skills=restored_skills,
                    passed=passed and same_age and (not novel or (
                        clean_controls(controls) and clean_controls(reloaded_controls))),
                    **({'trained_novel': controls, 'novel': reloaded_controls} if novel else {}))
    finally:
        fresh.End()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--resume', type=Path, required=True)
    parser.add_argument('--save', type=Path, required=True)
    parser.add_argument('--rounds', type=int, default=2)
    parser.add_argument('--review', action='store_true')
    parser.add_argument('--novel', action='store_true',
                        help='also score unseen arbitrary word/intensity pairs after reload')
    args = parser.parse_args()
    report = run(args.model, args.resume, args.save, args.rounds, review=args.review, novel=args.novel)
    print(json.dumps(report))
    return 0 if report['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
