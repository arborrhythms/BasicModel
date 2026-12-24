"""X17 CPU measurement. The observer only counts the ordinary chooser's decisions."""
from collections import Counter
from pathlib import Path
import tempfile
import pytest
from test_item17_places import model_for, nominate
from reading_fixtures import use_eager_reading
from AgeChart import Question, early_lessons
from Assessment import assess_word_echo, begin_echo_lesson, _text_row
from pretrain_to_age import teach
from taught_cut import install, taught_cut
from SyntheticMath import ECHO_LEARNING_RATE, practice_recall


def main(path, patch):
    use_eager_reading(patch)
    m = install(model_for(path, patch, rules='look enqueue act done',
                          architecture_overrides={'attentionBudget': 6}), taught_cut())
    begin_echo_lesson(m)
    optimizer = m.getOptimizer(lr=ECHO_LEARNING_RATE)
    words = ('Ash', 'Bay', 'Fern', 'Dale')
    cases = [Question(w, w) for w in words]
    recall = early_lessons('train')['one word'][:4]
    counts = Counter()

    choose = m._stm_reducer().choose_look

    def spy(*args, **kw):
        result = choose(*args, **kw)
        tree = int(result['tree'][0])
        name = (m.attention.control.TREE_OPERATORS[tree] if tree >= 0 else
                'enqueue' if result['push'][0] else 'look' if result['look'][0] else
                'done' if result['close'][0] else 'other')
        counts[name] += 1
        return result

    patch.setattr(m._stm_reducer(), 'choose_look', spy)
    try:
        nominate(m, words)
        for i in range(4):
            if i:
                teach(m, cases, optimizer)
            counts.clear()
            result = _text_row(m, cases)
            print('ECHO', i, result['passed'], dict(counts), [x.get('returned') for x in result['cases']])
        counts.clear()
        transfer = assess_word_echo(m)
        print('TRANSFER', transfer['passed'], transfer['total'], dict(counts))
        history = practice_recall(m, optimizer, recall, rounds=2)
        for i in range(3):
            counts.clear()
            result = next(history)
            print('PAST', i, result['passed'], dict(counts), [x.get('returned') for x in result['cases']])
    finally:
        m.End()


if __name__ == '__main__':
    with tempfile.TemporaryDirectory() as d, pytest.MonkeyPatch.context() as patch:
        main(Path(d), patch)
