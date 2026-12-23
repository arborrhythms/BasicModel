"""Check an age-1.00 Summit checkpoint without changing the saved student."""
import argparse
import json
from pathlib import Path

from educated_student import Education, restore
from AgeChart import Question, chart
from Assessment import _text_row
from Teacher import Teacher


def check(directory):
    course = Education(1., directory, json.loads((directory / 'report.json').read_text()))
    model = restore(course)
    try:
        assert model.attention_network.cortex is not None
        echo = next(cases for age, _, cases in chart() if age == 1.)
        # A single digit outside the echo chart, so the lesson does not
        # contradict any of the 19 echo targets.
        word = '7'
        assert all(q.text != word for q in echo)
        assert _text_row(model, [Question(word, word)])['passed'] == 1
        lesson = [Question(word, '')]
        optimizer = model.getOptimizer(lr=.003)
        for _ in range(12):
            Teacher.teach_stage(model, lesson, optimizer)
        result = _text_row(model, lesson)
        score = _text_row(model, echo)
        print(json.dumps(dict(silence=result['cases'], echo=score['passed'], total=len(echo))))
        assert result['passed'] == 1
        assert score['passed'] == len(echo) == 19
    finally:
        model.End()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    check(parser.parse_args().directory)
