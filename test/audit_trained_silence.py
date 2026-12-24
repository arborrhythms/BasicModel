"""Audit trained silence on any age-1.00 student, with or without a Summit.

The lesson of ``check_trained_silence.py`` (twelve presentations of ``7`` with
the answer ``''``) on a restored student, without that check's Summit
assertion. Reports the echo score before and after, every parameter the
lessons moved, and what the student says when one moved parameter alone is put
back, or kept alone. The saved student is not changed.

    python test/audit_trained_silence.py <course directory> [interleave]
"""
import json, sys
from pathlib import Path
import torch
from educated_student import Education, restore
from AgeChart import Question, chart
from Assessment import _text_row
from Teacher import Teacher

def main(directory, interleave):
    course = Education(1., directory, json.loads((directory / 'report.json').read_text()))
    model = restore(course)
    out = dict(directory=directory.name, cortex=model.attention.network.cortex is not None, interleave=interleave)
    try:
        echo = next(cases for age, _, cases in chart() if age == 1.)
        word = '7'; lesson = [Question(word, '')]
        out['before'] = dict(seven=_text_row(model, [Question(word, word)])['passed'], echo=_text_row(model, echo)['passed'])
        params = dict(model.named_parameters())
        before = {n: p.detach().clone() for n, p in params.items()}
        optimizer = model.getOptimizer(lr=.003)
        out['optimizer'] = type(optimizer).__name__
        steps = []
        for k in range(1, 13):
            Teacher.teach_stage(model, lesson, optimizer)
            if interleave:
                steps.append(dict(lessons=k, silent=_text_row(model, lesson)['passed'], echo=_text_row(model, echo)['passed']))
        out['steps'] = steps
        silent = _text_row(model, lesson); score = _text_row(model, echo)
        out['after'] = dict(silent=silent['passed'], echo=score['passed'], total=len(echo))
        moved = []
        for n, p in params.items():
            d = (p.detach() - before[n])
            if bool(d.any()):
                moved.append(dict(name=n, shape=list(p.shape), l2=float(d.norm()), maxabs=float(d.abs().max()),
                                  changed=int((d != 0).sum()), rel=float(d.norm() / before[n].norm().clamp_min(1e-12))))
        moved.sort(key=lambda r: -r['l2']); out['moved'] = moved
        after = {r['name']: params[r['name']].detach().clone() for r in moved}
        restores = []
        with torch.no_grad():
            for r in moved:                       # put back one parameter only
                n = r['name']; params[n].copy_(before[n])
                restores.append(dict(only_restored=n, silent=_text_row(model, lesson)['passed'], echo=_text_row(model, echo)['passed']))
                params[n].copy_(after[n])
            for r in moved:                       # put back everything except one
                n = r['name']
                for m in after: params[m].copy_(before[m])
                params[n].copy_(after[n])
                restores.append(dict(only_kept=n, silent=_text_row(model, lesson)['passed'], echo=_text_row(model, echo)['passed']))
            for m in after: params[m].copy_(after[m])
        out['restores'] = restores
    finally:
        model.End()
    print('AUDIT ' + json.dumps(out))

main(Path(sys.argv[1]), len(sys.argv) > 2)
