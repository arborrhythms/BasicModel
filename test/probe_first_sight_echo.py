"""Teach immediate echo without exposing either probe, then test both in one forward.

The age curriculum itself includes the question "What was there?" and
the cut lesson includes "three". Do not use an age checkpoint for this test.
"""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree
from unittest.mock import patch

import GraphPump
from AgeChart import Question, early_lessons
from Assessment import begin_echo_lesson, present_contexts, _text_row
from FieldReverse import codebook
from Models import BaseModel
from Teacher import Teacher
from data import Data


def main():
    root = Path(__file__).resolve().parents[1]
    words = tuple(dict.fromkeys(q.answer for q in early_lessons('train')['one word']))
    probes = ('three', 'there')
    assert not any(probe in name.lower() for name in words for probe in probes)
    with TemporaryDirectory() as directory, patch.dict(os.environ, BASIC_AUTOLOAD='0'):
        xml = ElementTree.parse(root/'data/MM_early.xml')
        arch = xml.find('architecture')
        ElementTree.SubElement(arch, 'singlePump').text = 'true'
        arch.find('training/batchSize').text = str(len(words))
        config = Path(directory)/'student.xml'
        xml.write(config)
        model, _ = BaseModel.from_config(str(config), data=Data())
        model._tensor_peer_while_eager = True
        model._lesson_batch_size = len(words)
        try:
            begin_echo_lesson(model, include_act=True)
            optimizer = model.getOptimizer()
            model._optimizer = optimizer
            present_contexts(model, [Question('', None, context=(word,)) for word in words])
            model.dispatch_per_row_reset([True] * len(words))
            familiar = [Question(word, word) for word in words]
            Teacher.teach(model, familiar, optimizer)
            training = _text_row(model, familiar)
            basic = model._concept_owner().basic_percepts
            _, table = codebook(basic)
            known = {bytes(x for x in row if x >= 0) for row in table.tolist()}
            if any(word.encode() in known or word.encode() in basic._ephemeral_runs for word in probes):
                raise RuntimeError('whole probe already present in the percept inventory')
            # Keep even the supervised answer channel blind to the probes.
            # Record only accepted leaves, decoding the trace after the batch.
            takes = []
            enqueue = GraphPump.enqueue

            def trace(reader, ascent, peak, pushing, grammar, publish):
                result = enqueue(reader, ascent, peak, pushing, grammar, publish)
                takes.append(peak.span.detach().masked_fill(~result[1][:, None], -1))
                return result

            with patch.object(GraphPump, 'enqueue', trace):
                test = _text_row(model, [Question(w, words[0]) for w in probes])
            spans = [[] for _ in probes]
            for step in takes:
                for lane, (lo, hi) in enumerate(step.tolist()):
                    if lo >= 0:
                        spans[lane].append((lo, hi))
            cases = []
            for word, case, extents in zip(probes, test['cases'], spans, strict=True):
                cover = sorted(i for lo, hi in extents for i in range(lo, hi))
                passed = (case.get('returned') == word and len(extents) > 1
                          and cover == list(range(len(word))))
                cases.append(dict(input=word, returned=case.get('returned'),
                                  enqueue=extents, passed=passed))
            print(json.dumps(dict(familiar=training['passed'], total=len(words),
                                  decoy=words[0], first_sight=cases)))
            return int(not all(case['passed'] for case in cases))
        finally:
            model.End()


if __name__ == '__main__':
    raise SystemExit(main())
