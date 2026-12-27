"""Online synthetic STEM practice through the ordinary teacher and student."""
from collections import Counter
from itertools import islice
import json
from pathlib import Path
from time import perf_counter
from xml.etree import ElementTree as ET

import torch

from AgeChart import early_lessons, echo_lesson
from Assessment import assess_age, assess_math_examples, open_assessed_operators
from STEMCurriculum import BANDS, stream
from Teacher import Teacher


def schedule(bands, examples, width, counts=None):
    """Round-robin spiral. No band is exhausted before the others start."""
    base, extra = divmod(examples, len(bands))
    remaining = (dict(zip(bands, counts, strict=True)) if counts is not None else
                 {b: base + int(i < extra) for i, b in enumerate(bands)})
    while any(remaining.values()):
        for band in bands:
            size = min(width, remaining[band])
            if size:
                yield band, size
                remaining[band] -= size


def word_count(case):
    return sum(len((x['text'] if isinstance(x, dict) else x).split())
               for x in (*case.context, case.text))


def modality(case):
    return tuple(tuple(sorted(x)) if isinstance(x, dict) else () for x in (*case.context, case.text))


def review(model, optimizer, width, index):
    lessons = early_lessons('train')
    lessons['echo'] = echo_lesson()
    lessons['two words'] = Teacher.practice()['test_echo_a_sentence_of_two_words']
    for name, group in lessons.items():
        start = (index * width) % len(group)
        rotated = group[start:] + group[:start]
        Teacher.teach_stage(model, rotated[:width], optimizer, batch_size=width,
                            previous_input=name == 'one word')


def enter(model):
    language = model.attention.control
    age = float(model.age.item())
    raised = open_assessed_operators(language, age) if age >= 1.75 else ()
    return age, raised, not language.answers_once()


def student(config, checkpoint=None):
    from Models import BaseModel
    from data import Data
    model, _ = BaseModel.from_config(str(config), data=Data())
    if checkpoint and not model.load_weights(str(checkpoint), require_match=True):
        raise ValueError(f'cannot restore {checkpoint}')
    if not model.no_backprop:
        raise ValueError('STEM training requires local learning')
    return model


def recipe(source, path, width, bands, *, continuing=False):
    xml = ET.parse(source)
    architecture = xml.find('architecture')
    # The newly available manipulators otherwise compete against enqueue
    # even on an empty tree. Keep the full menu after sensory acquisition.
    intake = architecture.find('intakeFirst')
    if continuing and intake is None:
        ET.SubElement(architecture, 'intakeFirst').text = 'true'
    # Native pixels and text share the same power-of-two occurrence bound.
    capacity = 1024 if 4 in bands else 256 if 5 in bands else 64 if 3 in bands else 32
    for name, minimum in (('occurrenceCapacity', capacity),
                          ('wordSurfaceCapacity', 128 if 3 in bands or 4 in bands else 64)):
        entry = architecture.find(name)
        if entry is None:
            entry = ET.SubElement(architecture, name)
        entry.text = str(max(minimum, int(entry.text or 0)))
    training = xml.find('architecture/training')
    for tag, value in (('batchSize', str(width)), ('autoload', 'false'), ('autosave', 'false'),
                       ('noBackprop', 'true'), ('sigmaPiCostCritic', 'true')):
        node = training.find(tag)
        if node is None:
            node = ET.SubElement(training, tag)
        node.text = value
    xml.write(path, encoding='utf-8', xml_declaration=True)


def score(model, episodes):
    model.eval()
    predictions = []
    for episode in episodes:
        result, = assess_math_examples(model, [episode.case])
        if 'unavailable' in result:
            raise ValueError(f"cannot present {episode.case.task}: {result['unavailable']}")
        predictions.append(result['returned'])
    return predictions


@torch.no_grad()
def train(config, output, *, bands=BANDS, examples=2000, epochs=1, batch_size=16,
          seed=0, evaluate=16, checkpoint_every=500, resume=None, band_examples=None):
    bands = tuple(bands)
    if band_examples is not None:
        if len(band_examples) != len(bands) or any(n < 1 for n in band_examples):
            raise ValueError('supply a positive episode count for each selected band')
        examples = sum(band_examples)
    if (not bands or len(set(bands)) != len(bands) or not set(bands).issubset(BANDS)
            or min(examples, epochs, batch_size, evaluate, checkpoint_every) < 1 or examples < len(bands)):
        raise ValueError('use distinct bands, positive budgets and at least one example per band')
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    xml = output/'student.xml'
    recipe(config, xml, batch_size, bands, continuing=resume is not None)
    started = perf_counter()
    model = student(xml, resume)
    try:
        age, opened, rehearse = enter(model)
        optimizer = model.getOptimizer()
        streams = {b: stream(b, seed=seed) for b in bands}
        seen, words, times = Counter(), Counter(), Counter()
        report = dict(seed=seed, epochs=epochs, examples_per_epoch=examples, batch_size=batch_size,
                      certified_age_at_entry=age, opened=opened, reviews=0, checkpoints=[], results=[])
        if rehearse:
            review(model, optimizer, batch_size, 0)
            report['reviews'] += 1
        total = 0
        checkpoint = output/'student.ckpt'
        next_save = checkpoint_every
        for epoch in range(epochs):
            for band, size in schedule(bands, examples, batch_size, band_examples):
                start = perf_counter()
                cases = [e.case for e in islice(streams[band], size)]
                # Keep consecutive context turns on the same lane. The public
                # teacher sleeps after each prefix and before its question.
                Teacher.teach_stage(model, sorted(cases, key=modality), optimizer, batch_size=batch_size)
                seen[band] += size
                words[band] += sum(map(word_count, cases))
                times[band] += perf_counter()-start
                total += size
                print(f'STEM epoch={epoch+1} band={band} examples={total}', flush=True)
                if total < next_save and total < epochs*examples:
                    continue
                if rehearse:
                    review(model, optimizer, batch_size, report['reviews'])
                    report['reviews'] += 1
                model.sleep(max_repeats=1, transition_steps=1, optimizer=optimizer)
                Teacher.save_checkpoint(model, checkpoint)
                report['checkpoints'].append(total)
                next_save = (total//checkpoint_every+1)*checkpoint_every
        # Compare target-free held-out answers across a strict fresh load.
        probes = [next(stream(b, 'validation', seed)) for b in bands]
        before = score(model, probes)
        model.End()
        del optimizer
        model = None
        model = student(xml, checkpoint)
        restored, _, _ = enter(model)
        if restored != age or score(model, probes) != before:
            raise RuntimeError('reloaded age or held-out predictions differ')
        report.update(reload_verified=True, examples_seen=total)
        for band in bands:
            for split in ('validation', 'test'):
                start = perf_counter()
                correct = 0
                chance = 0.
                for episode in islice(stream(band, split, seed), evaluate):
                    returned, = score(model, [episode])
                    correct += returned == episode.case.answer
                    chance += episode.chance
                report['results'].append(dict(band=band, split=split, examples_seen=seen[band],
                    evaluated=evaluate, correct=correct, accuracy=correct/evaluate, chance_baseline=chance/evaluate,
                    words=words[band], words_per_second=words[band]/times[band], wall_seconds=times[band],
                    evaluation_seconds=perf_counter()-start))
        if age >= 1.75:
            measured = assess_age(model, through_age=1.75)
            report['retention'] = dict(age=measured['age'], passed=measured['age'] >= 1.75,
                measures=[{k: r[k] for k in ('measure', 'passed', 'total')} for r in measured['rows']])
        report['wall_seconds'] = perf_counter()-started
        (output/'report.json').write_text(json.dumps(report, indent=2)+'\n')
        return report
    finally:
        if model is not None:
            model.End()
