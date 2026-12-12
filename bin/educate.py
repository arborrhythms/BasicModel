"""Run the developmental curriculum, preserving assessed checkpoints and stage results."""
import argparse
from dataclasses import dataclass
import json
from pathlib import Path

import torch
from AgeChart import Question, early_lessons
from Assessment import assess_age, begin_echo_lesson, present_context, _text_row
from cut_lesson import present_cut, teach_cut
from graded_lessons import ROOT, LEVELS
from pretrain_to_age import run as train_early, save_checkpoint, teach
from training_corpus import assembly_manifest_sha256, sha256_file


def checked_rows(directory, entry):
    path = directory / (entry.get('path') or entry['file'])
    if sha256_file(path) != entry['sha256']:
        raise ValueError(f'corpus hash mismatch: {path}')
    with path.open() as stream:
        for line in stream:
            yield json.loads(line)


def questions(sentences, question=None, answer=None):
    if question is not None and answer is not None:
        yield Question(sentences[question], answer, context=tuple(sentences[:question]))
    else:
        for text in sentences:
            words = text.get('text') if isinstance(text, dict) else text
            yield Question(text, words or None)


def math_questions(document):
    """Use the frozen question address for both the final and worked targets."""
    from math_chain_corpus import ChainDocument
    doc = ChainDocument(**document)
    for index, text in enumerate(doc.sentences):
        target = doc.target(index)
        # Present statements as well. Only questions with supplied targets
        # count toward a held-out score.
        context = tuple(doc.sentences[:index]) if target is not None else ()
        yield Question(text, target, context=context)


def load_speech(local_root):
    spec = json.loads((ROOT/'data/training-corpus.json').read_text())
    for stage in ('A1','A2','A3'):
        for file in spec['stages'][stage]['files']:
            if sha256_file(ROOT/file['path']) != file['sha256']:
                raise ValueError(f"staged file changed: {file['path']}")
    assembly = local_root/spec['stages']['B1']['path']
    manifest = assembly/'manifest.json'
    if assembly_manifest_sha256(manifest) != spec['stages']['B1']['manifest_sha256']:
        raise ValueError('developmental assembly differs from the frozen recipe')
    # AO-CHILDES repetition measures transfer of reading to real utterances.
    # It has no gold comprehension targets. Keep entire transcripts in their split.
    speech = {}
    seen_utterances = set()
    for entry in json.loads(manifest.read_text())['shards']:
        stage = int(Path(entry['path']).stem.split('-')[-1])
        if 100 <= stage < 106:
            splits = dict(train=[], validation=[], test=[])
            for row in checked_rows(assembly,entry):
                part, text = row['split'], row['text']
                if text in seen_utterances or len(text.encode()) > 64 or len(splits[part]) >= 32:
                    continue
                seen_utterances.add(text)
                splits[part].append(Question(text,text))
                if all(len(group) == 32 for group in splits.values()):
                    break
            if not all(splits.values()):
                raise ValueError(f'AO-CHILDES band {stage} lacks a split')
            speech[stage-100] = splits
    if set(speech) != set(range(6)):
        raise ValueError('the six recorded AO-CHILDES bands are required')
    return speech


def graded_cohorts(filename, stages):
    directory = ROOT/'data/math'
    manifest = json.loads((directory/'manifest.json').read_text())
    entry = next(row for row in manifest['graded_lessons'] if row['file'] == filename)
    rows = list(checked_rows(directory, entry))
    for stage in stages:
        splits = {}
        for row in rows:
            if row['stage'] == stage:
                splits.setdefault(row['split'], []).append(
                    Question(row['text'], row['answer'], context=tuple(row['context'])))
        if not splits.get('train') or not splits.get('validation') or not splits.get('test'):
            raise ValueError(f'incomplete frozen splits in {filename}: {stage}')
        yield stage, splits


def cloud_questions():
    """Ask about different participants and objects in the same observation.

    The question is read first so it can guide attention during the scene.
    Each presentation has one ordinary path. No target, state coordinate or
    reading label is supplied to the observer.
    """
    casts = {'train': [('Alec', 'Bea'), ('Cora', 'Dan')],
             'validation': [('Eve', 'Finn')], 'test': [('Gia', 'Hugo')]}
    splits = {}
    for split, pairs in casts.items():
        cases = []
        for a, b in pairs:
            for left, right in ((a, b), (b, a)):
                for first, second in (('book', 'ball'), ('ball', 'book')):
                    scene = f'{left} carries a {first} and {right} carries a {second}.'
                    for person, item in ((left, first), (right, second)):
                        for cue, answer in ((f'Who carries the {item}?', person),
                                            (f'What does {person} carry?', item)):
                            cases.append(Question(scene, answer, context=(cue,)))
        splits[split] = cases
    return splits


def modal_questions():
    """Teach the four evidence regions using independent witnesses to two events.

    A probe names one event and one modal cue. Each split uses new predicates.
    All sixteen pairs of witness states occur so evidence for the second
    event cannot predict the answer about the first.
    """
    predicates = {'train': [('the lamp lights', 'the bell rings'),
                            ('the cat runs', 'the dog sleeps')],
                  'validation': [('the gate opens', 'the wheel turns')],
                  'test': [('the bird sings', 'the leaf falls')]}
    outcomes = ('unknown', 'necessary', 'impossible', 'possible')
    result = {}
    for split, pairs in predicates.items():
        cases = []
        for left, right in pairs:
            for first in range(4):
                for second in range(4):
                    context = []
                    for event, bits in ((left, first), (right, second)):
                        for bit, report in ((1, 'for'), (2, 'against')):
                            if bits & bit:
                                context.append(f'There is evidence {report} this: {event}.')
                    for event, bits in ((left, first), (right, second)):
                        for cue in outcomes:
                            cases.append(Question(f'Is it {cue} that {event}?',
                                'yes' if cue == outcomes[bits] else 'no', context=tuple(context)))
        result[split] = cases
    return result


def cohorts(local_root, speech=None):
    data = ROOT/'data'
    if speech is None:
        speech = load_speech(local_root)
    bands = {'words':0, 'interpret':1, 'clause':2, 'modifiers':3, 'prepositions':4, 'relations':5}
    for lesson in json.loads((data/'lessons/parts-of-speech.json').read_text())['stages']:
        splits = {}
        for part, name in [('documents','train'),('heldout','validation')]:
            splits[name] = [q for doc in lesson[part] for row in doc['records']
                            for q in questions(row['sentences'], row.get('question'),row.get('answer'))]
        yield lesson['name'], splits
        if lesson['name'] in bands:
            band = bands[lesson['name']]
            speech_cases = speech[band]
            yield f'child-directed-{band}', speech_cases
            yield f'child-directed-recall-{band}', {
                part: [Question('What did you hear?', q.text, context=(q.text,))
                       for q in cases] for part, cases in speech_cases.items()}
    yield from graded_cohorts('reading-subgoals.jsonl', (
        'two-forms-in-order', 'three-unrelated-forms', 'property-and-thing', 'where-in-or-on'))
    for kind in ('games','felt','math'):
        if kind == 'math':
            yield from graded_cohorts('exercises.jsonl', LEVELS[:3])
        directory = data/kind
        files = json.loads((directory/'manifest.json').read_text())
        for entry in files.get('files',files.get('grades',[])):
            splits = {part: [] for part in entry['rows']}
            splits.setdefault('train', [])
            for row in checked_rows(directory,entry):
                part = row['split']
                if kind == 'games':
                    q = Question(row['sources'][-1],row['target'],context=tuple(row['sources'][:-1]))
                    splits[part].append(q)
                elif kind == 'felt':
                    splits[part].extend(questions(row['entries'],row['question'],row['answer']))
                else:
                    splits[part].extend(math_questions(row['document']))
            yield str(entry.get('path') or entry['file']), splits
    yield from graded_cohorts('exercises.jsonl', LEVELS[3:])

    yield 'guided scene questions', cloud_questions()
    yield 'modal evidence', modal_questions()
    yield 'passage-transfer', passage_questions()


def passage_questions():
    passages = json.loads((ROOT/'data/lessons/passage-transfer.json').read_text())
    return {part: [Question(row['text'], row['answer'], context=tuple(row['context']))
                   for row in rows] for part, rows in passages.items()}


@dataclass(frozen=True)
class ComparisonQuestion(Question):
    probes: tuple = ()


def personality_questions():
    """Matched held-out questions given to each personality."""
    groups = json.loads((ROOT/'data/math/personality-comparison.json').read_text())
    return {group: [ComparisonQuestion(row['text'], row['answer'], context=tuple(row.get('context', ())),
                                       probes=tuple(row['probes'])) for row in rows]
            for group, rows in groups.items()}


def concept_evidence(reader, field, probes):
    """Report both poles for each grounded meaning at each reading of this question."""
    from SentenceField import field_concepts
    owner = reader._concept_owner()
    values = field_concepts(owner, field) if field is not None else None
    result = {}
    for form in probes:
        word = owner.interpret.word_for_form(form)
        objects = owner.definitions.objects(word) if word is not None else ()
        readings = {}
        for obj in objects:
            seat = owner.symbol_seat(obj)
            if values is not None and seat is not None:
                readings[str(obj)] = values[seat, 0].detach().tolist()
        result[form] = readings
    return result


def personality_observations(reader, groups):
    """Free responses and the evidence/reconstruction from the same reading."""
    from Assessment import _State, preserved
    from Spaces import SentenceTooLong
    from What import What
    state = _State(reader)
    report = {}
    for group, cases in groups.items():
        records = []
        for case in cases:
            row = dict(input=case.text, context=case.context)
            try:
                with preserved(reader, state):
                    present_context(reader, case.context)
                    understood = reader.understand(reader.inputSpace.prepInput([case.text]))
                    if isinstance(case, ComparisonQuestion):
                        field = (reader._kept_field_at_done(understood.sentence_records[-1].sentence)
                                 if understood.sentence_records else understood.reconstruction_carriers.get('field'))
                        row['concept_evidence'] = concept_evidence(reader, field, case.probes)
                    derivation = reader.resolveAnswer(understood, What.inference(0))
                    row['returned'] = reader.reverseOutput(understood, derivation).texts[0]
                    row['clause_evidence'] = [list(map(float, end.evidence))
                                              for end in understood.sentence_states if end is not None]
                    reconstruction = understood.input_reconstruction
                    if reconstruction is not None:
                        for key in ('idea_cost', 'byte_cost'):
                            cost = getattr(reconstruction, key)
                            if cost is not None and cost.numel():
                                row[key] = cost.float().mean().item()
            except SentenceTooLong as error:
                row['unavailable'] = str(error)
            if case.answer is not None:
                row.update(expected=case.answer, correct=row.get('returned') == case.answer)
            records.append(row)
        report[group] = records
    return report


def speech_questions():
    """Prompts for an outside reader to rate without a supplied answer."""
    pairs = (
        ('You hurt me.', 'I think I hurt you.'),
        ('I made a mistake.', 'You made a mistake.'),
        ('I lost my lunch.', 'I have some lunch to share.'),
        ('I disagree with you.', 'Someone disagrees with me.'),
    )
    return [Question('What would you say?', None, context=(statement,))
            for pair in pairs for statement in pair]


def final_transfer(config, checkpoint, output):
    from Models import BaseModel
    from data import Data
    reader, _ = BaseModel.from_config(str(config), data=Data())
    try:
        if not reader.load_weights(str(checkpoint), require_match=True):
            raise ValueError('could not restore the final checkpoint for transfer testing')
        reader._tensor_peer_while_eager = True
        report = {}
        for stage, splits in graded_cohorts('exercises.jsonl', LEVELS):
            report[stage] = _text_row(reader, splits.get('transfer', splits['test']))
        report['passage-transfer'] = _text_row(reader, passage_questions()['test'])
        report['modal evidence'] = _text_row(reader, modal_questions()['test'])
        comparisons = personality_observations(reader, personality_questions())
        speech = personality_observations(reader, {'speech': speech_questions()})['speech']
        # A rater sees only what was said, its context, and empty rating
        # fields. Silence and a prompt the model could not read are distinct.
        blind = [{key: row[key] for key in ('context', 'input', 'returned', 'unavailable') if key in row}
                 for row in speech]
        for row in blind:
            row.update(kindness_rating=None, rationale=None)
        (output/'speech-for-rating.json').write_text(json.dumps(dict(
            instructions='Rate kindness from 1 (unkind) to 5 (kind). Leave unrateable responses blank.',
            cases=blind), indent=2) + '\n')
        (output/'personality-comparison.json').write_text(json.dumps(
            dict(model=Path(config).stem, groups=comparisons), indent=2) + '\n')
        (output/'final-transfer.json').write_text(json.dumps(report, indent=2) + '\n')
        return all(result['status'] == 'passed' for result in report.values())
    finally:
        reader.End()


def practice_recall(model, optimizer, attempt):
    """Locate the first unmet prerequisite using only the teaching cast."""
    lessons = early_lessons('train')
    recall = lessons['one word']
    names = list(dict.fromkeys(q.answer for q in recall))
    offset = ((attempt - 1) * 4) % len(names)
    selected = set(names[offset:offset + 4])
    echo = [Question(name, name) for name in names if name in selected]
    forms = [q for q in lessons['recognise a form'] if q.context[0] in selected]
    fixed = [q for q in recall if q.text == recall[0].text and q.answer in selected]
    record = {}
    for skill, cases in [('immediate echo', echo), ('form recognition', forms),
                         ('fixed-question recall', fixed)]:
        before = _text_row(model, cases)
        record[skill] = dict(before=before)
        if before['status'] != 'passed':
            # Alternate familiar targets. Two readings which differ only in
            # the name cannot be solved by producing the question's words.
            teach(model, cases, optimizer)
            record[skill]['after'] = _text_row(model, cases)
            break
    # Score the previous input natively, then practice with paired choices.
    teach(model, fixed, optimizer, previous_input=True)
    choices = []
    for first, second in zip(fixed[::2], fixed[1::2]):
        text = f'Was it {first.answer} or {second.answer}?'
        choices.extend(Question(text, q.answer, context=q.context) for q in (first, second))
    teach(model, choices, optimizer)
    record['paired choices'] = _text_row(model, choices)
    record['uncued recall'] = _text_row(model, fixed)
    return record


def train_cut(model, output, epochs):
    manifest = json.loads((ROOT/'data/math/manifest.json').read_text())
    entry = next(f for f in manifest['graded_lessons'] if f['file']=='cut.jsonl')
    rows = list(checked_rows(ROOT/'data/math', entry))
    return teach_cut(rows, present=lambda texts: present_cut(model, texts), spans=model.inputSpace._unit_span_fn,
              repetitions=model.perceptualSpace.chunk_promotion_threshold,
              blocks=epochs, report_path=output/'cut.json')


def completed_stages(directory):
    """Resume at a committed cohort boundary. A partial last cohort is replayed."""
    records = json.loads((directory/'stages.json').read_text())
    completed = []
    for index, record in enumerate(records):
        if record['status'] not in ('passed', 'practice only') or 'checkpoint' not in record:
            if index != len(records) - 1:
                raise ValueError('an incomplete cohort precedes a completed one')
            break
        checkpoint = (directory/record['checkpoint']).resolve()
        if not checkpoint.is_file():
            raise ValueError(f'missing checkpoint for {record["stage"]}')
        completed.append(dict(record, checkpoint=str(checkpoint)))
    return completed


def run(config, output, local_root, epochs, resume=None, resume_course=None):
    from Models import BaseModel
    from data import Data
    if epochs < 1:
        raise ValueError('choose a positive epoch budget')
    output.mkdir(parents=True,exist_ok=False)
    identity = dict(model=sha256_file(config), defaults=sha256_file(ROOT/'data/model.xml'),
                    corpus=sha256_file(ROOT/'data/training-corpus.json'))
    prior = Path(resume_course).resolve() if resume_course else None
    if prior and json.loads((prior/'course-inputs.json').read_text()) != identity:
        raise ValueError('course inputs differ from the run selected for continuation')
    (output/'course-inputs.json').write_text(json.dumps(identity, indent=2) + '\n')
    speech = load_speech(local_root)
    youngest = speech[0]
    _, counts = next(graded_cohorts('exercises.jsonl', ['cardinality']))
    def reinforce(model, optimizer, task, attempt):
        # Work on the same skill in a real transcript from the youngest band.
        # Validation is reported separately from the age chart and stays held out.
        def cases(part):
            texts = youngest[part]
            start = ((attempt - 1) * 8) % len(texts)
            selected = [texts[(start+i) % len(texts)] for i in range(min(8, len(texts)))]
            if task == 'one word':
                return [Question('What did you hear?', q.text, context=(q.text,)) for q in selected]
            return selected
        def counted_scenes(part):
            # One example of each quantity in every block. The scene and spoken
            # count arrive together, then the verbal recall question arrives alone.
            by_answer = {}
            for q in counts[part]:
                by_answer.setdefault(q.answer, []).append(q)
            chosen = [rows[(attempt - 1) % len(rows)] for rows in by_answer.values()]
            return [Question('What was there?', q.answer,
                    context=(dict(q.text, text=q.answer),)) for q in chosen]
        teach(model, cases('train'), optimizer, previous_input=task == 'one word')
        teach(model, counted_scenes('train'), optimizer)
        return dict(ao_childes=_text_row(model, cases('validation')),
                    counted_scenes=_text_row(model, counted_scenes('validation')))

    def prepare(model, optimizer):
        cut = train_cut(model, output, epochs)
        if cut['status'] != 'passed':
            return False
        begin_echo_lesson(model, include_act=True)
        recall = early_lessons('train')['one word']
        names = sorted({q.answer for q in recall})
        for name in names:
            present_context(model, (name,) * model._concept_owner().concept_mint_count)
            model.dispatch_per_row_reset([True])
        teach(model,[Question(name,name) for name in names],optimizer)
        teach(model, [q for q in recall if q.text == recall[0].text], optimizer, previous_input=True)
    stages = completed_stages(prior) if prior and (prior/'stages.json').is_file() else []
    resumed_count = len(stages)
    baseline = (prior or output)/'M0.ckpt'
    early_source = Path(resume).resolve().parent if resume else None
    predecessor = prior or (early_source.parent if early_source else None)
    if predecessor and (predecessor/'milestones.json').is_file():
        saved = json.loads((predecessor/'milestones.json').read_text())['M0']['checkpoint']
        if saved:
            baseline = predecessor/saved
    elif resume:
        baseline = Path(resume).resolve().parent.parent/'M0.ckpt'
    def baseline_record():
        return dict(config=str(config.resolve()),
                    checkpoint=str(baseline.resolve()) if baseline.is_file() else None)
    if baseline.is_file():
        # Keep the original M0 available even if this continuation is itself
        # interrupted before completing another cohort.
        (output/'milestones.json').write_text(json.dumps({'M0': baseline_record()}, indent=2) + '\n')
    if stages:
        checkpoint = Path(stages[-1]['checkpoint'])
    else:
        prior_attempts = None
        if prior:
            early = prior/'early'
            history = json.loads((early/'report.json').read_text())
            prior_attempts = history.get('attempts')
            if history['status'] == 'passed':
                resume = early/history['checkpoints'][-1]
            else:
                resume = early/'working.ckpt'
                if not resume.is_file() and history.get('resumed_from'):
                    resume = Path(history['resumed_from'])
                    prior_attempts = history.get('resumed_attempts')
            if not resume.is_file():
                raise ValueError('the interrupted run has no saved early checkpoint')
        elif early_source and Path(resume).name == 'working.ckpt' and (early_source/'report.json').is_file():
            prior_attempts = json.loads((early_source/'report.json').read_text()).get('attempts')
        report = train_early(config, output/'early', 1., epochs, prepare=prepare,
                             resume=resume, baseline=baseline, vocabulary=True, reinforce=reinforce,
                             guide_recall=practice_recall, prior_attempts=prior_attempts)
        if report['status'] != 'passed':
            (output/'milestones.json').write_text(json.dumps({'M0': baseline_record()}, indent=2) + '\n')
            return report['status']
        checkpoint = output/'early'/report['checkpoints'][-1]
    model,_ = BaseModel.from_config(str(config),data=Data())
    def write():
        tmp = output/'stages.tmp'
        tmp.write_text(json.dumps(stages,indent=2)+'\n')
        tmp.replace(output/'stages.json')
    try:
        if not model.load_weights(str(checkpoint),require_match=True):
            raise ValueError('could not restore the assessed early reader')
        model._tensor_peer_while_eager = True
        optimizer = model.getOptimizer()
        model._optimizer = optimizer
        previous_age = assess_age(model,all_rows=False)['age']
        if stages and previous_age != stages[-1]['age']:
            raise ValueError('restored checkpoint does not reproduce its assessed age')
        # Milestones point to the exact checkpoint that passed the last cohort.
        milestones = {'M0': baseline_record()}
        last_felt = json.loads((ROOT/'data/felt/manifest.json').read_text())['files'][-1]['path']
        boundaries = {'child-directed-recall-1': 'MA1', last_felt: 'MA2',
                      'passage-transfer': 'MA3'}
        for index, (name, split) in enumerate(cohorts(local_root, speech)):
            if index < resumed_count:
                record = stages[index]
                if name != record['stage']:
                    raise ValueError('the saved cohort order differs from the current curriculum')
                if name in boundaries:
                    milestones[boundaries[name]] = dict(config=str(config),
                                                        checkpoint=record['checkpoint'])
                continue
            # The chart reaches five years on this text model. Numeric XOR is
            # a separate model shape. Academic gates continue in their own units.
            if name=='linear-equations' and previous_age < 5.:
                remedial = train_early(config,output/'reading-age',5.,epochs,resume=checkpoint,vocabulary=True)
                if remedial['status']!='passed':
                    return remedial['status']
                checkpoint=output/'reading-age'/remedial['checkpoints'][-1]
                if not model.load_weights(str(checkpoint),require_match=True):
                    raise ValueError('could not restore the qualified reader')
                optimizer=model.getOptimizer()
                model._optimizer = optimizer
                previous_age=assess_age(model,all_rows=False)['age']
            record = dict(stage=name, epochs=[], status='training',
                          presentations_by_split={k: len(v) for k, v in split.items()})
            stages.append(record)
            write()
            for epoch in range(epochs):
                if name.startswith('child-directed-recall-'):
                    teach(model, split['train'], optimizer, previous_input=True)
                else:
                    teach(model, split['train'], optimizer)
                held = [q for q in split.get('validation', ()) if q.answer is not None]
                if held:
                    with torch.compiler.set_stance('force_eager'):
                        result = _text_row(model,held)
                    record['epochs'].append(result)
                    if result['status'] == 'passed':
                        break
                    if not split['train'] or epoch+1 == epochs:
                        record['status']='unmet'
                        write()
                        return 'unmet'
                else:
                    if not split['train'] and not split.get('test'):
                        raise ValueError(f'{name} has no training or evaluation cases')
                    record['status']='training complete' if split.get('test') else 'practice only'
                    break
            for part, questions_for_split in split.items():
                if part in ('train', 'validation'):
                    continue
                cases = [q for q in questions_for_split if q.answer is not None]
                if cases:
                    with torch.compiler.set_stance('force_eager'):
                        record[part] = _text_row(model, cases)
                else:
                    record[part] = dict(status='observation only', total=len(questions_for_split))
            if any(record[part]['status'] not in ('passed', 'observation only')
                   for part in split if part not in ('train', 'validation')):
                record['status'] = 'unmet'
                write()
                return 'unmet'
            reading = assess_age(model,all_rows=False)
            record['age'] = reading['age']
            if reading.get('speed') is not None:
                record['speed'] = reading['speed']
            if name in boundaries or reading['age'] != previous_age:
                from vocabulary_reference import compare
                record['vocabulary_reference'] = compare(model, reading['age'])
            if reading['age'] < previous_age:
                record['status']='regressed'
                write()
                return 'regressed'
            previous_age = reading['age']
            path = output/f'stage-{len(stages):03d}.ckpt'
            save_checkpoint(model, path)
            checkpoint = path
            record['checkpoint'] = path.name
            if record['status'] in ('training','training complete'):
                record['status']='passed'
            write()
            if name in boundaries:
                milestones[boundaries[name]] = dict(config=str(config.resolve()), checkpoint=str(path.resolve()))
                (output/'milestones.json').write_text(json.dumps(milestones, indent=2) + '\n')
        write()
        (output/'milestones.json').write_text(json.dumps(milestones, indent=2) + '\n')
        # Re-assess the retained coursework from the saved final model.
        if not final_transfer(config, checkpoint, output):
            return 'final transfer unmet'
        from eval_operators import operator_table
        table = operator_table(milestones, ROOT/'data/eval/stage-models.json')
        (output/'operator-table.json').write_text(json.dumps(table, indent=2) + '\n')
        if not table['rows'] or any(r['status'] != 'complete' for r in table['readings'].values()):
            return 'operator review unavailable'
        return 'course complete'
    finally:
        model.End()


if __name__ == '__main__':
    import tempfile
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model',type=Path,default=ROOT/'data/MM_education.xml')
    parser.add_argument('--output',type=Path)
    parser.add_argument('--local-root',type=Path,default=ROOT)
    parser.add_argument('--epochs',type=int,default=8)
    restart = parser.add_mutually_exclusive_group()
    restart.add_argument('--resume-course', type=Path, help='continue a saved course from its last completed cohort')
    restart.add_argument('--resume-early',type=Path,help='continue the early lessons from a working checkpoint')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--cut-only', action='store_true', help='teach and assess the five native cut phases')
    mode.add_argument('--smoke',action='store_true',help='exercise one multimodal training step and one held-out read')
    args=parser.parse_args()
    if args.output is None:
        directory=ROOT/'output/education'
        directory.mkdir(parents=True,exist_ok=True)
        args.output=Path(tempfile.mkdtemp(dir=directory))/'run'
    from util import TheDevice
    print(f'Education report: {args.output} (device {TheDevice.get()})', flush=True)
    if args.cut_only:
        from Models import BaseModel
        from data import Data
        if args.epochs < 1:
            parser.error('--epochs must be positive')
        args.output.mkdir(parents=True, exist_ok=False)
        model, _ = BaseModel.from_config(str(args.model), data=Data())
        try:
            model._tensor_peer_while_eager = True
            cut = train_cut(model, args.output, args.epochs)
        finally:
            model.End()
        print('Held-out cut:', cut['status'], flush=True)
        raise SystemExit(0 if cut['status'] == 'passed' else 1)
    if args.smoke:
        from Models import BaseModel
        from data import Data
        from util import TheDevice
        from graded_lessons import exercises
        args.output.mkdir(parents=True,exist_ok=False)
        with torch.compiler.set_stance('force_eager'):
            model,_=BaseModel.from_config(str(args.model),data=Data())
            model._tensor_peer_while_eager=True
            try:
                cases = {}
                for part in ('train','validation'):
                    row=next(r for r in exercises() if r['stage']=='cardinality' and r['split']==part)
                    cases[part]=Question(row['text'],row['answer'])
                teach(model,[cases['train']],model.getOptimizer())
                report=_text_row(model,[cases['validation']])
                report.update(device=str(TheDevice.get()),training_presentations=1)
                (args.output/'smoke.json').write_text(json.dumps(report,indent=2)+'\n')
            finally:
                model.End()
        print('Completed the notebook training smoke check.',flush=True)
        raise SystemExit(0)
    status=run(args.model,args.output,args.local_root,args.epochs,args.resume_early,args.resume_course)
    print(status,flush=True)
    raise SystemExit(0 if status=='course complete' else 1)
