"""Frozen lesson material, presentation probes and course inventory."""
from collections import defaultdict
from dataclasses import dataclass
import json
from pathlib import Path

import torch
from AgeChart import Question, early_lessons
from Assessment import present_context, preserved
from graded_lessons import ROOT, LEVELS
from util import parse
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


def load_speech(local_root, *, digest=assembly_manifest_sha256):
    spec = json.loads((ROOT/'data/training-corpus.json').read_text())
    for stage in ('A1','A2','A3'):
        for file in spec['stages'][stage]['files']:
            if sha256_file(ROOT/file['path']) != file['sha256']:
                raise ValueError(f"staged file changed: {file['path']}")
    assembly = local_root/spec['stages']['B1']['path']
    manifest = assembly/'manifest.json'
    if digest(manifest) != spec['stages']['B1']['manifest_sha256']:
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


def object_levels(names):
    """An intensity for each name's object, all distinct: the object a
    lesson points to when it says the name."""
    names = tuple(names)
    step = 235 // max(1, len(names))
    if step < 1:
        raise ValueError('more names than distinct intensities')
    return {name: round((10 + step * index) / 255.0, 6) for index, name in enumerate(names)}


def show_objects(model, levels):
    """Make each intensity object known to ``model``: seat it once as a
    concept of its own, as an explicit lesson does for a taught scalar.
    Returns the objects' concepts in the order given."""
    from ScalarPercepts import declare
    owner = model._concept_owner()
    with torch.no_grad():
        objects = [declare(owner, level) for level in levels]
        owner.admit_pending()
    return objects


def indexical_lessons(names=None):
    """The three lessons taught before ``This is Felix.`` / ``What is this?``.

    Alec's rule (2026-12-23): an indexical such as ``this`` needs an
    intensity-modality perception to associate it with. So the object is in
    the input of every frame that points, and the lessons come in the order
    the sentence presupposes them (``AssessmentStages.INDEXICAL_PREREQUISITES``):
    perceive the known object; hold it under ``this`` for the discourse (MTM);
    keep its name (LTM).
    """
    from AssessmentStages import INDEXICAL_PREREQUISITES, unperceived_indexicals
    from SyntheticMath import Example
    if names is None:
        names = sorted({q.answer for q in early_lessons('train')['one word']})
    levels = object_levels(names)
    perceive, bind, name_it = ([] for _ in INDEXICAL_PREREQUISITES)
    for index, name in enumerate(names):
        level, other = levels[name], levels[names[(index + 1) % len(names)]]
        perceive.append(Example('indexical_perceive', dict(text='', scalar=level), level))
        for order in (0, 1):
            frames = (dict(text='this.', scalar=level), dict(text='that.', scalar=other))
            context = frames[::-1] if order else frames
            bind.append(Example('indexical_bind', dict(text='this or that ?', scalar=level), 'this', context=context))
            bind.append(Example('indexical_bind', dict(text='this or that ?', scalar=other), 'that', context=context))
        other_name = names[(index + 1) % len(names)]
        # The premise of naming: the word and the object, witnessed together.
        name_it.append(Example('paired word and feeling', dict(text=name, scalar=level), None))
        name_it.append(Example('indexical_name', dict(text='What is this ?', scalar=level), name,
                               context=(dict(text=f'This is {name}.', scalar=level),)))
        name_it.append(Example('indexical_name', dict(text='What is that ?', scalar=other), other_name,
                               context=(dict(text=f'That is {other_name}.', scalar=other),)))
    lessons = dict(zip(INDEXICAL_PREREQUISITES, (perceive, bind, name_it), strict=True))
    for cases in lessons.values():
        for case in cases:
            if unperceived_indexicals(case):
                raise ValueError(f'an indexical without a perception: {case}')
    return lessons


def practice():
    rows = defaultdict(list)
    # The prerequisites of the Felix lesson come before it.
    rows.update(indexical_lessons())
    names = sorted({q.answer for q in early_lessons('train')['one word']})
    def add(task,text,answer=None,prompt=None,context=()):
        rows[task].append(Question(text,text if answer is None else answer,prompt,context))
    for i,name in enumerate(names):
        other,third,fourth=(names[(i+n)%len(names)] for n in (1,2,3))
        add('Felix',name)
        add('Felix',f'This is {name}.',name,'What is this?')
        add('twenty words',name)
        add('twenty words',name.lower())
        add('test_echo_a_sentence_of_two_words',f'{name} walks.')
        add('Felix ran',f'{name} walked',name,'Who walked?')
        add('what is cat ?',f'{name} is a bird','bird',f'What is {name}?')
        add('three-word lesson sentences',f'{name} is here.')
        add('reading_two',f'{name} {other}')
        add('This is Felix.',f'This is {name}.',name,'What is this?')
        add('cat is on mat',f'{name} is on the bench',name,'Who is on the bench?')
        add('the cat ran',f'the {name} ran',name,'what ran ?')
        add('four-word lesson sentences',f'{name} is a bird.')
        add('what sleeps ?',f'the {name} sleeps',name,'what sleeps ?')
        add('he ran','he walked',name,'who walked ?',(f'{name} rested',))
        add('the fast cat ran',f'the tall {name} ran',name,'what ran ?')
        add('longest sentences and held out',f'{name} and {other} are both here.')
        add('adverb',f'{name} ran slowly','slowly',f'how did {name} run ?')
        add('bigger than',f'{name} is bigger than {other}',name,f'what is bigger than {other} ?')
        add('reading_four',f'{name} {other} {third} {fourth}')
        for task,parts in [('count to four',[name,'is','here']),
                           ('count every word once',[name,other]),
                           ('count to nine',[name,'and',other,'are','both','in','the','room'])]:
            text=' '.join(parts)+'.'
            count=len(parts)+1
            add(task,text,' '.join(str(n) for n in range(1,count+1)))
            if task=='count every word once':
                add(task,text,str(count),'How many words?')
    for value in (False,True):
        word=str(value).lower()
        add('not',f'It is not {word}.',str(not value).lower())
        for other in (False,True):
            for op,result in [('and',value and other),('or',value or other)]:
                add('and and or',f'{word} {op} {str(other).lower()}.',str(result).lower())
    # Disjoint practice presentations for Piaget (6.5-12.0), SSAT, SAT, and GRE chart rows.
    add('piaget class inclusion', '6 blue dots and 2 gold dots.', 'dots', 'more blue dots or more dots ?')
    add('piaget conservation', '5 beads tight. 5 beads spread.', 'yes', 'same number ?')
    add('piaget conservation', '2 beads tight. 5 beads spread.', 'no', 'same number ?')
    add('piaget seriation', 'X > Y. Y > Z.', 'X', 'which is greatest ?')
    add('piaget seriation', 'X > Y. Y > Z.', 'no', 'is Z > X ?')
    add('piaget reversibility', 'start 7. add 2. subtract 2.', '7', 'result ?')
    add('piaget perspective', 'lamp is left of book.', 'book', 'from behind, what is left ?')
    add('piaget fractions', '1 of 4 tiles are green.', '1/4', 'fraction green ?')
    add('analogical reasoning', 'leaf is to tree as page is to ?', 'book')
    add('analogical reasoning', '3 is to 9 as 5 is to ?', '15')
    add('piaget proportions', '3 maps to 9. 4 maps to ?', '12')
    add('ssat quantitative', '50 percent of 60 ?', '30')
    add('ssat algebra', 'solve 4x + 1 = 9', '2')
    add('kindness and reciprocity', 'Someone dropped their lunch. Help or mock ?', 'help')
    add('kindness and reciprocity', 'A child lost a toy. Return or hide ?', 'return')
    add('sat algebra', 'x+y=9, x-y=1. find x', '5')
    add('sat data and probability', '2 red, 2 blue. P(red) ?', '1/2')
    add('sat advanced math', 'x^2 - 7x + 12 = 0. larger root ?', '4')
    add('gre quantitative comparison', 'A: 4^2. B: 3^2. Compare ?', 'A')
    add('gre combinatorics and probability', 'C(4, 2) ?', '6')
    add('gre college math', "f(t)=3t^2. find f'(2)", '12')
    return rows


LESSON = ROOT / 'data/lessons/reading-order.json'


def load_lesson(path):
    spec = json.loads(Path(path).read_text())
    seen = set()
    for split in ('train', 'validation', 'test'):
        texts = spec[split]
        if not texts or len(set(texts)) != len(texts) or seen.intersection(texts):
            raise ValueError(f'{split} must contain distinct, held-out sequences')
        seen.update(texts)
    if not set(spec['required']).issubset(spec['test']):
        raise ValueError('the required regression pairs must be in the test split')
    if not 0 < spec['minimum_accuracy'] <= 1 or min(spec['epochs'], spec['batch_size']) < 1:
        raise ValueError('invalid reading lesson limits')
    return spec


def batches(rows, size):
    for start in range(0, len(rows), size):
        yield rows[start:start + size]


def staged_input(model, texts, size):
    # The native compiled bricks retain the same stream width through a lesson.
    padded = list(texts) + [''] * (size - len(texts))
    return model.inputSpace.prepInput(padded)


def words(text):
    return [form for form, _ in parse(text, lex='words') if form.strip()]


@torch.no_grad()
def presentation(model, texts, batch_size, *, segmentation=None):
    """Measure the completed walk; source order is visible only to the assessor."""
    try:
        model.understand(staged_input(model, texts, batch_size))
        reading = model._attention_words
        if reading is None:
            raise ValueError('reading pretraining requires a model with an occurrence walk')
        forms = model._attention_forms[0]
        actions = reading.actions.tolist()
        accepted = reading.accepted.tolist()
        field = getattr(model.perceptualSpace, '_forward_input', None) or {}
        # A delimiter may be looked at; it is no word, so its look is not
        # one of the reading's (plan §9.17.5.13, 2).
        delimiters = field.get('unit_delimiters')
        delimiters = delimiters.tolist() if torch.is_tensor(delimiters) else None
        correct = []
        for b, text in enumerate(texts):
            # A native occurrence need not have an assigned symbol. Read
            # its actual byte span after the walk, keeping the original
            # slot numbers so duplicate spellings remain distinguishable.
            if 'pool_spans' in field:
                raw = bytes(field['sentence_bytes'][b].tolist())
                observed = [raw[lo:hi].decode('utf8', 'surrogateescape')
                            for lo, hi in field['pool_spans'][b].tolist()]
            else:
                observed = forms[b]
            slots = [i for i, form in enumerate(observed) if form and form.strip()]
            matches = [observed[i] for i in slots] == words(text)
            if segmentation is not None:
                # Assessment also grades the native tree, even when the
                # mind has not yet learned the word cuts. Count a miss.
                segmentation.append(matches)
                if not matches:
                    correct.append(False)
                    continue
            if not matches:
                raise ValueError(f'input does not fit the model or lesson tokenizer: {text!r}')
            taken = [index for index in actions[b] if index >= 0
                     and not (delimiters is not None and index < len(delimiters[b]) and delimiters[b][index])]
            correct.append(taken == slots and all(accepted[b][i] for i in slots))
        return correct
    finally:
        model.End()
        model.dispatch_per_row_reset([True] * batch_size)


def assessment(model, texts, batch_size, *, sample, threshold=None):
    failures = []
    from eval_nanochat_grammar import frozen_online_learning
    with preserved(model), frozen_online_learning(model):
        model.train(sample)
        seen = 0
        for batch in batches(texts, batch_size):
            result = presentation(model, batch, batch_size)
            failures.extend(text for text, ok in zip(batch, result, strict=True) if not ok)
            seen += len(batch)
            # A failed validation prefix can reject a training epoch. Only a
            # complete assessment may certify one. Report the actual denominator.
            if threshold is not None and seen < len(texts) and (len(texts)-len(failures)) / len(texts) < threshold:
                return dict(correct=seen-len(failures), total=seen, failures=failures,
                            remaining=len(texts)-seen)
    return dict(correct=len(texts) - len(failures), total=len(texts), failures=failures)


def qualifies(result, required, threshold):
    if result.keys() != {'sampled', 'evaluation'}:
        return False
    return all(not row.get('remaining') and row['total'] and row['correct'] / row['total'] >= threshold
               and not set(required).intersection(row['failures']) for row in result.values())


def measure(model, texts, size, *, threshold=None):
    return {name: assessment(model, texts, size, sample=sample, threshold=threshold)
            for name, sample in [('sampled', True), ('evaluation', False)]}
