import pytest
import torch

from SyntheticMath import STAGES, drawing, examples, partition


def test_every_stage_has_reproducible_teaching_validation_and_test_facts():
    for stage in STAGES:
        for split in ('train', 'validation', 'test'):
            rows = examples(stage, split, 17, 8, (4, 4, 1))
            assert rows == examples(stage, split, 17, 8, (4, 4, 1))
            assert all(row.answer is not None for row in rows)
    assert partition('addition', (2, 3)) == partition('addition', (3, 2)) == 'test'


def test_addition_presentations_agree_and_the_drawing_has_one_mark_per_object():
    from math_chain_corpus import NUMBER_WORDS
    for bound, verbal, scene, draw in zip(*[iter(examples('addition', 'test', 1, 8, (4, 4, 1)))]*4):
        pixels = scene.text['scene']
        assert len({tuple(pixel[:3]) for pixel in pixels}) == len(pixels)
        assert len({pixel[3] for pixel in pixels}) <= 2
        assert scene.answer == verbal.answer == bound.answer == NUMBER_WORDS[len(pixels)]
        assert draw.answer == drawing(len(pixels))
        assert draw.answer.count('*') == len(pixels)


def test_teacher_updates_a_fresh_student_before_reporting_its_first_unmet_task(tmp_path, monkeypatch, eager_reading):
    from test_item17_places import model_for
    model = model_for(tmp_path, monkeypatch, architecture_overrides={'sceneShape': '4 4 1'})
    try:
        # The local learner writes parameters with autograd disabled.
        params = [(p, p.detach().clone()) for p in model.parameters()]
        assert params and not any(p.requires_grad for p, _ in params)
        report = model.environment.teacher.teach_math(model, facts_per_round=1, rounds=1, through='number names')
        assert any(p.shape == old.shape and not torch.equal(p, old) for p, old in params)
        assert report['history'][0]['stage'] == 'single-word echo'
        assert report['history'][0]['total'] == 19
        assert report['status'] in ('learning', 'passed', 'transfer failed')
    finally:
        model.End()


def test_generated_word_pairs_teach_a_fresh_basic_reader_held_out_boundaries():
    from pathlib import Path
    from Models import BaseModel
    from data import Data
    from SyntheticMath import prepare_word_boundaries
    config = Path(__file__).resolve().parents[1] / 'data/Basis.xml'
    model, _ = BaseModel.from_config(str(config), data=Data())
    try:
        score = prepare_word_boundaries(model, seed=0, rounds=2)
        assert score['before'] == 0
        assert score['passed'] == score['total'] == 57
    finally:
        model.End()


def test_mixed_lesson_trains_native_text_and_intensity_answers(tmp_path, monkeypatch, eager_reading):
    from dataclasses import replace
    from Assessment import assess_math_examples
    from pretrain_to_age import teach
    from test_item17_places import model_for
    model = model_for(tmp_path, monkeypatch, word_buckets='16,32', architecture_overrides={'sceneShape': '4 4 1'})
    try:
        rows = examples('number names', 'validation', 2, 1, (4, 4, 1))
        rows += examples('feelings', 'train', 2, 1, (4, 4, 1))
        rows += examples('collections', 'train', 2, 1, (4, 4, 1))
        supervised = [replace(row, answer=torch.tensor([[row.answer]]))
                      if isinstance(row.answer, float) else row for row in rows]
        teach(model, supervised, model.getOptimizer())
        records = assess_math_examples(model, rows)
        assert len(records) == len(rows) and all('returned' in item for item in records)
        assert isinstance(records[1]['returned'], float)
    finally:
        model.End()


def test_training_chains_never_contain_a_reserved_sum():
    from SyntheticMath import facts
    for fact in facts('chains'):
        if partition('chains', fact) == 'train':
            n, *steps = fact
            for step in steps:
                assert partition('addition', (n, step)) == 'train'
                n += step
    final = examples('addition', 'test', 19, 1, (4, 4, 1))
    assert final[1].text in ('what is two plus three ?', 'what is three plus two ?')
    assert final[-1].answer == '[*****]'


def test_teacher_revisits_a_forgotten_prerequisite(monkeypatch):
    from types import SimpleNamespace
    import Assessment
    import pretrain_to_age
    import SyntheticMath
    model = SimpleNamespace(inputSpace=SimpleNamespace(scene_shape=(4, 4, 1),
        reads_text=True, reads_intensity=True), answers_text=True, answers_intensity=True,
        getOptimizer=lambda: object())
    trained = []
    visits = iter([True, False, True, True, True, True])
    monkeypatch.setattr(SyntheticMath, 'prepare_echo', lambda *args, **kw: [dict(status='passed')])
    monkeypatch.setattr(Assessment, 'assess_math_examples',
                        lambda model, cases: [dict(correct=next(visits))])
    monkeypatch.setattr(pretrain_to_age, 'teach', lambda model, cases, optimizer: trained.extend(cases))
    result = SyntheticMath.teach_course(model, facts_per_round=1, rounds=1, through='feelings')
    assert result['status'] == 'passed'
    assert [case.task for case in trained] == ['paired word and feeling', 'feeling to word']


def test_generated_echo_words_have_each_target_at_all_three_byte_offsets():
    from SyntheticMath import echo_practice
    words, practice = echo_practice(3, 5)
    assert echo_practice(4, 5)[0] != words
    for word in words:
        rows = [q for q in practice if q.answer == word]
        assert [q.text.split().index(word) for q in rows] == [0, 1, 2]
        assert all(q.text.encode()[q.answer.place:].split()[0] == word.encode() for q in rows)


def test_echoing_student_starts_grounding_without_echo_training(monkeypatch):
    import Assessment
    import pretrain_to_age
    from SyntheticMath import prepare_echo
    seen = []
    def measure(model, cases):
        seen.extend(cases)
        return dict(status='passed', passed=len(cases), total=len(cases), cases=[])
    monkeypatch.setattr(Assessment, '_text_row', measure)
    monkeypatch.setattr(pretrain_to_age, 'teach', lambda *args: pytest.fail('already echoes'))
    from types import SimpleNamespace
    opened = {'look'}
    language = SimpleNamespace(runs=opened.__contains__, make_available=opened.add)
    result = prepare_echo(SimpleNamespace(attention=SimpleNamespace(control=language)), None, seed=7, count=2, rounds=1)
    assert opened == {'look', 'enqueue', 'done', 'act'}
    assert len(result) == 1 and len(seen) == 19
    assert all(q.text == q.answer and len(q.text.split()) == 1 for q in seen)


def test_assessment_scores_the_four_abilities_independently(monkeypatch):
    from types import SimpleNamespace
    from AssessmentMath import early_abilities
    import Assessment
    model = SimpleNamespace(age=1., inputSpace=SimpleNamespace(model_type='embedding', reads_text=True,
        reads_intensity=True), answers_text=True, answers_intensity=True)
    seen = {}
    def assess(model, cases):
        seen[cases[0].task] = cases
        return [dict(correct=q.task in ('single-word echo', 'word to feeling')) for q in cases]
    monkeypatch.setattr(Assessment, 'assess_math_examples', assess)
    report = early_abilities(model, 1, 4)
    assert all(row['assessed_model_age'] == 1. for row in report.values())
    assert {name: row['passed'] for name, row in report.items()} == {
        'single-word echo': 4, 'word to feeling': 4, 'feeling to word': 0, 'spoken instruction': 0}
    for bare, name, feel, command in zip(seen['single-word echo'], seen['feeling to word'],
            seen['word to feeling'], seen['spoken instruction']):
        assert bare.text == bare.answer == name.answer == feel.text == command.answer
        assert name.text == dict(text='', scalar=feel.answer)
        assert command.text.split()[-1] == bare.text

def test_full_teacher_course_requires_the_independent_math_assessment(monkeypatch):
    import Assessment
    import AssessmentMath
    import SyntheticMath
    from types import SimpleNamespace
    model = SimpleNamespace(inputSpace=SimpleNamespace(scene_shape=(4, 4, 1),
        reads_text=True, reads_intensity=True), answers_text=True, answers_intensity=True,
        getOptimizer=lambda: object())
    monkeypatch.setattr(SyntheticMath, 'prepare_echo', lambda *args, **kw: [dict(status='passed')])
    monkeypatch.setattr(Assessment, 'assess_math_examples', lambda model, cases: [dict(correct=True)])
    grades = {'identity': dict(status='passed'), 'depth_three': dict(status='failed')}
    monkeypatch.setattr(AssessmentMath, 'assess_math_grades', lambda model, seed, count: grades)
    report = SyntheticMath.teach_course(model, facts_per_round=1, rounds=1)
    assert report['assessment_grades'] == grades
    assert report['status'] == 'transfer failed'


def test_teacher_curriculum_and_deepcopy_ownership(tmp_path, monkeypatch, eager_reading):
    import copy
    import SyntheticMath
    from Assessment import assess_math_examples
    from test_item17_places import model_for

    model = model_for(tmp_path, monkeypatch, architecture_overrides={'sceneShape': '4 4 1'})
    try:
        cloned = copy.deepcopy(model)
        assert cloned.stm is not model.stm
        assert cloned.mtm is not model.mtm
        assert cloned.conceptualSpace.stm is cloned.stm
        assert cloned.conceptualSpace.mtm is cloned.mtm
        assert cloned.ltm._temporal_owner() is cloned.stm.proprioception
        assert cloned.ltm.parts._ltm_write_owner() is cloned.ltm
        cloned.End()

        stages = [
            ('number names', SyntheticMath.examples('number names', 'train', 1, 1, (4, 4, 1)),
             SyntheticMath.examples('number names', 'validation', 1, 1, (4, 4, 1))),
        ]
        res = model.environment.teacher.teach_curriculum(
            model,
            stages,
            rounds=1,
            evaluate_fn=lambda m, c: [dict(correct=True) for _ in c],
            verify_reload=True,
        )
        assert res['status'] == 'passed' and res['certified'] == ('number names',)

        demo = SyntheticMath.run_demo(model, through='number names', facts_per_round=1, rounds=1)
        assert 'course' in demo and 'abilities' in demo and 'modalities' in demo
        assert any(r['source'] == 'scalar' for r in demo['modalities'])
    finally:
        model.End()


def test_clause_corpus_partitions_and_ambiguous_observations():
    from secrets import randbits
    from SyntheticMath import clause_examples
    splits = ('train', 'validation', 'test')
    texts = {}
    for split in splits:
        cases = clause_examples(split)
        assert examples('sentences', split, randbits(64), 1, (4, 4, 1))[-len(cases):] == cases
        texts[split] = {case.text for case in cases}
        assert all(isinstance(case.answer, str) and case.prompt for case in cases)
    assert all(not texts[a] & texts[b] for a in splits for b in splits if a != b)
    scene = [case for case in cases if case.text == 'I saw the man with the telescope']
    assert {case.answer for case in scene if not case.context} == {'I', 'man', 'telescope'}
    assert {case.context: case.answer for case in scene if case.context} == {
        ('I carried the telescope',): 'I', ('the man carried the telescope',): 'the man'}
    assert {'Alec helped Bea', 'Bea helped Alec'} <= texts['test']


def test_clause_exam_reuses_one_read_and_requires_both_clauses():
    from types import SimpleNamespace
    from Assessment import assess_math_examples
    from SyntheticMath import clause_examples
    cases = [case for case in clause_examples('test') if ' and ' in case.text]
    reads = []
    questions = []

    def understand(text):
        reads.append(text)
        return [clause.split() for clause in text.split(' and ')]

    def resolve(reading, question):
        questions.append(question.prompt)
        if 'both' in question.prompt:
            return 'yes' if all(verb == 'helped' for _, verb, _ in reading) else 'no'
        clause = reading[0 if 'first' in question.prompt else 1]
        return clause[-1] if 'was' in question.prompt else clause[0]

    model = SimpleNamespace(eval=lambda: None, inputSpace=SimpleNamespace(prepInput=lambda items: items[0]),
                            dispatch_per_row_reset=lambda _: None, understand=understand, resolveAnswer=resolve,
                            reverseOutput=lambda reading, answer: SimpleNamespace(texts=[answer]))
    records = assess_math_examples(model, cases)
    assert len(reads) == len(set(reads)) == 6
    assert questions == [case.prompt for case in cases]
    assert len(records) == 30 and all(row['correct'] for row in records)
    joint = [row for row in records if row['input'] == 'Alec helped Bea and Bea helped Alec']
    assert [row['returned'] for row in joint] == ['Alec', 'Bea', 'Bea', 'Alec', 'yes']

    # A reader that looks at the first clause alone misses each reversed
    # subject/object and each counterexample with a different second verb.
    model.understand = lambda text: [understand(text)[0]] * 2
    errors = [row for row in assess_math_examples(model, cases) if not row['correct']]
    assert {row['task'] for row in errors} == {'clause subject', 'clause object', 'agreement'}
    assert sum(row['task'] == 'agreement' for row in errors) == 2


def test_generated_clauses_retain_ordered_operands_in_one_wff():
    from Memory import LTM0
    from SyntheticMath import clause_examples
    from ValueOps import remember_clause

    # A controlled compositional encoder isolates the memory contract from
    # language acquisition. Only the three words supply each idea's values.
    names = ('Alec', 'Bea')
    verbs = ('helped', 'thanked')
    basis = torch.eye(6)
    for case in clause_examples('test'):
        if case.task != 'agreement':
            continue
        clauses = [clause.split() for clause in case.text.split(' and ')]
        store = LTM0(34, capacity=32, percept_width=28, content_width=6)
        records, roots = [], []
        for subject, verb, patient in clauses:
            # A clause is a tree: its root over who acted and who received.
            actor, recipient = basis[names.index(subject)], basis[4 + names.index(patient)]
            root = actor + basis[2 + verbs.index(verb)] + recipient
            roots.append(root)
            records.append(dict(
                held=torch.ones(3, dtype=torch.bool), root=2, nodes=torch.stack((actor, recipient, root)),
                children=torch.tensor([[-1, -1], [-1, -1], [0, 1]]),
                orders=torch.tensor([0, 0, 1]), truth=torch.zeros(3, 2)))
        # The clauses cover the field they were read from, with nothing left.
        field = torch.stack((torch.stack(roots).amax(0), torch.zeros(6)), -1)[None]
        cover = torch.zeros_like(field)
        for root in roots:
            result = remember_clause(cover, root[None], field)
            cover = result['cover']
        assert result['loss'].item() == 0 and result['residual'].abs().sum().item() == 0
        # Each clause is a sentence of its own in LTM, which joins nothing.
        rows = tuple(store.write_wff([record])['roots'][0] for record in records)
        assert len(set(rows)) == len(records)
        said = set()
        for row in rows:
            first, second = store.operands_of(row)
            actor = store.slots[first, :2].argmax().item()
            recipient = store.slots[second, 4:6].argmax().item()
            action = store.slots[row, 2:4].argmax().item()
            said.add((names[actor], verbs[action], names[recipient]))
        assert said == {tuple(c) for c in clauses}
        # "Did everyone help?": every clause of the WFF answers alike, or not.
        helped = [store.slots[row, 2].item() >= 0.5 for row in rows]
        assert all(helped) == (case.answer == 'yes')
        assert (any(helped) and not all(helped)) == (case.answer == 'no')


def test_number_properties_multistep_and_simple_proofs_stages():
    from math import gcd
    from SyntheticMath import facts, word

    new_stages = ('number properties', 'multi-step reasoning', 'simple proofs')
    assert STAGES[-3:] == new_stages
    for stage in new_stages:
        splits = {'train': set(), 'validation': set(), 'test': set()}
        for fact in facts(stage):
            splits[partition(stage, fact)].add(fact)
        assert all(splits.values()), f'{stage} missing a split'
        assert splits['train'].isdisjoint(splits['validation'])
        assert splits['train'].isdisjoint(splits['test'])
        assert splits['validation'].isdisjoint(splits['test'])
        for shape in ((4, 4, 1), (8, 8, 1)):
            for split in ('train', 'validation', 'test'):
                rows = examples(stage, split, 5, 3, shape)
                assert rows
                for row in rows:
                    if isinstance(row.text, dict) and row.text.get('scene') is not None:
                        scene = row.text['scene']
                        assert len({tuple(p[:3]) for p in scene}) == len(scene)
                        assert all(0 <= p[0] < shape[0] and 0 <= p[1] < shape[1] and 0 <= p[2] < shape[2]
                                   and 1 <= p[3] <= 255 for p in scene)

    # Check exact ground-truth math on number properties tile rectangle and gcd.
    np_rows = examples('number properties', 'test', 7, 2, (8, 8, 1))
    assert any(r.task == 'gcd' for r in np_rows)
    tile_row = next(r for r in np_rows if r.task == 'tile rectangle')
    assert tile_row.answer == word(len(tile_row.text['scene']))
    div_row = next(r for r in np_rows if r.task == 'divisibility')
    non_div_row = next(r for r in np_rows if r.task == 'non-divisibility')
    assert div_row.answer == 'yes' and non_div_row.answer == 'no'

    # Check exact ground-truth math on multi-step reasoning and simple proofs.
    ms_rows = examples('multi-step reasoning', 'test', 7, 2, (8, 8, 1))
    assert {'multi-step arithmetic', 'multi-step reverse', 'multi-step scene', 'multi-step transfer'} <= {
        r.task for r in ms_rows
    }
    pr_rows = examples('simple proofs', 'test', 7, 2, (8, 8, 1))
    assert {'parity proof', 'divisibility transitivity', 'order transitivity', 'distributive identity'} <= {
        r.task for r in pr_rows
    }
    order_yes = next(r for r in pr_rows if r.task == 'order transitivity' and r.text == 'is alpha > gamma ?')
    order_no = next(r for r in pr_rows if r.task == 'order transitivity' and r.text == 'is gamma > alpha ?')
    assert order_yes.answer == 'yes' and order_no.answer == 'no'
