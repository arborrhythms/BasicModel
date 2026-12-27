"""The three prerequisites of ``This is Felix.`` / ``What is this?`` (Alec, 2026-12-23).

General rule: any indexical such as ``this`` requires an intensity-modality
perception to associate it with. The sentence therefore presupposes, in
order: (1) a known intensity object recognized in the input; (2) ``this``
bound to that object for the discourse, in MTM; (3) that object bound to
``Felix`` for good, in LTM, and found again through ``InputSpace`` after
sleep and a reload. Each is a stage of ``AssessmentStages`` and a lesson of
``TeachingMaterials``; each test below runs a fresh ``MM_early`` student.
"""
from sensory_fixtures import chart, charted_lessons
import torch

CONFIG = 'data/MM_early.xml'


def practice_values(model, *frames):
    from SyntheticMath import Example
    from pretrain_to_age import teach
    cases = [Example('perceive', dict(text='', scalar=frame['scalar']), None) for frame in frames]
    teach(model, cases, model.getOptimizer())


def see(model, frame):
    """Read one input frame alone; return what the opening recognized and
    how many MTM bind links are held while it is open."""
    import GroundedSequence
    with torch.no_grad():
        model.dispatch_per_row_reset([True])
        model.understand(model.inputSpace.prepInput([frame]))
        cue, = GroundedSequence.observed(model)
        links = int(model.mtm.bind_links.link_valid.sum())
        model.End()
        model.flush_word_buffers()
        model.dispatch_soft_reset()
        model.post_tick_compact()
        model.dispatch_per_row_reset([True])
    return cue, links


def answers(model, cases):
    from Assessment import assess_math_examples
    return [record.get('returned') for record in assess_math_examples(model, cases)]


def test_every_indexical_of_the_prerequisites_has_a_perception():
    from AssessmentStages import (INDEXICAL_PREREQUISITES, SPEC_BY_NAME, indexicals_in, perceived,
                                  stage_examples, stage_facts, stage_partition, unperceived_indexicals)
    from SyntheticMath import Example
    from TeachingMaterials import indexical_lessons, practice
    # The rule itself: a pointing word alone is refused, with its object it is not.
    bare = Example('x', 'What is this ?', 'Felix', context=('This is Felix.',))
    assert unperceived_indexicals(bare) == ('This is Felix.', 'What is this ?')
    assert unperceived_indexicals(Example('x', 'Felix', 'Felix', prompt='What is this?')) == ('What is this?',)
    held = Example('x', dict(text='What is this ?', scalar=.5), 'Felix', context=(dict(text='This is Felix.', scalar=.5),))
    assert not unperceived_indexicals(held)
    assert not unperceived_indexicals(Example('x', dict(text='', scalar=.5), 'Felix', prompt='What is this?'))
    assert indexicals_in('That, there; not thistle.') == ('that', 'there')
    assert perceived(dict(text='', scene=[[0, 0, 0, 9]])) and not perceived(dict(text='this', scene=[]))
    # The stages come in order before the chart's Felix row and are met with the object in the input.
    from AgeChart import chart
    felix, = (age for age, measure, _ in chart() if measure == 'Felix')
    ages = [SPEC_BY_NAME[name].age for name in INDEXICAL_PREREQUISITES]
    assert ages == sorted(ages) and len(set(ages)) == 3 and ages[-1] < felix
    pointing = 0
    for name in INDEXICAL_PREREQUISITES:
        assert SPEC_BY_NAME[name].modalities == ('multimodal',)
        for split in ('train', 'validation', 'test'):
            count = sum(stage_partition(name, fact) == split for fact in stage_facts(name))
            for case in stage_examples(name, split=split, count=count):
                assert not unperceived_indexicals(case)
                assert perceived(case.text)
                pointing += bool(indexicals_in(case.text) or any(map(indexicals_in, case.context)))
    assert pointing
    # The lessons: the same three, in order, ahead of the Felix lesson, each object its own.
    lessons = indexical_lessons()
    assert tuple(lessons) == INDEXICAL_PREREQUISITES and all(lessons.values())
    taught = list(practice())
    assert taught[:3] == list(INDEXICAL_PREREQUISITES) and taught.index('Felix') > 2
    named = {case.text['text']: case.text['scalar'] for case in lessons['indexical_name']
             if case.task == 'paired word and feeling'}
    assert len(set(named.values())) == len(named) > 1
    for cases in lessons.values():
        assert not any(map(unperceived_indexicals, cases))


def test_perceive_recognizes_a_known_intensity_object():
    from probe_concept_movement import student
    from TeachingMaterials import indexical_lessons
    known, novel = (case.text for case in indexical_lessons()['indexical_perceive'][:2])
    model = student(CONFIG, None)
    try:
        # Nothing is known before the object has been shown.
        assert see(model, known)[0] is None
        practice_values(model, known)
        obj, _ = see(model, known)
        assert obj is not None
        assert see(model, known)[0] == obj
        # Recognition is of that object: another intensity is still unknown,
        # and seeing it did not make it known.
        assert see(model, novel)[0] is None
        assert see(model, known)[0] == obj
    finally:
        model.End()


def test_this_is_bound_to_the_perceived_object_in_mtm():
    from probe_concept_movement import student
    from TeachingMaterials import indexical_lessons
    case = indexical_lessons()['indexical_bind'][0]
    this, that = case.context
    assert (this['text'], that['text']) == ('this.', 'that.')
    model = student(CONFIG, None)
    try:
        from taught_cut import install, taught_cut
        install(model, taught_cut())
        practice_values(model, this, that)
        # The object alone is recognized and binds nothing.
        obj, links = see(model, dict(text='', scalar=this['scalar']))
        assert obj is not None and links == 0
        # Pointed to, it is held under ``this`` while the discourse is open.
        cue, links = see(model, this)
        assert cue == obj
        assert links == 1
        # The binding is temporary: a closed discourse holds none.
        assert int(model.mtm.bind_links.link_valid.sum()) == 0
        # Alternatives cannot establish their own answer without context.
        _, links = see(model, case.text)
        assert links == 0
        # Both choices work in both orders of presentation.
        cases = indexical_lessons()['indexical_bind'][:4]
        for choice in cases:
            assert answers(model, [choice]) == [choice.answer]
    finally:
        model.End()


def test_the_object_keeps_its_name_after_sleep_and_reload(tmp_path):
    from probe_concept_movement import student
    from pretrain_to_age import save_checkpoint, teach
    from SyntheticMath import Example
    from TeachingMaterials import indexical_lessons, object_levels
    levels = object_levels(('Felix', 'Ciao', 'Aster'))
    lessons = indexical_lessons(tuple(levels))['indexical_name']
    premises = [case for case in lessons if case.task == 'paired word and feeling']
    assert [case.text['text'] for case in premises] == list(levels)
    # Two of the three are named; the third object is shown to nobody.
    taught, unnamed = premises[:2], levels['Aster']
    cues = [Example('object to name', dict(text='', scalar=case.text['scalar']), case.text['text']) for case in taught]
    cues.append(Example('object to name', dict(text='', scalar=unnamed), 'Aster'))
    path = tmp_path / 'named.ckpt'

    def check(model):
        owner = model._concept_owner()
        objects = []
        for case in taught:
            word = owner.interpret.word_for_form(case.text['text'])
            obj, = owner.definitions.objects(word)
            assert owner.definitions.words(obj) == (word,)
            # The object in the input is recognized as the one named ...
            assert see(model, dict(text='', scalar=case.text['scalar']))[0] == obj
            objects.append(obj)
        assert len(set(objects)) == len(taught)
        # ... and, asked through InputSpace with the object alone, the student says its name.
        assert answers(model, cues) == [case.text['text'] for case in taught] + ['']
        assert owner.interpret.word_for_form('Aster') is None
        return objects

    model = student(CONFIG, None)
    try:
        for _ in range(3):
            # The stem retains a unit on its third observation.
            teach(model, taught, None)
        expected = check(model)
        save_checkpoint(model, path)
    finally:
        model.End()
    model = student(CONFIG, path)
    try:
        assert check(model) == expected
    finally:
        model.End()


def test_this_and_that_bidirectional_symbol_grounding(tmp_path):
    """Self is 0 at the origin; 'this' and 'that' name intensity values 1 and 2.

    Tests both directions so we verify symbol grounding rather than just a sign:
    1. Echo the name of the identity: intensity 1 -> 'this', intensity 2 -> 'that', 0 -> ''.
    2. Identify the object given the name: 'this' -> 1.0, 'that' -> 2.0.
    """
    from Assessment import assess_math_examples
    from probe_concept_movement import student
    from pretrain_to_age import save_checkpoint, teach
    from SyntheticMath import Example

    taught = [
        Example('paired word and feeling', dict(text='this', scalar=1.0), None),
        Example('paired word and feeling', dict(text='that', scalar=chart(2.0)), None),
    ]
    object_to_name = [
        Example('object to name', dict(text='', scalar=1.0), 'this'),
        Example('object to name', dict(text='', scalar=chart(2.0)), 'that'),
        Example('object to name', dict(text='', scalar=0.0), ''),
    ]
    name_to_object = [
        Example('name to object', 'this', 1.0),
        Example('name to object', 'that', chart(2.0)),  # the number's chart: the answer is an intensity
    ]
    path = tmp_path / 'this_that.ckpt'

    def check(model):
        model.answers_intensity = True
        assert answers(model, object_to_name) == ['this', 'that', '']
        records = assess_math_examples(model, name_to_object)
        assert [r['correct'] for r in records] == [True, True], records

    model = student(CONFIG, None)
    try:
        practice_values(model, dict(scalar=0.0))
        for _ in range(3):
            teach(model, taught, None)
        check(model)
        save_checkpoint(model, path)
    finally:
        model.End()

    model = student(CONFIG, path)
    try:
        check(model)
    finally:
        model.End()


def test_define_in_stm_and_varied_is_corpus():
    """'is' maps to WFF operator 'define' in STM with parallel WFF & MTM tree enabled,
    and the varied indexical naming corpus spans distinct referents and names."""
    from OrderContract import rule_id
    from probe_concept_movement import student
    from pretrain_to_age import teach
    from TeachingMaterials import indexical_lessons, object_levels

    assert rule_id('define') >= 0
    names = ('Felix', 'Ciao', 'Aster')
    levels = object_levels(names)
    lessons = indexical_lessons(tuple(levels))['indexical_name']
    premises = [case for case in lessons if case.task == 'paired word and feeling']
    varied = [case for case in lessons if case.task == 'indexical_name']
    assert len(varied) == 2 * len(names)
    assert {case.answer for case in varied} == set(names)

    model = student(CONFIG, None)
    try:
        assert model.attention.network.cortex.mtm_tree is True
        for _ in range(3):
            teach(model, premises, None)
        assert answers(model, varied) == [case.answer for case in varied]
    finally:
        model.End()


def test_this_raises_over_distinct_named_perceptions():
    from Assessment import present_context
    from GroundedSequence import _handle
    from SyntheticMath import Example
    from TeachingMaterials import indexical_lessons
    from pretrain_to_age import teach
    from probe_concept_movement import student
    from taught_cut import install, taught_cut

    model = student(CONFIG, None)
    try:
        install(model, taught_cut())
        lessons = indexical_lessons(('Felix', 'Ciao', 'Aster'))['indexical_name']
        pairs = [case for case in lessons if case.task == 'paired word and feeling'][:2]
        for _ in range(3):
            teach(model, pairs, None)
        frames = [dict(text=f"This is {case.text['text']}.", scalar=case.text['scalar'])
                  for case in pairs]
        model.dispatch_per_row_reset([True])
        links = model.mtm.bind_links
        key = _handle(b'this')
        present_context(model, frames[:1])
        single = links.handle_distribution(0, key)
        assert single['order'] == 0 and len(single['members']) == 1
        present_context(model, frames[1:])
        raised = links.handle_distribution(0, key)
        assert raised['type_raised'] and raised['order'] == 1
        a, b = raised['members']
        assert not links.are_equated(0, a['token'], b['token'])
        assert a['concept_row'] != b['concept_row']
        from GroundedSequence import binding
        for frame, name in zip(frames, ('Felix', 'Ciao'), strict=True):
            opening = dict(text='What is this?', scalar=frame['scalar'])
            with torch.no_grad():
                model.understand(model.inputSpace.prepInput([opening]))
                unit, obj = binding(model, 0)
                assert unit.lower() == b'this'
                owner = model._concept_owner()
                assert owner.definitions.objects(owner.interpret.word_for_form(name)) == (obj,)
                model.End()
                model.flush_word_buffers()
                model.dispatch_soft_reset()
                model.post_tick_compact()
        model.dispatch_per_row_reset([True])
        assert not links.handle_distribution(0, key)['members']
        for frame, name in zip(frames, ('Felix', 'Ciao'), strict=True):
            question = dict(text='What is this?', scalar=frame['scalar'])
            case = Example('identify', question, name, context=tuple(frames))
            assert answers(model, [case]) == [name]
    finally:
        model.End()
