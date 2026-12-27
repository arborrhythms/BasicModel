"""Procedural lessons are checked against the actual inputs the student sees."""
from itertools import islice
import json
from secrets import randbits

import pytest
import torch

import STEMCurriculum as stem
from AssessmentStages import DEFAULT_MNIST_DIR, unperceived_indexicals
from SyntheticMath import word


def check_frames(case):
    assert not unperceived_indexicals(case)
    for turn in (*case.context, case.text):
        pixels = turn.get('scene', ())
        assert len(pixels) == len({(x, y) for x, y, z, v in pixels})
        assert all(0 <= x < 32 and 0 <= y < 32 and z == 0 and 1 <= v <= 255
                   for x, y, z, v in pixels)


def test_independent_streams_and_held_out_families():
    seed = randbits(64)
    for band in (1, 2, 3, 5):
        families = set()
        for split in stem.SPLITS:
            samples = stem.stream(band, split, seed)
            found = set()
            for episode in islice(samples, 1000):
                check_frames(episode.case)
                found.add(episode.family)
                if band == 1:
                    name = episode.facts['actor']
                    source = episode.case.text
                    if 'scalar' in source:
                        assert source['scalar'] == stem.LEVELS[name]
                    else:
                        assert source['scene'][0][-1] == stem.STEPS[name]
                    cls = 'who' if name in stem.NAMES else 'what'
                    assert episode.case.answer == (cls if 'or' in source['text'] else name)
                if band == 2:
                    case = episode.case
                    first = case.context[0]['scalar']
                    last = case.text['scalar']
                    assert 0 < first <= 1 and 0 < last <= 1
                    assert (first != last) == (case.answer in ('changed', 'ran', 'yes'))
                    assert stem.partition(episode.family) == split
            assert not families.intersection(found)
            families.update(found)
            assert next(samples) == next(stem.stream(band, split, seed, start=1000))
            assert list(islice(stem.stream(band, split, seed+1), 16)) != list(islice(stem.stream(band, split, seed), 16))


def test_simultaneous_motion_and_answers_from_rendered_coordinates():
    seen = set()
    sizes = set()
    for split in stem.SPLITS:
        for e in islice(stem.stream(3, split, randbits(64)), 1000):
            c = e.case
            tracks = [{v: (x, y) for x, y, z, v in frame['scene']} for frame in (*c.context, c.text)]
            for a, b in zip(tracks, tracks[1:]):
                movers = [v for v in a if a[v] != b[v]]
                still = [v for v in a if a[v] == b[v]]
                assert len(movers) == 1 and still and a.keys() == b.keys()
                v, = movers
                dx, dy = b[v][0]-a[v][0], b[v][1]-a[v][1]
                k = abs(dx)+abs(dy)
                assert 1 <= k <= 6 and not dx*dy
                for i in range(1, k+1):
                    assert (a[v][0]+i*dx//k, a[v][1]+i*dy//k) not in {a[w] for w in still}
            direction = ('right' if dx > 0 else 'left') if dx else ('down' if dy > 0 else 'up')
            assert stem.partition(('move', direction, k)) == split
            assert stem.partition(e.family) == split
            actor = e.facts['mover']
            anchor = stem.STEPS[e.facts['anchor']]
            assert stem.STEPS[actor] == v and anchor in still
            if c.task == 'stationary':
                assert still == [stem.STEPS[c.answer]]
            elif c.task == 'mover':
                assert c.answer == actor
            elif c.task == 'distance':
                assert c.answer == word(k)
            elif c.task == 'direction':
                assert c.answer == direction
            elif c.task == 'trajectory':
                assert c.answer == word(sum(abs(x-y) for x,y in zip(tracks[0][v], b[v])))
            elif c.task == 'stop':
                stopped = stem.STEPS[c.answer]
                assert stopped in still and tracks[0][stopped] != a[stopped]
            elif c.task == 'contact':
                assert (c.answer == 'yes') == (sum(abs(x-y) for x,y in zip(b[v], b[anchor])) == 1)
            elif c.task == 'relative':
                def gap(t):
                    return max(abs(x-y) for x,y in zip(t[v], t[anchor]))
                assert c.answer == ('approaching' if gap(b) < gap(a) else 'receding')
            seen.add(c.task)
            sizes.add(len(a))
    assert min(sizes) == 2 and max(sizes) >= 6
    assert seen == {'mover', 'stationary', 'distance', 'direction', 'trajectory', 'stop', 'contact', 'relative'}


def test_geometry_predicates_and_conditional_memory():
    a, b, c, d = (1, 0), (3, 2), (1, 2), (3, 0)
    assert stem.intersects(a, b, c, d) and stem.perpendicular(a, b, c, d)
    assert stem.collinear(a, b, (2, 1)) and not stem.collinear(a, b, d)
    assert stem.parallel(a, b, (2, 0), (4, 2))
    assert stem.length2(a, b) == stem.length2(c, d) == 8
    kinds, outcomes = set(), set()
    for e in islice(stem.stream(5, seed=randbits(64)), 1000):
        case, facts = e.case, e.facts
        kinds.add(case.task)
        if case.task == 'conditional':
            assert case.context
            pts = {(x, y): v for x, y, _, v in case.text['scene']}
            p, = [p for p, value in pts.items() if value == stem.STEPS['pixel one']]
            x, y = stem.add(p, facts['delta'])
            i, j = facts['a']
            k, l = facts['b']
            assert (case.answer == 'yes') == ((x-i)*(l-j) == (y-j)*(k-i))
            outcomes.add(case.answer)
        if case.task.endswith('chain'):
            assert len(case.context) == 2
            one, two, three = facts['lines']
            if case.task == 'length chain':
                assert (case.answer == 'yes') == (stem.length2(*one) == stem.length2(*three))
            else:
                assert (case.answer == 'yes') == stem.parallel(*one, *three)
    assert kinds == set(stem.GEOMETRY) and outcomes == {'no', 'yes'}


def test_native_digits_preserve_every_intensity_and_official_split(monkeypatch):
    # On a data-free checkout exercise the same placement with an asymmetric
    # full-resolution image. Never download a dataset during test collection.
    local = all(any(DEFAULT_MNIST_DIR.glob(prefix+'-'+part+'*'))
                for prefix in ('train', 't10k') for part in ('images', 'labels'))
    if not local:
        images = (torch.arange(10*784).reshape(10, 28, 28) % 256).byte()
        monkeypatch.setattr(stem, 'digits', lambda split, root: (images, torch.arange(10)))
    samples, tasks = set(), set()
    for split in stem.SPLITS:
        images, labels = stem.digits(split, None)
        ids, offsets = set(), set()
        for e in islice(stem.stream(4, split, randbits(64)), 1000):
            check_frames(e.case)
            key = e.facts['sample']
            ids.add(key)
            if 'previous' in e.facts:
                ids.add(e.facts['previous'])
            assert key[0] == ('t10k' if split == 'test' else 'train')
            index = key[1] - (50000 if split == 'validation' else 0)
            assert 0 <= index < len(images)
            dx, dy = e.facts['offset']
            offsets.add((dx, dy))
            restored = torch.zeros(32, 32, dtype=torch.uint8)
            pixels = torch.tensor(e.case.text['scene'])
            restored[pixels[:, 1], pixels[:, 0]] = pixels[:, 3].byte()
            assert torch.equal(restored[dy:dy+28, dx:dx+28], images[index])
            assert restored.sum() == images[index].sum()
            if e.case.task == 'digit':
                assert e.case.answer == str(int(labels[index]))
            if e.case.task == 'maximum':
                assert e.case.answer == str(int(images[index].max()))
            tasks.add(e.case.task)
        assert len(offsets) == 25
        assert not ids.intersection(samples)
        samples.update(ids)
    assert tasks == {'digit', 'maximum', 'brightness', 'region', 'compare', 'digit motion'}


def test_stem_cli_trains_and_reloads_real_model(tmp_path):
    import Teacher
    out = tmp_path/'stem'
    assert Teacher.main(['--stem-train', '--bands', '2', '--examples', '2',
                         '--batch-size', '2', '--eval-examples', '1', '--output', str(out)]) == 0
    report = json.loads((out/'report.json').read_text())
    assert report['reload_verified'] and report['examples_seen'] == 2
    assert report['checkpoints'] == [2]
    assert {r['split'] for r in report['results']} == {'validation', 'test'}
    assert all(r['chance_baseline'] == .5 and r['words_per_second'] > 0 for r in report['results'])


def test_post_echo_opening_rehearses_all_earlier_skills(monkeypatch):
    from types import SimpleNamespace
    import DynamicSTEMTrainer as trainer
    calls = []
    language = SimpleNamespace(answers_once=lambda: not calls)
    model = SimpleNamespace(age=torch.tensor(1.75), attention=SimpleNamespace(control=language))
    monkeypatch.setattr(trainer, 'open_assessed_operators', lambda control, age: calls.append((control, age)))
    assert trainer.enter(model)[2] and calls == [(language, 1.75)]
    records = []
    monkeypatch.setattr(trainer.Teacher, 'teach_stage',
                        lambda m, cases, o, **kw: records.append((cases, kw)))
    trainer.review(model, None, 2, 0)
    assert len(records) == 4 and records[0][1]['previous_input']
    assert all(cases for cases, _ in records)
    assert list(trainer.schedule((2, 5), 6, 2, (1, 5))) == [(2, 1), (5, 2), (5, 2), (5, 1)]
    assert list(trainer.schedule((1, 2, 3), 10, 2)) == [(1,2),(2,2),(3,2),(1,2),(2,1),(3,1)]


def test_intake_defers_untrained_manipulation_only_while_a_word_is_ready():
    from types import SimpleNamespace
    from test_learned_legality import _tiny_chooser

    chooser = _tiny_chooser().eval()
    control = SimpleNamespace(intake_first=True, runs=lambda name: torch.tensor(True),
                              available_fragments=lambda: torch.empty(0, dtype=torch.bool))
    object.__setattr__(chooser, '_rule_owner', control)
    scores = torch.zeros(3, 9)
    scores[:, 0] = 5  # An untried operation outranks enqueue.
    scores[:, 4] = 2
    scores[2, 3] = 6  # Done remains the student's choice.
    result = chooser.choose_look(
        scores, torch.tensor([True, False, True]), rules=torch.ones(3, 2, dtype=torch.bool),
        push_open=torch.ones(3, dtype=torch.bool), tree_open=torch.ones(3, 4, dtype=torch.bool),
        pipeline=(torch.zeros(3, 3), 0, True))
    assert result['push'].tolist() == [True, False, False]
    assert result['rule'].tolist() == [-1, 0, -1]
    assert result['action'][2] == 1
