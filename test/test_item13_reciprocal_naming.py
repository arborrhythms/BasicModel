"""Two ordinary naming lessons in independent streams, replayed from LTM."""
import pytest
import torch

from Output import intensity
from SymbolField import replay_transitions
from reading_fixtures import use_eager_reading
from test_item14_meta_concept import answered
from test_item16_naming import ECHO_ROUNDS, naming_model, said_back, value_of, word_of
from test_item16_scene_field import known, present
from test_item17_echo import answer_text


@pytest.mark.parametrize('concept_rows', [96, 512])
def test_two_names_survive_stream_reset_and_replay(tmp_path, monkeypatch, concept_rows):
    model = naming_model(tmp_path, monkeypatch, concept_rows=concept_rows, ltm_capacity=256,
                         episodic_concepts=4)
    use_eager_reading(monkeypatch)
    names, levels = ('two', 'five'), (50, 125)
    words = [dict(text=name, scene=None) for name in names]
    pixels = [dict(text='', scene=[[3, 2, 0, level]]) for level in levels]
    try:
        known(model, words)
        known(model, pixels)
        owner = model._concept_owner()
        ids = [word_of(model, name) for name in names]
        objects = [value_of(model, level) for level in levels]
        assert None not in ids + objects
        assert all(owner.interpret.referent(word) is None for word in ids)
        for _ in range(4):
            present(model, words)
            present(model, pixels)
        model.dispatch_per_row_reset([True, True])
        store = model.symbolSpace.ltm_store
        assert not store.__dict__.get('_percept_openings')
        pairs = set()
        for left, right in store.parts.reference_pairs(sorted(store.parts.transition_rows())).values():
            a, b = store.index_of_row(left[1]), store.index_of_row(right[1])
            pairs.add((store.referent_of(a)[1], store.referent_of(b)[1]))
        assert pairs == set(zip(ids, objects)) | set(zip(objects, ids))
        # Replay trains the seated conceptual layers without rewriting M0.
        from Sleep import sleep
        witness = int(store.episodic_concepts[a, 0])
        assert witness in ids + objects
        before = store.referent_of(a)
        layers = owner._concept_allocator.layer(0)
        weights = [pi.candidate_weight for pi in layers.field_pi if pi.n_candidates]
        weights.extend(sigma.candidate_weight for sigma in layers.orders if sigma.n_candidates)
        initial_weights = [w.detach().clone() for w in weights]
        report = sleep(model)
        assert report['presented']['s0'] > 0
        assert any(not torch.equal(w, prev) for w, prev in zip(weights, initial_weights))
        assert store.referent_of(a) == before
        assert int(store.episodic_concepts[a, 0]) == witness
        predictor = model.symbolSpace.expectation
        initial = model.sequence_replay_loss(batch_size=len(store.parts))
        assert initial is not None and float(initial.detach()) > 0.
        # Replay teaches the predictor by local proposals, as sleep's
        # rehearsal does (``Sleep._rehearse_transitions``): no optimizer.
        from LocalLearning import LocalTrainingStep
        session = getattr(predictor.word_predictor, '_local_session', None)
        with torch.no_grad():
            for _ in range(16):
                step = LocalTrainingStep(.015)
                assert replay_transitions(predictor, store, len(store.parts), step=step) is not None
                step.publish_offline(session)
        assert float(replay_transitions(predictor, store, len(store.parts)).detach()) < float(initial.detach())
        from AssessmentMath import number_modalities
        records = number_modalities(model, (2, 5))
        # No stroke is made here. The linked partner itself answers, in both
        # directions (634ccf7cc8): the name of an intensity, and the
        # intensity as it was felt.
        assert [(r['source'], r['word'], r['status']) for r in records] == [
            (source, name, 'passed') for name in names for source in ('word', 'pixel')], records
        # Practice voluntary speech on the words alone. The held-out
        # probes below are the first spoken responses to either intensity.
        said_back(model, monkeypatch, names)
        from SyntheticMath import ECHO_LEARNING_RATE
        optimizer = model.getOptimizer(lr=ECHO_LEARNING_RATE)
        # The visual modality also practices an act, with each pixel's
        # own intensity as its answer. No name grades a visual cue here.
        targets = [torch.tensor([[level / 255.]]) for level in levels]
        for _ in range(ECHO_ROUNDS):
            for pixel, target in zip(pixels, targets, strict=True):
                answered(model, monkeypatch, pixel, target, train=True, optimizer=optimizer)
            with torch.no_grad():
                values = []
                for pixel, target in zip(pixels, targets, strict=True):
                    answered(model, monkeypatch, pixel, target, train=False, optimizer=optimizer)
                    values.append(intensity(model, model._last_answer_construction).item())
            if all(abs(value - level / 255.) <= .5 / 255. for value, level in zip(values, levels, strict=True)):
                break
        for i, name in enumerate(names):
            assert owner.interpret.referent(ids[i]) == objects[i]
            assert owner.word_concept_of_object(objects[i]) == ids[i]
            # Swap the grader's answers. Each response must follow the cue alone.
            with torch.no_grad():
                pred = answered(model, monkeypatch, pixels[i], names[1-i], train=False, optimizer=optimizer)
                assert answer_text(pred) == name
                # Both outputs belong to the same construction, even when the
                # grader asks for only the name.
                spoken = model._last_answer_construction
                assert intensity(model, spoken).item() == pytest.approx(levels[i] / 255., abs=.5 / 255.)
                answered(model, monkeypatch, words[i], torch.tensor([[levels[1-i] / 255.]]),
                         train=False, optimizer=optimizer)
                value = intensity(model, model._last_answer_construction).item()
                assert value == pytest.approx(levels[i] / 255., abs=.5 / 255.)
    finally:
        model.End()


def test_reciprocal_transitions_preserve_direction_and_competition_without_publication(monkeypatch):
    from collections import Counter
    from types import SimpleNamespace
    from GroundedSequence import keep
    from architecture import WHEN_WIRES, WHERE_WIRES
    from part_fixtures import native_store

    width = WHERE_WIRES + WHEN_WIRES + 4
    points = torch.eye(width)[:3]
    store, (word, obj, foil) = native_store(width, capacity=32, points=points, percept_width=width)
    owner = store.owner()
    monkeypatch.setattr(owner, '_word_definition_ids', lambda: {word})
    monkeypatch.setattr(owner.interpret, 'define', lambda *a: pytest.fail('transitions published a definition'))
    from BasicPercepts import BasicPercepts
    basic = BasicPercepts(None, 4, 4, 16)
    basic.bind(None)
    object.__setattr__(owner, '_basic_percepts', basic)
    pixels = {cid: basic.perceive_intensity(value) for cid, value in ((obj, .25), (foil, .75))}
    for cid, atom in pixels.items():
        owner._concept_allocator.brought[atom] = owner._concept_row_of(cid)
    data = SimpleNamespace(scene_shape=(1, 1))
    model = SimpleNamespace(inputSpace=data, _concept_owner=lambda: owner, idea_transitions=False,
        symbolSpace=SimpleNamespace(ltm_store=store),
        where_registry=SimpleNamespace(band=lambda _: torch.zeros(WHERE_WIRES)))
    sequence = (word, foil, word, obj, word, foil, word, obj, word, obj)
    for cid in sequence:
        named = cid == word
        data._scenes = [None if named else [[0, 0, 0, 1]]]
        data._scene_value_reading = None if named else (torch.tensor([[pixels[cid]]]), torch.tensor([[0]]))
        # The object of the row's image and attention on it, as the opening keeps them.
        from PerceptCollections import hold
        hold(model, None if named else {0: (dict(percept=pixels[cid], where=0),)}, attended=None if named else {0: 0})
        model._attention_forms = (None, None, None, torch.tensor([[named]]))
        model._attention_word_concepts = torch.tensor([[word if named else -1]])
        keep(model, training=True)
    pairs = store.parts.reference_pairs(sorted(store.parts.transition_rows()))
    actual = Counter(tuple(store.referent_of(store.index_of_row(end[1]))[1] for end in pair)
                     for pair in pairs.values())
    assert actual == Counter(zip(sequence, sequence[1:]))
    assert owner.definitions.objects(word) == ()
