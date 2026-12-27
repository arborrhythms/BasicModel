"""The joint reading of a row's words and its scene (Phase 3 of
``doc/plans/2026-12-27-unify-scalar-scene-and-stm-percepts.md``).

A row said words and shown a scene at one opening has, after its words'
readings and its image's, one reading in which the percepts of both are
present together, so a concept of order zero reads both by one Sigma.
"""
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import pytest
import torch

from data import Data
from Models import BaseModel

CONFIG = str(Path(__file__).resolve().parents[1] / "data" / "MM_early.xml")


@pytest.fixture(scope="module")
def model():
    with patch.dict("os.environ", BASIC_AUTOLOAD="0"):
        model, _ = BaseModel.from_config(CONFIG, data=Data())
    yield model
    model.End()


def _open(model, frames):
    with torch.no_grad():
        model.understand(model.inputSpace.prepInput(frames))
    owner = model._concept_owner()
    return owner, owner._percept_field


def _modalities(owner, field, stream):
    """Which of the field's rows are the stream's words' and which its image's:
    by the readings that lie in the text's range and in the scene's."""
    registry = owner.where_registry
    (t0, t1), (s0, s1) = registry.slices["text"], registry.slices["scene"]
    where = field.where[stream]
    live = where[:, 1] > where[:, 0]
    said = live & (where[:, 0] >= t0) & (where[:, 1] <= t1)
    shown = live & (where[:, 0] >= s0) & (where[:, 1] <= s1)
    joint = live & (where[:, 0] < s0) & (where[:, 1] > t1)
    present = field.values[:, stream].ne(0).any(-1)                      # [rows, readings]
    return (present[:, said].any(1), present[:, shown].any(1), said, shown, joint, present)


def test_words_and_scene_are_present_together_in_one_reading(model):
    owner, field = _open(model, [dict(text="Felix", scene=[[8, 10, 0, 64]])])
    basic = owner.basic_percepts
    words, image, said, shown, joint, present = _modalities(owner, field, 0)
    assert bool(words.any()) and bool(image.any()) and not bool((words & image).any())
    assert any(basic.is_value(field.keys[i][1]) for i in image.nonzero().flatten().tolist())
    # Each modality's own readings hold only its own percepts, as before.
    assert not bool(present[image][:, said].any()) and not bool(present[words][:, shown].any())
    # One reading, and only one, holds both: every percept of the words and
    # every percept of the image, as present as its own readings have it.
    column, = joint.nonzero().flatten().tolist()
    assert bool(present[words, column].all()) and bool(present[image, column].all())
    # (The published field is normalized reading by reading, so the sizes
    # there are the joint reading's own.)
    values = field.values[:, 0]
    # It is at the opening's one moment, over the bracket from the words to the scene.
    assert field.when[0, column].tolist() == field.when[0, 0].tolist()
    lo, hi = owner.where_registry.slices["scene"]
    assert field.where[0, column].tolist() == [int(field.where[0, said][:, 0].min()), hi]

    # A concept of order zero reads the joint reading by both: taking the
    # words away changes what it reads there, and so does taking the image away.
    rows = torch.arange(owner._order_caps()[0])

    def read(kept):
        with torch.no_grad():
            lanes = values * kept[:, None, None].to(values)
            return owner._read_percept_rows(replace(field, values=lanes[:, None]), rows, publish=False, keep=False)[:, 0]

    full, wordless, imageless = read(torch.ones_like(words)), read(~words), read(~image)
    by_words = (full - wordless).abs().amax(-1) > 0                      # [concepts, readings]
    by_image = (full - imageless).abs().amax(-1) > 0
    both = by_words & by_image
    print(dict(readings=int(values.shape[1]), joint=column, by_words=by_words.sum(0).tolist(),
               by_image=by_image.sum(0).tolist(), by_both=both.sum(0).tolist()))
    assert int(both[:, column].sum()) > 0
    # In no other reading does one concept read both.
    assert not bool(both[:, [k for k in range(values.shape[1]) if k != column]].any())


def test_the_joint_reading_is_no_place_of_the_image(model):
    """What is put back of the image is put back from the readings of single
    places in the scene's box: the joint reading is none, and gives nothing."""
    from ImagePercepts import _given_back, put_back
    owner, _ = _open(model, [dict(text="Felix", scene=[[8, 10, 0, 64]])])
    opened = model._sentence_open_fields[0]
    lo, hi = owner.where_registry.slices["scene"]
    where = opened.where[0]
    joint = (where[:, 1] > where[:, 0]) & (where[:, 0] < lo) & (where[:, 1] > lo)
    assert int(joint.sum()) == 1
    place = (where[:, 0] >= lo) & (where[:, 1] <= hi) & (where[:, 1] - where[:, 0] == 1)
    assert int(place.sum()) == 1 and not bool((place & joint).any())
    with torch.no_grad():
        back = put_back(model, opened)
        silent = opened.evidence.clone()
        silent[:, :, joint] = 0.
        without = put_back(model, replace(opened, evidence=silent))
    torch.testing.assert_close(back, without)
    pixels, by_pixels, _thing, _by_things = _given_back(model, opened)
    assert by_pixels[0].nonzero().flatten().tolist() in ([], [int(where[place][0, 0]) - lo])


def test_a_row_with_only_words_or_only_a_scene_has_no_joint_reading(model):
    for frame, expected in ((dict(text="Felix", scene=[]), 0), (dict(text="", scene=[[8, 10, 0, 64]]), 0),
                            (dict(text="Felix", scene=[[8, 10, 0, 64]]), 1)):
        owner, field = _open(model, [frame])
        *_, joint, _present = _modalities(owner, field, 0)
        assert int(joint.sum()) == expected, frame
        if not expected:
            assert not bool(field.values[:, 0, -1].any()), frame
    # Words alone build no image's bank: no reading beyond the words' own.
    for frame in (dict(text="Felix"), dict(text="Felix", scene=None)):
        owner, field = _open(model, [frame])
        t0, t1 = owner.where_registry.slices["text"]
        assert bool((field.where[..., 1] <= t1).all()), frame


@pytest.mark.parametrize("frame, objects", [
    (dict(text="", scalar=.25), 1),
    (dict(text="", scene=[[8, 10, 0, 64]]), 1),
    (dict(text="", scene=[[8, 10, 0, 64], [2, 3, 0, 200]]), 2),
])
def test_a_scene_with_no_word_is_attended_and_reaches_stm(model, frame, objects):
    """A row with a scene and no word opens its walk: its pixels are units
    of the attention buffer beside word forms (``SentenceAttends``), one is
    looked at and deposited in STM, and the opening is understood as read."""
    with torch.no_grad():
        understanding = model.understand(model.inputSpace.prepInput([frame]))
    try:
        assert model._attention_forms is not None
        record = understanding.sentence_records[0]
        owner = model._concept_owner()
        lo, hi = owner.where_registry.slices["scene"]
        where = record.open_field.where[0]
        places = (where[:, 0] >= lo) & (where[:, 1] <= hi) & (where[:, 1] - where[:, 0] == 1)
        assert int(places.sum()) == objects
        # The idea STM holds of the scene, after the walk.
        assert record.scene_idea is not None and bool(record.scene_idea[0].any())
        # What is understood is the opening's readings at their places.
        field = record.understanding_field
        assert field.where.shape[1] >= objects and bool(field.evidence.ne(0).any())
    finally:
        model.End()
        model.flush_word_buffers()
        model.dispatch_soft_reset()
        model.post_tick_compact()
