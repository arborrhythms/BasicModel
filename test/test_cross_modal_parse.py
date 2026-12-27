"""A scene's place as a leaf of the parse beside words.

A leaf of the parse is named by its reading: a word's, or beyond the words
a place of the scene (``Models.direct_leaf``, ``ParseForest``). Only where
it lies tells the two apart. A row said words and shown a scene deposits
its attended place in STM with the words, an operator may take it as an
operand, and the sentence closes and is kept with it.
"""
from pathlib import Path
from unittest.mock import patch

import pytest
import torch

import ParseForest as forests
from data import Data
from Models import BaseModel
from sensory_fixtures import charted_lessons

CONFIG = str(Path(__file__).resolve().parents[1] / "data" / "MM_early.xml")


@pytest.fixture
def parses(monkeypatch):
    """Every parse the close builds, as it built it, with how many of its
    readings were words' (``built.words``, set by the test, says so)."""
    class Built(list):
        words = None

    built = Built()
    init = forests.ParseForest.__init__

    def record(self, *args, **kwargs):
        init(self, *args, **kwargs)
        self.said = built.words()
        built.append(self)

    monkeypatch.setattr(forests.ParseForest, '__init__', record)
    return built


def _leaves(parse):
    """The parse's leaves by action, each with its reading."""
    return {at: parse.units[word] for at, (kind, _, word) in enumerate(parse.steps) if kind == 0}


def test_an_operator_takes_a_place_of_the_scene_as_its_operand(tmp_path, monkeypatch, eager_reading, parses):
    from test_compiled_word_chunk import _tiny_canonical_model
    model = _tiny_canonical_model(tmp_path, monkeypatch, batch_size=1)
    model._tensor_peer_while_eager = True
    lesson = charted_lessons()
    parses.words = lambda: int(model.inputSpace._word_active_mask.shape[1])
    model.eval()
    try:
        question = lesson['recognition_question']
        model.forward(model.inputSpace.prepInput([dict(text=question, scalar=lesson['lessons'][0]['scalar'])]))
        words = int(model.inputSpace._word_active_mask[0].sum())
        assert parses, 'the sentence closed with a parse'
        composed = []
        for parse in parses:
            leaves = _leaves(parse)
            # Each leaf has one address, and a word's is among the words.
            assert len(set(leaves.values())) == len(leaves)
            spatial = {at for at, reading in leaves.items() if reading >= words}
            said = set(leaves) - spatial
            for at, operands in enumerate(parse.operands):
                if spatial & set(operands):
                    composed.append((parse, at, operands, said))
        assert composed, 'an operator took the place of the scene as an operand'
        parse, at, operands, said = composed[0]
        # Beside a word, under one operator, which is the parent of both.
        assert said & set(operands)
        assert all(parse.parents[child] == at for child in operands)
        # The place stands in no run of delimiters; the words keep theirs.
        assert set(parse.spoken) == {parse.units[parse.steps[leaf][2]] for leaf in said}
        assert parse.forest
    finally:
        model.End()


def test_words_and_a_scene_close_and_are_kept_with_the_place_as_a_leaf(parses):
    from pretrain_to_age import teach
    from SyntheticMath import Example
    with patch.dict("os.environ", BASIC_AUTOLOAD="0"):
        model, _ = BaseModel.from_config(CONFIG, data=Data())
    try:
        store = model.symbolSpace.ltm_store
        parses.words = lambda: int(model.inputSpace._word_active_mask.shape[1])
        lessons = [Example("paired word and feeling", dict(text="Felix ran", scene=[[8, 10, 0, 64], [24, 20, 0, 192]]), None),
                   Example("paired word and feeling", dict(text="Felix", scalar=64 / 255.), None)]
        before = len(store)
        # Which reading a look takes is not fixed (no seed is): the place is
        # taken beside the words in most presentations, not in each. Teach
        # until one sentence has held it, sixteen rounds at the most.
        for _ in range(16):
            teach(model, lessons, None)
            if any(reading >= parse.said for parse in parses for reading in _leaves(parse).values()):
                break
        assert parses, 'the sentences closed with a parse'
        spatial = 0
        for parse in parses:
            leaves = _leaves(parse)
            assert len(set(leaves.values())) == len(leaves)
            # A reading past the words is a place of the scene.
            beyond = [at for at, reading in leaves.items() if reading >= parse.said]
            assert not set(parse.units[parse.steps[at][2]] for at in beyond) & set(parse.spoken) or parse.runs is None
            spatial += len(beyond)
            for at in beyond:
                # It is a root of the forest or an operand of one of its nodes.
                assert at in parse.roots or parse.parents[at] is not None
        assert spatial, 'a place of the scene was a leaf beside words'
        # The kept sentences were written with it.
        assert len(store) > before
    finally:
        model.End()


def test_text_alone_lays_out_no_reading_past_its_words():
    with patch.dict("os.environ", BASIC_AUTOLOAD="0"):
        model, _ = BaseModel.from_config(CONFIG, data=Data())
    try:
        with torch.no_grad():
            model.understand(model.inputSpace.prepInput([dict(text="Felix ran")]))
        assert not model.inputSpace._imaged
        events = model._reconstruction_stack()._parse_word_events
        assert events.shape[1] == model.inputSpace._word_active_mask.shape[1]
    finally:
        model.End()
