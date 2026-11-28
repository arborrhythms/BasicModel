"""Item 1.4: text and intensity, in and out (plan §9.18).

Four keys in ``data/model.xml`` (``architecture.inputText``,
``inputIntensity``, ``outputText``, ``outputIntensity``) say which kinds a
model reads and answers, in any combination; each is 1 by default, so every
model reads and answers what its stem has, as before. A kind whose key is 0
is refused, with a message that names the key: an input at ``prepInput``,
an answer where it is scored, and at construction a model that would read
nothing or a numeric stem that may not read intensities.

The models are the text model of the echo test with the scene's box
(``test_item16_scene_field.scene_model``), and the numeric stem of
``data/MM_xor.xml``. Each prints what it measured.
"""
import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("BASICMODEL_DEVICE", "cpu")

import pytest
import torch

#: The word, and a pixel of the scene whose intensity is 50 steps of 255.
WORD, PIXEL = 'two', [3, 2, 0, 50]
#: The pixel's value as an answer.
LEVEL = PIXEL[3] / 255.
KEYS = ('inputText', 'inputIntensity', 'outputText', 'outputIntensity')


def scene_model(tmp_path, monkeypatch, **keys):
    """The echo test's text model with the scene's box and the keys given."""
    from test_item17_echo import echo_model
    from test_item16_scene import _declared_shape
    from reading_fixtures import use_eager_reading
    model = echo_model(tmp_path, monkeypatch, architecture_overrides=dict(sceneShape=_declared_shape(), **keys))
    use_eager_reading(monkeypatch)
    return model


def asked(model, monkeypatch, row, answer, *, train=True):
    """``row`` read once with ``answer`` its supervised answer; the answer
    made (``_last_answer_construction``) and the answer's cost."""
    from test_item14_meta_concept import answered
    costs = []
    cost = model._output_target_cost

    def scored(construction, values):
        value = cost(construction, values)
        costs.append(value)
        return value
    monkeypatch.setattr(model, '_output_target_cost', scored)
    try:
        answered(model, monkeypatch, row, answer, train=train)
    finally:
        monkeypatch.setattr(model, '_output_target_cost', cost)
    return model._last_answer_construction, costs


def word_row():
    return dict(text=WORD, scene=None)


def pixel_row():
    return dict(text='', scene=[PIXEL])


def test_the_four_keys_are_on_by_default():
    """``data/model.xml`` gives each of the four keys 1, and the schema
    declares each."""
    from xml.etree import ElementTree
    root = os.path.join(os.path.dirname(__file__), '..', 'data')
    architecture = ElementTree.parse(os.path.join(root, 'model.xml')).getroot().find('architecture')
    values = {key: architecture.findtext(key) for key in KEYS}
    schema = open(os.path.join(root, 'model.xsd'), encoding='utf-8').read()
    print('defaults', values)
    assert values == dict.fromkeys(KEYS, '1')
    assert all(f'name="{key}"' in schema for key in KEYS)


def test_a_model_that_reads_nothing_is_refused(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match='architecture.inputText and architecture.inputIntensity'):
        scene_model(tmp_path, monkeypatch, inputText=0, inputIntensity=0)


def test_the_numeric_stem_alone(tmp_path):
    """The numeric stem reads and answers intensities with the defaults, and
    is refused at construction where it may not read them."""
    from test_mm_xor import _fresh_model, _variant_config
    model, _, data = _fresh_model()
    try:
        assert model.numeric_percepts is not None
        assert model.inputSpace.reads_intensity and model.answers_intensity
        with torch.no_grad():
            understood = model.understand(model.inputSpace.prepInput(data.test_input[:1]))
        print('the numeric stem answers', understood.execution[2].reshape(-1).tolist())
    finally:
        model.End()
    path = _variant_config([('<architecture>', '<architecture>\n    <inputIntensity>0</inputIntensity>')])
    try:
        with pytest.raises(ValueError, match=r'architecture\.inputIntensity is 0'):
            _fresh_model(path)
    finally:
        os.unlink(path)


def test_intensity_in_and_out_alone(tmp_path, monkeypatch):
    """With only ``inputIntensity`` and ``outputIntensity`` on, the text
    model reads a scene, and an answer of values asked of it is scored on
    the field's readout, which the cost reaches; words in and a text answer
    are refused, each naming its key."""
    model = scene_model(tmp_path, monkeypatch, inputText=0, outputText=0)
    try:
        with pytest.raises(ValueError, match=r'architecture\.inputText is 0'):
            model.inputSpace.prepInput([word_row()])
        from test_item16_scene_field import known
        known(model, [pixel_row()])
        readout = model.outputSpace.field_readout
        assert readout is not None
        before = [p.detach().clone() for p in readout.parameters()]
        construction, costs = asked(model, monkeypatch, pixel_row(), torch.tensor([[LEVEL]]))
        moved = sum(float((p.detach() - q).abs().sum()) for p, q in zip(readout.parameters(), before))
        print('intensity alone: costs', [c.detach().tolist() for c in costs], 'readout moved', moved)
        assert construction.answer_field is not None
        assert costs and all(torch.isfinite(c).all() for c in costs)
        assert moved > 0
        with pytest.raises(ValueError, match=r'architecture\.outputText is 0'):
            model._refuse_answer_kinds([WORD])
    finally:
        model.End()


def test_text_in_and_out_alone(tmp_path, monkeypatch):
    """With only ``inputText`` and ``outputText`` on, the text model reads
    and answers words; a scene in and an answer of values are refused,
    each naming its key, and no answer carries a field for values."""
    model = scene_model(tmp_path, monkeypatch, inputIntensity=0, outputIntensity=0)
    try:
        with pytest.raises(ValueError, match=r'architecture\.inputIntensity is 0'):
            model.inputSpace.prepInput([pixel_row()])
        construction, costs = asked(model, monkeypatch, word_row(), WORD)
        print('text alone: costs', [c.detach().tolist() for c in costs], 'said', construction.texts)
        assert construction.answer_field is None
        assert costs
        with pytest.raises(ValueError, match=r'architecture\.outputIntensity is 0'):
            asked(model, monkeypatch, word_row(), torch.tensor([[LEVEL]]))
    finally:
        model.End()


def test_all_four_a_word_and_an_intensity_together(tmp_path, monkeypatch):
    """With the four keys on: a row with a word and a pixel reads both into
    the one field, each at its place (the text range and the scene's); the
    word may be asked an intensity and the pixel a word, each scored."""
    from test_item16_scene_field import Opening
    model = scene_model(tmp_path, monkeypatch)
    try:
        opening = Opening(monkeypatch)
        construction, costs = asked(model, monkeypatch, dict(text=WORD, scene=[PIXEL]), torch.tensor([[LEVEL]]))
        registry = model.where_registry
        field = opening.seen[0]['field']
        starts = field.where[..., 0].reshape(-1)
        spans = field.where[..., 1].reshape(-1) > starts
        ranges = {name: bool(((starts >= lo) & (starts < hi) & spans).any())
                  for name, (lo, hi) in registry.slices.items() if name in ('text', 'scene')}
        print('both: readings in', ranges, 'value cost', [c.detach().tolist() for c in costs])
        assert ranges == dict(text=True, scene=True)
        assert construction.answer_field is not None and costs
        _, word_costs = asked(model, monkeypatch, pixel_row(), WORD)
        print('the pixel answered with a word: costs', [c.detach().tolist() for c in word_costs])
        assert word_costs
    finally:
        model.End()
