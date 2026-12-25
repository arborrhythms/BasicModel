"""Item 1.4: text and intensity, in and out (plan §9.8, §9.18).

Four keys in ``data/model.xml`` (``architecture.inputText``,
``inputIntensity``, ``outputText``, ``outputIntensity``) say which kinds a
model reads and answers, in any combination; each is 1 by default. A kind
whose key is 0 is absent, not refused: words are read as no words, a scene
or a value beside the words is not kept, a numeric input is read as no
light; an answer has no bytes without ``outputText`` (its values alone,
``Output.values_only``) and no values without ``outputIntensity`` (the
output has no readout, and what it reads is zeros). A kind asked of an
answer that does not hold it is scored against nothing.

The models are the text model of the echo test with the scene's box
(``test_item16_scene_field.scene_model``), and the numeric stem of
``data/MM_xor.xml``. Each test prints what it measured.
"""
import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("BASICMODEL_DEVICE", "cpu")

import torch

#: The word, and a pixel of the scene whose intensity is 50 steps of 255.
WORD, PIXEL = 'two', [3, 2, 0, 50]
#: The pixel's value as an answer.
LEVEL = PIXEL[3] / 255.
KEYS = ('inputText', 'inputIntensity', 'outputText', 'outputIntensity')
#: Words and the intensity each is answered with, and the rounds of teaching.
LEVELS, ROUNDS = {'one': .25, 'two': .75}, 32


#: The echo model's operators with the motor output: ``act`` takes the
#: tree's oldest entry to the motor field and emits it. Spoken
#: output requires an act emission (a6802ab33b; Alec, 2026-12-07: "if act()
#: is not voluntary chosen, no action happens").
SPOKEN = '* done enqueue act'


def scene_model(tmp_path, monkeypatch, rules=None, **keys):
    """The echo test's text model with the scene's box and the keys given;
    ``rules``, the operators that run (``SPOKEN`` for a model whose answers
    are spoken)."""
    from test_item17_echo import echo_model
    from test_item16_scene import _declared_shape
    from reading_fixtures import use_eager_reading
    model = echo_model(tmp_path, monkeypatch, rules=rules,
                       architecture_overrides=dict(sceneShape=_declared_shape(), **keys))
    use_eager_reading(monkeypatch)
    return model


def own(tmp_path, key):
    """A directory of its own for each model a test builds."""
    path = tmp_path / str(key)
    path.mkdir()
    return path


def asked(model, monkeypatch, row, answer, *, train=True):
    """``row`` read once with ``answer`` its supervised answer; the answer
    made (``_last_answer_construction``) and the answer's cost. Where the
    model has the motor output, the reading is supplied its looks, the
    enqueue of each unit, then ``act``."""
    from test_item14_meta_concept import answered
    from test_item14_tree_operators import supplied
    costs = []
    cost = model._output_target_cost

    def scored(construction, values):
        value = cost(construction, values)
        costs.append(value)
        return value
    with monkeypatch.context() as reading:
        reading.setattr(model, '_output_target_cost', scored)
        if bool(model.attention.control.motor_output_enabled()):
            supplied(model, reading, ['act'])
        answered(model, monkeypatch, row, answer, train=train)
    return model._last_answer_construction, costs


def values_of(model, construction):
    from Output import intensity
    return intensity(model, construction).detach().reshape(-1)


def word_row(word=WORD):
    return dict(text=word, scene=None)


def pixel_row():
    return dict(text='', scene=[PIXEL])


def read_in(model, monkeypatch, row):
    """Which ranges of the ``.where`` the opening's field holds readings
    in, for ``row`` read once: ``text`` and ``scene``."""
    from test_item16_scene_field import Opening, present
    opening = Opening(monkeypatch)
    present(model, [row])
    field = opening.seen[0]['field']
    starts = field.where[..., 0].reshape(-1)
    spans = field.where[..., 1].reshape(-1) > starts
    return {name: bool(((starts >= lo) & (starts < hi) & spans).any())
            for name, (lo, hi) in model.where_registry.slices.items() if name in ('text', 'scene')}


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


def test_input_text(tmp_path, monkeypatch):
    """``inputText``: with 1 a word beside a pixel is read into the field's
    text range; with 0 the row is read as no words, and the field holds the
    pixel alone."""
    row = dict(text=WORD, scene=[PIXEL])
    got = {}
    for key in (1, 0):
        model = scene_model(own(tmp_path, key), monkeypatch, inputText=key)
        try:
            model.inputSpace.prepInput([row])
            got[key] = (model.inputSpace._last_sentences, read_in(model, monkeypatch, row))
        finally:
            model.End()
    print('inputText 1:', got[1], '| inputText 0:', got[0])
    assert got[1][0] == [WORD] and got[1][1] == dict(text=True, scene=True)
    assert got[0][0] == [''] and got[0][1] == dict(text=False, scene=True)


def test_input_intensity(tmp_path, monkeypatch):
    """``inputIntensity``: with 1 a pixel beside the words is read into the
    scene's range; with 0 no scene is kept, and the field holds nothing
    there."""
    got = {}
    for key in (1, 0):
        model = scene_model(own(tmp_path, key), monkeypatch, inputIntensity=key)
        try:
            model.inputSpace.prepInput([dict(text=WORD, scene=[PIXEL])])
            scenes = model.inputSpace._scenes
            got[key] = (scenes, read_in(model, monkeypatch, dict(text=WORD, scene=[PIXEL])))
        finally:
            model.End()
    print('inputIntensity 1:', got[1], '| inputIntensity 0:', got[0])
    assert got[1][0][0] is not None and got[1][1] == dict(text=True, scene=True)
    assert got[0][0] == [None] and got[0][1] == dict(text=True, scene=False)


def test_output_intensity(tmp_path, monkeypatch):
    """``outputIntensity``: with 1 an intensity asked of a word is read
    from the field by the output's readout and its error reaches the
    readout; with 0 the output has no readout, the answer's values are
    zeros, and the error is that of zeros, reaching nothing."""
    got = {}
    for key in (1, 0):
        model = scene_model(own(tmp_path, key), monkeypatch, SPOKEN, outputIntensity=key)
        try:
            # The word is known before it is asked: its reading leaves a
            # leaf on the tree for ``act`` to take and emit.
            from test_item16_scene_field import known
            known(model, [word_row()])
            from reading_fixtures import say_the_present_unit
            say_the_present_unit(model)
            readout = model.outputSpace.field_readout
            before = None if readout is None else [p.detach().clone() for p in readout.parameters()]
            construction, costs = asked(model, monkeypatch, word_row(), torch.tensor([[LEVEL]]))
            moved = (None if readout is None else
                     sum(float((p.detach() - q).abs().sum()) for p, q in zip(readout.parameters(), before)))
            got[key] = dict(readout=readout is not None, values=values_of(model, construction).tolist(),
                            costs=[float(c.detach()) for c in costs],
                            moved=moved,
                            bytes=construction.byte_amounts is not None)
        finally:
            model.End()
    print('outputIntensity 1:', got[1], '| outputIntensity 0:', got[0])
    # The error reaches the readout by the session's local update: training
    # by autograd is retired (4011121613), so no cost holds a graph.
    assert got[1]['readout'] and got[1]['moved'] > 0
    assert not got[0]['readout'] and got[0]['values'] == [0.]
    assert got[0]['costs'] and all(abs(c - LEVEL ** 2) < 1e-6 for c in got[0]['costs'])
    # The text answer is made either way.
    assert got[1]['bytes'] and got[0]['bytes']


def test_output_text(tmp_path, monkeypatch):
    """``outputText``: with 1 the answer's bytes are made and a word asked
    is scored on them; with 0 no bytes are made, the answer is its values
    alone and says no words, and a word asked is scored against nothing
    put back."""
    got = {}
    for key in (1, 0):
        model = scene_model(own(tmp_path, key), monkeypatch, outputText=key)
        try:
            construction, costs = asked(model, monkeypatch, word_row(), WORD)
            got[key] = dict(bytes=construction.byte_amounts is not None, texts=construction.texts,
                            made=construction.trace[-1]['operation'],
                            costs=[float(c.detach()) for c in costs],
                            field=construction.answer_field is not None)
        finally:
            model.End()
    print('outputText 1:', got[1], '| outputText 0:', got[0])
    assert got[1]['bytes'] and got[1]['costs']
    assert not got[0]['bytes'] and got[0]['made'] == 'output:values' and got[0]['texts'] == ('',)
    assert got[0]['field'] and got[0]['costs'] and all(c == got[0]['costs'][0] for c in got[0]['costs'])


def test_a_text_model_answers_an_intensity(tmp_path, monkeypatch):
    """A model that reads text and answers intensities only (``inputText``
    and ``outputIntensity`` 1, the other two 0) is taught two words, each
    answered with its own intensity; the answers are values read from the
    field, and their error falls."""
    model = scene_model(tmp_path, monkeypatch, SPOKEN, inputIntensity=0, outputText=0)
    try:
        from test_item16_scene_field import known
        for word in LEVELS:
            known(model, [word_row(word)])
        history = []
        for _ in range(ROUNDS):
            said = {}
            for word, level in LEVELS.items():
                construction, costs = asked(model, monkeypatch, word_row(word), torch.tensor([[level]]))
                assert construction.trace[-1]['operation'] == 'output:values'
                said[word] = (float(values_of(model, construction)[0]), float(costs[-1].detach()))
            history.append(said)
        first, last = (sum(cost for _, cost in said.values()) for said in (history[0], history[-1]))
        print('asked', LEVELS, '| first round', history[0], '| last round', history[-1])
    finally:
        model.End()
    assert last < first


def test_all_four_a_word_and_an_intensity_together(tmp_path, monkeypatch):
    """With the four keys on: a row with a word and a pixel reads both into
    the one field, each at its place (the text range and the scene's); the
    word may be asked an intensity and the pixel a word, each scored."""
    model = scene_model(tmp_path, monkeypatch)
    try:
        construction, costs = asked(model, monkeypatch, dict(text=WORD, scene=[PIXEL]), torch.tensor([[LEVEL]]))
        ranges = read_in(model, monkeypatch, dict(text=WORD, scene=[PIXEL]))
        print('both: readings in', ranges, 'value cost', [c.detach().tolist() for c in costs])
        assert ranges == dict(text=True, scene=True)
        assert construction.answer_field is not None and construction.byte_amounts is not None and costs
        _, word_costs = asked(model, monkeypatch, pixel_row(), WORD)
        print('the pixel answered with a word: costs', [c.detach().tolist() for c in word_costs])
        assert word_costs
    finally:
        model.End()


def test_the_numeric_stem(tmp_path):
    """The numeric stem with the defaults reads and answers intensities;
    with ``inputIntensity`` 0 it reads no light, and with
    ``outputIntensity`` 0 its output has no readout and answers zeros."""
    from test_mm_xor import _fresh_model, _variant_config
    got = {}
    for name, keys in (('defaults', ''), ('inputIntensity 0', '<inputIntensity>0</inputIntensity>'),
                       ('outputIntensity 0', '<outputIntensity>0</outputIntensity>')):
        path = _variant_config([('<architecture>', f'<architecture>\n    {keys}')])
        try:
            model, _, data = _fresh_model(path)
            try:
                assert model.numeric_percepts is not None
                with torch.no_grad():
                    source = model.inputSpace.prepInput(data.test_input[:2])
                    read = [source.reshape(-1).abs().sum().item()]
                    understood = model.understand(source)
                got[name] = dict(read=read, readout=model.outputSpace.field_readout is not None,
                                 answers=understood.execution[2].reshape(-1).tolist())
            finally:
                model.End()
        finally:
            os.unlink(path)
    print('the numeric stem:', got)
    assert got['defaults']['readout'] and got['inputIntensity 0']['readout']
    assert got['inputIntensity 0']['read'] == [0.]
    assert not got['outputIntensity 0']['readout'] and got['outputIntensity 0']['answers'] == [0., 0.]
