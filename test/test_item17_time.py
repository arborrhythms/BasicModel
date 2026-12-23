"""Certificate 55: one time of the model, encoded in one place (rule 64)."""
import ast
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from test_cs_sparse_weights import _D  # one percept band: .where and .when

ROOT = Path(__file__).resolve().parents[1]


def _source():
    return {path.name: path.read_text() for path in (ROOT / 'bin').glob('*.py')}


def test_55a_one_clock_and_no_second_counter_is_read_as_time():
    from Memory import LTM0, Ideas
    names = ('model_clock', '_ModelTimeEncoding', '_model_tick', 'when_encoding.t ', 'when_age_scale',
             'age_band', 'age_interval', 'relative_idea', 'next_time')
    for file, text in _source().items():
        for name in names:
            assert name not in text, (file, name)
    # A store names its rows by a count and keeps no clock of its own.
    for store in (LTM0(_D + 4, capacity=2, percept_width=_D), Ideas(12, 2, address_domain='stm-v1', working=True)):
        assert 'names_issued' in dict(store.named_buffers())
        assert not any('clock' in name for name, _ in store.named_buffers())


def test_55b_every_code_of_a_time_comes_from_the_one_encoder():
    from RowTime import encoder
    from Spaces import event_when_encoding
    assert encoder() is encoder()
    assert event_when_encoding(4) is encoder()
    # No encoder of time is made anywhere else: outside the one encoder, the
    # time codecs are constructed only as zero-width carriers and in their
    # own self-tests.
    classes = ('WhenEncoding', 'DocumentWhenEncoding', 'WhenStartDurationEncoding', 'WhenRangeEncoding')
    for file, text in _source().items():
        if file == 'RowTime.py':
            continue
        tree = ast.parse(text)
        for function in ast.walk(tree):
            if not isinstance(function, ast.FunctionDef):
                continue
            for node in ast.walk(function):
                if isinstance(node, ast.Call) and getattr(node.func, 'id', None) in classes:
                    zero = ([k.value.value for k in node.keywords if k.arg == 'n_when'
                             and isinstance(k.value, ast.Constant)] == [0]
                            or [a.value for a in node.args if isinstance(a, ast.Constant)] == [0, 0])
                    assert zero or function.name == 'test', (file, function.name)


def _model(tick=0):
    from clock_fixtures import install
    from RowTime import encoder
    store = SimpleNamespace(when_start=8)
    model = install(SimpleNamespace(symbolSpace=SimpleNamespace(ltm_store=store)), tick)
    return model, encoder()


def test_55c_a_reader_is_given_the_whole_idea_and_no_age_of_it():
    """A concept is opaque: no reader takes its time out to make an age of
    it, and the mixer's bind composes a stream with the time it holds."""
    import RowTime
    from Spaces import ConceptualSpace
    _, clock = _model(40)
    for name in ('compared', 'how_far_back'):
        assert not hasattr(RowTime, name)
    for file, text in _source().items():
        for name in ('compared(', 'how_far_back(', 'score_keys', 'key_age'):
            assert name not in text, (file, name)
    assert not hasattr(ConceptualSpace, '_bind_read')
    value = torch.cat((torch.ones(1, 2, 10), clock.encode(torch.tensor([[33, 40]]))), -1)
    sub = SimpleNamespace(is_empty=lambda: False, materialize=lambda: value,
                          nWhat=6, nWhere=4, nWhen=4, whenEncoding=clock)
    content, _, stored = ConceptualSpace._bind_demux(sub, 14)
    torch.testing.assert_close(content, value, rtol=0, atol=0)
    torch.testing.assert_close(stored, value, rtol=0, atol=0)


@pytest.mark.parametrize('sigma_pi', (False, True), ids=('linear', 'sigma_pi'))
def test_55c_the_expectation_predictor_is_given_whole_keys_and_no_time_beside_them(monkeypatch, sigma_pi):
    """The predictor's keys and context reach it as they are held, whatever
    the present, and it has no input of time beside them. A checkpoint
    that had four such inputs loads without them."""
    from Layers import SymbolExpectation
    from Memory import LTM0
    from architecture import WHERE_WIRES, WHEN_WIRES
    from util import TheXMLConfig
    get = TheXMLConfig.get
    monkeypatch.setattr(TheXMLConfig, 'get', lambda key, *args, **kwargs: (
        sigma_pi if key == 'architecture.sigmaPiPredictors' else get(key, *args, **kwargs)))
    clock = _model(0)[1]
    percept = 4 + WHERE_WIRES + WHEN_WIRES
    width = percept + 4
    predictor = SymbolExpectation(n_symbols=4, max_depth=8, n_dim=width, concept_dim=width, batch=1)
    store = LTM0(width, capacity=8, percept_width=percept)
    predictor._ltm_store = store
    present = [7]
    store._model_present = lambda: present[0]
    keys = torch.rand(1, 4, width)
    keys[..., store.when_start:store.when_start + 4] = clock.encode(torch.tensor([1, 2, 3, 4])).float()
    context, source = torch.rand(1, 2 * width), torch.rand(1, 4, 2)
    scores = []
    for tick in (7, 19):
        present[0] = tick
        given = predictor._prediction_inputs((keys, context, source))
        assert len(given) == 3
        for value, held in zip(given, (keys, context, source)):
            torch.testing.assert_close(value, held, rtol=0, atol=0)
        scores.append(predictor.word_predictor(*given).detach())
    torch.testing.assert_close(scores[0], scores[1], rtol=0, atol=0)
    assert predictor.word_predictor.use_sigma_pi == sigma_pi
    if sigma_pi:
        assert predictor.word_predictor.context.inputs == 4 * width
        # The checkpoint with four more inputs is the linear layer's.
        return
    first = predictor.word_predictor.context[0]
    assert first.in_features == 4 * width
    old = predictor.state_dict()
    name = next(key for key in old if key.endswith('context.0.weight'))
    kept = old[name].clone()
    old[name] = torch.cat((kept, torch.ones(len(kept), 4)), -1)
    predictor.load_state_dict(old, strict=True)
    torch.testing.assert_close(first.weight, kept, rtol=0, atol=0)


def test_55d_no_learned_reader_is_given_a_count_of_ticks():
    texts = _source()
    # The reference policy reads how far back a mention lies as a code, and
    # no rank of recency.
    close = texts['ReferenceClose.py']
    assert 'recency' not in close.split('def score_order')[1].split('def continuity')[0]
    assert "gap = encoder().encode(" in close
    # A question's context: no normalized position and no raw count.
    models = texts['Models.py']
    context = models.split('def _what_grammar_context')[1].split('def choose_what_slot')[0]
    assert '/ extent' not in context and 'memory_scalar' not in context


def test_55d_a_question_context_gives_its_quantities_as_codes():
    from Models import BasicModel
    from Spaces import WhereEncoding
    from What import What
    ladder = WhereEncoding(8, 4, 0)
    model = SimpleNamespace(_what_memory=lambda: SimpleNamespace(what_context=lambda question, b: dict(
        temporal=question.context_values(), input_mask=(1, 1, 1), output_mask=(1,),
        input_representations=(), output_representations=(), open_depth=2, parity=True,
        closure_pressure=0.)),
        _what_where_encoder=lambda split: ladder,
        _what_representation_summary=lambda value, device, dtype: torch.zeros(4, device=device, dtype=dtype),
        _question_coordinates=BasicModel._question_coordinates)
    rows, _ = BasicModel._what_grammar_context(model, (What.past(5, offset=-2),),
                                               device=torch.get_default_device(), dtype=torch.float32)
    codes = rows[0, 5:33].reshape(7, 4)
    expected = ladder.encode(torch.tensor([-2., 5., 3., 3., 1., 2., 0.])).float()
    torch.testing.assert_close(codes, expected)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason='needs the MPS device')
def test_55d_a_question_context_runs_on_mps():
    from Models import BasicModel
    from Spaces import WhereEncoding
    from What import What
    mps = torch.device('mps')
    ladder = WhereEncoding(8, 4, 0)
    model = SimpleNamespace(_what_memory=lambda: SimpleNamespace(what_context=lambda question, b: dict(
        temporal=question.context_values(), input_mask=(1, 1, 1), output_mask=(1,),
        input_representations=(), output_representations=(), open_depth=2, parity=True,
        closure_pressure=0.)),
        _what_where_encoder=lambda split: ladder,
        _what_representation_summary=lambda value, device, dtype: torch.zeros(4, device=device, dtype=dtype),
        _question_coordinates=BasicModel._question_coordinates)
    rows, _ = BasicModel._what_grammar_context(model, (What.past(5, offset=-2),), device=mps, dtype=torch.float32)
    assert rows.device.type == 'mps'
    expected = ladder.encode(torch.tensor([-2., 5., 3., 3., 1., 2., 0.])).float()
    torch.testing.assert_close(rows[0, 5:33].reshape(7, 4).cpu(), expected.cpu())


def test_55e_a_row_promoted_to_a_concept_keeps_the_time_its_idea_holds():
    """The store writes no time over the idea, so what is promoted is the
    time the idea was given and not the present of its write."""
    from Memory import LTM0
    from MemoryConsolidation import _content
    from RowTime import encoder
    store = LTM0(_D + 4, capacity=2, percept_width=_D)
    store._model_present = lambda: 9
    idea = torch.ones(_D + 4)
    idea[_D - 4:_D] = encoder().encode(4)
    row = store.append_idea(idea)
    torch.testing.assert_close(_content(store, row)[_D - 4:_D], encoder().encode(4).float(), rtol=0, atol=0)


def test_55f_the_code_on_the_model_follows_every_advance_of_the_clock():
    from RowTime import encoder
    model, clock = _model(0)
    for _ in range(5):
        tick = model._advance_when_time()
        assert tick == int(model.when_time)
        torch.testing.assert_close(model.present_code(), clock.encode(model.when_time).float())
    model.set_present(1_000_003)
    torch.testing.assert_close(model.present_code(), encoder().encode(1_000_003).float())
