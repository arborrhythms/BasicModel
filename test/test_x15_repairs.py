"""CPU regressions for the large-batch and delimiter reading paths."""
from types import SimpleNamespace

import pytest
import torch


@pytest.mark.parametrize("bf16", [False, True])
@pytest.mark.parametrize("batch", [1, 4, 8])
def test_occurrence_credit_replays_forward_sigma_after_new_word(bf16, batch, monkeypatch):
    import torch.utils.checkpoint as cp
    from LookForecast import OccurrenceCredit
    from test_open_attend import _cs, _mint_row, wire_percepts

    cs = _cs(nS=64, order=2)
    field = torch.zeros(cs.nVectors, batch, 1, 2)
    row = _mint_row(cs, 0, 9001)
    sigma = wire_percepts(cs, row, 0)
    sigma.set_w(sigma.find(row, 0), 1.)
    field[row, :, 0, 0] = .35
    credit = OccurrenceCredit.__new__(OccurrenceCredit)
    credit.owner, credit.choose_extent = cs, False
    credit.bank = SimpleNamespace(rows=(0, 1), row_ids=torch.arange(2),
        span=torch.zeros(batch, 1, 2), registry=None, place_axes=None, table=None)
    request = torch.rand(cs.nVectors, batch, 2, requires_grad=True)
    calls = []
    checkpoint = cp.checkpoint

    def observe(fn, *args, **kwargs):
        def replay(*inputs):
            calls.append(True)
            return fn(*inputs)
        return checkpoint(replay, *args, **kwargs)

    monkeypatch.setattr(cp, 'checkpoint', observe)
    cs._checkpoint_occurrence_credit = False
    with torch.autocast('cpu', dtype=torch.bfloat16, enabled=bf16):
        expected = credit.forecast(request, field)
    gradient, = torch.autograd.grad(expected.sum(), request)
    assert gradient.abs().sum() > 0
    assert not calls
    cs._checkpoint_occurrence_credit = True
    with torch.autocast('cpu', dtype=torch.bfloat16, enabled=bf16):
        actual = credit.forecast(request, field)
    assert len(calls) == 1
    # A later sentence admits another word before the first backward.
    new_row = _mint_row(cs, 0, 9002)
    wire_percepts(cs, new_row, 1)
    sigma.set_w(sigma.find(row, 0), .5)
    replayed, = torch.autograd.grad(actual.sum(), request)
    assert len(calls) == 2
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(replayed, gradient, rtol=0, atol=0)


def test_profile_batch_after_steady_sentence_preserves_only_live_objectives():
    import cProfile
    from Layers import Error
    from Models import BasicModel
    model = SimpleNamespace(errors=Error(), _single_sentence_steps=0, _sentence_reader_updates=0)
    x = torch.tensor(2., requires_grad=True)
    assert BasicModel._batch_objective(model, x, x).requires_grad

    def batch(reader):
        model.errors.reset()
        model._sentence_reader_updates = reader
        loss = x.square()
        loss.backward()
        model._single_sentence_steps = 1
        model.errors.add('output', loss, category='prediction', trained=False)
        report = BasicModel._batch_objective(model, x.detach(), loss)
        assert not report.requires_grad
        assert report.item() == x.item()

    batch(1)
    cProfile.Profile().runcall(batch, 0)
    assert x.grad.item() == 8.
    model.errors.add('late', x.square(), category='prediction')
    assert BasicModel._batch_objective(model, x.detach(), x.detach()).requires_grad


def test_text_adapter_recognizes_a_recurrent_delimiter(monkeypatch):
    import ModelAttention
    from Memory import ShortTermMemory
    active = torch.ones(1, 3, dtype=torch.bool)
    fields = dict(word_texts=[['a', ' ', 'b']], word_intervals=[[(0, 1), (1, 2), (2, 3)]],
                  unit_delimiters=torch.tensor([[False, True, False]]))
    words = {'a': 20, 'b': 21}
    from Definitions import form_key
    # b6ee83f84e hands word_for_form the unit's raw bytes; the reader keys forms by form_key.
    owner = SimpleNamespace(interpret=SimpleNamespace(word_for_form=lambda form: words.get(form_key(form))))
    model = SimpleNamespace(inputSpace=SimpleNamespace(_word_active_mask=active,
        _ar_embedded_N=torch.zeros(1, 3, 4)), perceptualSpace=SimpleNamespace(_forward_input=fields),
        attention_budget=4, _concept_owner=lambda: owner, _stm_reducer=lambda: SimpleNamespace(d_model=4),
        conceptualSpace=owner, _sentence_ends=True, environment=SimpleNamespace(grammar_phases=None))
    monkeypatch.setattr(ModelAttention, 'stage_percept_expectation', lambda *args: None)
    monkeypatch.setattr(ModelAttention, 'native_word_poles', lambda *args: torch.zeros(1, 3, 2))
    monkeypatch.setattr(ShortTermMemory, 'reserve_look_history', lambda *args: None)
    ModelAttention.stage_input(model)
    assert model._attention_word_concepts.tolist() == [[20, -1, 21]]
    words[' '] = 22
    ModelAttention.stage_input(model)
    assert model._attention_word_concepts.tolist() == [[20, 22, 21]]


@pytest.mark.parametrize("order, expected", [
    ((0, 1, 2), ((), (32,), (), ())),
    ((2, 1, 0), ((), (32,), (), ())),
    ((1, 2, 0), ((32,), (), (), ())),
    ((0, 2, 1), ((), (), (32,), ())),
    ((0, 2), ((), (32,), ())),
])
def test_delimiter_follows_its_leaf_in_surface_and_ltm_pairs(order, expected):
    from Memory import OCCURRENCE, RELATION
    from ParseForest import ParseForest
    lang = SimpleNamespace(_compose_binary_rules=(), _compose_unary_rules=())
    leaves = [(OCCURRENCE, unit) for unit in order]
    forest = ParseForest(None, [(0, 0, i) for i in range(len(order))], order,
                         (), leaves, (), lang, runs=[(), (32,), (), ()])
    assert (forest.before, *forest.between_roots, forest.after) == expected
    pairs = [(leaves[0], leaves[1])]
    if len(order) == 3:
        pairs.append(((RELATION, 0), leaves[2]))
    assert forest.pair_runs(pairs, {i: i for i in order}) == list(expected[1:-1])


def test_profile_epoch_after_steady_input_only_epoch(tmp_path, eager_reading):
    import cProfile
    from Models import BaseModel
    from data import TheData
    from test_one_backward import native_config

    TheData.processLM({split: dict(text=['This.', 'That.'] if split == 'train' else [], label=[])
                      for split in ('train', 'validation', 'test')})
    model = BaseModel.from_config(str(native_config(tmp_path)), data=TheData)[0]
    try:
        options = dict(optimizer=model.getOptimizer(lr=.001), batchSize=1, split='train', max_batches=1)
        model.runEpoch(**options)
        assert model._single_sentence_steps == 1
        cProfile.Profile().runcall(model.runEpoch, **options)
        assert model._single_sentence_steps == 1
        assert model._sentence_reader_updates == 0
    finally:
        model.End()
