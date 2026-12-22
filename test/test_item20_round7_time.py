"""One sentence/thought clock, reversible epochs, and clock-independent reads."""
from types import SimpleNamespace
import copy

import pytest
import torch

from RowTime import encoder, HORIZON


def native(tmp_path, monkeypatch, *, rules=None, episodic_concepts=None):
    from test_compiled_word_chunk import _tiny_canonical_model
    import util
    monkeypatch.setattr(util, 'TheCompileBackend', 'none')
    model = _tiny_canonical_model(tmp_path, monkeypatch, word_buckets='8',
        input_width=32, concept_rows=64, episodic_concepts=episodic_concepts,
        language_overrides=None if rules is None else {'rulesAvailable': rules},
        training_overrides={'reconstructionPlacement': 'eager'},
        architecture_overrides={'ltmConsolidation': True, 'answerSynthesis': False})
    model._tensor_peer_while_eager = True
    model.inputSpace.data.has_supervised_outputs = False
    return model


@pytest.mark.usefixtures('taught_models')
def test_sentences_tick_before_perception_on_one_ladder(tmp_path, monkeypatch):
    import SentenceTraining
    from PrependedSymbols import word_view
    model = native(tmp_path, monkeypatch)
    entries = []
    begin = SentenceTraining.begin_sentence
    def capture(owner):
        sid = max(owner._sentence_ticks)
        tick = owner._sentence_ticks[sid]
        assert tick == owner.present()
        # A delimiter is read but names no symbol, so its symbol band holds
        # no time: the words of the sentence are those that are none.
        delimiters = owner.perceptualSpace._forward_input['unit_delimiters']
        selected = owner.inputSpace._word_active_mask & ~delimiters
        assert selected.any()
        decoded = owner.when_encoding.decode_index(word_view(owner.inputSpace, 'symbol_when'))
        assert (decoded[selected] == tick).all()
        entries.append((sid, tick))
        return begin(owner)
    monkeypatch.setattr(SentenceTraining, 'begin_sentence', capture)
    try:
        # MTM nominates a form on recurrence (sigma-pi §21, rule 20).
        from nomination_fixtures import nominated_forms
        nominated_forms(model, ['alpha beta'])
        source0 = model.inputSpace.prepInput(['alpha beta', 'beta alpha'])
        with torch.no_grad():
            model.runBatch(train=False, batchSize=2,
                batch_override=(source0, torch.empty(2, 0)))
        assert (model._sentence_open_fields[0].when[..., 0] == entries[-1][1]).all()
        model.flush_word_buffers()
        model.dispatch_sentence_soft_reset([False, True])
        model.dispatch_per_row_reset([False, True])
        model.dispatch_soft_reset()
        model.post_tick_compact()
        source1 = model.inputSpace.prepInput(['beta alpha', ''])
        with torch.no_grad():
            model.runBatch(train=False, batchSize=2,
                batch_override=(source1, torch.empty(2, 0)))
        assert (model._sentence_open_fields[0].when[..., 0] == entries[-1][1]).all()
        assert [sid for sid, _ in entries] == [0, 0]
        assert entries[1][1] > entries[0][1] > 0
    finally:
        model.End()


def test_thought_deposits_take_unique_nonempty_model_ticks_and_updates_keep_them():
    from clock_fixtures import install
    from Memory import ShortTermMemory
    from Meaning import ConceptualMeaning
    from ThoughtChunks import put
    from ThoughtReferences import bindings
    model = install(SimpleNamespace())
    stm = ShortTermMemory(batch=1, capacity=4, concept_dim=8)
    object.__setattr__(stm, '_time_owner', lambda: model)
    value = ConceptualMeaning.from_description(torch.ones(8))
    first = put(stm, value)
    one = bindings(first)['_chunk_when']
    second = put(stm, value)
    two = bindings(second)['_chunk_when']
    assert one != two and any(one) and any(two)
    assert [int(encoder().decode_index(torch.tensor(band))) for band in (one, two)] == [1, 2]
    put(stm, first, when=one, existing=True)
    assert model.present() == 2 and not hasattr(stm, '_thought_clock')




def test_word_order_survives_the_full_clock_horizon():
    from RowTime import subintervals
    for tick in (0, 25, 50, 100, 200, 400, 777, 1500, 3000, HORIZON):
        # Float64 intervals preserve the subdivisions even at the ladder's
        # largest tick, a stronger bound than any permitted default epoch.
        count = 256
        rank = torch.arange(count, dtype=torch.float64)
        intervals = subintervals(torch.full((count,), tick, dtype=torch.long), rank, torch.tensor(count))
        assert torch.equal(((intervals[:, 0] - tick) * count).long(), rank.long())


@pytest.mark.parametrize('device', ('cpu', 'mps'))
def test_word_subintervals_preserve_order_on_the_native_device(device):
    from RowTime import subintervals
    if device == 'mps' and not torch.backends.mps.is_available():
        pytest.skip('Metal is unavailable')
    rank = torch.arange(256, device=device)
    intervals = subintervals(torch.full_like(rank, HORIZON), rank, torch.tensor(256, device=device))
    # Each word's end is a distinct time, later than the one before: no two collapse.
    ends = intervals[:, 1]
    assert torch.unique(ends).shape[0] == 256 and bool((ends[1:] > ends[:-1]).all())


@pytest.mark.learning_certificate
def test_trained_numeric_answers_do_not_move_at_nine_clock_offsets(tmp_path):
    """One ordinary fit; replay its weights without selecting a random draw.
    Each offset replays the same state: the weights and what the unit delay
    kept one step back, which a learned where weight makes depend on the
    weights it was read under. The fit is the model's local one (the
    autograd trainer is retired, 4011121613), held to the same bar."""
    from numeric_xor import fit
    from test_mm_xor import _CONFIG
    rows = []
    def inspect(model, source, target):
        reference = None
        parameters = {name: value.detach().clone() for name, value in model.named_parameters()}
        state = copy.deepcopy(model.state_dict())
        with torch.no_grad():
            for tick in (0, 25, 50, 100, 200, 400, 777, 1500, 3000):
                model.load_state_dict(state)
                model.begin_presentation()
                model.set_present(tick)
                result, _ = model.runBatch(train=False, batchSize=len(source), split='runtime',
                    batch_override=(source, target))
                answers = result.outputPred.detach().clone()
                if reference is None:
                    reference = answers
                torch.testing.assert_close(answers, reference, rtol=0, atol=0)
                rows.append(dict(clock=tick, answers=answers.cpu().tolist(),
                                 maximum_change=float((answers-reference).abs().max())))
        for name, value in model.named_parameters():
            torch.testing.assert_close(value, parameters[name], rtol=0, atol=0)
    model, _, error = fit(_CONFIG)
    try:
        assert error < .20
        source, target = next(iter(model.inputSpace.data.data_loader(split='train', num_streams=4)))
        inspect(model, model.inputSpace.prepInput(source), model.outputSpace.prepOutput(target))
    finally:
        model.End()
        model.symbolSpace.soft_reset()
    import json
    (tmp_path/'trained-clock-answers.json').write_text(json.dumps(rows, indent=2)+'\n')


def test_same_weights_and_sentences_choose_the_same_derivations_at_nine_clock_offsets(tmp_path, monkeypatch):
    """Replay one ordinary initialization; no random draw is selected to pass."""
    initial, reference = None, None
    rows = []
    for tick in (0, 25, 50, 100, 200, 400, 777, 1500, 3000):
        model = native(tmp_path, monkeypatch)
        try:
            if initial is None:
                initial = copy.deepcopy(model.state_dict())
            else:
                model.load_state_dict(initial)
            model.set_present(tick)
            source = model.inputSpace.prepInput(['alpha beta', 'beta alpha'])
            with torch.no_grad():
                model.runBatch(train=False, batchSize=2,
                    batch_override=(source, torch.empty(2, 0)))
            choices = model._reconstruction_stack()._choice_actions.detach().clone()
            if reference is None:
                reference = choices
            assert torch.equal(choices, reference), (tick, choices, reference)
            rows.append(dict(clock=tick, choices=choices.tolist()))
        finally:
            model.End()
            del model
            import gc
            gc.collect()
    import json
    (tmp_path/'clock-derivations.json').write_text(json.dumps(rows, indent=2)+'\n')



