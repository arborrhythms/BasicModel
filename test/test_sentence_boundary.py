"""Raw forward and evaluation share the training sentence boundary."""
import copy
import torch
import pytest


@pytest.mark.usefixtures('taught_models')
@pytest.mark.parametrize('entry', ['forward_train_mode', 'forward_eval_mode', 'batch_eval'])
def test_every_entry_writes_once_with_one_trial_and_no_optimizer(tmp_path, monkeypatch, entry):
    from test_meronomy_ladder import _build_ladder_variant
    import util
    monkeypatch.setattr(util, 'TheCompileBackend', 'none')
    model = _build_ladder_variant(tmp_path, 'single_boundary', [
        ('<architecture>', '<architecture><ltmConsolidation>true</ltmConsolidation>'),
        ('<occurrenceCapacity>8</occurrenceCapacity>', '<occurrenceCapacity>16</occurrenceCapacity>')])
    model._tensor_peer_while_eager = True
    from reading_fixtures import read_in_source_order, take_binary_rules
    read_in_source_order(model, monkeypatch)
    # Only a joined sentence closes a clause; an untaught chooser may end it apart.
    take_binary_rules(model, monkeypatch, operation='sum')
    model.inputSpace.data.has_supervised_outputs = False  # Input/storage probe has no answer target.
    model._chart_compose_per_word = lambda: None
    model._install_unit_span_fn()
    model.reconstruct_in_loop = False
    model.loss.reconstruction_scale = 0.
    def forbidden(*args, **kwargs):
        raise AssertionError('inference invoked the optimizer')
    monkeypatch.setattr(model, '_sentence_train_step', forbidden)
    writes = []
    store = model.symbolSpace.ltm_store
    # Count external source closes. An admitted clause may itself contain
    # several records, including an occurrence and anonymous constituents.
    from reading_fixtures import wrap_ltm_method
    def observed(original, _store):
        def write(clause, **kwargs):
            result = original(clause, **kwargs)
            if kwargs.get('written_rows') is not None:      # a reading's close, not a thought's
                # The source close is a live stream/slot, not a durable document key.
                writes.append((kwargs['stream'], model._open_sentence_slot))
            return result
        return write
    wrap_ltm_method(store, 'write_clause', observed, monkeypatch)
    try:
        # MTM nominates a form on recurrence (sigma-pi §21, rule 20).
        from nomination_fixtures import nominated_sentences; nominated_sentences(model, ['1 plus 2', '3 plus 4'])
        model.train(entry == 'forward_train_mode')
        before = {name: value.detach().clone() for name, value in model.attention.control._tree_layer(2).chooser.named_parameters()}
        for idx, sent in enumerate(('1 plus 2', '3 plus 4')):
            inputs = model.inputSpace.prepInput([sent])
            if entry == 'batch_eval':
                model.runBatch(train=False, batchSize=1, split='runtime',
                               batch_override=(inputs, torch.zeros(1, 1, 0)))
            else:
                model(inputs)
            if idx == 0:
                model.flush_word_buffers()
                model.dispatch_sentence_soft_reset([False])
                model.dispatch_per_row_reset([False])
                model.dispatch_soft_reset()
                model.post_tick_compact()
        assert len(writes) == 2
        assert set(model._sentence_fields) == {0}
        assert all(cost.shape == (1,) for cost in model._sentence_path_costs)
        assert model._open_sentence_slot is None
        assert not model._reconstruction_stack()._choice_mask.any()
        for name, value in model.attention.control._tree_layer(2).chooser.named_parameters():
            if name in before:
                torch.testing.assert_close(value, before[name], rtol=0, atol=0)
    finally:
        model.End()
        model.symbolSpace.soft_reset()
        torch._dynamo.reset()
