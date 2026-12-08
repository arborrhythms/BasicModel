"""A restored sentence trial has the same grad contract as later words."""
import pytest
import torch


@pytest.mark.usefixtures('taught_models')
def test_first_and_later_words_keep_the_same_grad_carry_contract(tmp_path, monkeypatch):
    from test_compiled_word_chunk import _tiny_canonical_model
    import util
    monkeypatch.setattr(util, 'TheCompileBackend', 'none')
    model = _tiny_canonical_model(tmp_path, monkeypatch, word_buckets='8')
    model._tensor_peer_while_eager = True
    from reading_fixtures import read_in_source_order
    read_in_source_order(model, monkeypatch)
    # Learned legality (item 1.2) leaves the untaught chooser free to take an
    # operator that cannot run, round after round: no look is made.
    monkeypatch.setattr(model.languageSpace, 'learned_legality', False)
    model._chart_compose_per_word = lambda: None
    # This checks the word brick's input contract. The existing compiled
    # forward/interleave cases cover compilation and tied reconstruction.
    model.inputSpace.data.has_supervised_outputs = False
    model.reconstruct_in_loop = False
    model.loss.reconstruction_scale = 0.
    original = model._run_sentence_word_bricks
    seen = []

    def driver(*args, **kwargs):
        compose = args[-1]

        def checked(payload, index, unused, lang, stm, *, at_close=None, **kwargs):
            carries = tuple(v for bank in (lang, stm) for v in bank
                            if v.is_floating_point())
            assert all(v.requires_grad for v in carries), (
                'restored and later word carries must all require grad')
            # ``index`` is each row's word, ``[B]``: the rows' loops are
            # their own (item 1.4).
            seen.extend((model._sentence_trial, int(i)) for i in torch.as_tensor(index).reshape(-1).tolist())
            return compose(payload, index, unused, lang, stm, at_close=at_close, **kwargs)

        return original(*args[:-1], checked, **kwargs)

    monkeypatch.setattr(model, '_run_sentence_word_bricks', driver)
    try:
        inputs = model.inputSpace.prepInput(['alpha beta', 'gamma delta'])
        model.runBatch(train=True, batchSize=2, optimizer=model.getOptimizer(lr=.003),
            batch_override=(inputs, torch.empty(2, 0)))
        # Under the taught cut each row is a word, a delimiter and a word:
        # the words, units 0 and 2, have their bricks; the delimiter none.
        assert set(seen) == {('exploit', 0), ('exploit', 2),
                             ('explore', 0), ('explore', 2)}
    finally:
        model.End()
        model.symbolSpace.soft_reset()
        torch._dynamo.reset()
