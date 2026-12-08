"""Native support reads, independent meters and sentence lifetime isolation."""
import pytest
from Memory import STM0
import torch


def _model(tmp_path, monkeypatch, rules=None):
    """``rules``: the operators that run (``rulesAvailable``), the default
    where not given."""
    import util
    from test_compiled_word_chunk import _tiny_canonical_model
    monkeypatch.setattr(util, 'TheCompileBackend', 'none')
    model = _tiny_canonical_model(tmp_path, monkeypatch, word_buckets='8', input_width=32,
        concept_rows=32, training_overrides={'reconstructionPlacement': 'eager'},
        language_overrides=None if rules is None else {'rulesAvailable': rules})
    model._tensor_peer_while_eager = True
    model.inputSpace.data.has_supervised_outputs = False
    return model


@pytest.mark.usefixtures('taught_models')
def test_native_reads_one_supported_word_and_charges_only_kept_trial(tmp_path, monkeypatch):
    # Repeated bind used the remaining rounds after one word. Let the
    # supplied pair form a surface after both words arrive.
    model = _model(tmp_path, monkeypatch, rules='attend enqueue symbolize interpret surface')
    from reading_fixtures import read_in_source_order
    read_in_source_order(model, monkeypatch)
    # The supplied reading is chosen among the legal operators: with learned
    # legality (item 1.2) the untaught chooser need not close the sentence.
    monkeypatch.setattr(model.languageSpace, 'learned_legality', False)
    registries = []
    path_cost = model._sentence_path_cost
    def observed(*args, **kwargs):
        result = path_cost(*args, **kwargs)
        registries.append(model._sentence_cost_registry)
        return result
    monkeypatch.setattr(model, '_sentence_path_cost', observed)
    try:
        # MTM nominates a form on recurrence (sigma-pi §21, rule 20).
        from nomination_fixtures import nominated_forms
        nominated_forms(model, ['alpha alpha', 'beta beta'])
        import RowTime
        interval_reads = []
        original_intervals = RowTime.subintervals
        def measured_intervals(*args):
            interval_reads.append(1)
            return original_intervals(*args)
        monkeypatch.setattr(RowTime, 'subintervals', measured_intervals)
        inputs = model.inputSpace.prepInput(['alpha alpha', 'beta beta'])
        model.runBatch(train=True, optimizer=model.getOptimizer(lr=.003), batchSize=2,
                       batch_override=(inputs, torch.empty(2, 0)))
        assert not interval_reads
        report = model._last_sentence_field
        assert len(interval_reads) == len(report['trials'])
        assert model._last_sentence_field is report
        assert len(report['trials']) == 2
        for trial in report['trials']:
            # The two words are admitted and read in order; the delimiter
            # between them (unit 1 under the taught cut) is not admitted.
            admitted = trial['admission'].bool()
            assert admitted.tolist() == [[True, False, True]] * 2
            assert (trial['when'][:, 0, 1] <= trial['when'][:, 2, 0]).all()
            # Rows can push on different rounds. The report groups by
            # round and unit, while source order is a per-stream property.
            for row in range(len(admitted)):
                assert [int(entry['index']) for entry in trial['reads'] if entry['rows'][row]] == [0, 2]
        assert report['iterations'].tolist() == [2, 2]
        assert all(m.counts['look'] > 0 for m in model._attention_meters)
        assert all('serial-word-loop' not in m.counts for m in model._attention_meters)
        assert model._last_field_cost is None  # the compose-forest reconstruction is retired
        assert model._sentence_field is None and model._sentence_read_order is None
        # The NULL closing must not erase the final read's symbol activation.
        record = model._last_sentence_understanding
        assert record.word_values[record.word_valid].abs().sum(-1).gt(0).all()
        terms = registries[-1]._terms
        assert not terms['reconstruction.free_bytes']['trained']
        assert 'reconstruction_reverse.pyramid' not in terms  # one reconstruction
        assert terms['reconstruction_order_zero.pyramid']['trained']
    finally:
        model.End()


def test_new_run_resets_trial_scratch_even_if_the_body_raises(tmp_path, monkeypatch):
    model = _model(tmp_path, monkeypatch)
    try:
        model._sentence_field = object()
        model._last_sentence_field = object()
        try:
            with model._sentence_run():
                assert model._sentence_field is None and model._last_sentence_field is None
                model._sentence_field = object()
                model._sentence_read_order = ([1, 0],)
                raise RuntimeError('fixture abort')
        except RuntimeError as error:
            assert str(error) == 'fixture abort'
        assert model._sentence_field is None and model._sentence_read_order is None
    finally:
        model.End()


@pytest.mark.usefixtures('taught_models')
def test_trial_leaf_mask_does_not_leak_to_the_next_trial_or_commit(tmp_path, monkeypatch):
    # A model that has learned no grammar: its reading's operators are named.
    from test_item18_expect import READING
    model = _model(tmp_path, monkeypatch, READING)
    from SentenceAttention import SentenceField
    import SentenceCredit
    departure = SentenceCredit.departure
    def compose_departure(_narrowing, compose, **options):
        # Whole paths may depart after composition. This contract explicitly
        # exercises a second compose path so both leaf masks are observed.
        # Which rule a round takes is the loop round's own departure (its
        # ``closings``); the compose choice's are the taken rule's variants.
        return departure(None, compose, active=options['active'],
            compose_round=options['compose_round'], closings=options['closings'], used=options['used'])
    monkeypatch.setattr(SentenceCredit, 'departure', compose_departure)
    original = model._sentence_path_cost
    masks = []
    def cost(*args, **kwargs):
        masks.append(model.inputSpace._ar_grammar_leaf_mask.clone())
        result = original(*args)
        # Perturb scratch only after this trial's complete observation. The
        # following trial and admission must use their own native source mask.
        model.inputSpace._ar_grammar_leaf_mask = torch.zeros_like(masks[-1])
        return result
    monkeypatch.setattr(model, '_sentence_path_cost', cost)
    from reading_fixtures import read_in_source_order
    read_in_source_order(model, monkeypatch)
    # The supplied reading is chosen among the legal operators: with learned
    # legality (item 1.2) the untaught chooser need not close the sentence.
    monkeypatch.setattr(model.languageSpace, 'learned_legality', False)
    try:
        inputs = model.inputSpace.prepInput(['alpha beta', 'beta alpha'])
        model.runBatch(train=True, optimizer=model.getOptimizer(lr=.003), batchSize=2,
                       batch_override=(inputs, torch.empty(2, 0)))
        assert len(masks) == 2 and masks[0].any()
        torch.testing.assert_close(masks[0], masks[1])
        assert model.inputSpace._ar_grammar_leaf_mask.any()
    finally:
        model.End()


@pytest.mark.usefixtures('taught_models')
def test_reversed_candidate_reads_keep_native_field_order_without_teacher(tmp_path, monkeypatch):
    from test_reverse_traversal import _select_completed_binary_path
    model = _model(tmp_path, monkeypatch)
    _select_completed_binary_path(model)
    chooser = model._stm_reducer()
    choose_look = chooser.choose_look
    from reading_fixtures import SourceOrder, push_action, pushing
    class LastFirst(SourceOrder):
        def positions(self, forms, spans):
            return [row[::-1] for row in super().positions(forms, spans)]
    # The words are read last first (a supplied reading).
    monkeypatch.setattr(model, '_attention_supplied_reading', LastFirst(), raising=False)
    chooser.trial_choices = []
    def read(key, can_attend, **options):
        # This reading deliberately declines the first push it is offered
        # and looks again; every later one is taken. The other rounds are
        # the chooser's.
        push = pushing(chooser, options, can_attend)
        if push.any().item():
            chooser.trial_choices.append(None)
        given = options.get('replay_action')
        given = torch.full_like(can_attend, -1, dtype=torch.long) if given is None else given
        supplied = torch.full_like(given, push_action(chooser, options) if len(chooser.trial_choices) > 1 else 0)
        options['replay_action'] = torch.where(push & (given < 0), supplied, given)
        return choose_look(key, can_attend, **options)
    monkeypatch.setattr(chooser,'choose_look',read)
    try:
        inputs = model.inputSpace.prepInput(['alpha beta', 'beta alpha'])
        model.runBatch(train=True, optimizer=model.getOptimizer(lr=.003), batchSize=2,
                       batch_override=(inputs, torch.empty(2, 0)))
        # The last word, unit 2 after the delimiter, is read first.
        assert int(model._last_sentence_field['trials'][0]['reads'][0]['index']) == 2
    finally:
        model.End()
