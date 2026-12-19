"""A canonical sentence reads and composes both words through its closing choice."""
import pytest
import torch


@pytest.mark.parametrize('sigma_pi', (False, True), ids=('linear', 'sigma_pi'))
def test_native_sentence_carries_grammar_through_done(tmp_path, monkeypatch, taught_models, sigma_pi):
    import util
    from SentenceAttends import Attends
    from reading_fixtures import SourceOrder
    from test_item18_expect import lesson, read
    from chooser_fixtures import learned_credit

    # The reading operators, named as a unit: this model has learned no grammar.
    from test_item18_expect import READING
    model = lesson(tmp_path, monkeypatch, READING, architecture_overrides={'sigmaPiPredictors': sigma_pi})
    assert model.attention_network.use_sigma_pi is sigma_pi
    model._attention_supplied_reading = SourceOrder()
    # The pump reads an unknown word by its letters.
    from nomination_fixtures import nominated_forms
    nominated_forms(model, ['cat dog'])
    # The rounds are supplied in the test only: the loop forces no push, and
    # an untaught chooser offered every operator (unmasked by legality since
    # item 1.2) need not look again. Each word is looked at and enqueued, a
    # binary rule is taken where one is offered, and done closes the row.
    from reading_fixtures import take_binary_rules; take_binary_rules(model, monkeypatch)
    model.eval()
    if sigma_pi:
        # A Sigma/Pi stage keeps its inverse receipt only in training mode,
        # its forward the same either way. Hold the policy's stages there
        # through the evaluation read, so that what reaches them is seen.
        from SigmaPi4 import SigmaPi4Layer
        for stage in model.attention_network.modules():
            if isinstance(stage, SigmaPi4Layer):
                stage.training = True
                monkeypatch.setattr(stage, 'train', lambda mode=True, stage=stage: stage, raising=False)
    original = Attends.run
    paths = []

    def capture(path, stack=None):
        # The sentence's one loop: its rounds run through done, eager or
        # compiled alike (a native while loop where compiled).
        with monkeypatch.context():
            with torch.enable_grad():
                result = original(path, stack)
                # This choice followed the first shift. Its policy must still
                # receive credit after the remaining looks and the close.
                # A Sigma/Pi policy is no optimizer's: what reaches it is the
                # error its stages' inverse receipts take.
                first = path.rounds[1]['scores'].sum()
                credit = learned_credit(model.attention_network, first)
                assert any(0 < value < float('inf') for value in credit.values()), credit
        paths.append(path)
        return result

    monkeypatch.setattr(Attends, 'run', capture)
    try:
        assert model.wholeSpace.unit_spans_of_bytes(b'cat dog') == [(0, 3), (3, 4), (4, 7)]
        with torch.no_grad():
            read(model, 'cat dog')
        path, = paths
        assert path._compose_rounds.closed.all()
        # The pump issues its last command a round before it retires.
        issued = [int(choice['action'][0]) for choice in path.rounds if int(choice['action'][0]) >= 0]
        assert issued[-1] == 1 and issued.count(1) == 1
        assert path.source_orders() == ([0, 2],)
        assert path._round_count == path._decision_count + 1
    finally:
        model.End()


def test_native_training_keeps_one_topology_until_sentence_close(tmp_path, monkeypatch, taught_models):
    import util
    from SentenceAttends import Attends
    from reading_fixtures import SourceOrder
    from test_item18_expect import lesson

    # The reading operators, named as a unit: this model has learned no grammar.
    from test_item18_expect import READING
    model = lesson(tmp_path, monkeypatch, READING)
    model._attention_supplied_reading = SourceOrder()
    # The pump reads an unknown word by its letters.
    from nomination_fixtures import nominated_forms
    nominated_forms(model, ['cat dog'])
    # The rounds are supplied in the test only: the loop forces no push, and
    # an untaught chooser offered every operator (unmasked by legality since
    # item 1.2) need not look again. Each word is looked at and enqueued, a
    # binary rule is taken where one is offered, and done closes the row.
    from reading_fixtures import take_binary_rules; take_binary_rules(model, monkeypatch)
    paths, placement_calls, brick_idx = [], [], [0]
    native = Attends._run_compose_loop
    run = Attends.run
    place = model._place_observations

    def _topology_snapshot(owner, store):
        return (
            tuple(store._index),
            store.symbol_table.pi.nnz,
            tuple(int(s.nnz) for s in store.orders),
        )

    def watch(path):
        owner = model._concept_owner()
        store = owner._concept_allocator.layer(0)
        before = _topology_snapshot(owner, store)
        assert len(placement_calls) == brick_idx[0]
        native(path)
        assert before == _topology_snapshot(owner, store)
        assert path._compose_rounds.closed.all()
        paths.append((path.sid, path.source_orders()))

    def capture(path, **options):
        with monkeypatch.context() as patch:
            patch.setattr(util, 'TheCompileBackend', 'eager')
            return run(path, **options)

    def publish():
        assert paths
        assert model._single_sentence_steps > 0
        res = place()
        placement_calls.append(res)
        return res

    monkeypatch.setattr(Attends, 'run', capture)
    monkeypatch.setattr(Attends, '_run_compose_loop', watch)
    monkeypatch.setattr(model, '_place_observations', publish)
    try:
        optimizer = model.getOptimizer(lr=.003)
        for idx, sent in enumerate(('cat dog', 'dog cat')):
            brick_idx[0] = idx
            source = model.inputSpace.prepInput([sent])
            model.runBatch(train=True, optimizer=optimizer, batchSize=1,
                           batch_override=(source, torch.empty(1, 0)))
            if idx == 0:
                model.flush_word_buffers()
                model.dispatch_sentence_soft_reset([False])
                model.dispatch_per_row_reset([False])
                model.dispatch_soft_reset()
                model.post_tick_compact()
        assert paths[0] == (0, ([0, 1],)) or paths[0] == (0, ([0, 2],))
        assert len(paths) >= 2 and all(len(order[0]) == 2 for _, order in paths)
        assert len(placement_calls) == 2
    finally:
        model.End()


def test_captured_compose_graph_contains_the_complete_reading(tmp_path, monkeypatch, taught_models):
    from SentenceAttends import Attends
    from reading_fixtures import SourceOrder
    from test_item18_expect import lesson, read
    import util

    # The reading operators, named as a unit: this model has learned no grammar.
    from test_item18_expect import READING
    model = lesson(tmp_path, monkeypatch, READING)
    model._attention_supplied_reading = SourceOrder()
    # The pump reads an unknown word by its letters.
    from nomination_fixtures import nominated_forms
    nominated_forms(model, ['cat dog'])
    # The rounds are supplied in the test only: the loop forces no push, and
    # an untaught chooser offered every operator (unmasked by legality since
    # item 1.2) need not look again. Each word is looked at and enqueued, a
    # binary rule is taken where one is offered, and done closes the row.
    from reading_fixtures import take_binary_rules; take_binary_rules(model, monkeypatch)
    model.eval()
    graphs = []
    def backend(graph, inputs):
        graphs.append(graph)
        return graph.forward

    captured = torch.compile(Attends._run_compose_loop, backend=backend, fullgraph=True)
    def compose(path):
        captured(path)
        assert path._compose_rounds.closed.all()
        assert path.source_orders() == ([0, 2],)

    run = Attends.run
    def execute(path, **options):
        with monkeypatch.context() as patch:
            patch.setattr(util, 'TheCompileBackend', 'eager')
            return run(path, **options)

    monkeypatch.setattr(Attends, '_run_compose_loop', compose)
    monkeypatch.setattr(Attends, 'run', execute)
    try:
        with torch.no_grad():
            read(model, 'cat dog')
        graph, = graphs
        assert any(node.target == torch.ops.higher_order.while_loop for node in graph.graph.nodes)
    finally:
        model.End()


def test_capture_padding_contributes_no_symbol_loss_or_gradient():
    from SymbolField import SymbolField

    def objective(costs, rows):
        field = SymbolField(None, strength=1., epsilon=1e-7, saturation=1.)
        for cost, active in zip(costs.unbind(), rows.unbind(), strict=True):
            field.record_costs([cost], active)
        return field.loss()

    value = torch.rand(32, 2, requires_grad=True)
    rows = torch.zeros(32, 2, dtype=torch.bool)
    rows[1, 0] = rows[5, 1] = True
    padded = torch.compile(objective, backend='eager', fullgraph=True)(
        torch.where(rows, value, 0.), rows)
    expected = objective(torch.where(rows, value, 0.)[[1, 5]], rows[[1, 5]])
    torch.testing.assert_close(padded, expected)
    torch.testing.assert_close(torch.autograd.grad(padded.sum(), value)[0],
                               torch.autograd.grad(expected.sum(), value)[0])


def test_look_publication_preserves_a_closed_streams_entire_forecast():
    from types import SimpleNamespace
    from ConceptSpread import write_look

    opening = torch.rand(3, 4, 2)
    owner = SimpleNamespace(_expected_knowing=opening.clone())
    seats = torch.tensor([0, 2])
    first, second = torch.rand(2, 3, 2, 2)
    write_look(owner, seats, first, active=torch.tensor([False, True, True]))
    write_look(owner, seats, second, active=torch.tensor([False, False, True]))
    torch.testing.assert_close(owner._expected_knowing[0], opening[0])
    torch.testing.assert_close(owner._expected_knowing[1, seats], first[1])
    torch.testing.assert_close(owner._expected_knowing[2, seats], second[2])
    assert owner._expected_knowing[1:, [1, 3]].eq(0).all()


def test_native_history_reserves_only_reachable_seats_at_production_capacity():
    from types import SimpleNamespace as NS
    from Spaces import ConceptualSpace
    from SentenceAttends import Attends
    from Memory import STMAttendHistory

    first, second = 65536, 98304
    # Percept 11 lights row 3, 12 lights row 4. The second order also has a
    # delayed and a standing definition. The unreachable cycle stays out.
    entries = {(first, 3), (first + 1, 4), (second, first), (second + 1, -2),
               (second + 2, -1), (second + 3, second + 4), (second + 4, second + 3)}
    store = NS(_index=entries, orders=(), column_rows=lambda col: (col,), bias_column=lambda: -1)
    owner = NS(_concept_allocator=NS(layer=lambda: store), _symbolic_order=2, outputShape=(8,),
               _order_caps=lambda: (65536, 32768, 16384), _behind_of=lambda _: lambda col: 3 if col == -2 else None,
               order_zero=NS(entry_pairs=lambda: [(3, 11), (4, 12)]))
    caps = ConceptualSpace._look_field_caps(owner, [11])
    assert caps == (8, 1, 3)
    with torch.device('meta'):
        ids = torch.empty(28, 64, dtype=torch.long)
        walk = NS(known=ids, spans=ids, keys=ids.float(), history=NS(actions=ids[:, :32]))
        state = NS(bank=NS(where=ids, surface_width=64), read=NS(rows=65536), forecasts=None, fragments=False)
        path = NS(_native_field_caps=caps, _walk_state=state, walk=walk, present=ids[:, 0].bool(),
                  model=NS(training=False), look_credit=None, supplied=True)
        history = STMAttendHistory.empty(walk.keys, path.present)
        columns = Attends._reserve_look_history(path, NS(history=history)).observations
        assert columns['evidence'].shape == (32, 12, 28, 64, 2)
        assert columns['evidence'].nbytes == 5505024


@pytest.mark.usefixtures('serial_loop')
def test_native_loop_keeps_the_last_forecast_of_each_reading(tmp_path, monkeypatch, taught_models):
    from LookForecast import LookForecast
    from SentenceAttends import Attends
    from reading_fixtures import SourceOrder
    from test_item18_expect import lesson
    import util

    # The reading operators, named as a unit: this model has learned no grammar.
    from test_item18_expect import READING
    model = lesson(tmp_path, monkeypatch, READING)
    model.eval()
    model._attention_supplied_reading = SourceOrder()
    # The pump reads an unknown word by its letters.
    from nomination_fixtures import nominated_forms
    nominated_forms(model, ['cat dog'])
    # The rounds are supplied in the test only: the loop forces no push, and
    # an untaught chooser offered every operator (unmasked by legality since
    # item 1.2) need not look again. Each word is looked at and enqueued, a
    # binary rule is taken where one is offered, and done closes the row.
    from reading_fixtures import take_binary_rules; take_binary_rules(model, monkeypatch)
    original, forecast = Attends.run, LookForecast.forecast
    finished = []

    def identifiable(self, extent, looked=None, **kwargs):
        value = forecast(self, extent, looked, **kwargs)
        if looked is None:
            return value
        # Keep live and inactive forecasts distinguishable even before training.
        return torch.where(looked[:, None, None], (1. + value) / 2., 0.)

    def capture(path, **options):
        with monkeypatch.context() as patch:
            patch.setattr(util, 'TheCompileBackend', 'eager')
            result = original(path, **options)
        activity = path._look_inputs.history.observations['active']
        assert 0 < activity[:, 0].sum() < activity[:, 1].sum()
        owner = model._concept_owner()
        prediction = owner._expected_knowing[:2, path.open_forecast.inventory_rows()]
        assert (prediction >= .5).all()
        finished.append(path)
        return result

    monkeypatch.setattr(LookForecast, 'forecast', identifiable)
    monkeypatch.setattr(Attends, 'run', capture)
    try:
        with torch.no_grad():
            source = model.inputSpace.prepInput(['cat dog', 'cat dog cat'])
            model.runBatch(train=False, optimizer=model.getOptimizer(lr=.003), batchSize=2,
                           batch_override=(source, torch.empty(2, 0)))
        assert len(finished) == 1
    finally:
        model.End()
