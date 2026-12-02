"""A canonical sentence reads and composes both words through its closing choice."""
import torch


def test_native_sentence_carries_grammar_through_done(tmp_path, monkeypatch, taught_models):
    import util
    from SentenceLooks import Looks
    from reading_fixtures import SourceOrder
    from test_item18_expect import lesson, read

    model = lesson(tmp_path, monkeypatch)
    model._attention_supplied_reading = SourceOrder()
    model.eval()
    native_loop = torch.while_loop
    original = Looks.run
    paths, trips = [], []

    def capture(path, arrive, stack=None):
        # Only this sentence loop selects the native higher-order operator.
        with monkeypatch.context() as patch:
            patch.setattr(util, 'TheCompileBackend', 'eager')
            def watch(condition, body, initial):
                result = native_loop(condition, body, initial)
                if body.__qualname__.startswith('Looks._run_compose_loop.'):
                    trips.append(int(result[0]) - int(initial[0]))
                return result
            patch.setattr(torch, 'while_loop', watch)
            with torch.enable_grad():
                result = original(path, arrive, stack)
                # This choice followed the first shift. Its policy must still
                # receive credit after the remaining looks and the close.
                first = path.rounds[1]['scores'].sum()
                parameters = tuple(path.walk.chooser.chooser.parameters())
                grads = torch.autograd.grad(first, parameters, allow_unused=True)
                assert any(g is not None and g.isfinite().all() and g.abs().sum() > 0 for g in grads)
        paths.append(path)
        return result

    monkeypatch.setattr(Looks, 'run', capture)
    try:
        assert model.wholeSpace.unit_spans_of_bytes(b'cat dog') == [(0, 3), (3, 4), (4, 7)]
        with torch.no_grad():
            read(model, 'cat dog')
        path, = paths
        assert trips == [path._field_count]
        assert path._compose_rounds.closed.all()
        assert path.rounds[-1]['action'].eq(1).all()
        assert path.source_orders() == ([0, 2],)
        assert path._field_count == int(path.walk.history.turn)
        assert path._round_count == path._field_count + 1
    finally:
        model.End()


def test_native_training_keeps_one_topology_until_sentence_close(tmp_path, monkeypatch, taught_models):
    import CandidateGrowth
    import util
    from SentenceLooks import Looks
    from reading_fixtures import SourceOrder
    from test_item18_expect import lesson

    model = lesson(tmp_path, monkeypatch)
    model._attention_supplied_reading = SourceOrder()
    paths, committed = [], []
    native = Looks._run_compose_loop
    run = Looks.run
    commit = CandidateGrowth.GrowthTrial.commit

    def watch(path):
        owner = model._concept_owner()
        store = owner._concept_allocator.layer(0)
        before = tuple(store._index), tuple(CandidateGrowth.pair_rows(owner))
        assert len(committed) == path.sid
        native(path)
        assert before == (tuple(store._index), tuple(CandidateGrowth.pair_rows(owner)))
        assert path._compose_rounds.closed.all()
        paths.append((path.sid, path.source_orders()))

    def capture(path, arrive, **options):
        with monkeypatch.context() as patch:
            patch.setattr(util, 'TheCompileBackend', 'eager')
            return run(path, arrive, **options)

    def publish(trials, winners):
        assert paths and all(trial.looks for trial in trials)
        assert model._single_sentence_steps > 0
        commit(trials, winners)
        committed.append(tuple(winners))

    monkeypatch.setattr(Looks, 'run', capture)
    monkeypatch.setattr(Looks, '_run_compose_loop', watch)
    monkeypatch.setattr(CandidateGrowth.GrowthTrial, 'commit', staticmethod(publish))
    try:
        source = model.inputSpace.prepPackedInput([['cat dog', 'dog cat']])
        model.runBatch(train=True, optimizer=model.getOptimizer(lr=.003), batchSize=1,
                       batch_override=(source, torch.empty(1, 0)))
        assert paths[0] == (0, ([0, 2],))
        assert any(sid == 1 and len(order[0]) == 2 for sid, order in paths)
        assert len(committed) == 2
    finally:
        model.End()


def test_captured_compose_graph_contains_the_complete_reading(tmp_path, monkeypatch, taught_models):
    from SentenceLooks import Looks
    from reading_fixtures import SourceOrder
    from test_item18_expect import lesson, read
    import util

    model = lesson(tmp_path, monkeypatch)
    model._attention_supplied_reading = SourceOrder()
    model.eval()
    graphs = []
    def backend(graph, inputs):
        graphs.append(graph)
        return graph.forward

    captured = torch.compile(Looks._run_compose_loop, backend=backend, fullgraph=True)
    def compose(path):
        captured(path)
        assert path._compose_rounds.closed.all()
        assert path.source_orders() == ([0, 2],)

    run = Looks.run
    def execute(path, arrive, **options):
        with monkeypatch.context() as patch:
            patch.setattr(util, 'TheCompileBackend', 'eager')
            return run(path, arrive, **options)

    monkeypatch.setattr(Looks, '_run_compose_loop', compose)
    monkeypatch.setattr(Looks, 'run', execute)
    try:
        with torch.no_grad():
            read(model, 'cat dog')
        graph, = graphs
        assert any(node.target == torch.ops.higher_order.while_loop for node in graph.graph.nodes)
    finally:
        model.End()
