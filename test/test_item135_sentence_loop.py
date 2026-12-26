"""A canonical sentence reads and composes both words through its closing choice."""
import pytest
import torch


def test_native_sentence_carries_grammar_through_done(tmp_path, monkeypatch, taught_models):
    from SentenceAttends import Attends
    from reading_fixtures import SourceOrder
    from test_item18_expect import lesson, read

    # The reading operators, named as a unit: this model has learned no grammar.
    from test_item18_expect import READING
    model = lesson(tmp_path, monkeypatch, READING)
    # The policy is the Sigma/Pi cost critic's: there is no linear chooser.
    assert model.attention.network.use_sigma_pi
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
    original = Attends.run
    paths = []

    def capture(path, stack=None):
        # The sentence's one loop: its rounds run through done, eager or
        # compiled alike (a native while loop where compiled).
        result = original(path, stack)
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
        # The choice that followed the first shift must still receive credit
        # after the remaining looks and the close. The policy learns locally:
        # what reaches it is the return the sentence's cost tape gives each
        # realized choice, which the session teaches the critic.
        model.train()
        session = model.getOptimizer(lr=.003)
        credit, credited = session.cost_credit, []

        from ViterbiCredit import OnlineCredit
        bootstrap = OnlineCredit.bootstrap
        successors = []
        def capture_successor(self, session, network, turn, episode, active, q, legal, **kwargs):
            prior = self.pending.rows(self.address(episode))
            linked = (prior.episode == episode) & (prior.turn + 1 == turn)
            best = q.detach().masked_fill(~legal, torch.inf).amin(1)
            successors.append(torch.where(linked, best, 0.))
            return bootstrap(self, session, network, turn, episode, active, q, legal, **kwargs)
        monkeypatch.setattr(OnlineCredit, 'bootstrap', capture_successor)

        def recorded(network, tape, targets, **kwargs):
            credited.append((network, tape, targets.clone()))
            return credit(network, tape, targets, **kwargs)
        monkeypatch.setattr(session, 'cost_credit', recorded)
        critic = model.attention.network.critic
        weights = critic.cost_pi, critic.cost_sigma
        before = [p.detach().clone() for p in weights]
        read(model, 'cat dog', training=True, optimizer=session)
        # Credit is given online: each round settles the decision before it
        # against the best cost-to-go of the round it led to, and the close
        # settles the last against the sentence's end.
        assert all(network is model.attention.network for network, _, _ in credited)
        settled = [(tape, targets) for _, tape, targets in credited if bool(tape.active[0])]
        assert len(settled) > 2
        tape, targets = settled[1]
        assert int(tape.action[0]) >= 0
        assert 0 < float(targets[0]) < float('inf')
        # TD(0) adds the actual legal successor, including an unpriced
        # action at zero. Check every active bootstrap before terminal credit.
        assert len(successors) == len(credited) - 1
        for (_, step, price), successor in zip(credited[:-1], successors, strict=True):
            assert torch.equal(price[step.active], (step.cost + successor)[step.active])
        # The last decision is charged the close as well.
        tape, targets = settled[-1]
        assert float(targets[0]) > float(settled[1][1][0])
        assert all(torch.isfinite(p).all() for p in weights)
        assert any(not torch.equal(p.detach(), q) for p, q in zip(weights, before))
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
    # Read whole: once the first sentence is reconstructed, the omission
    # lesson would hide a drawn unit of the second from its reading.
    monkeypatch.setattr(model.omission, 'target', 1)
    # The pump reads an unknown word by its letters.
    from nomination_fixtures import nominated_forms
    nominated_forms(model, ['cat dog'])
    # The rounds are supplied in the test only: the loop forces no push, and
    # an untaught chooser offered every operator (unmasked by legality since
    # item 1.2) need not look again. Each word is looked at and enqueued, a
    # binary rule is taken where one is offered, and done closes the row.
    from reading_fixtures import take_binary_rules; take_binary_rules(model, monkeypatch)
    paths, publications, brick_idx = [], [], [0]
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
        assert len(publications) == brick_idx[0]
        native(path)
        assert before == _topology_snapshot(owner, store)
        assert path._compose_rounds.closed.all()
        paths.append((path.sid, path.source_orders()))

    def capture(path, **options):
        with monkeypatch.context() as patch:
            patch.setattr(util, 'TheCompileBackend', 'eager')
            return run(path, **options)

    def placed():
        # A placement step, where the opening gives one, follows the
        # sentence's publication.
        assert paths and len(publications) == brick_idx[0] + 1
        return place()

    monkeypatch.setattr(Attends, 'run', capture)
    monkeypatch.setattr(Attends, '_run_compose_loop', watch)
    monkeypatch.setattr(model, '_place_observations', placed)
    try:
        optimizer = model.getOptimizer(lr=.003)
        # The sentence's local proposals are published once, at its close:
        # after its loop, never inside it.
        commit = optimizer.commit

        def publish(*args, **kwargs):
            assert len(paths) > brick_idx[0]
            publications.append(len(paths))
            return commit(*args, **kwargs)
        monkeypatch.setattr(optimizer, 'commit', publish)
        for idx, sent in enumerate(('cat dog', 'dog cat')):
            brick_idx[0] = idx
            source = model.inputSpace.prepInput([sent])
            model.runBatch(train=True, optimizer=optimizer, batchSize=1,
                           batch_override=(source, torch.empty(1, 0)))
            assert model._single_sentence_steps > 0
            if idx == 0:
                model.flush_word_buffers()
                model.dispatch_sentence_soft_reset([False])
                model.dispatch_per_row_reset([False])
                model.dispatch_soft_reset()
                model.post_tick_compact()
        assert paths[0] == (0, ([0, 1],)) or paths[0] == (0, ([0, 2],))
        assert len(paths) >= 2 and all(len(order[0]) == 2 for _, order in paths)
        assert len(publications) == 2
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
