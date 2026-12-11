"""The closing is the transaction boundary across successive sentence bricks."""
import torch
import pytest


@pytest.mark.usefixtures('taught_models')
@pytest.mark.parametrize('compiled', [False, pytest.param(True, marks=pytest.mark.slow)])
def test_real_sentence_bricks_train_and_carry_context(tmp_path, monkeypatch, compiled):
    from test_compiled_word_chunk import _tiny_canonical_model
    from test_reverse_traversal import _select_completed_binary_path
    model = _tiny_canonical_model(tmp_path, monkeypatch, word_buckets='8',
        concept_rows=128, part_rows=64, input_width=16, training_overrides={},
        stm_capacity=3, chooser_depth=1,
        architecture_overrides={'singlePassExplore': False, 'ltmConsolidation': True, 'conceptLayers': 2,
                                'omissionTarget': 1})
    # Completion is a fixture for this causal mechanism test. Both winners
    # must leave a real predecessor, regardless of the untrained chooser.
    _select_completed_binary_path(model, operation='conjunction')
    # This certificate compares two readings. The whole-path menu can also
    # depart later; restrict this fixture's draw to its reading walks.
    import SentenceCredit
    draw = SentenceCredit.departure
    def reading_departure(*args, **kwargs):
        return draw(*args, **dict(kwargs, thought=None, output=None))
    monkeypatch.setattr(SentenceCredit, 'departure', reading_departure)
    # Since the loop of looks a word is perceived when it arrives at a look,
    # so which words arrive, and when, is the chooser's draw. The words are
    # read in source order here so the count of perceptions is fixed.
    from reading_fixtures import read_in_source_order
    read_in_source_order(model, monkeypatch)
    model.inputSpace.data.has_supervised_outputs = False
    optimizer = model.getOptimizer(lr=1e-4)
    import util
    monkeypatch.setattr(util, 'TheCompileBackend', 'none')
    model.reconstruction_placement = 'eager'
    def eager_while(condition, body, values):
        while bool(condition(*values)):
            values = body(*values)
        return values
    monkeypatch.setattr(torch, 'while_loop', eager_while)
    if compiled:
        import SentenceCompose
        from CompileGuard import guarded_compile
        monkeypatch.setattr(SentenceCompose, 'compile_word_brick',
            lambda fn, *, initial_phase=None: guarded_compile(
                fn, initial_phase=initial_phase, backend='eager', fullgraph=True))
    # Sentence ends land at different word columns in the two rows; successive
    # bricks also exercise document-spanning predecessor continuity.
    # MTM nominates a form on recurrence (sigma-pi §21, rule 20).
    from nomination_fixtures import nominated_sentences
    nominated_sentences(model, [['a', 'c d'], ['e f', 'g']])
    bricks = [['a', 'e f'], ['c d', 'g']]
    events = []
    candidates, prior_context = {}, []
    brick_index = [0]
    path_cost = model._sentence_path_cost
    def controlled_cost(path, sid, active, **kwargs):
        b_idx = brick_index[0]
        cost, recon, observation = path_cost(path, sid, active, **kwargs)
        alternative = model._sentence_trial == 'explore'
        candidates[b_idx, alternative] = observation
        if b_idx == 1:
            # The second brick sees exactly the chain committed by the
            # first, including its occurrence identity, in both trials.
            disc = model.symbolSpace.expectation
            assert tuple(tuple(row) for row in disc._inter_context_occurrences) == prior_context[0]
        fixed = cost.new_tensor([1., 2.] if alternative else [2., 1.])
        # Fix the comparison's reconstruction component and zero its gated
        # expectation view, preserving both owners' live training entries.
        model._sentence_expectation_comparison = None
        registry = model._sentence_cost_registry
        original_total = registry.total
        def fixed_total(*args, **kwargs):
            value = original_total(*args, **kwargs)
            return (value - value.detach() + fixed
                    if kwargs.get('objective') == 'reconstruction' else value)
        registry.total = fixed_total
        return cost - cost.detach() + fixed, recon, observation
    monkeypatch.setattr(model, '_sentence_path_cost', controlled_cost)
    perceived = []
    # The perception owner must see the committed predecessor before it is
    # called for the next sentence. The second path can reuse cached positions.
    perceive = model.perceptualSpace.synthesize_word_parts
    def perception(*args, **kwargs):
        # Input staging also builds a detached reporting slab. Count the
        # live word perception shared by the two compose/backward paths.
        if torch.is_grad_enabled() and not torch.compiler.is_compiling():
            perceived.append((brick_index[0], model._sentence_trial))
            if brick_index[0] == 1:
                disc = model.symbolSpace.expectation
                assert tuple(tuple(row) for row in disc._inter_context_occurrences) == prior_context[0]
        return perceive(*args, **kwargs)
    explore_misses = []
    if not compiled:
        import SentenceCompose
        cached = SentenceCompose.cached_word_sources
        def observe_cache(fold, cache, positions, active, **options):
            if model._sentence_trial == 'explore':
                streams = torch.arange(len(active), device=positions.device)
                if bool((active & ~cache[0][positions, streams]).any()):
                    explore_misses.append(brick_index[0])
            return cached(fold, cache, positions, active, **options)
        monkeypatch.setattr(SentenceCompose, 'cached_word_sources', observe_cache)
        monkeypatch.setattr(model.perceptualSpace, 'synthesize_word_parts', perception)
    # The words are read in their order (a supplied reading).
    from reading_fixtures import SourceOrder
    monkeypatch.setattr(model, '_attention_supplied_reading', SourceOrder(), raising=False)
    # The push of each word is supplied in the test only: the loop forces none.
    from reading_fixtures import take_binary_rules
    take_binary_rules(model, monkeypatch, operation='conjunction')
    original = model._sentence_train_step
    def step(loss):
        events.append(('step', float(loss.detach())))
        return original(loss)
    monkeypatch.setattr(model, '_sentence_train_step', step)
    commit = model._commit_sentence
    committed = {}
    def observe(*args):
        b_idx = brick_index[0]
        events.append(('commit', b_idx))
        result = commit(*args)
        disc = model.symbolSpace.expectation
        context = tuple(tuple(row) for row in disc._inter_context_occurrences)
        # Each stream holds its kept sentence occurrences. Document covers
        # are retired; the last frame remains the just-kept reading.
        assert [len(row) for row in context] == [b_idx + 1] * 2
        assert all(occurrence is not None for row in context for occurrence in row)
        for b, alternative in enumerate((True, False)):
            expected = candidates[b_idx, alternative]
            # Context reads the retained occurrence/Part view after working Relations
            # dissolves; it does not retain the trial's wide operand array.
            stored = model.symbolSpace.ltm_store.meaning_of(
                model.symbolSpace.ltm_store.location(context[b][-1]))
            roles, occupied = stored.roles, stored.role_mask
            committed[b_idx, b] = roles.detach().clone(), occupied.clone()
            depth, payload, mask = disc._read_context(b)[0][-1]
            # Inter-sentence context carries the occurrence's regional point.
            # The retained field above still has the complete relation.
            location = model.symbolSpace.ltm_store.location(context[b][-1])
            row = model.symbolSpace.ltm_store.row(location)
            point = row['point'] if isinstance(location, int) else row['head_point']
            assert depth == int(point is not None) == int(mask.sum())
            if point is not None:
                assert mask[0]
                torch.testing.assert_close(payload[0], point)
            assert not payload[~mask].any()
        if b_idx == 0:
            prior_context.append(context)
        return result
    monkeypatch.setattr(model, '_commit_sentence', observe)
    try:
        for b_idx, row_texts in enumerate(bricks):
            brick_index[0] = b_idx
            raw = model.inputSpace.prepInput(row_texts)
            model.runBatch(train=True, optimizer=optimizer, batchSize=2,
                batch_override=(raw, torch.empty(2, 0)), split='runtime')
            model.flush_word_buffers()
            model.dispatch_sentence_soft_reset([False, False] if b_idx == 0 else [True, True])
            model.dispatch_per_row_reset([False, False] if b_idx == 0 else [True, True])
            model.dispatch_soft_reset()
            model.post_tick_compact()
            for b, alternative in enumerate((True, False)):
                actual = model._last_understanding.sentence_fields[0][b]
                roles, occupied = committed[b_idx, b]
                torch.testing.assert_close(actual.meaning.roles, roles)
                torch.testing.assert_close(actual.meaning.role_mask, occupied)
                assert not hasattr(actual, 'actions')
        assert [e[0] for e in events] == ['commit', 'step'] * 2
        assert model._training_step_count == 2
        if not compiled:
            assert perceived and [count for count, _ in perceived] == sorted(count for count, _ in perceived)
            assert {count for count, _ in perceived} == {0, 1}
            # An alternative can reach a word the first path never enqueued.
            # Every explore fold must correspond to one such cache miss.
            assert [brick for brick, trial in perceived if trial == 'explore'] == explore_misses
            assert {brick for brick, trial in perceived if trial == 'exploit'} == {0, 1}
    finally:
        model.End()
        model.symbolSpace.soft_reset()




def test_disabled_sentence_prediction_leaves_adam_momentum_unused():
    from types import SimpleNamespace
    from Models import BasicModel
    predictor = torch.nn.Parameter(torch.tensor(2.))
    root = torch.nn.Parameter(torch.ones(1, 2))
    optimizer = torch.optim.Adam([predictor, root], lr=.1)
    predictor.square().backward()
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    before = predictor.detach().clone()
    from Layers import Error
    disc = SimpleNamespace()
    observation = dict(observed_depths=[1], observed=[root], arrival_count=torch.ones(1, dtype=torch.long),
        mask=torch.tensor([True]), layout='stm', roles=None, meanings=[None], reference_plans=[],
        clauses=[None])
    from Understanding import ConceptualField
    from SentenceUnderstanding import SentenceUnderstanding
    field = ConceptualField(torch.empty(0, dtype=torch.long), torch.empty(0, 1, 1, 2),
        torch.tensor([[[0, 1]]]), torch.tensor([[[1, 2]]]), None)
    record = SentenceUnderstanding(root, root[:, None].expand(-1, 3, -1),
        torch.ones(1, dtype=torch.long), root[:, None], torch.ones(1, 1, dtype=torch.long),
        root[:, None], torch.zeros(1, 1, dtype=torch.long), torch.ones(1, 1, dtype=torch.bool),
        None, torch.tensor(0), open_field=field)
    observation['entries'] = [SimpleNamespace(actions=torch.tensor([[0, 0, 0]]),
        concept_ids=torch.tensor([-1]), interpret_forced=False, tree=None)]
    model = SimpleNamespace(reconstruct_in_loop=False, symbol_field_loss_weight=0.,
        expectation_gain=0., symbolSpace=SimpleNamespace(expectation=disc),
        _publish_sentence_scratch=lambda state: None,
        _trial_understanding=lambda *args: record,
        _concept_owner=lambda: None,
        languageSpace=SimpleNamespace(_tree_layer=lambda arity: SimpleNamespace()),
        _sentence_leaf_positions=lambda record, row: torch.arange(1),
        _tensor_pushed_ideas=root[:, None],
        _sentence_observation=lambda *a, record, incoming_trust: dict(observation, record=record),
        _expectation_documents_for_slot=lambda *a: None)
    lang = [None] * 12
    lang[6], lang[10], lang[11] = root[:, None], root.repeat(1, 3)[:, None], torch.ones(1, 1)
    cost, *_ = BasicModel._sentence_path_cost(
        model, ((root[:, None],), lang, None), 0, torch.tensor([True]))
    cost.sum().backward()
    assert predictor.grad is None
    optimizer.step()
    torch.testing.assert_close(predictor, before, rtol=0, atol=0)


@pytest.mark.parametrize("compiled", [False, True])
def test_shared_word_folds_preserve_each_streams_values_and_gradients(compiled):
    from SentenceCompose import cached_word_sources

    def read(table, positions, active, cache):
        def fold(index):
            value = table[index, torch.arange(len(index))]
            return value.sin(), value.cos()
        return cached_word_sources(fold, cache, positions, active)

    if compiled:
        read = torch.compile(read, backend="eager", fullgraph=True)
    table = torch.linspace(-1, 1, 12).reshape(3, 2, 1, 2).requires_grad_()
    cache = (torch.zeros(3, 2, dtype=torch.bool),
             torch.zeros_like(table, requires_grad=True), torch.zeros_like(table, requires_grad=True))
    loss, expected_loss = 0., 0.
    # The second stream first arrives on round two. One stream reuses an
    # earlier position while the other reads a new one, then both replay.
    for indices, active in (([1, 0], [True, False]), ([1, 2], [True, True]),
                            ([0, 2], [True, True]), ([1, 2], [True, True])):
        positions, active = torch.tensor(indices), torch.tensor(active)
        (parts, wholes), cache = read(table, positions, active, cache)
        expected = table[positions, torch.arange(2)][active]
        torch.testing.assert_close(parts[active], expected.sin())
        torch.testing.assert_close(wholes[active], expected.cos())
        loss = loss + parts[active].sum() + wholes[active].sum()
        expected_loss = expected_loss + expected.sin().sum() + expected.cos().sum()
    assert cache[0].tolist() == [[True, False], [True, False], [False, True]]
    torch.testing.assert_close(torch.autograd.grad(loss, table)[0],
                               torch.autograd.grad(expected_loss, table)[0])
