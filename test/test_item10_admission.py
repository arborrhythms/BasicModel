"""Boundary invariants for the local-learning and dispatch gates."""
import torch


def test_learning_contrasts_are_conditional_and_stop_at_prefix_change():
    from learning_factorial import cells, contrasts
    arms = dict(cells())
    assert len(arms) == 4
    for key, flags in arms.items():
        assert key.startswith('11') and '--sigma-pi-cost-critic' in flags
        assert ('--bind-target-critic' in flags) == (key[2] == '1')
        assert ('--normalize-concepts' in flags) == (key[3] == '1')
        assert ('--no-normalize-concepts' in flags) == (key[3] == '0')
    assert all(k.startswith('1') and '--no-backprop' not in v for k, v in arms.items())
    def row(count, loss):
        return dict(lane_counts=[count], words=3, input_reconstruction=loss)
    effects = contrasts({'1000': [row(1,.25)] * 3,
                         '1100': [row(1,.5), row(2,.25), row(1,.5)]})
    assert effects['sigma-pi-cost-critic'] == {'1000': [.25, None, None]}


@torch.no_grad()
def test_bounded_document_hubs_survive_repeated_saturation():
    from TemporaryPools import BindSymbolLinks
    from IdentityCredit import BindTargetCritic
    from LocalLearning import LocalTrainingStep
    from util import TheDevice
    device = TheDevice.get()
    capacity = 8
    links = BindSymbolLinks(2, bind_slots=capacity, max_members=capacity + 1, device=device)
    scorer = BindTargetCritic().to(device)
    shape = {k: (x.shape, x.data_ptr()) for k, x in links.named_buffers()}
    active = torch.ones(2, dtype=torch.bool, device=device)
    vector = torch.rand(2, links.width, device=device)
    place = torch.rand(2, links.where_wires, device=device)
    for doc in range(32):
        step = LocalTrainingStep(.01)
        start = 1 + doc * 100
        for k in range(capacity):
            name = torch.full((2,), start+k, device=device, dtype=torch.long)
            links.bind_everywhere(scorer, active, name, name+50, vector, place, name,
                torch.rand(2, capacity, 14, device=device), links.sigma_active.clone(), step=step)
        assert links.sigma_active.all()
        saved = links.snapshot()
        extra = name + 1
        refused = links.bind_batch(active, extra, extra+50, vector, place, extra)
        assert (refused == -1).all()
        assert all(torch.equal(saved[k], x) for k, x in links.named_buffers())
        links.route(torch.ones_like(links.sigma_active, dtype=torch.float32),
                    torch.zeros_like(links.sigma_active, dtype=torch.float32),
                    cost=.05, rebate=.2, step=step)
        for k in range(capacity):
            links.release_identity(start+k)
        assert int(links.sweep_deleted()) == 2 * capacity
        step.publish_offline()
        assert torch.isfinite(scorer.cost_sigma).all()
        assert not links.link_valid.any() and (links.sigma_occ == -1).all()
        assert {k: (x.shape, x.data_ptr()) for k, x in links.named_buffers()} == shape


def test_resident_search_backlog_drops_only_obsolete_requests():
    from types import SimpleNamespace
    from MemoryCache import request, REQUESTS
    store = SimpleNamespace(_requests=[])
    for i in range(REQUESTS*3):
        request(store, i)
    assert store._requests == list(range(REQUESTS*2, REQUESTS*3))


def test_require_native_fails_before_recording(monkeypatch):
    import pytest
    import ContinuousBrick
    monkeypatch.setenv('BASICMODEL_REQUIRE_NATIVE_ROUND', '1')
    with pytest.raises(RuntimeError, match='sequential round fallback'):
        ContinuousBrick.run(None, None, 2)


def test_missing_ltm_domains_do_not_grow_the_catalog_or_match_events():
    from test_reference_ledger_tables import _mtm
    from Memory import STMChunks as C
    ledger = _mtm().reference_ledger
    domains = dict(ledger._codes._spaces)
    refs = ledger.entry_rows.new_tensor([[[C.OCCURRENCE, 3], [C.OCCURRENCE, 3]]])
    for name in ('unseen-a', 'unseen-b'):
        assert ledger.reference_seats(refs, refs.new_tensor([-1]), name).item() == -1
    assert domains == ledger._codes._spaces
    ledger.reserve_admission(48, 8)
    assert len(ledger.event_live) >= len(ledger.entry_live)*max(4, ledger.horizon)


def test_native_binding_preserves_identity_before_scope_reduction():
    from WffFrontier import Bindings, Cache, understand
    from test_parallel_wff import formula, addr
    f = formula([(-1,-1), (0,-1), (-1,-1), (1,2)])
    f = f._replace(identity=torch.tensor([[False, True, False, False]]),
                   weight=torch.rand(2, 4, 3))
    env = Bindings(torch.tensor([[7]]), torch.tensor([[3]]), torch.tensor([[7,-1,7,-1]]),
                   torch.rand(1,1,3,3,2), torch.tensor([[[.25,.5,.25]]]), torch.tensor([[0]]))
    with torch.enable_grad():
        expected = understand(f, addr(3), Cache.empty(f), env, 3)
    with torch.no_grad():
        actual = understand(f, addr(3), Cache.empty(f), env, 3, native=True)
    assert expected.complete.all() and actual.complete.all()
    torch.testing.assert_close(actual.idea, expected.idea)
    assert torch.equal(actual.cache.ready, expected.cache.ready)


def test_compiled_stm_producer_clears_only_turning_lanes():
    from Memory import STMChunks as C
    stm = list(C.empty(48, 8, 16, nodes=256))
    stm[C.BUFFER].uniform_()
    stm[C.ROOTS][:, :2] = torch.tensor([0, 2])
    stm[C.CHILDREN][:, 2] = torch.tensor([0, 1])
    state = C.with_roots(stm, stm[C.ROOTS])
    compiled = torch.compile(C.soft_reset_rows, backend='eager', fullgraph=True)
    for mask in (torch.arange(48) % 3 == 0, torch.arange(48) % 2 == 1):
        expected = C.clear(state, mask[:, None] & C.held(state))
        actual = compiled(state, mask)
        assert all(torch.equal(a,b) for a,b in zip(actual, expected, strict=True))


def test_pack_drain_leaves_expensive_successor_unread_and_fits_first():
    from StreamBrick import StreamBrickBatch, build_lane_stream_plan, packed_horizon
    lanes = [["a", "aa"]] * 3 + [["a", "aaaaaaa"]]
    batch = StreamBrickBatch([], lanes, [], [[False, False]]*4, [], [], None,
                             [False]*4, 2, continuous=True, batch_rounds=48)
    options = dict(ring=True, attention_budget=52,
                   unit_span_fn=lambda s: [(i, i+1) for i in range(len(s))])
    assert build_lane_stream_plan(batch, **options).round_bound == 48
    plan = build_lane_stream_plan(batch, pack_drain=True, **options)
    assert plan.round_bound == 28
    assert (plan.latest_start[:, 0] >= 0).all()
    assert plan.latest_start[:, 1].tolist() == [12, 12, 12, -8]
    assert packed_horizon([[1, 1], [9]], [[12, 12], [44]], 44) == 44
    assert packed_horizon([[1, 1], [1]], [[12, 12], [12]], 24, 18) >= 18


def test_tail_pumps_contribute_neither_bias_nor_denominator_to_accepted_samples():
    from SigmaPiOperator import Operator
    op = Operator(torch.eye(3), record=True)
    op.bounded_samples = True
    op.sample_mass = None
    x, y = torch.rand(3, 2), torch.rand(3, 2)
    op.record_sample(x, y)
    op.sample_live = torch.tensor(False)
    for _ in range(8):
        op.record_sample(torch.ones_like(x), torch.ones_like(y))
    op.sample_live = torch.tensor(True)
    op.record_sample(y, x)
    for value in op.sample_matrices():
        assert torch.equal(value, (x + y) / 2)


def test_temporal_read_and_write_are_independent_and_speech_reads_cached_root():
    from types import SimpleNamespace
    from Articulation import Temporal
    from MotorCortex import motor_root
    from Memory import STMChunks as C
    chooser = SimpleNamespace(_look_menu_columns=torch.tensor([0, 1]),
                              _push_menu_column=torch.tensor([2]),
                              _tree_menu_columns=torch.tensor([3]))
    scores = torch.tensor([[1., 0.]]).expand(3, -1)
    temporal = Temporal(torch.zeros_like(scores), scores, scores > 0)
    menu = temporal.menu(chooser, torch.zeros(3, 4), (None, None, None, torch.zeros(3)),
                         None, None, pushes=torch.tensor([1, 0, 1]),
                         available=torch.tensor([True, True, False]), independent=True)
    assert torch.equal(menu[:, 2:] > 0, torch.tensor([[True, True], [True, False], [False, True]]))
    assert menu[0, 2] == menu[1, 2] and menu[0, 3] == menu[2, 3]
    tree = [None] * (max(C.READY, C.IDEA)+1)
    tree[C.BUFFER] = torch.rand(2, 3, 4)
    tree[C.IDEA] = torch.rand(2, 3, 4, 2)
    tree[C.READY] = torch.zeros(2, 3, dtype=torch.bool)
    tree[C.READY][0, 2] = True
    result = motor_root(tree, torch.tensor([2, 1]))
    assert torch.equal(result[0], tree[C.IDEA][0, 2].amax(-1))
    assert torch.equal(result[1], tree[C.BUFFER][1, 1])


def test_recycled_column_stream_is_independent_of_tail_draws():
    from types import SimpleNamespace
    from Spaces import PartSpace
    device = torch.device('cpu')
    readers = SimpleNamespace(), SimpleNamespace()
    with torch.random.fork_rng(devices=[]):
        def column(reader):
            return torch.empty(8, device=device).normal_(generator=PartSpace._recycle_generator(reader, device))
        first = column(readers[0])
        torch.rand(300, device=device)
        assert torch.equal(first, column(readers[1]))
        second = column(readers[1])
        torch.rand(20, device=device)
        assert torch.equal(second, column(readers[0]))
        assert not torch.equal(first, second)
