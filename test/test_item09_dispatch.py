import torch


def test_pump_witness_distinguishes_exploration_from_menu_changes():
    from check_ring_parity import parameter_errors
    key = 'precommit.pump.0.'
    actions = key + 'actions'
    left = {actions: torch.tensor([[3], [1]]), key+'scores': torch.ones(2, 1, 3),
            key+'legal': torch.ones(2, 1, 3, dtype=torch.bool), key+'draws': torch.ones(2, 1, 4)}
    right = {k: v.clone() for k, v in left.items()}
    right[actions][1] = 2
    right[key+'draws'][1, 0, 2] = .5
    witness = parameter_errors(left, right, [actions])[actions]['first_choice']
    assert witness == dict(tick=1, lane=0, sequential=1, replay=2,
                           same_legal=True, score_delta=0., same_draw=False,
                           first_draw_change=1, replay_draw_at_sequential_ticks=[])
    right[key+'legal'][1, 0, 1] = False
    right[key+'draws'].copy_(left[key+'draws'])
    witness = parameter_errors(left, right, [actions])[actions]['first_choice']
    assert witness['same_draw'] and not witness['same_legal']


def test_warm_recording_reuses_layout_without_reusing_storage(monkeypatch):
    import MLXTraining as m
    x = torch.randn(3, 5).T
    ids = torch.tensor([0, 2])
    def body(x):
        return (x.index_select(-1, ids), x.gather(1, ids.expand(5, 2)),
                x @ x.T, x.to(torch.float64), x.any(1), x.new_zeros((4, 2)),
                torch.scalar_tensor(1., dtype=x.dtype), x.clone(), x[:, :2],
                torch.cat((x, x), 1), torch.stack((x, x)), x.flip((1,)),
                x.sum(), x.mean(0), x.argmax(-1), x.cumsum(1), x.amin(-1),
                x.index_add(0, ids, x[:2]))
    expected = body(x)
    def record():
        with m.Page(None, resident=True):
            return body(x)
    first = record()
    def unexpected(x):
        raise AssertionError('repeated meta probe')
    monkeypatch.setattr(m, '_shape', unexpected)
    second = record()
    for a, b, ref in zip(first, second, expected, strict=True):
        assert (b.shape, b.stride(), b.dtype) == (ref.shape, ref.stride(), ref.dtype)
        assert (a.data_ptr() == b.data_ptr()) == (ref.data_ptr() == x.data_ptr())


def test_member_norm_preserves_ordered_recurrence(monkeypatch):
    from MemberCut import observe_ordered
    counts = torch.randint(4, (45, 7)).float()
    args = (torch.rand(7, 4), torch.rand(3, 4), torch.rand(3, 4), torch.rand(3),
            torch.zeros(3, dtype=torch.long), counts, counts.sum(1, keepdim=True),
            counts > 0, torch.rand(45, 3) > .5, torch.randint(7, counts.shape))
    # Recompute the reference through the former wrapper, restoring
    # vector_norm inside Tensor.norm itself to avoid recursion.
    norm = torch.linalg.vector_norm
    def previous(x, **kwargs):
        with monkeypatch.context() as patch:
            patch.setattr(torch.linalg, 'vector_norm', norm)
            return x.norm(**kwargs)
    with monkeypatch.context() as patch:
        patch.setattr(torch.linalg, 'vector_norm', previous)
        expected = observe_ordered(args, .03, .997)
    def unexpected(*a, **kw):
        raise AssertionError('Tensor.norm wrapper')
    monkeypatch.setattr(torch.Tensor, 'norm', unexpected)
    for a, b in zip(expected, observe_ordered(args, .03, .997), strict=True):
        assert torch.equal(a, b)


def test_resident_exclusions_use_the_prepared_idea_revision(monkeypatch):
    from Memory import Ideas
    from MLXTraining import Page

    store = Ideas(8, capacity=16, relation_capacity=16)
    for i in range(16):
        store.append_idea(torch.eye(8)[i % 2], trust=.8)
    calls = []
    def order(row):
        calls.append(row)
        return 0
    monkeypatch.setattr(store, 'order_of_row', order)
    assert store.prepare_observations()
    assert calls == list(range(16))
    with Page(None, resident=True):
        mask = store.coordinate_exclusion_mask()
    assert mask.shape == (1, 8, 8)
    assert calls == list(range(16))
    assert store.coordinate_exclusion_mask()[0, 0, 1]
