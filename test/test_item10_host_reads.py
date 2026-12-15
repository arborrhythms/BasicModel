"""Device work inside the sentence must not extract Python scalars."""
import torch
from bench_sentence_speed import _run_host_read_census


def test_mask_is_read_once_across_copy_and_close():
    import Comprehension
    import SentenceBoundary
    from Meaning import ConceptualMeaning
    from dataclasses import replace

    mask = torch.tensor([True, False, True])
    roles = torch.ones(3, 5, requires_grad=True)
    def copies():
        m = ConceptualMeaning.from_payload(roles, depth=3, layout='infix', role_mask=mask)
        return (m, m.detached(), m.snapshot(), m.annotated(bindings=()),
                replace(m), Comprehension.detached(m), SentenceBoundary.detached(m))

    results, reads = _run_host_read_census(copies)
    assert reads['total'] <= 1, reads
    mask.zero_()
    flags, reads = _run_host_read_census(lambda: [v.role_mask_flags() for v in results])
    assert flags == [(True, False, True)] * len(results)
    assert reads['total'] == 0
    assert all(not v.roles.requires_grad for v in results[-2:])


def test_tree_and_reachability_without_host_predicates():
    from test_item10_order_contract import tree, apply
    from Memory import STMChunks as C
    from OrderContract import tree_types
    from TemporaryPools import BindSymbolLinks
    state = apply(tree([4, 7]), 'part')
    children = torch.tensor([[[1, 2], [2, -1], [3, -1], [0, -1], [-1, -1]]])
    start = torch.tensor([[True, False, False, False, False]])
    for row, expected in ((7, 2), (-1, -1)):
        state[C.ROWS][0, 1] = row
        (orders, reach), reads = _run_host_read_census(
            lambda: (tree_types(state)[0], BindSymbolLinks.reachable(children, start)))
        assert reads['total'] == 0, reads
        assert orders[0, 2] == expected
        assert reach.tolist() == [[True, True, True, True, False]]


def test_ambiguous_paired_inverse_stays_on_device():
    from SigmaPi4 import SparseSigma4
    layer = SparseSigma4(5, 2, 4, n_candidates=1)
    layer.full_start = 1
    inputs = torch.arange(2, 5)
    a = torch.rand(2, 2, 2)
    sparse = torch.zeros(3, 2)
    def solve():
        return layer._complete_inverse(sparse, a, inputs, None, None, nonneg_both_lanes=True)
    for occupied in (False, True):
        if occupied:
            layer.set_w(layer.add_read(0, 2), .5)
        value, reads = _run_host_read_census(solve)
        assert reads['total'] == 0, reads
        assert value.isfinite().all()
        if occupied:
            supported = layer._complete_inverse(sparse, a, inputs, None, torch.ones(3, dtype=torch.bool),
                                                nonneg_both_lanes=True)
            assert torch.equal(value, supported)


def test_query_winners_share_one_packet_and_respect_record_limit(monkeypatch):
    import ExtendedRecall
    import MemoryActivity
    from types import SimpleNamespace
    from Queries import ThoughtLTMCapability
    from QueryWork import QueryWorkBudget

    class Window:
        _concept_owner = staticmethod(object)
        ltm_window = 3
        trust = torch.tensor([0., .5, -.9, .8])
        episodic_values = torch.ones(4, 2)

        def __len__(self):
            return 4

        def occurrence_of(self, row):
            return ('row', row)

    store = Window()
    read = []
    monkeypatch.setattr(MemoryActivity, 'accessed', lambda store, row: read.append(row))
    monkeypatch.setattr(ExtendedRecall, 'forest', lambda *a, **kw: (1,))
    monkeypatch.setattr(ExtendedRecall, 'matches', lambda store, forest: SimpleNamespace(
        ids=torch.arange(1, 4), values=torch.tensor([[1., .2], [1., .1], [.9, .1]])
        if forest else torch.zeros(3, 2)))
    monkeypatch.setattr(ExtendedRecall, 'pervasion', lambda *a, **kw: dict(support_true=0., support_false=0.))
    cap = ThoughtLTMCapability(store=lambda: store, equal=lambda a, b: 0., tau_id=.6)

    def query(limit=1):
        return cap._region_evidence(None, max_records=limit, work=QueryWorkBudget(128))

    first = query()
    assert read == [1] and first['incomplete'] == ('record_limit',)
    assert first['existence'] == (.5, float(torch.tensor(.1)))
    assert first['exact'] == (.5, 0.)
    result, census = _run_host_read_census(lambda: query(3))
    assert census['total'] == 1, census
    assert read == [1, 1, 2, 3]
    assert result['existence_witnesses'] == ((('row', 3),), (('row', 2),))
    store.episodic_values.zero_()
    assert query()['records_scanned'] == 0
    assert _run_host_read_census(query)[1]['total'] == 0


def test_fresh_look_owns_evidence_and_scales_in_field_dtype():
    from Understanding import ConceptualField
    evidence = torch.rand(32, 4, 11, 2, dtype=torch.bfloat16, requires_grad=True)
    names = torch.arange(32)
    field = ConceptualField.from_composition(names, evidence, None, None, None)
    assert field.evidence is evidence
    names.zero_()
    assert field.concept_ids[-1] == 31
    weights = torch.rand(4, 11, requires_grad=True)
    result = field.scaled_at_locations(weights)
    assert result.evidence.dtype == evidence.dtype
    result.evidence.sum().backward()
    assert weights.grad.isfinite().all() and evidence.grad.isfinite().all()


def test_field_pi_backward_keeps_original_routes_without_expanded_saves():
    from Layers import OrderFieldPi
    pi = OrderFieldPi(7, 32, 3)
    with torch.no_grad():
        pi.coordinates[:, 0] = 2
        pi.exponents[:, 0] = 1
    x = torch.rand(8, 11, 2, 7, requires_grad=True)
    saved = []

    def pack(value):
        saved.append(value.shape)
        return value.detach()

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        sparse, dense = pi(x, x.new_zeros(32, 8, 11, 2))
    assert not any(len(shape) == 5 and shape[-2] > 1 for shape in saved)
    pi.coordinates[:, 0] = 4
    sparse.sum().backward()
    expected = torch.zeros_like(x)
    expected[..., 2] = 32
    torch.testing.assert_close(x.grad, expected, rtol=0, atol=0)
    assert dense.shape == (3, 8, 11, 2)


def test_round_constants_survive_eval_and_refresh_after_layout_change():
    from types import SimpleNamespace
    from RoundTensors import index_range, row_table
    owner = SimpleNamespace()
    device = torch.device('cpu')
    with torch.inference_mode():
        old = row_table(owner, 'ids', (0, 1), device)
        positions = index_range(4, device)
    assert old is row_table(owner, 'ids', (0, 1), device)
    assert positions is index_range(4, device)
    changed = row_table(owner, 'ids', (1, 0), device)
    assert torch.equal(changed, old.flip(0))
    values = torch.rand(4, requires_grad=True)
    values[positions][old].sum().backward()
    assert torch.equal(values.grad, torch.tensor([1., 1., 0., 0.]))


def test_first_pi_topology_publishes_without_device_reads():
    from OrderZero import SparsePositivePi
    rows = [['ab', 'a', 'b'], ['c'], ['abcde', 'a', 'b', 'c', 'd', 'e', 'a'], [], ['de', 'd', 'e']]
    published, appended = SparsePositivePi(6, 18), SparsePositivePi(6, 18)
    for layer in (published, appended):
        layer.append(['stale', 'x'])
    appended.clear()
    for keys in rows:
        appended.append(keys)
    _, reads = _run_host_read_census(lambda: published.refresh_members(rows))
    assert reads['total'] == 0, reads
    # A row longer than three seats continues on a tied extension row.
    assert published.active_out == appended.active_out == 7
    for name in ('indices', 'mask', 'raw_values', 'tied_next', 'row_owner', '_active_out_buf'):
        assert torch.equal(getattr(published, name), getattr(appended, name)), name
    assert (published.keys, published.members, published.n_rows, published.nnz) == \
        (appended.keys, appended.members, appended.n_rows, appended.nnz)
    published._row_member_keys = []
    assert [published.row_members(r) for r in range(len(rows))] == [list(dict.fromkeys(k)) for k in rows]
    assert published.rows_reading('a') == appended.rows_reading('a') == [0, 2]
