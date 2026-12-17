"""Device work inside the sentence must not extract Python scalars."""
import torch
from HostReads import accelerator_rules
from bench_sentence_speed import _run_host_read_census


def test_mask_stays_on_device_across_copy_and_close():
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
    assert reads['total'] == 0, reads
    mask.zero_()
    flags, reads = _run_host_read_census(lambda: torch.stack([v.role_mask for v in results]))
    assert flags.tolist() == [[True, False, True]] * len(results)
    assert all(v.role_mask_flags() == (True, False, True) for v in results)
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
        with accelerator_rules():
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


def _dispatched(fn):
    from torch.utils._python_dispatch import TorchDispatchMode

    class Count(TorchDispatchMode):
        total = 0

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            self.total += 1
            return func(*args, **(kwargs or {}))

    with Count() as count:
        value = fn()
    return value, count.total


def test_reachability_covers_long_paths_shared_children_and_cycles():
    from TemporaryPools import BindSymbolLinks
    for n in (1, 2, 3, 5, 8, 9, 33, 128):
        chain = torch.full((1, n, 2), -1)
        chain[0, :-1, 0] = torch.arange(1, n)
        # Any graph, cycles and shared children included, beside the longest path.
        children = torch.cat((chain, torch.randint(-1, n, (3, n, 2))))
        starts = torch.rand(4, n) < .2
        starts[0] = torch.arange(n) == 0
        expected = []
        for links, start in zip(children.tolist(), starts.tolist(), strict=True):
            seen, todo = set(), [i for i, live in enumerate(start) if live]
            while todo:
                node = todo.pop()
                if node not in seen:
                    seen.add(node)
                    todo.extend(c for c in links[node] if c >= 0)
            expected.append([i in seen for i in range(n)])
        # The level walk that eager CPU code takes agrees with the device closure.
        assert BindSymbolLinks.reachable(children, starts).tolist() == expected
        with accelerator_rules():
            reach, reads = _run_host_read_census(lambda: BindSymbolLinks.reachable(children, starts))
        assert reach.tolist() == expected
        assert reads['total'] == 0, reads


def test_reachability_work_grows_with_the_logarithm_of_the_bank():
    from TemporaryPools import BindSymbolLinks
    counts = {}
    for n in (32, 64, 128):
        children, starts = torch.full((2, n, 2), -1), torch.ones(2, n, dtype=torch.bool)
        with accelerator_rules():
            counts[n] = _dispatched(lambda: BindSymbolLinks.reachable(children, starts))[1]
    assert counts[128] - counts[64] == counts[64] - counts[32] < 10, counts


def test_sparse_admission_reads_one_packet_per_row():
    from Layers import SparsePositiveSVDLayer
    layer = SparsePositiveSVDLayer(9, 2, max_k=2, tied_headroom=2)
    placed = {}
    for inp, weight, seat, rows in ((4, 1., (0, 0), 1), (7, 2., (0, 1), 1), (4, 3., (0, 0), 1),
                                    (1, 4., (2, 0), 1), (8, 5., (2, 1), 2), (1, 6., (2, 0), 2)):
        got, reads = _run_host_read_census(lambda: layer.admit(0, inp, weight))
        assert got == seat and reads['total'] == rows, (inp, got, reads)
        placed[seat] = (inp, weight)
    for seat, (inp, weight) in placed.items():
        assert layer.mask[seat] and layer.indices[seat] == inp and layer.raw_values[seat] == weight
    assert layer.tied_next.tolist() == [2, -1, -1, -1] and layer.active_out == 3


def test_columns_in_use_share_one_read():
    from Spaces import _columns_in_use
    pair, single = torch.zeros(5, 4, 2), torch.zeros(3, 2)
    pair[2, 1, 1] = -1.
    pair[0, 3, 0] = .5
    single[1, 0] = 1.
    used, reads = _run_host_read_census(lambda: _columns_in_use(dict(pair=pair, single=single, none=None)))
    assert used == dict(pair={1, 3}, single={0}, none=set())
    assert reads['total'] == 1, reads


def test_batch_report_accumulates_costs_without_host_reads():
    import Models
    from types import SimpleNamespace
    from unittest.mock import patch
    owner = SimpleNamespace(_what_report_state=lambda: report, environment=SimpleNamespace(diagnostics_enabled=True))
    report = dict(families={}, batches=0, sentences=0, seconds=0.)
    kinds = [SimpleNamespace(relation=SimpleNamespace(value=v)) for v in ('what', 'what', 'where')]
    answer, recon = torch.rand(()), torch.rand(())
    with patch.object(Models, 'question_batch', lambda q: q):
        _, reads = _run_host_read_census(
            lambda: Models.BasicModel._record_what_batch(owner, kinds, answer, recon))
    assert reads['total'] == 0, reads
    assert report['families']['what'] == dict(batches=2, answer_cost_sum=2 * float(answer),
                                              reconstruction_cost_sum=2 * float(recon))
    assert report['families']['where']['batches'] == 1


def test_unchanged_live_bank_is_not_assembled_again(monkeypatch):
    import weakref
    import LookNetwork
    from types import SimpleNamespace

    class Book:
        W = torch.rand(6, 8)
        mereology = SimpleNamespace(meaning_pairs=3, percept_event_width=2, placement=torch.rand(6, 3))

    book, bank, built = Book(), LookNetwork._CodebookBank(), []
    bank.rows, bank._codebook_ref, bank._inv_norm_cache = 6, weakref.ref(book), None
    live_codes = LookNetwork.live_codes
    monkeypatch.setattr(LookNetwork, 'live_codes', lambda *a: built.append(1) or live_codes(*a))
    read = lambda: bank._codebook_weights_and_inv_norm(torch.device('cpu'), torch.float32)
    first = read()
    again = read()
    assert len(built) == 1 and all(a is b for a, b in zip(first, again, strict=True))
    book.mereology.placement.add_(1.)
    moved, norm = read()
    assert len(built) == 2
    torch.testing.assert_close(moved, live_codes(book, 6), rtol=0, atol=0)
    torch.testing.assert_close(norm, moved.norm(dim=-1).reciprocal(), rtol=0, atol=0)


def test_symbol_match_reads_each_streams_own_keys():
    from Expectation import match_symbols
    for banks in (1, 3):
        keys = torch.rand(banks, 20, 6)
        want = torch.stack([torch.randperm(20)[:4] for _ in range(3)])
        values = keys.expand(3, -1, -1).gather(1, want[..., None].expand(-1, -1, 6))
        index, matched = match_symbols(keys, values)
        assert torch.equal(index, want) and matched.all()
        assert not match_symbols(keys, values + 1.)[1].any()


def test_symbol_match_broadcast_keys_do_not_require_a_flat_batch_copy():
    from Expectation import match_symbols
    keys = torch.rand(1, 24, 7)
    values = keys[:, ::3].expand(4, -1, -1)
    bank = torch.arange(24)
    identities = bank[::3].repeat(4, 1)
    identities[1::2, ::2] = -1
    actual = match_symbols(keys.expand(4, -1, -1), values, identities=identities, bank_ids=bank)
    expected = match_symbols(keys, values, identities=identities, bank_ids=bank)
    for got, want in zip(actual, expected, strict=True):
        torch.testing.assert_close(got, want, rtol=0, atol=0)


def test_anticipation_checkpoint_has_exact_parameter_gradients():
    from types import SimpleNamespace
    from Expectation import ActivationPredictor
    from SymbolField import _anticipate_core
    from HostReads import HostReads, accelerator_rules
    keys = torch.rand(1024, 8)
    orders = torch.arange(len(keys)) % 2
    predictor = ActivationPredictor(8, hidden=16)
    owner = SimpleNamespace(_inter_predictor=predictor, _bank_keys=keys, _bank_order_count=2,
        _bank_orders=orders, _bank_addresses=torch.arange(len(keys)),
        _prediction_inputs=lambda inputs, orders: (*inputs, orders))
    values = keys[:6].expand(4, -1, -1)
    identities = torch.arange(6).expand(4, -1)
    lanes = torch.rand(4, 6, 2)
    weights = tuple(predictor.parameters())
    with accelerator_rules(), HostReads() as census:
        bank, actual, context, source, _ = _anticipate_core(
            owner, lanes, values, orders[:6].expand(4, -1), identities)
        gradients = torch.autograd.grad(actual.sum(), weights)
    census.assert_boundary()
    expected = predictor(bank, context, source, orders)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(gradients, torch.autograd.grad(expected.sum(), weights), rtol=0, atol=0)


def test_simultaneous_replay_preserves_tied_gradients():
    from ConceptEvidence import simultaneous
    # Repeated evidence forces shared maxima and the last stream is absent.
    x = torch.randint(0, 3, (1025, 2, 17, 2)).float().requires_grad_()
    support = torch.rand(2, 17, 17) > .5
    support[1].zero_()
    saved = []
    def pack(t):
        saved.append(t.numel())
        return t
    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        actual = simultaneous(x, support)
    assert max(saved) <= x.numel()
    # Original eager tile schedule, including its reduction order. Splitting
    # the inventory instead would change the floating-point sum of ties.
    tile = max(1, (1 << 20) // x.numel())
    absent = ~support
    expected = torch.cat([x.unsqueeze(2).masked_fill(mask[None, ..., None], -torch.inf).amax(3)
                          for mask in absent.split(tile, dim=1)], dim=2)
    expected = expected.masked_fill(absent.all(-1)[None, ..., None], 0.)
    dy = torch.rand_like(expected)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(torch.autograd.grad(actual, x, dy),
                               torch.autograd.grad(expected, x, dy), rtol=0, atol=0)
