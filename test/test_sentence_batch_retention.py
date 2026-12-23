"""Retained rows have one tensor operation graph per batch."""
from types import SimpleNamespace

import pytest
import torch


@pytest.fixture(params=['cpu', 'mps'])
def device(request):
    if request.param == 'mps' and not torch.backends.mps.is_available():
        pytest.skip('requires Metal')
    return torch.device(request.param)


def test_stream_selection_preserves_values_and_gradients_with_flat_graph(device):
    from SentenceCompose import select_streams
    operations = []
    def backend(graph, inputs):
        operations.append(sum(node.op == 'call_function' for node in graph.graph.nodes))
        return graph.forward
    for batch in (4, 16):
        values = [torch.randn(batch, 5, 3, device=device).requires_grad_()
                  for _ in range(3)]
        winners = torch.arange(batch, device=device) % 3
        function = torch.compile(lambda values, winners: select_streams(values, winners),
                                 backend=backend, fullgraph=True, dynamic=False)
        selected = function(values, winners)
        expected = torch.stack([values[int(winners[row])][row] for row in range(batch)])
        torch.testing.assert_close(selected, expected, rtol=0, atol=0)
        actual_grad = torch.autograd.grad(selected.square().sum(), values, retain_graph=True)
        expected_grad = torch.autograd.grad(expected.square().sum(), values)
        for actual, wanted in zip(actual_grad, expected_grad, strict=True):
            torch.testing.assert_close(actual, wanted, rtol=0, atol=0)
    assert len(operations) == 2 and operations[0] == operations[1]


def test_temporal_head_publication_uses_each_stream_tick_and_restores(device):
    from Proprioception import CarriedState
    state = CarriedState().to(device)
    state.reserve_heads(4, 20)
    def publication(ticks, heads):
        state.publish_heads(ticks, heads)
        return state.root_at(torch.arange(len(heads), device=heads.device), ticks)
    captured = torch.compile(publication, backend='eager', fullgraph=True)
    oracle = {}
    for ticks, heads in [([5, 6, 7, 8], [11, -9, 13, -17]),
                         ([3, 5, 5, 8], [-21, 22, -1, 0]),
                         ([5, 6, 5, 6], [-25, 31, 42, -18]),
                         ([8, 8, 8, 8], [0, -1, 0, -1])]:
        ticks, heads = torch.tensor(ticks, device=device), torch.tensor(heads, device=device)
        for stream, (tick, head) in enumerate(zip(ticks.tolist(), heads.tolist())):
            if head not in (-1, 0):
                oracle[stream, tick] = head
        actual = captured(ticks, heads)
        assert actual.tolist() == [oracle.get((stream, tick), -1) for stream, tick in enumerate(ticks.tolist())]
        probes = [(stream, tick) for stream in range(-1, 6) for tick in range(-1, 10)]
        stream, tick = torch.tensor(probes, device=device).T
        assert state.root_at(stream, tick).tolist() == [oracle.get(pair, -1) for pair in probes]
    restored = CarriedState().to(device)
    restored.load_state_dict(state.state_dict(), strict=True)
    assert restored.root_at(stream, tick).tolist() == state.root_at(stream, tick).tolist()
    restored.forget_heads(torch.tensor([31, 42], device=device), relations=True)
    restored.forget_heads(torch.tensor([23, 16], device=device), relations=False)
    kept = {key: value for key, value in oracle.items() if value in (31, 42, -25, -18)}
    assert restored.root_at(stream, tick).tolist() == [kept.get(pair, -1) for pair in probes]
    restored.publish_heads(4, [52, -28])
    assert restored.root_at(torch.tensor([0, 1]), 4).tolist() == [52, -28]


def test_temporal_publication_has_a_flat_batch_graph(device):
    from TemporalHeads import publish
    operations = []
    def backend(graph, inputs):
        operations.append(sum(node.op == 'call_function' for node in graph.graph.nodes))
        return graph.forward
    for batch in (4, 16):
        rows = torch.full((32, batch + 1), -1, device=device, dtype=torch.long)
        ticks = torch.arange(batch, device=device) % 3 + 6
        heads = -torch.arange(batch, device=device) - 3
        function = torch.compile(publish, backend=backend, fullgraph=True, dynamic=False)
        result = function(rows, ticks, heads)
        for b in range(batch):
            assert result[ticks[b] - 6, b + 1] == heads[b]
        assert result[3:].eq(-1).all()
    assert operations[0] == operations[1]


@pytest.mark.parametrize('sequential', [True, False])
def test_batched_relation_translation_preserves_stream_allocation_order(device, sequential):
    from Memory import OCCURRENCE, SYMBOL, RELATION
    from ReadingMemory import translate_batch
    operations = []
    def backend(graph, inputs):
        operations.append(sum(sum(node.op == 'call_function' for node in module.graph.nodes)
                              for module in graph.modules() if isinstance(module, torch.fx.GraphModule)))
        return graph.forward
    for batch in (4, 16):
        handles = torch.tensor([7, 9, 14], device=device).expand(batch, -1)
        active = torch.ones(batch, 3, device=device, dtype=torch.bool)
        active[2::3, 2] = False
        active[3::4] = False
        ends, roots = [], []
        for b in range(batch):
            ends.append([[(SYMBOL, 100+b % 2), (SYMBOL, 200)],
                         [(RELATION, 7), (OCCURRENCE, 1000+b)],
                         [(SYMBOL, 300), (RELATION, 9)]])
            roots.append((OCCURRENCE, 1000+b) if b % 4 == 3 else (RELATION, 9 if b % 3 == 2 else 14))
        endpoints, heads = torch.tensor(ends, device=device), torch.tensor(roots, device=device)
        refs = torch.zeros(96, 2, device=device, dtype=torch.long)
        tags = torch.zeros(96, 2, device=device, dtype=torch.uint8)
        refs[1] = torch.tensor([100, 200], device=device)
        tags[1] = SYMBOL
        blocked = tags[:, 0] != 0
        blocked[0] = True
        known = {((SYMBOL, 100), (SYMBOL, 200)): 1}
        next_id = 2
        expected_names = torch.zeros_like(handles)
        expected_pairs = torch.zeros_like(endpoints)
        expected_fresh = torch.zeros_like(active)
        expected_roots = []
        for b in range(batch):
            local = {}
            for c in range(3):
                if not bool(active[b, c]):
                    continue
                pair = tuple((kind, local.get(value, value) if kind == RELATION else value) for kind, value in ends[b][c])
                fresh = pair not in known
                if fresh:
                    known[pair] = next_id
                    next_id += 1
                name = known[pair]
                local[(7, 9, 14)[c]] = name
                expected_names[b, c] = name
                expected_pairs[b, c] = torch.tensor(pair, device=device)
                expected_fresh[b, c] = fresh
            kind, root = roots[b]
            expected_roots.append((kind, local.get(root, root) if kind == RELATION else root))
        function = torch.compile(lambda *args: translate_batch(*args, sequential=sequential),
                                 backend=backend, fullgraph=True, dynamic=False)
        actual = function(handles, endpoints, heads, active, refs, tags, blocked, refs.new_tensor(2))
        assert torch.equal(actual[0], expected_names)
        assert torch.equal(actual[1], expected_pairs)
        assert torch.equal(actual[2], expected_fresh)
        assert actual[3].tolist() == [list(root) for root in expected_roots]
        assert int(actual[4]) == next_id and bool(actual[5])
        for pair, name in known.items():
            assert tuple(zip(tags[name].tolist(), refs[name].tolist())) == pair
        # The same device loop and scalar allocation order for a wider batch.
    assert operations[0] == operations[1]


def test_sequential_pair_publication_matches_ordinary_writer(device):
    from Memory import LTM1, SYMBOL, RELATION
    from ReadingMemory import _publish_sequential_pairs
    result, expected = [LTM1(32).to(device) for _ in range(2)]
    for store in (result, expected):
        store.add((SYMBOL, 20), (SYMBOL, 21), symbol=2, truth_plus=.3, surprise=.45)
    refs, tags = result.refs.clone(), result.ref_kinds.clone()
    samples = [(3, (RELATION, 2), (SYMBOL, 22), True, .5, .1, .25),
               (2, (SYMBOL, 20), (SYMBOL, 21), False, .7, .2, .15),
               (3, (RELATION, 2), (SYMBOL, 22), False, .2, .6, .15),
               (4, (SYMBOL, 23), (RELATION, 3), True, .9, 0., .65),
               (2, (SYMBOL, 20), (SYMBOL, 21), False, .1, .8, .75)]
    names, fresh, observed = [], [], []
    for handle, left, right, new, plus, minus, activity in samples:
        expected.add(left, right, symbol=handle, truth_plus=plus, truth_minus=minus, surprise=activity)
        names.append(handle)
        fresh.append(new)
        observed.append([plus, minus, activity])
        tags[handle] = tags.new_tensor([left[0], right[0]])
        refs[handle] = refs.new_tensor([left[1], right[1]])
    class Allocator:
        next_id = 3

        def new_concept(self):
            self.next_id += 1

    allocator = Allocator()
    _publish_sequential_pairs(result, allocator, refs, tags, refs.new_tensor(5), refs.new_tensor(names),
                              torch.tensor(fresh, device=device), result.activity.new_tensor(observed))
    assert allocator.next_id == 5 and len(result) == len(expected)
    for column in (*result.columns, 'relation_order'):
        assert torch.equal(getattr(result, column), getattr(expected, column))
    assert result.find((SYMBOL, 23), (RELATION, 3)) == 4


def test_kept_output_is_the_paths_and_retains_prior_packed_output_where_absent(device):
    from Output import AnswerConstruction
    from SentencePath import keep_output
    def path(name, width):
        values = torch.arange(3 * width, device=device).reshape(3, width) + 10 * name
        answer = AnswerConstruction(values, None, values, values, values, (), tuple(str(name) for _ in values))
        return SimpleNamespace(construction=answer, output_trace=(values,))
    previous = path(5, 3)
    slots = torch.tensor([True, False, True], device=device)
    model = SimpleNamespace(_kept_path_output=previous.construction,
                            _kept_path_output_actions=previous.output_trace[0])
    keep_output(model, path(1, 4), slots)
    assert model._kept_path_output.texts == ('1', '5', '1')
    assert model._kept_path_output.surface.tolist() == [[10, 11, 12, 13], [53, 54, 55, 0], [18, 19, 20, 21]]
    assert model._kept_path_output_actions.tolist() == [[10, 11, 12, 13], [53, 54, 55, -1], [18, 19, 20, 21]]


def test_retained_rows_keep_stream_names_local_and_translate_referent_chains(device):
    from Memory import OCCURRENCE, RELATION, SYMBOL
    from ReadingMemory import retained_rows
    operations = []

    def backend(graph, _inputs):
        operations.append(sum(node.op == 'call_function' for node in graph.graph.nodes))
        return graph.forward

    for batch in (4, 16):
        # The same local names designate different payload on every stream.
        names = torch.tensor([500, 3, 46], device=device).repeat(batch, 1)
        handles = names.new_tensor([9, 12]).repeat(batch, 1)
        endpoints = names.new_tensor([[(OCCURRENCE, 46), (SYMBOL, 53)],
                                      [(RELATION, 9), (OCCURRENCE, 46)]]).repeat(batch, 1, 1, 1)
        referents = names.new_tensor([(SYMBOL, 4), (SYMBOL, 5), (OCCURRENCE, 3)]).repeat(batch, 1, 1)
        heads = names.new_tensor([(RELATION, 12), (OCCURRENCE, 46),
                                  (OCCURRENCE, 500), (OCCURRENCE, 76)]).repeat(batch // 4, 1)
        shared = torch.arange(batch, device=device) % 4 == 3
        read = torch.compile(retained_rows, backend=backend, fullgraph=True, dynamic=False)
        args = (heads, handles, handles >= 0, endpoints, names, names >= 0, referents,
                names.new_tensor(1000), shared, names.new_tensor([76]), names.new_zeros(80))
        kept, relations, moved, refs, pairs, roots, valid = read(*args)
        assert valid
        first = 1001
        for b in range(batch):
            ideas = [[1, 2], [1, 2], [0], []][b % 4]
            assert kept[b].nonzero().flatten().tolist() == ideas
            assert relations[b].tolist() == [b % 4 == 0] * 2
            assert moved[b, ideas].tolist() == list(range(first, first + len(ideas)))
            if b % 4 < 2:
                assert refs[b, 2].tolist() == [OCCURRENCE, first]
            if b % 4 == 0:
                assert pairs[b, 1, 1].tolist() == [OCCURRENCE, first + 1]
            expected = [(RELATION, 12), (OCCURRENCE, first + 1), (OCCURRENCE, first), (OCCURRENCE, 76)]
            assert roots[b].tolist() == list(expected[b % 4])
            first += len(ideas)
    assert operations[0] == operations[1]


def test_shared_tick_partial_rewrites_match_per_stream_merge(device):
    from TemporalHeads import publish

    rows = torch.full((5, 7), -1, device=device, dtype=torch.long)
    def shared(rows, tick, heads):
        return publish(rows, tick, heads)
    scalar = torch.compile(shared, fullgraph=True, backend='eager')
    for tick, names in [(7, [15, -9, 0, 17]), (3, [-1, 21]), (12, [2, 3, 4, 5, 6, 7]),
                        (5, [31, 32]), (4, [-3]), (7, [0, -1, 16]), (24, [-1, 0])]:
        heads = rows.new_tensor(names)
        when = rows.new_tensor(tick)
        expected = publish(rows, when.expand_as(heads), heads)
        updated = scalar(rows, when, heads)
        assert torch.equal(updated, expected)
        rows = updated
    assert rows[:, 0].tolist() == [3, 4, 5, 7, 12]
    assert rows[3].tolist() == [7, 15, -9, 16, 17, -1, -1]


def test_temporal_heads_random_stream_batches_match_coordinate_map(device):
    from TemporalHeads import publish

    rows = torch.full((11, 33), -1, device=device, dtype=torch.long)
    expected = {}
    for width in (32, 7, 1, 19, 32):
        ticks = torch.randint(11, (width,), device=device)
        names = torch.randint(-12, 13, (width,), device=device)
        for stream, (tick, name) in enumerate(zip(ticks.tolist(), names.tolist(), strict=True)):
            if name not in (0, -1):
                expected.setdefault(tick, [-1] * 32)[stream] = name
        rows = publish(rows, ticks, names)
        assert rows.tolist() == [[tick, *expected[tick]] for tick in sorted(expected)] + [
            [-1] * 33 for _ in range(11 - len(expected))]


def test_host_head_batch_reserves_all_distinct_ticks(device):
    from Proprioception import CarriedState

    state = CarriedState().to(device)
    ticks = list(reversed(range(32)))
    heads = [i + 1 if i % 2 else -i - 2 for i in range(32)]
    state.publish_heads(ticks, heads)
    assert state.root_at(torch.arange(32, device=device), ticks).tolist() == heads
    state.publish_heads(torch.tensor(ticks), [-1, 0] + heads[2:])
    assert state.root_at(torch.arange(32, device=device), ticks).tolist() == heads
