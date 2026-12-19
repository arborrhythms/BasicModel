"""Source and exported graph agreement for the real pump's tensor primitives."""
import torch
from PumpExport import capture, gather, stable_sort


def test_gather_block_slices_and_scalar_indices():
    x = torch.randn(3, 4, 5, 2)
    for index in (torch.randint(4, (3, 6, 5, 2)),
                  torch.randint(4, (3, 6, 1, 1)).expand(3,6,5,2),
                  torch.randint(4, (1, 2, 1, 2)),
                  torch.empty(2,0,5,2,dtype=torch.long)):
        assert torch.equal(gather(x, -3, index), x.gather(-3, index))


def test_tied_symbol_ids_and_max_stable_sort():
    ids = torch.tensor([[1, -1, 1, torch.iinfo(torch.long).max, 0],
                        [0, -1, 2, torch.iinfo(torch.long).max, 0]])
    for dim in (0,1,-1):
        for descending in (True, False):
            key = dict(stable=True, dim=dim, descending=descending)
            values, order = stable_sort(ids, **key)
            expected = torch.sort(ids, **key)
            assert torch.equal(values, expected.values)
            assert torch.equal(order, expected.indices)


def test_export_lifts_shared_weights_and_reuses_new_version():
    weights = torch.randn(3, 4)
    x = torch.randn(2, 4)
    cursor = torch.tensor(0)
    def round_step(value, at):
        return value + weights.index_select(0, at.view(1)), at+1
    graph, args, slots = capture((x,cursor), round_step, lambda x,i:i < 2, 3)
    assert len(args) == 3 and slots == (0,1,2)
    assert not list(graph.named_buffers()) and not list(graph.named_parameters())
    exported = torch.export.export(graph,args).module()
    for w in (weights, weights+1):
        y, n = exported(x,cursor,w)
        assert torch.equal(y,x+w[0]+w[1])
        assert n == 2


def test_index_search_repeats_and_sentinels():
    from PumpExport import searchsorted
    ids = torch.tensor([[1, 2, 2, 2, 4, 6, 8, 100]])
    q = torch.tensor([[-1,0,1,2,3,4,5,8,100,101]])
    for ordered in (ids, ids.flatten(), ids[:, :0]):
        for right in (True, False):
            torch.testing.assert_close(searchsorted(ordered, q, right=right),
                                       torch.searchsorted(ordered, q, right=right))


def test_stable_sort_never_perturbs_close_floats():
    vals = torch.tensor([float('-inf'), 1., 1., 0., float('inf'), float('-inf')])
    vals[3] = vals[1].nextafter(vals[4])
    for reverse in (True,False):
        kwargs = dict(descending=reverse, stable=True)
        values, order = stable_sort(vals, **kwargs)
        expected = torch.sort(vals, **kwargs)
        assert torch.equal(values, expected.values)
        assert torch.equal(order, expected.indices)


def test_random_stream_is_an_input_to_export():
    generator = torch.default_generator
    def step(x):
        return (x + torch.rand(x.shape, generator=generator),)
    graph, args, _ = capture((torch.randn(1, 4),), step, lambda x: x.new_tensor(True, dtype=torch.bool), 1)
    assert not any('generator' in str(n.target) for n in graph.graph.nodes)
    names = [str(n.target) for n in graph.graph.nodes if n.op == 'placeholder']
    at = next(i for i, name in enumerate(names) if name.startswith('draw_uniform'))
    actual = list(args)
    actual[at] = torch.zeros_like(args[at])
    assert torch.equal(graph(*actual)[0], args[0])
    actual[at] = torch.ones_like(args[at])
    assert torch.equal(graph(*actual)[0], args[0]+1)


def test_binary_row_scale_remains_exact():
    from PumpExport import power_of_two
    exponents = torch.arange(-126, 128, dtype=torch.float32)
    assert torch.equal(power_of_two(exponents), torch.exp2(exponents))


def test_indexed_writes_reduce_duplicates_without_losing_high_bits():
    import MLXWrites as writes
    ids = torch.tensor([[1,2,2,0,2],[2,0,1,0,0]])
    vals = torch.tensor([[2**44,2,3,-2**48,2],[1,-7,0,4,-5]])
    base = torch.tensor([[1,0,1,0],[5,0,3,1]])
    assert torch.equal(writes.add(base, 1, ids, vals), base.scatter_add(1, ids, vals))
    for src in (vals, vals.float()):
        x = base.to(src)
        for mode in ('amax','amin'):
            for include in (False,True):
                expected = x.scatter_reduce(1, ids, src, mode, include_self=include)
                got = writes.scatter(x, 1, ids, src, reduce=mode, include_self=include)
                assert torch.equal(got, expected)
        assert torch.equal(writes.scatter(x, 1, ids, src), x.scatter(1,ids,src))
    rows = torch.tensor([1,0])
    columns = torch.tensor([0,2])
    assert torch.equal(writes.put(base, [rows, columns], vals[:,0]),
                       base.index_put((rows,columns),vals[:,0]))
    assert torch.equal(writes.put(base, [None, columns], vals[:,:2]),
                       base.index_copy(1, columns, vals[:,:2]))


def test_lower_functional_updates_in_one_partition(tmp_path):
    from MLXWrites import rules
    from BrickEngine import write_delegate

    class Writes(torch.nn.Module):
        def forward(self, x, index, v):
            return (x.index_add(0,index,v), x.index_copy(0,index,v),
                    x.scatter(0,index,v), x.scatter_reduce(0,index,v,'amax'),
                    x.scatter_add(0,index,v))

    args = (torch.arange(5), torch.tensor([1,3]), torch.tensor([-2**43, 2**44]))
    program = torch.export.export(Writes(), args, strict=False).run_decompositions(rules())
    torch.testing.assert_close(program.module()(*args), Writes()(*args), rtol=0, atol=0)
    dest = tmp_path / 'writes.pte'
    write_delegate(program, dest)
    assert dest.stat().st_size


def test_training_export_returns_previous_cursor_and_weights_on_rejection():
    from types import SimpleNamespace
    import pytest
    from PumpExport import TrainingCapture, _AtBarrier
    cap = TrainingCapture()
    weight = torch.randn(3,2)
    cap.strokes = (torch.ones(2,dtype=torch.int32), torch.ones(2), torch.randn(2,24),
                   torch.ones(2,dtype=torch.long))
    cap.previous_ring = (torch.tensor([2,1]), torch.tensor([3,3]),
                         torch.tensor([False,True]), torch.tensor(1))
    cap.next_ring = (torch.tensor([3,3]), torch.tensor([3,3]),
                     torch.tensor([True,False]), torch.tensor(2))
    for failure in ([1,0,0], [0,1,0], [0,0,1], [0,0,0]):
        packet = SimpleNamespace(payload=torch.tensor([*failure,3,2]), width=2, flags=[None])
        with pytest.raises(_AtBarrier) as result:
            cap.barrier(packet, {weight: weight+1})
        out = result.value.args[0]
        assert torch.equal(out[4], packet.payload)
        torch.testing.assert_close(out[5:9], cap.previous_ring if any(failure) else cap.next_ring)
        assert torch.equal(out[9], weight if any(failure) else weight+1)
        assert out[3].tolist() == ([0,0] if any(failure) else [1,1])


def test_pump_masks_prefixes_and_packet_bits():
    import MLXWrites as writes
    x = torch.tensor([[5,-1,7,-1,2,0],[4,0,0,-2,-1,-2]])
    for dim in (0,1,-1):
        values, indices = writes.cummin(x,dim)
        expected = x.cummin(dim)
        assert torch.equal(values, expected.values)
        assert torch.equal(indices, expected.indices)
        values, indices = writes.cummax(x,dim)
        expected = x.cummax(dim)
        assert torch.equal(values, expected.values)
        assert torch.equal(indices, expected.indices)
        assert torch.equal(writes.cumprod(x,dim), x.cumprod(dim))
        assert torch.equal(writes.unfold(x,dim,2,1), x.unfold(dim,2,1))
    offsets = torch.arange(62)
    assert torch.equal(writes.tensor_shift(1, offsets), 1 << offsets)
    assert torch.equal(writes.scalar_shift(offsets, 44), offsets << 44)
    assert torch.equal(writes.scalar_power(.998046875, offsets), .998046875 ** offsets)
    initial = torch.zeros(12,dtype=torch.bool)
    mask = writes.index_fill(initial, 0, x.flatten(), 1)
    assert mask.dtype == torch.bool
    assert torch.equal(mask, initial.index_fill(0, x.flatten(), 1))


def test_finite_place_binary32_packet_round_trip():
    from MLXWrites import place_bits
    powers = torch.arange(0,255, dtype=torch.int32)[:, None] * (1 << 23)
    tags = torch.tensor([0,1,2,3,(1 << 23)-2,(1 << 23)-1], dtype=torch.int32)
    bits = (powers + tags).flatten()
    bits = torch.cat((bits, bits | torch.iinfo(torch.int32).min,
                      torch.randn(1000).view(torch.int32)))
    actual = place_bits(bits, torch.float32)
    assert torch.equal(actual.view(torch.int32), bits)
    assert torch.equal(place_bits(actual, torch.int32), bits)


def test_logical_reductions_and_wire_format_in_one_delegate(tmp_path):
    from MLXWrites import rules
    from BrickEngine import write_delegate

    class Address(torch.nn.Module):
        def forward(self, places, tags, mask):
            return (places.view(torch.int32), tags.view(torch.float32),
                    mask.any(1), mask.all(0), mask.any(), mask.all(),
                    mask.any((1, 2)), mask.all((0, 2)))

    values = torch.rand(5,3,2)
    args = values, torch.randn_like(values).view(torch.int32), values >= .5
    expected = Address()(*args)
    ep = torch.export.export(Address(), args, strict=False).run_decompositions(rules())
    torch.testing.assert_close(ep.module()(*args), expected, rtol=0, atol=0)
    path = tmp_path / "addresses.pte"
    write_delegate(ep,path)
    assert path.stat().st_size


def test_saved_prefix_and_state_write_lower_in_one_delegate(tmp_path):
    import export_mlx

    class Journal(torch.nn.Module):
        def forward(self, values, state):
            last, indices = values.cummax(1)
            state.copy_(last)
            return indices, last.cummin(0).values

    values = torch.tensor([[2, 2, 1], [1, 4, 4]])
    args = values, torch.zeros_like(values)
    program = torch.export.export(Journal(), args, strict=False).run_decompositions({})
    source, path = tmp_path / 'journal.pt2', tmp_path / 'journal.pte'
    torch.export.save(program, source)
    assert export_mlx.main([str(source), str(path)]) == 0
    assert path.stat().st_size
