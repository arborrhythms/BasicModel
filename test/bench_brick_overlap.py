"""Isolated brick-boundary probes. No live model writes."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from statistics import median
from time import perf_counter_ns

import torch


def elapsed_us(fn, synchronize):
    if synchronize:
        synchronize()
    start = perf_counter_ns()
    fn()
    if synchronize:
        synchronize()
    return (perf_counter_ns() - start) / 1000


def compare(*, synchronize=None, **methods):
    names = list(methods)
    samples = {k: [] for k in names}
    for i in range(len(names) + 30):
        for key in names:
            t = elapsed_us(methods[key], synchronize)
            if i >= len(names):
                samples[key].append(t)
        names.append(names.pop(0))
    return {key + '_us': median(values) for key, values in samples.items()}


def snapshot(store, capacity, width):
    """Called by the owner. Read only occupied, nonzero, most recent claims."""
    trust = store.trust[:len(store)]
    ids = trust.nonzero().flatten()[-capacity:]
    size = min(width, max(1, min(store.content_width, store.nDim)))
    return (store.address_domain, store.row_names.index_select(0, ids),
            store.slots[:, :size].index_select(0, ids), trust.index_select(0, ids))


def pack(view, capacity, width):
    """Pure worker. No access to the store, model, device streams or RNG."""
    domain, names, values, confidence = view
    out = values.new_zeros(capacity, width)
    out[:len(names), :values.size(1)] = values * confidence[:, None]
    return out, [('ltm', domain, name) for name in names.tolist()], confidence.tolist()


def truth_probe(worker, rows, width=128, capacity=1024):
    from Layers import TruthLayer
    from Memory import LongTermMemory
    store = LongTermMemory(width, capacity=max(1, rows), content_width=width-8)
    # Fixture only. No claim admission or forgetting happens during the probe.
    store._write_count(rows)
    store.row_names[:rows].copy_(torch.arange(rows) * 3 + 7)
    store.slots.uniform_(-1, 1)
    store.trust.uniform_(-1, 1)
    store.trust[::4] = 0
    layer = TruthLayer(width, max_truths=capacity)
    layer.attach_ltm(store)
    n = layer.sync_from_ltm()
    target = torch.empty_like(layer.truths)

    def candidate(offload):
        view = snapshot(store, capacity, width)
        if offload:
            out, sources, trusts = worker.submit(pack, view, capacity, width).result()
        else:
            out, sources, trusts = pack(view, capacity, width)
        target.copy_(out)
        return sources, trusts

    for offload in (False, True):
        sources, trusts = candidate(offload)
        assert n == len(sources) and sources == layer._sources and trusts == layer._trusts
        assert torch.equal(target, layer.truths)
    times = compare(reference=layer.sync_from_ltm, inline=lambda: candidate(False),
                    worker=lambda: candidate(True))
    view = snapshot(store, capacity, width)
    store.slots.zero_()
    store.trust.zero_()
    store.row_names.fill_(-1)
    out, sources, trusts = worker.submit(pack, view, capacity, width).result()
    assert torch.equal(out, layer.truths) and sources == layer._sources and trusts == layer._trusts
    return dict(rows=rows, claims=n, snapshot_bytes=sum(t.nbytes for t in view[1:]), **times)


def route_probe(batch=48, size=1024, device="cpu"):
    """Use one shared seat vector only for a provably broadcast map."""
    from SparseGraph import principal_window
    slots = torch.randperm(size, device="cpu").to(device)
    seats = torch.randperm(size, device="cpu").to(device)
    seats[::17] = -1
    slots[::13] = -1
    principal = torch.arange(size, device=device)
    expanded = seats[:, None].expand(-1, batch)
    values = torch.rand(size, batch, 1, 2, device=device)
    def read(address):
        return principal_window(values, address, principal, False, slots)
    def candidate():
        return read(expanded[:, 0] if expanded.stride(1) == 0 else expanded)
    assert torch.equal(read(expanded), candidate())
    result = compare(reference=lambda: read(expanded), shared=candidate,
                     synchronize=torch.mps.synchronize if device == "mps" else None)
    expanded = expanded.clone()
    expanded[:, 1] = expanded[:, 1].roll(1)
    assert torch.equal(read(expanded), candidate())
    assert not torch.equal(read(expanded), read(expanded[:, 0]))
    return dict(batch=batch, seats=size, **result)


def reset_probe(batch=48, width=128, device="cpu"):
    """Compare only the tensor part of the soft reset, without publication."""
    from Memory import STMChunks as C
    from ClauseScope import ClauseScope
    lane = torch.arange(batch, device=device)
    state = C.empty(batch, 8, width, nodes=16, percepts=1, device=device)
    for i in range(4):
        state, _ = C.deposit(state, torch.rand(batch, width, device=device), lane % 4 >= i,
                             row=lane, truth=torch.rand(batch, 2, device=device))
    clause = ClauseScope.empty(state[C.BUFFER])
    clause.random_(1, 256)
    gate = lane % 3 != 0
    masks = [lane == i for i in range(batch) if i % 3 != 0]

    def serial():
        tree, scope = state, clause
        for mask in masks:
            tree = C.soft_reset_rows(tree, mask)
            scope = ClauseScope.reset(scope, mask)
        return (*tree, scope)

    def batched():
        return (*C.soft_reset_rows(state, gate), ClauseScope.reset(clause, gate))

    assert all(torch.equal(a, b) for a, b in zip(serial(), batched(), strict=True))
    assert torch.equal(batched()[C.BUFFER][~gate], state[C.BUFFER][~gate])
    times = compare(serial=serial, batched=batched,
                    synchronize=torch.mps.synchronize if device == "mps" else None)
    return dict(batch=batch, selected=len(masks), **times)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', choices=['cpu', 'mps'], default='cpu')
    device = parser.parse_args().device
    with torch.no_grad():
        results = dict(device=device)
        if device == 'cpu':
            with ThreadPoolExecutor(max_workers=1) as worker:
                results['truth'] = [truth_probe(worker, n) for n in (0, 256, 2048)]
        results['principal'] = route_probe(device=device)
        results['reset'] = reset_probe(device=device)
        print(json.dumps(results, indent=2))
