"""Check work bounds independently of accelerator timing."""
from types import SimpleNamespace

import torch


def test_prefix_bound_includes_both_crossing_edges():
    from BasicPercepts import delivery_capacity, extra_capacity
    forms = (b'abc', b'bc', b'cabc', b'aba')
    raw = b'abcabcabcabc'
    delivery = delivery_capacity([raw.decode()], list(range(256)))
    for extent in range(1, len(raw)):
        bound = extra_capacity(delivery, [], forms, extent=extent)
        for start in range(len(raw)):
            occupied = {(i, i+len(f)) for i in range(len(raw)) for f in forms
                        if raw.startswith(f, i) and i < start+extent and i+len(f) > start}
            assert len(occupied) <= bound
    assert extra_capacity(delivery, [], forms, extent=2) < extra_capacity(delivery, [], forms)


def test_sparse_pump_uses_exact_seats_and_compiled_inner_kernels(monkeypatch):
    import util, SentenceAttends, FieldReverse, ChunkJournal
    from Models import BasicModel
    def capture(fn, **kw):
        return lambda *args: fn(*args)
    monkeypatch.setattr(util, 'compile', capture)
    model = SimpleNamespace(no_backprop=True, single_pump=True, sparse_graph=True)
    BasicModel._enable_sentence_regions(model, 'inductor', 'mps')
    regions = model._compiled_sentence_regions
    assert not model._compiled_narrow
    assert regions['narrow'] is SentenceAttends.narrow
    assert regions['field_reverse'] is FieldReverse._reverse_core
    assert regions['chunk_journal_apply'].__func__ is ChunkJournal.ChunkJournal._apply_core.__func__
    assert regions['pump_deposit'].__name__ == '<lambda>'
