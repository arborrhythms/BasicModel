"""Predicted sentence spread and the observed placement ledger are row-local."""
import torch
from test_priming_energy import _chain_cs


def _entry(cs, row, source):
    """The weight of ``row``'s one entry, the one on ``source``'s column."""
    store = cs._concept_allocator.layer(0)
    entries = [(column, index) for (at, column), index in store._index.items() if at == row]
    assert len(entries) == 1 and store.column_rows(entries[0][0]) == (source,)
    return store.values[entries[0][1]].detach()


def test_serial_reading_keeps_prediction_separate_from_placed_rows(monkeypatch):
    cs, first, _ = _chain_cs()
    monkeypatch.setattr(cs, '_sparse_active', lambda: False)
    cs.prime_seen(torch.tensor([[3]]))
    assert cs.prime_seen(torch.tensor([[3]])).eq(1).all()
    cs._expected_knowing[0,first]=torch.tensor([.2,.7])
    surface=cs.relevance_weights(batch=1)
    assert surface.shape==(1,cs._priming_dim())
    torch.testing.assert_close(surface[0,first],torch.tensor(1.7))
    assert not cs.placement_context(0).any()
    cs._observed_knowing[0,3,0] = 1.
    # The observed row holds; its whole reads it through the store's
    # Sigma: its one entry (which starts at a random size) as it stands,
    # held within 0 to 1. A column-normalized Sigma is linear
    # (``NormalizeConcepts``, default true since 208fc64bae).
    assert cs.placement_context(0)[3] == 1.
    assert cs.placement_context(0)[first] == _entry(cs, first, 3).clamp(0, 1)


def test_batch_rows_never_prime_each_other():
    cs, first, _ = _chain_cs()
    cs._expected_knowing[0,3,0]=.5
    cs._expected_knowing[1,6,1]=.5
    surface=cs.prime_seen(torch.tensor([[3],[6]]))
    assert surface.shape==(2,cs._priming_dim())
    assert surface[0,3]==1.5 and surface[1,3]==1
    assert surface[0,6]==1 and surface[1,6]==1.5
    before=surface.clone()
    assert torch.equal(cs.prime_seen(torch.tensor([[3],[6]])),before)
    assert not cs.placement_context(0).any() and not cs.placement_context(1).any()
    cs._observed_knowing[0,3,0] = 1.
    cs._observed_knowing[1,6,0] = 1.
    assert cs.placement_context(0)[3]==1 and cs.placement_context(0)[6]==0
    assert cs.placement_context(1)[6]==1 and cs.placement_context(1)[3]==0
    assert cs.placement_context(0)[first]==_entry(cs, first, 3).clamp(0, 1)


def test_part_graph_uses_the_constructed_relation_capacity(monkeypatch):
    from types import SimpleNamespace
    from Memory import LTM1
    cs, _, _ = _chain_cs()
    count = 4100
    parts = LTM1(capacity=count + 2)
    parts.refs[1:count+1] = torch.stack((torch.arange(1, count+1), torch.arange(2, count+2)), -1)
    parts.ref_kinds[1:count+1].fill_(parts.SYMBOL)
    parts.count.fill_(count)
    monkeypatch.setattr(cs, '_concept_allocator', SimpleNamespace(
        concepts=range(1, count + 2), seated_order=lambda cid: 0, symbol_types={}, parts=parts,
        relate_idx={('part-base', i): (2, i-1) for i in range(2, count+2)}))
    monkeypatch.setattr(cs, '_concept_row_of', lambda symbol: symbol - 1)
    from Priming import part_edges
    src, dst, weight = part_edges(cs)
    assert src.numel() == dst.numel() == weight.numel() == count
    assert torch.equal(src+1, dst)
