"""Structural definitions, unlike grammar applications, obey ramification."""
import pytest
import torch

from OrderPolicy import validate_dependency


def inventory(monkeypatch, ramsified):
    from util import TheXMLConfig
    from test_item14_unit_delay import _two_orders
    # _cs constructs its own configuration, so scope the key on lookup.
    get = TheXMLConfig.get
    monkeypatch.setattr(TheXMLConfig, 'get', lambda key, *a, **kw:
                        ramsified if key == 'architecture.ramsifiedOrders' else get(key, *a, **kw))
    return _two_orders(monkeypatch)


@pytest.mark.parametrize('strict', [False, True])
def test_defining_a_kind_reads_lower_rows_in_both_modes(monkeypatch, strict):
    owner, store, rows = inventory(monkeypatch, strict)
    target, source = rows['gained'], rows['x']
    owner.add_concept_edge(target, source)
    assert (target, source) in store._index
    assert not validate_dependency(1, 0, ramsified=strict)
    assert store.ramsified_orders == strict


def test_peer_admission_previous_tick_and_revalidation(monkeypatch):
    owner, store, rows = inventory(monkeypatch, False)
    target, source = rows['gained'], rows['before']
    assert validate_dependency(1, 1)
    owner.add_concept_edge(target, source)
    col = store.delayed_column(source)
    assert (target, col) in store._index
    current = torch.zeros(store.nOutput, 1, 1, 2)
    before = current[:, :, 0].clone()
    for activity in ((.25, .75), (.5, .125)):
        current[source, 0, 0] = torch.tensor(activity)
        result = store.column_lanes(current, before)
        assert torch.equal(result[col, 0, 0], before[source, 0])
        before = current[:, :, 0].clone()
    saved = store.orders_state()
    owner, strict, rows = inventory(monkeypatch, True)
    old = strict.stated.clone()
    with pytest.raises(ValueError, match='lower epistemic'):
        owner.add_concept_edge(rows['gained'], rows['before'])
    with pytest.raises(ValueError, match='ramsified'):
        strict.load_orders_state(saved)
    assert torch.equal(strict.stated, old)
