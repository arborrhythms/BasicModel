"""Steady sentence regions keep the graphs compiled during warmup.

Each case reproduces a guard that recompiled a sentence region on MPS
Inductor after warmup: a percept field whose rows and readings changed, a
charge before the first observed form, and a spelling table whose width
grew from one byte.
"""
from types import SimpleNamespace

import torch
from torch._dynamo.testing import CompileCounter


def _percept_field(rows, readings, batch=4):
    from PerceptField import PerceptField
    attended = readings + 3
    return PerceptField(
        keys=tuple(range(rows)),
        values=torch.rand(rows, batch, readings, 2),
        events=torch.rand(rows, batch, attended, 2),
        spans=torch.randint(0, 9, (batch, attended, 2)),
        where=torch.randint(0, 9, (batch, readings, 2)),
        when=torch.randint(0, 9, (batch, readings, 2)),
        reading=torch.randint(-1, readings, (batch, attended)),
        index=torch.randint(-1, attended, (batch, attended)),
        codes=torch.rand(rows, 5))


def test_published_percept_field_growth_reuses_the_region_graph():
    from Spaces import ConceptualSpace
    counter = CompileCounter()

    def region(owner, concepts):
        # As Salience reads the published field inside the narrow and look.
        pf = owner._percept_field
        if pf.values.shape[1:3] != concepts.shape[1:3]:
            return concepts.sum()
        present = (pf.values[..., 0] * pf.values[..., 1]).amax(0)
        events = pf.events.clamp(0, 1).sum((0, 2, 3))
        return (present * concepts[0, ..., 0]).sum(-1) + events + pf.codes.sum() + pf.where.sum((1, 2))

    compiled = torch.compile(region, backend=counter, fullgraph=True)
    owner = SimpleNamespace(_PERCEPT_FIELD_AXES=ConceptualSpace._PERCEPT_FIELD_AXES)
    # Vocabulary growth between sentences, then one fewer reading.
    for rows, readings in ((22, 11), (56, 11), (63, 10)):
        owner._percept_field = _percept_field(rows, readings)
        concepts = torch.rand(3, 4, readings, 2)
        torch._dynamo.maybe_mark_dynamic(concepts, 2)
        ConceptualSpace._mark_percept_field_dynamic(owner)
        torch.testing.assert_close(compiled(owner, concepts), region(owner, concepts))
    assert counter.frame_count == 1


def test_charge_before_first_form_shares_the_bucketed_graph(monkeypatch):
    import FieldReverse
    import Omission
    import SentenceField

    raw = torch.randint(0, 256, (2, 1, 12))
    model = SimpleNamespace(_staged_concepts_in=raw, perceptualSpace=SimpleNamespace(percept_store=None))
    inventories = []

    def forms(radix, values, asked, *, with_cover=False):
        return inventories.pop(0)

    monkeypatch.setattr(Omission, 'target', lambda model: None)
    monkeypatch.setattr(SentenceField, '_charge_scope', lambda field, raw, targets, hidden: raw >= 0)
    monkeypatch.setattr(FieldReverse, 'sentence_forms', forms)
    monkeypatch.setattr(FieldReverse, 'byte_rows', lambda radix: torch.arange(256))
    # Before any form is observed, then two found forms of three seats.
    empty = (torch.zeros(0, dtype=torch.long), torch.zeros(0, 0, dtype=torch.long),
             torch.zeros(0, dtype=torch.bool), torch.zeros(2, 12, 0, dtype=torch.long))
    spellings = torch.tensor([[3, 4, -1], [5, 6, 7], [8, -1, -1]])
    cover = torch.randint(0, 2, (2, 12, 3))
    found = torch.tensor([True, False, True])
    inventories += [empty, (torch.tensor([10, 11, 12]), spellings, found, cover)]
    from HostReads import HostReads, accelerator_rules
    with accelerator_rules(), HostReads() as census:
        prepared = [SentenceField.prepare_charge_forms(model, None, hidden=False)[1] for _ in range(2)]
    census.assert_boundary()
    ids, words, live, coverage = prepared[1]
    assert ids[live].tolist() == [10, 12]
    assert torch.equal(words[live, :3], spellings[found])
    assert torch.equal(coverage[..., live], cover[..., found])
    assert (words[~live] == -1).all() and not coverage[..., ~live].any()
    assert [tuple(t.shape) for t in prepared[0]] == [tuple(t.shape) for t in prepared[1]]
    assert not prepared[0][2].any() and not prepared[0][3].any()

    codes = torch.rand(256, 6)
    table = torch.rand(16, 6)
    counter = CompileCounter()

    def put_back(amounts, rows_of, spellings, found):
        form_codes = torch.where(found[:, None], table[rows_of], 0.)
        return FieldReverse.content(amounts, codes, spellings, form_codes)

    compiled = torch.compile(put_back, backend=counter, fullgraph=True)
    for (rows_of, spells, present, _), kept in zip(prepared, (slice(0, 0), torch.tensor([0, 2]))):
        amounts = torch.rand(2, 12, 256, requires_grad=True)
        value = compiled(amounts, rows_of, spells, present)
        # The unpadded forms give the same content and gradient.
        reference = FieldReverse.content(amounts, codes, spellings[kept][:, :3], table[torch.tensor([10, 11, 12])[kept]])
        torch.testing.assert_close(value, reference)
        grad, = torch.autograd.grad(value.square().sum(), amounts)
        expected, = torch.autograd.grad(reference.square().sum(), amounts)
        torch.testing.assert_close(grad, expected)
    assert counter.frame_count == 1


def test_single_byte_spelling_table_keeps_the_reverse_graph():
    from FieldReverse import general_inventory
    counter = CompileCounter()

    def spelt_bytes(table, weights, place):
        # As _reverse_core spells and pastes each chosen percept.
        P, L = table.shape
        spelt = torch.nn.functional.one_hot(table.clamp_min(0), 256).to(weights) * (table >= 0)[..., None]
        offsets = (weights @ spelt.reshape(P, L * 256)).reshape(len(weights), L, 256)
        amounts = weights.new_zeros(len(weights), 9 + L, 256)
        at = (place[:, None] + torch.arange(L))[..., None].expand(-1, -1, 256)
        return amounts.scatter_add(1, at, offsets)

    compiled = torch.compile(spelt_bytes, backend=counter, fullgraph=True)
    pull = (torch.zeros(0, dtype=torch.long), torch.zeros(0, dtype=torch.long))
    weights, place = torch.rand(3, 4), torch.tensor([0, 2, 5])
    for table in (torch.tensor([[97], [98], [99], [100]]),
                  torch.tensor([[97, 98, -1, -1, -1, -1, -1, -1], [99, -1, -1, -1, -1, -1, -1, -1],
                                [100, 101, 102, 103, 104, 105, 106, 107], [98, -1, -1, -1, -1, -1, -1, -1]])):
        said, pulled, padded = general_inventory(None, pull, table, 3, table.device)
        assert said.shape == (3, 2, 2) and (said == -1).all()
        assert len(pulled[0]) == 2 and (pulled[1] == -1).all()
        torch._dynamo.maybe_mark_dynamic(padded, 1)
        value = compiled(padded, weights, place)
        unpadded = spelt_bytes(table, weights, place)
        # The padded column spells nothing: only the buffer grows.
        torch.testing.assert_close(value[:, :unpadded.shape[1]], unpadded)
        assert not value[:, unpadded.shape[1]:].any()
    assert counter.frame_count == 1
