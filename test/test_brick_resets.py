"""Boundary work is per observation and per shared tree, not per ending document."""
import torch

from test_autobind_from_cs import _make_radix_model


def test_chunk_counts_once_per_stash_across_document_and_sentence_boundaries(monkeypatch):
    model = _make_radix_model()
    model.symbolSpace.ensure_microbatch(3, 1)
    ps = model.perceptualSpace
    cs = model.conceptualSpaces[0]
    store = ps.percept_store
    seed = torch.rand(store.dim)
    pid = store.insert(b"orchard", init_vector=seed)
    def forbidden(*args, **kwargs):
        raise AssertionError('reset reread the input')

    monkeypatch.setattr(cs.interpret, 'observe_form', forbidden)
    monkeypatch.setattr(cs.interpret, 'word_for_form', forbidden)
    monkeypatch.setattr(store, 'bytes_for', forbidden)
    raw = torch.tensor(list(b'orchard'))
    before = store.form_hits.get(b'orchard', 0)
    # Identical spellings in different slots and lanes are distinct observations.
    def stage():
        store.observe_forms(torch.tensor([7, 7, 7, 0, 0, 0]), raw.expand(6, -1))
        ps._forward_input = dict(indices=torch.tensor([[pid, pid], [pid, -1], [-1, -1]]),
                                 seed_event=seed.expand(3, 2, -1), percept_store=store)
        model.inputSpace._sentence_present_mask = torch.tensor([True, True, False])

    stage()
    model.dispatch_per_row_reset([True, True, False])
    assert store.form_hits[b'orchard'] == before + 3
    cs.Reset()
    assert store.form_hits[b'orchard'] == before + 3
    stage()
    model.dispatch_sentence_soft_reset([False] * 3)
    model.dispatch_per_row_reset([False] * 3)
    assert store.form_hits[b'orchard'] == before + 6
    stage()
    model.dispatch_per_row_reset([True] * 3)
    assert store.form_hits[b'orchard'] == before + 9


def test_shared_stm_resets_once_with_mixed_rows(monkeypatch):
    from Memory import STMChunks
    model = _make_radix_model()
    model.symbolSpace.ensure_microbatch(4, 1)
    stm = model.conceptualSpaces[0].stm
    stm.ensure_batch(4)
    for row in range(4):
        stm.push(row, torch.rand(stm.concept_dim))
    stm._clause_state = torch.randint_like(stm.ensure_clause_state(), 1, 256)
    start = tuple(value.clone() for value in stm.state)
    for row in (0, 3):
        stm.clear(b=row, hard=False)
    expected = tuple(value.clone() for value in stm.state)
    scope = stm.ensure_clause_state().clone()
    stm.set_state(start)
    masks = []
    original = STMChunks.soft_reset_rows

    def record(state, mask):
        masks.append(mask.tolist())
        return original(state, mask)

    monkeypatch.setattr(STMChunks, 'soft_reset_rows', staticmethod(record))
    model.inputSpace._sentence_present_mask = torch.tensor([True, False, True, True])
    model.dispatch_sentence_soft_reset([False, False, True, False])
    assert masks == [[True, False, False, True]]
    for actual, wanted in zip(stm.state, expected, strict=True):
        assert torch.equal(actual, wanted)
    assert torch.equal(stm.ensure_clause_state(), scope)
    model.dispatch_sentence_soft_reset([True] * 4)
    assert len(masks) == 1


def test_batched_field_clear_matches_serial_without_aliasing():
    from PerceptField import PerceptField
    model = _make_radix_model()
    cs = model.conceptualSpaces[0]
    field = PerceptField(
        (1, 2), torch.rand(2, 4, 3, 2), torch.rand(2, 4, 5, 2),
        torch.randint(1, 10, (4, 5, 2)), torch.rand(4, 3, 2), torch.rand(4, 3, 2),
        reading=torch.randint(0, 3, (4, 5)), when_band=torch.rand(4, 3, 4),
        boundaries=torch.rand(2, 2, 4, 3, 2))
    original = field.clone()
    scratch = tuple(torch.rand(4, 2) for _ in range(4))
    cs._percept_field = field
    cs.subspace._percept_field = scratch
    for row in (0, 2):
        cs._clear_percept_field(batch=row)
    reference = cs._percept_field
    expected = cs.subspace._percept_field
    cs._percept_field = field
    cs.subspace._percept_field = scratch
    cs._clear_percept_field(batch=[0, 2])
    for name in ('values', 'events', 'spans', 'reading', 'where', 'when', 'when_band', 'boundaries'):
        assert torch.equal(getattr(original, name), getattr(field, name))
        assert torch.equal(getattr(reference, name), getattr(cs._percept_field, name))
    for actual, wanted in zip(cs.subspace._percept_field, expected, strict=True):
        assert torch.equal(actual, wanted)
