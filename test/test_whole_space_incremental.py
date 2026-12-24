"""Parity test for incremental WholeSpace._index and WholeSpace.stage."""
from types import SimpleNamespace as NS

import torch

from Spaces import WholeSpace


def _make_identity(width=8, ones=2, property_width=16):
    return NS(
        words={},
        word_rows={},
        atoms={},
        added=[],
        revision=0,
        width=width,
        ones=ones,
        property_width=property_width,
    )


def _admit_word(identity, raw, part_texts, row):
    for text in part_texts:
        key = ('part', text)
        if key not in identity.atoms:
            identity.atoms[key] = row
            row += 1
    identity.word_rows[raw] = row
    row += 1
    identity.words[raw] = tuple(('part', t) for t in part_texts)
    identity.added.append(raw)
    identity.revision += 1
    return row


def test_incremental_whole_space_matches_fresh_rebuild():
    inc = WholeSpace()
    identity = _make_identity()
    next_row = 0

    batches = [
        [(b'cat', ('c', 'a', 't')), (b'at', ('a', 't'))],
        [(b'bat', ('b', 'at', 'a', 't'))],
        [(b'hat', ('h', 'a', 't')), (b'ca', ('c', 'a'))],
    ]
    for batch in batches:
        for raw, parts in batch:
            next_row = _admit_word(identity, raw, parts, next_row)
        # Exercise incremental _index and stage after every batch.
        sample_rows = sorted(set(identity.atoms.values()) | set(identity.word_rows.values()))
        parts_t = torch.tensor([sample_rows, sample_rows[:1] + [-1] * (len(sample_rows) - 1)])
        got_stage = inc.stage(identity, parts_t)

        fresh = WholeSpace()
        ref_stage = fresh.stage(identity, parts_t)

        assert inc._holders == fresh._holders
        assert set(inc._bounds.keys()) == set(fresh._bounds.keys())
        for k in fresh._bounds:
            assert torch.equal(inc._bounds[k], fresh._bounds[k])
        assert torch.equal(got_stage, ref_stage)


def test_add_enclosing_wholes_caps_at_eight():
    from Spaces import ConceptualSpace

    added = []
    called_with = {}

    def enclosing_wholes(parts, *, max_wholes=8):
        called_with['max_wholes'] = max_wholes
        return tuple(range(max_wholes))

    structural = WholeSpace()
    identity = _make_identity()
    model = NS(
        _structural_wholes=structural,
        perceptualSpace=NS(
            percept_store=NS(identity=identity),
            enclosing_wholes=enclosing_wholes,
        ),
    )
    cs = object.__new__(ConceptualSpace)
    cs._model = model
    cs.add_whole = lambda sym, whole: added.append((sym, whole))

    cs.add_enclosing_wholes(42, (1,))
    assert called_with['max_wholes'] == 8
    assert len(added) == 8


def test_whole_space_setter_symmetry():
    from Models import BasicModel

    ws = WholeSpace()
    dummy = object.__new__(BasicModel)
    torch.nn.Module.__init__(dummy)
    object.__setattr__(dummy, 'propertySpace', None)
    object.__setattr__(dummy, '_structural_wholes', ws)

    assert dummy.wholeSpace is ws
    dummy.wholeSpace = dummy.wholeSpace
    assert dummy.propertySpace is None
    assert dummy._structural_wholes is ws

    dummy.wholeSpace = None
    assert dummy.propertySpace is None
    assert dummy._structural_wholes is None
    assert dummy.wholeSpace is None
