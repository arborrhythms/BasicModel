"""Frozen concepts (Alec 2026-07-11): freezing fixes a concept's
RELATIONAL STRUCTURE -- no FORMING of new connections, no FORGETTING of
existing ones, no WEIGHT drift on them. Content rows stay live. The
hard-coded 'reading' concept is the first frozen concept: desired, it
primes the word-isolating wholes (the staged span->slot->row chain).
cpu/eager.
"""

import pytest
import os
os.environ.setdefault("BASICMODEL_DEVICE", "cpu")
os.environ.setdefault("MODEL_COMPILE", "eager")
import functools
import sys

sys.path.insert(0, "bin")
import torch
from test_cs_sparse_weights import _evidence

from recon_bench import _build_model, _resolve_config
from symbol_fixtures import weigh


@functools.lru_cache(maxsize=None)
def _build(cfg):
    from configuration_fixtures import parallel_concepts
    with parallel_concepts() as path:
        model, *_ = _build_model(_resolve_config(path))
    return model


def _fixture():
    from test_cs_sparse_weights import _cs, _mint_row
    cs = _cs(nS=16, order=1)
    rA = _mint_row(cs, 1, 301)
    rB = _mint_row(cs, 1, 302)
    from symbol_fixtures import readable
    readable(cs, 3, 5, 6)
    weigh(cs, cs.add_concept_edge(rA, 3), 2.0)
    weigh(cs, cs.add_concept_edge(rB, 5), 0.5)
    return cs, rA, rB


def test_frozen_no_forming():
    """No NEW connections form on a frozen concept's row."""
    cs, rA, _rB = _fixture()
    ly = cs._sparse_families(0)
    cs.freeze_concept(301)
    nnz = ly.nnz
    assert cs.add_concept_edge(rA, 6) is None
    assert ly.nnz == nnz, "frozen definition must not grow"


def test_others_can_reference_frozen():
    """A higher order may still reference the symbol of a frozen concept."""
    from test_cs_sparse_weights import _cs, _mint_row
    cs = _cs(nS=64, order=2)
    rA, rB = _mint_row(cs, 1, 301), _mint_row(cs, 2, 302)
    from symbol_fixtures import readable
    readable(cs, 3)
    weigh(cs, cs.add_concept_edge(rA, 3), 1.)
    cs.freeze_concept(301)
    assert cs.add_concept_edge(rB, rA) is not None


@pytest.mark.usefixtures('reduced_evidence')
def test_frozen_weights_no_grad():
    """Backprop cannot move a frozen concept's edge values; unfrozen
    edges keep training."""
    cs, rA, rB = _fixture()
    ly = cs._sparse_families(0)
    cs.freeze_concept(301)
    a_0 = torch.zeros(8, 1)
    a_0[3, 0] = 0.9
    a_0[5, 0] = 0.9
    what = torch.randn(16, 32)
    field = cs.cs_forward_content(_evidence(a_0))
    field.sum().backward()
    from symbol_fixtures import joined_grad
    g = joined_grad(ly)
    assert g is not None
    idx_A = [i for (r, _c), i in ly._index.items() if r == rA]
    idx_B = [i for (r, _c), i in ly._index.items() if r == rB]
    assert idx_A and idx_B
    assert all(float(g[i]) == 0.0 for i in idx_A), "frozen weights: no drift"
    assert any(float(g[i]) != 0.0 for i in idx_B), "unfrozen weights train"




def test_mint_frozen_idempotent():
    """mint_frozen_concept: stable named handle, frozen, idempotent."""
    from test_cs_sparse_weights import _cs
    cs = _cs(nS=16, order=1)
    c1 = cs.mint_frozen_concept("reading")
    c2 = cs.mint_frozen_concept("reading")
    assert c1 == c2 and cs.is_frozen(c1)
    assert cs._concept_row_of(c1) is not None, "snap row reserved"


@pytest.mark.slow
def test_set_reading_primes_the_concept():
    """set_reading desires the frozen 'reading' concept on the CS surface;
    set_reading(False) clears the sustained desire (decay fades the rest)."""
    m = _build("data/MM_20M_xor.xml")
    cs0 = m.conceptualSpaces[0]
    try:
        cid = m.set_reading(True)
        assert cid is not None and cs0.is_frozen(cid)
        row = cs0._concept_row_of(cid)
        b = cs0.priming_weights()
        assert b is not None and float(b[0, row]) > 1.0, "reading row desired"
        assert getattr(m, "_reading_desire", None) == 1.0
        m.set_reading(False)
        assert getattr(m, "_reading_desire", None) is None
    finally:
        cs0._desire.zero_()
        object.__setattr__(m, "_reading_desire", None)
