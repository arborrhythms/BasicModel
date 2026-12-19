from definition_fixtures import class_over, collected
"""Relation-only CS symbol table + taxonomy (Stage 1; doc/specs/mereological-
order-raising.md "The CS symbol table + taxonomy").

A symbol is RELATION-ONLY (no vector): defined by two INDEPENDENT multi-valued
sets Parts(S)/Wholes(S), tying PS part-codes <-> WS whole-codes. Relations
between symbols are reified as symbols. Symbols accumulate parts/wholes, become
actionable when over-collecting, and collapse to an identity tie at one-part-
one-whole. This is the NEW additive home on ConceptualSpace.
"""
import os
import sys

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("BASICMODEL_DEVICE", "cpu")

_BIN = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "bin")
if _BIN not in sys.path:
    sys.path.insert(0, _BIN)

import torch
from definition_fixtures import with_definitions

import Spaces
from Layers import WORD, UNIVERSE, ATOM, NOTHING, EVERYTHING
from test_basicmodel import _populate_test_config
from nomination_fixtures import recurrent_interpretation

# The fixture's concept is one percept band wide (.where and .when).
from architecture import WHEN_WIRES, WHERE_WIRES
_D = WHERE_WIRES + WHEN_WIRES


def _cs(nS=64, *, order_limit=None, order_reservations=()):
    nP = 4
    _populate_test_config(
        inputDim=_D, perceptDim=_D, conceptDim=_D, symbolDim=_D,
        wordDim=_D, outputDim=_D,
        nInput=nP, nPercepts=nP, nConcepts=nS, nSymbols=nS,
        nWords=nS, nOutput=nS, nWhere=0, nWhen=0,
    )
    return with_definitions(Spaces.ConceptualSpace([nP, _D], [nS, _D], [nS, _D],
        order_limit=order_limit, order_reservations=order_reservations))


def test_new_symbol_starts_empty():
    cs = _cs()
    s = cs.new_concept()
    assert cs.concept_parts(s) == [] and cs.concept_wholes(s) == []


def test_parts_wholes_are_independent_multivalued():
    cs = _cs()
    A = cs.new_concept()
    cs.add_part(A, "cat-object")
    cs.add_part(A, "felix-object")              # A accumulates a second part
    cs.add_whole(A, "cat-object-properties")
    assert set(cs.concept_parts(A)) == {"cat-object", "felix-object"}
    assert cs.concept_wholes(A) == ["cat-object-properties"]




def test_reify_relation_between_symbols():
    cs = _cs()
    A = collected(cs, (1,), (2,))                          # cat-object <= cat-object-props
    B = collected(cs, (3,), (4,))                          # cat-word   <= cat-word-props
    C = cs._concept_allocator.parts.add(A, B, truth_plus=1.)                  # "the object is a word"
    assert cs._concept_allocator.parts.refs[C].tolist() == [A, B]
    assert cs._concept_allocator.parts.find(A, B) == C


def test_identity_at_one_part_one_whole():
    cs = _cs()
    A = collected(cs, (1,), (2,))
    assert cs.concept_is_identity(A)              # 1 part + 1 whole = identity tie
    cs.add_part(A, 99)
    assert not cs.concept_is_identity(A)          # 2 parts -> no longer identity


def test_counts_alone_do_not_request_refinement():
    cs = _cs()
    A = cs.new_concept()
    for p in range(6):
        cs.add_part(A, p)                        # 6 parts > k_parts
    assert not cs.concept_over_collected(A)
    B = cs.new_concept()
    for w in range(6):
        cs.add_whole(B, ("w", w))                # 6 wholes > k_wholes
    assert not cs.concept_over_collected(B)
    assert not cs.concept_over_collected(collected(cs, (7,), (8,)))   # 1+1, not over




# -- live population from the .where binding (S2a) -----------------------------

def test_populate_cs_symbols_location_knitting():
    cs = _cs()
    pid_2d = torch.tensor([[65, 66, 67, 68]])        # 4 percepts
    percept_where = torch.tensor([[0, 1, 2, 9]])     # first 3 in (0,3); last at 9
    spans = torch.tensor([[[0, 3], [8, 10]]])        # word-spans (0,3) and (8,10)
    cs._populate_cs_symbols(pid_2d, percept_where, spans)
    parts_sets = [frozenset(cs._concept_parts[s]) for s in cs._concept_parts]
    assert frozenset({65, 66, 67}) in parts_sets     # span (0,3): the 3 covered
    assert frozenset({68}) in parts_sets             # span (8,10): just 68
    # every location-symbol carries the word-whole
    for s in cs._concept_parts:
        assert WORD in cs._concept_wholes[s]


def test_resolve_identities_zeros_out_1to1():
    cs = _cs()
    A = collected(cs, (1,), (2,))                               # 1 part + 1 whole -> identity
    B = cs.new_concept()
    cs.add_part(B, 10)
    cs.add_part(B, 11)                                # 2 parts -> not 1:1
    cs.add_whole(B, 20)
    resolved = cs.resolve_identities()
    assert A in resolved and B not in resolved
    assert cs.symbol_identity(A) == (1, 2)           # identity recorded
    assert cs.concept_parts(A) == [] and cs.concept_wholes(A) == []   # sets vanished
    assert A not in cs.symbols_needing_processing()  # done, no further processing
    assert B in cs.symbols_needing_processing()      # still needs refinement
    assert cs.symbol_identity(B) is None


def test_populate_then_resolve_identities_live_lifecycle():
    cs = _cs()
    pid_2d = torch.tensor([[65, 66, 67, 68]])
    percept_where = torch.tensor([[0, 1, 2, 9]])
    spans = torch.tensor([[[0, 3], [8, 10]]])        # (0,3): 3 parts; (8,10): 1 part
    cs._populate_cs_symbols(pid_2d, percept_where, spans)
    cs.resolve_identities()
    # the single-part location ({68} <= WORD) is a 1:1 identity -> zeroed out
    assert (68, WORD) in [cs.symbol_identity(s) for s in cs._concept_parts]
    # the 3-part location (N:1) stays ACTIVE -- the send-back candidate
    active = cs.symbols_needing_processing()
    assert any(set(cs._concept_parts[s]) == {65, 66, 67} for s in active)


# -- word / object / meta creation (Alec 2026-06-17) -------------------------

def test_interpret_word_structure():
    cs = _cs()
    A, _ = recurrent_interpretation(cs, [65, 66, 67], WORD)
    from reading_fixtures import supply_object
    B = supply_object(cs, A)
    assert set(cs.concept_parts(A)) == {65, 66, 67}
    assert cs.concept_wholes(A) == [WORD]
    assert set(cs.concept_parts(B)) == {65, 66, 67}
    assert cs.concept_wholes(B) == [WORD]
    assert cs._concept_row_of(A) is not None
    assert cs._concept_row_of(B) is not None
    assert cs.definitions.deref(A) == B






def test_singleton_populates_one_untyped_edge():
    """Min-support exemption: the singleton's weighted reading is its ONE
    untyped edge onto the constituent's global row (v3)."""
    cs = _cs_sparse_active()
    # A word is an order-0 symbol; it names no object by reading alone.
    A, _ = recurrent_interpretation(cs, [1], 2, key="w")
    S = class_over(cs, [('sym', A)])
    assert cs._concept_source_order(S) == 1
    row = cs._csw_rows[(1, S)]
    # The edge is stated and given no value (System 1 weights by experience).
    assert [source for source, _ in cs.concept_weights(row)] == [cs._csw_rows[(0, A)]]




def test_interpret_word_idempotent_per_key():
    cs = _cs()
    A1, B1 = recurrent_interpretation(cs, [65, 66], WORD, key="ab")
    A2, B2 = recurrent_interpretation(cs, [65, 66], WORD, key="ab")
    assert (A1, B1) == (A2, B2)              # same word -> same triple
    # a different surface text mints a fresh triple
    A3, _ = recurrent_interpretation(cs, [67], WORD, key="c")
    assert A3 != A1
    # no key -> always fresh
    A4, _ = recurrent_interpretation(cs, [65, 66], WORD)
    assert A4 == A1  # native ordered parts resolve without a surface cache


def test_interpret_word_accumulates_word_parts():
    cs = _cs()
    A, _ = recurrent_interpretation(cs, [65], WORD, key="grows")
    # the same word re-presented with a new spelled-out part accrues it onto A.
    A2, _ = recurrent_interpretation(cs, [66], WORD, key="grows")
    assert A2 == A
    assert set(cs.concept_parts(A)) == {65, 66}


def test_object_symbol_is_refinable_not_yet_identity():
    cs = _cs()
    A, _ = recurrent_interpretation(cs, [65, 66, 67], WORD)
    # A word names no object by reading alone; one is supplied.
    from reading_fixtures import supply_object
    B = supply_object(cs, A)
    # B starts as a 1-part/1-whole tie (ATOM <= UNIVERSE) -- structurally an
    # identity SHAPE, but it is the unspecified poles awaiting refinement, so it
    # is still in the active set until the lifecycle specializes it.
    assert not cs.concept_is_identity(B)              # testimony has no whole yet
    assert B in cs.symbols_needing_processing()      # poles not yet resolved


def test_resolve_identities_does_not_collapse_unspecified_object():
    cs = _cs()
    A, _ = recurrent_interpretation(cs, [65, 66, 67], WORD)
    from reading_fixtures import supply_object
    B = supply_object(cs, A)
    resolved = cs.resolve_identities()
    # B (ATOM <= UNIVERSE) is the unspecified object -> NOT collapsed; it stays
    # active for refinement and is not recorded as a resolved identity.
    assert B not in resolved
    assert cs.symbol_identity(B) is None
    assert B in cs.symbols_needing_processing()
    assert set(cs.concept_parts(B)) == {65, 66, 67} and cs.concept_wholes(B) == [WORD]
    # once refined to a CONCRETE part + whole, it DOES resolve to an identity.
    cs._concept_parts[B] = {65}
    cs._concept_wholes[B] = {WORD}
    assert B in cs.resolve_identities()
    assert cs.symbol_identity(B) == (65, WORD)


def test_refinement_keeps_definitions_without_a_both_reading():
    cs = _cs()
    ident = collected(cs, (1,), (2,))
    keep = cs.new_concept()
    for part in range(20):
        cs.add_part(keep, part)
    cs.add_whole(keep, 100)
    assert cs.refine_over_collected() == []
    assert cs.symbol_identity(ident) == (1, 2)
    assert set(cs.concept_parts(keep)) == set(range(20))
    assert cs.refine_over_collected() == []




def _cs_sparse_active(nS=64, order=1):
    """A sparse-active bare CS: stamps mirror the Models.py build stamps
    (P2: the _n_ps_codes/_n_ws_codes source-layout stamps retired with the
    percept families)."""
    cs = _cs(nS=nS)
    object.__setattr__(cs, "_symbolic_order", order)
    object.__setattr__(cs, "_serial", False)
    return with_definitions(cs)


# -- .when consistency at the tie site (2026-07-02 plan, Task 7) ---------------

def test_populate_cs_symbols_when_mismatch_raises():
    cs = _cs()
    pid = torch.tensor([[1, 2]])
    where = torch.tensor([[0, 1]])
    when = torch.tensor([[7, 8]])                    # DIFFERENT .when: invalid
    spans = torch.tensor([[[0, 2]]])
    try:
        cs._populate_cs_symbols(pid, where, spans, percept_when=when)
        assert False, "mismatched .when must fail loud"
    except ValueError as e:
        assert ".when" in str(e)


def test_populate_cs_symbols_when_uniform_ok():
    cs = _cs()
    pid = torch.tensor([[1, 2]])
    where = torch.tensor([[0, 1]])
    when = torch.tensor([[3, 3]])                    # same .when: fine
    spans = torch.tensor([[[0, 2]]])
    cs._populate_cs_symbols(pid, where, spans, percept_when=when)
    assert len(cs.symbols_needing_processing()) >= 1


# -- closest-links pruning rounds (2026-07-02 plan, Task 8) --------------------

def test_prune_drops_generic_word_class_when_specific_whole_linked():
    cs = _cs()
    c = cs.new_concept()
    cs.add_part(c, 5)
    cs.add_whole(c, WORD)                            # generic word-class
    cs.add_whole(c, 42)                              # specific word-whole
    dropped = cs.prune_concept_links()
    assert (c, "whole", WORD) in dropped
    assert set(cs.concept_wholes(c)) == {42}


def test_prune_drops_constituents_of_linked_raised_symbol():
    cs = _cs()
    H = class_over(cs, [7, 8])           # raised: Parts(H)={7,8}
    c = cs.new_concept()
    cs.add_part(c, 7)                                # constituent AND ...
    cs.add_part(c, ("sym", H))                       # ... the raised H itself
    cs.add_whole(c, 42)
    dropped = cs.prune_concept_links()
    assert (c, "part", 7) in dropped
    assert ("sym", H) in cs.concept_parts(c) and 7 not in cs.concept_parts(c)


def test_prune_removes_bias_edge_of_dropped_everything():
    """Raw links are reference-store only post-P2 (no PS/WS edges); the ONE
    physical edge pruning can retire is the EVERYTHING bias -- global
    (row, nVectors) -- of a pool concept once a tighter whole is linked."""
    cs = _cs_sparse_active()
    # A word is an order-0 symbol; it names no object by reading alone.
    A, _ = recurrent_interpretation(cs, [1], 2, key="w")        # A: order-0 sym
    c = cs.new_concept()
    cs.add_part(c, ("sym", A))                       # order 1
    cs.add_whole(c, EVERYTHING)
    cs._populate_concept_weights(c)
    ly = cs._sparse_families(0)                  # THE shared store
    before = ly.nnz
    row = cs._csw_rows[(1, c)]
    bias = int(cs.nVectors)
    # The bias edge is stated and given no value.
    assert bias in [col for (col, _w) in cs.concept_weights(row)]
    cs.add_whole(c, 42)                              # a tighter whole arrives
    cs.prune_concept_links()
    assert ly.nnz == before - 1                      # the bias edge retired
    assert bias not in [col for (col, _w) in cs.concept_weights(row)]


def test_prune_drops_raw_links_records_only():
    """Dropping a raw generic whole edits the RECORDS; no tensor edges are
    involved (raw codes never had columns post-P2)."""
    cs = _cs_sparse_active()
    c = cs.new_concept()
    cs.add_part(c, 1)
    cs.add_whole(c, WORD)                            # generic word-class
    cs.add_whole(c, 2)                               # specific whole
    cs._populate_concept_weights(c)                  # order 0: row reserved
    assert cs.concept_weights(cs._csw_rows[(0, c)]) == []
    dropped = cs.prune_concept_links()
    assert (c, "whole", WORD) in dropped
    assert set(cs.concept_wholes(c)) == {2}


def test_refine_over_collected_runs_pruning_round():
    cs = _cs()
    c = cs.new_concept()
    cs.add_part(c, 5)
    cs.add_whole(c, WORD)
    cs.add_whole(c, 42)
    cs.refine_over_collected()                       # hook at its tail
    assert set(cs.concept_wholes(c)) == {42}


# -- statement channel: assert_concept_relation (2026-07-02 plan, Task 10) -----







# -- the poles as presence-lattice vectors (Alec 2026-07-02) -------------------
# nothing = [0,0,...] (a part contributing zero: NO edge); everything =
# [1,1,...] (a whole = the trailing bias column N at order >= 1). Post-P2 a
# fresh zeroth-order object-concept B = (NOTHING, EVERYTHING) RESERVES its
# order-0 codebook row (the snap's maximally-general position; no edges).

def test_pole_rename_aliases_hold():
    from Layers import NOTHING, EVERYTHING
    assert ATOM == NOTHING and UNIVERSE == EVERYTHING






def test_prune_drops_everything_when_other_whole_linked():
    cs = _cs_sparse_active()
    c = cs.new_concept()
    cs.add_part(c, 1)
    cs.add_whole(c, EVERYTHING)
    cs.add_whole(c, 2)
    cs._populate_concept_weights(c)
    dropped = cs.prune_concept_links()
    assert (c, "whole", EVERYTHING) in dropped
    assert set(cs.concept_wholes(c)) == {2}


# -- Hebbian word/object tie strengthening (2026-07-02 plan, Task 11) ----------

def test_word_object_testimony_retains_distinct_reoccurrences():
    cs = _cs_sparse_active()
    A, _ = recurrent_interpretation(cs, [1, 2], 3, key="cat")
    from reading_fixtures import supply_object
    B = supply_object(cs, A)
    assert cs.interpret.forward(A, occurrence=(0, 0)) == B
    # A known word is found on one reading.
    assert cs.interpret_word([1, 2], 3, key="cat", occurrence=(1, 0)) == (A, B)
    assert cs._concept_allocator.testimony_seen[B] == {(0, 0), (1, 0)}
    assert cs._concept_row_of(A) is not None and cs.definitions.deref(A) == B
