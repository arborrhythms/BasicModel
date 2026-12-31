"""End-to-end: the shared untyped square concept store (v3).

Population (at mint) writes untyped edges onto ONE shared ConceptStore;
the forward (gated on symbolicOrder>0 + parallel) runs the iterated wave
encoder + dictionary decoder. Byte-identical when off.
"""

import pytest
import os
import sys
import warnings

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("BASICMODEL_DEVICE", "cpu")
os.environ.setdefault("MODEL_COMPILE", "eager")

_BIN = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "bin")
if _BIN not in sys.path:
    sys.path.insert(0, _BIN)

import torch
from definition_fixtures import with_definitions
from test_cs_sparse_weights import _evidence

import Spaces
import Language
from Layers import WORD
from test_basicmodel import _populate_test_config
from nomination_fixtures import recurrent_interpretation
from order_fixtures import set_order_zero_weight
from symbol_fixtures import weigh

_DATA = os.path.join(os.path.dirname(_BIN), "data")
_DEFAULTS = os.path.join(_DATA, "model.xml")
_D = 8


def _cs_active(nS=64, order=3, ramsified=True):
    nP = 4
    _populate_test_config(
        inputDim=_D, perceptDim=_D, conceptDim=_D, symbolDim=_D,
        wordDim=_D, outputDim=_D,
        nInput=nP, nPercepts=nP, nConcepts=nS, nSymbols=nS,
        nWords=nS, nOutput=nS, nWhere=0, nWhen=0,
    )
    if not ramsified:
        # The Paradox order policy (340a85f9d5): unramsified recurrence.
        from util import TheXMLConfig
        TheXMLConfig.set('architecture.ramsifiedOrders', False)
    cs = Spaces.ConceptualSpace([nP, _D], [nS, _D], [nS, _D], order_limit=order)
    object.__setattr__(cs, "_symbolic_order", order)
    object.__setattr__(cs, "_serial", False)
    cs = with_definitions(cs)
    # The Sigma of order zero, which a model installs where it binds the
    # basic percepts.
    cs.install_order_zero()
    return cs


def _build(name):
    import Models
    from util import init_config
    from configuration_fixtures import parallel_concepts
    assert name == 'MM_20M_xor.xml'
    with parallel_concepts() as path:
        init_config(path=path, defaults_path=_DEFAULTS)
        Language.TheGrammar._configured = False
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore")
            model, _ = Models.BasicModel.from_config(path)
    return model


# -- population at mint, keyed by ramsified order -----------------------------

def test_interpreted_object_keeps_the_native_features_in_one_row():
    cs = _cs_active()
    A, obj = recurrent_interpretation(cs, [1, 2], WORD, key="cat")
    # A reads native features. With no object, the word stands for itself:
    # only testimony can give it an object.
    assert obj is None
    assert cs._concept_source_order(A) == 0
    a_row = cs._concept_row_of(A)
    assert a_row is not None
    assert cs.concept_weights(a_row) == []          # no edges at order 0
    assert set(cs.concept_parts(A)) == {1, 2}       # the reference store
    assert cs.concept_wholes(A) == [int(WORD)]
    # §3.10 collects basic percepts: the part run and its whole belong to
    # that percept, rather than separate columns on the concept.
    percept = cs.basic_percepts.words[A]
    assert {p for row, p, _ in cs.order_zero_reads() if row == a_row} == {percept}
    assert cs.basic_percepts.occurrences[percept] == ((1, 2), (int(WORD),))
    b_row = cs._csw_concept_row(0, A)
    assert b_row == a_row == cs._concept_row_of(A)
    assert not cs.definitions.objects(A), "native form features do not invent an object"




def test_symbolic_order_reads_a_same_order_edge_one_step_back():
    """A concept of the reader's own order is read one step back (plan
    9.17.7, 4): the entry is on its symbol one step back, and nothing of it
    is read now. Since 340a85f9d5 a store of ramsified orders (the
    default) refuses an edge within one order, and only the Paradox policy
    reads it one step back."""
    from util import TheXMLConfig
    cs = _cs_active(order=1, ramsified=False)
    try:
        from order_fixtures import force_order
        for cid in (100, 101): force_order(cs, cid, 1)
        target = cs._csw_concept_row(1, 100)
        source = cs._csw_concept_row(1, 101)
        store = cs._concept_allocator.layer(0)
        weigh(cs, cs.add_concept_edge(target, source), 1.)
        assert (target, store.delayed_column(source)) in store._index
        assert cs.concept_weights(target) == []
    finally:
        TheXMLConfig.set('architecture.ramsifiedOrders', True)


def test_population_inactive_is_noop():
    nP = 4
    _populate_test_config(
        inputDim=_D, perceptDim=_D, conceptDim=_D, symbolDim=_D, wordDim=_D,
        outputDim=_D, nInput=nP, nPercepts=nP, nConcepts=64, nSymbols=64,
        nWords=64, nOutput=64, nWhere=0, nWhen=0)
    cs = with_definitions(Spaces.ConceptualSpace([nP, _D], [64, _D], [64, _D]))
    recurrent_interpretation(cs, [1, 2], WORD, key="cat")
    assert len(cs.order_zero_reads()) > 0


def test_order_block_overflow_is_safe():
    cs = _cs_active(nS=8, order=3)                     # order 0 cap = 4
    from Spaces import ConceptRowCapacityError
    from order_fixtures import force_order
    capacity = cs._order_caps()[0]
    for cid in range(100, 100+capacity): force_order(cs, cid, 0)
    rows = [cs._csw_concept_row(0, c) for c in range(100, 100+capacity)]
    assert rows == list(range(capacity))             # fills the fixed block
    before = cs._concept_allocator.next_id
    for cid in (100+capacity, 101+capacity):
        with pytest.raises(ConceptRowCapacityError, match='capacity exhausted'):
            force_order(cs, cid, 0)
    assert cs._concept_allocator.next_id == before   # no identity escapes


# -- the forward glue ---------------------------------------------------------

def test_symbolic_phase_unwritten_definitions_are_neither():
    cs = _cs_active()
    cs.eval()
    D = int(cs.similarity_codebook.getW().shape[-1])
    settled = torch.randn(2, 64, D)
    raw = torch.full((2, 64), 65, dtype=torch.long)
    ix = torch.arange(64)
    spans = torch.stack((ix, ix + 1), -1)[None].expand(2, -1, -1)
    extents = torch.tensor([[[0, 64]]]).expand(2, -1, -1)
    content, acts = cs.cs_symbolic_phase(settled, extents=extents,
                                        percepts=(raw, spans, None, raw, spans))
    assert acts.shape == (sum(cs._field_caps()), 2, 1, 2)
    assert acts.count_nonzero() == 0
    # One reading's 64 part events and its bracket: 65 attended percepts.
    assert cs._percept_field.events.shape[1:] == (2, 65, 2)
    assert not hasattr(cs, "_cs_position_evidence")
    assert content is settled


def test_symbolic_phase_inactive_is_noop():
    cs = _cs_active(order=0)                            # concept_order_limit=0
    settled = torch.randn(2, 64, _D)
    out, acts = cs.cs_symbolic_phase(settled)
    assert out is settled and acts is None


# -- driver config ------------------------------------------------------------

@pytest.mark.slow
def test_sparse_concept_config_builds_and_stamps():
    m = _build("MM_20M_xor.xml")
    # concept_order_limit=3: the wave iteration budget K (task 8.3, K=1 leaves deep links dark)
    assert m.word_brackets is False and m.concept_order_limit == 3
    assert not hasattr(m, 'symbol_tower')  # symbols have no codebook (rule 9)
    css = [cs for cs in m.conceptualSpaces if cs._sparse_active()]
    assert css
    cs = css[-1]
    # P2/P3: the _n_ps_codes/_n_ws_codes source-layout stamps retired with
    # the percept families, _sparse_replace with the two-phase cutover; the
    # sparse gates ride _symbolic_order/_serial alone.
    assert not hasattr(cs, "_n_ps_codes") and not hasattr(cs, "_n_ws_codes")
    assert not hasattr(cs, "_sparse_replace")


@pytest.mark.slow
def test_sparse_concept_forward_smoke():
    import Models
    from util import TheXMLConfig
    m = _build("MM_20M_xor.xml")
    Models.TheData.load(TheXMLConfig.get("data.dataset", default="xor"))
    loader = m.inputSpace.data.data_loader(split="train", num_streams=4)
    items, _ = next(iter(loader))
    x = m.inputSpace.prepInput(items)
    m.train()
    out = m.forward(x)                                 # runs the parallel loop
    assert out is not None


# -- follow-up 2: sparse weights are trainable (in the optimizer) -------------

def test_getparameters_includes_csw_after_population():
    cs = _cs_active()
    base = set(id(p) for p in cs.getParameters())
    A, _ = recurrent_interpretation(cs, [1, 2], WORD, key="cat")
    after = cs.getParameters()
    # An order-zero concept writes no edge of the definition store; what
    # learns is its entry in the order-zero Sigma, a parameter.
    csw = [matrix.values for matrix in Spaces._concept_alloc_of(cs).layer().definition_matrices()
           if matrix.values is not None]
    assert not csw
    after_ids = set(id(p) for p in after)
    assert id(cs.order_zero.value) in after_ids
    assert sum(abs(w) for _, w in cs.order_zero.entries(cs._concept_row_of(A))) > 0
    assert len(after) >= len(base)


def test_getparameters_byte_identical_when_inactive():
    nP = 4
    _populate_test_config(
        inputDim=_D, perceptDim=_D, conceptDim=_D, symbolDim=_D, wordDim=_D,
        outputDim=_D, nInput=nP, nPercepts=nP, nConcepts=64, nSymbols=64,
        nWords=64, nOutput=64, nWhere=0, nWhen=0)
    cs = with_definitions(Spaces.ConceptualSpace([nP, _D], [64, _D], [64, _D]))
    # No admitted word: forced interpret now activates feature parameters.
    expected = (*cs.params, *cs.components.parameters(), *cs.intuit_map.parameters(),
                *(() if cs.idea_stack is None else cs.idea_stack.parameters()),
                *(() if cs.concept_expectation is None else cs.concept_expectation.parameters()),
                *cs.intuition.parameters())
    assert [id(p) for p in cs.getParameters()] == list(dict.fromkeys(map(id, expected)))


@pytest.mark.slow
def test_model_optimizer_picks_up_csw_weights():
    m = _build("MM_20M_xor.xml")
    cs = [c for c in m.conceptualSpaces if c._sparse_active()][-1]
    # A declared word occupies order zero. Give the next order a real
    # definition too, so the test covers both kinds of learned entries.
    from order_fixtures import force_order
    from symbol_fixtures import store_parameters
    force_order(cs, 300, 1)
    target = cs._csw_concept_row(1, 300)
    for word in (b'cat', b'dog'):
        parts = m.perceptualSpace.percept_store.spell_out(word)
        cid, _ = recurrent_interpretation(cs, parts, WORD, key=word)
        weigh(cs, cs.add_concept_edge(target, cs._concept_row_of(cid)), .25)
    assert len(cs.concept_weights(target)) == 2
    store = Spaces._concept_alloc_of(cs).layer()
    weights = [w for w in store_parameters(store) if w.numel()]
    assert weights
    weights.append(cs.order_zero.value)
    # getOptimizer now owns local proposals. Its compatibility param_groups
    # hold the learning rate only. Verify publication on the model itself.
    opt = m.getOptimizer(lr=.01)
    assert {id(w) for w in weights} <= {id(p) for p in m.parameters()}
    before = [w.detach().clone() for w in weights]
    for w in weights:
        opt.reconstruct(w, torch.ones_like(w))
    opt.commit()
    for old, w in zip(before, weights, strict=True):
        assert not torch.equal(old, w)


@pytest.mark.slow
def test_distributional_code_cost_is_off_in_reconstruction_round():
    """§20.3 sets aside SBOW; reconstruction is the only code objective."""
    m = _build("MM_20M_xor.xml")
    assert m.loss.conceptual_similarity_scale == 0
    assert m.conceptual_sbow_loss() is None


@pytest.mark.usefixtures('reduced_evidence')
def test_csw_weights_update_under_optimizer_step():
    """Edge values train under the optimizer (dual-towers rev 2: grads reach
    the store only through ALLOCATED+selected rung rows -- mint first)."""
    cs = _cs_active(nS=16, order=1)                    # taper caps (8, 4)
    from order_fixtures import force_order
    for cid in (101, 102): force_order(cs, cid, 1)
    r1 = cs._csw_concept_row(1, 101)                   # allocated -> selected
    r2 = cs._csw_concept_row(1, 102)
    from symbol_fixtures import readable
    readable(cs, 0, 2)
    weigh(cs, cs.add_concept_edge(r1, 0), 0.5)
    weigh(cs, cs.add_concept_edge(r2, 2), 1.0)
    a_0 = torch.rand(8, 2)
    from symbol_fixtures import store_parameters
    store = cs._sparse_families(1)
    before = store.values.detach().clone()
    opt = torch.optim.SGD(store_parameters(store), lr=1.0)
    field = cs.cs_forward_content(_evidence(a_0))
    opt.zero_grad()
    field.sum().backward()
    opt.step()
    assert not torch.allclose(store.values.detach(), before)      # trained


@pytest.mark.slow
def test_demux_feedback_is_views_of_the_mixed_carrier():
    """P3 decision 7 (EXECUTION NOTES 4): the pump's C->P / C->S handoffs
    carry the per-tower WINDOWS of the MIXED carrier (combine.views), NEVER
    combine.reverse -- the exact inverse returns each tower its OWN input
    (zero information transfer; the root-caused sO=1 frozen-loss defect)."""
    import Models
    from util import TheXMLConfig
    m = _build("MM_20M_xor.xml")
    Models.TheData.load(TheXMLConfig.get("data.dataset", default="xor"))
    loader = m.inputSpace.data.data_loader(split="train", num_streams=4)
    items, _ = next(iter(loader))
    x = m.inputSpace.prepInput(items)
    m.eval()
    with torch.no_grad():
        m.forward(x)
    cs = m.body_stages[-1]["cs"]
    assert cs._sparse_active()
    carrier = getattr(cs.subspace, "_bind_carrier", None)
    assert carrier is not None
    views = cs.combine.views(carrier)
    part_fb = cs._subspaceForPS.materialize()
    assert torch.allclose(part_fb, views[0], atol=1e-6)     # part window
    ws_fb = getattr(cs, "_subspaceForWSDemux", None)
    assert ws_fb is not None and cs._subspaceForWS is ws_fb
    assert torch.allclose(ws_fb.materialize(), views[1], atol=1e-6)
    # ...and NOT the exact-inverse legs (the killed mutation): the windows
    # of the mix differ from the recovered pre-mix inputs.
    legs = cs.combine.reverse(carrier)
    assert not torch.allclose(views[0], legs[0], atol=1e-4)


@pytest.mark.slow
def test_two_phase_forward_cutover_stamps_terminal_activations(monkeypatch):
    """The post-pump membership field reaches the terminal CS and SS leg.

    Repeated forwards cannot invent feature evidence from zero memberships
    or move the reconstruction-owned dictionary without an optimizer step.
    """
    import Models
    from util import TheXMLConfig
    m = _build("MM_20M_xor.xml")
    Models.TheData.load(TheXMLConfig.get("data.dataset", default="xor"))
    loader = m.inputSpace.data.data_loader(split="train", num_streams=4)
    items, _ = next(iter(loader))
    x = m.inputSpace.prepInput(items)
    cs0 = m._concept_owner()
    assert cs0._sparse_active()
    # Meronomy admission writes native feature memberships. Admit the input
    # before making this fixture's no-evidence state, then freeze admission
    # so these reads test the cutover rather than minting fresh definitions.
    from configuration_fixtures import freeze_admission
    from nomination_fixtures import nominated_sentences
    nominated_sentences(m, items)
    freeze_admission(m, x, monkeypatch)
    reads = cs0.order_zero_reads()
    assert len(reads) > 0
    for row, percept, _ in reads:
        set_order_zero_weight(cs0, row, percept, 0.)
    # order_zero_reads enumerates established entries only. The nursery
    # also reads the input, on both poles, even before its first update.
    with torch.no_grad():
        cs0.order_zero.candidate_weight.zero_()
        cs0.order_zero.candidate_against.zero_()
    W = cs0.similarity_codebook.getW()
    start0, end0 = cs0._field_order_slice(0)
    before = W.detach().clone()
    m.train()
    m.forward(x)
    last_cs = getattr(m, "_combine_last_cs_sub", None)
    assert last_cs is not None
    acts = getattr(last_cs, "_concept_activations", None)
    assert acts is not None and int(acts.shape[0]) == sum(cs0._field_caps())
    assert torch.equal(W.detach(), before)
    assert acts[start0:end0].count_nonzero() == 0
    for _ in range(3):
        m.End()
        m.forward(x)
        acts = m._combine_last_cs_sub._concept_activations
        assert acts[start0:end0].count_nonzero() == 0
        assert torch.equal(W.detach(), before)
    m.End()
