"""Meronomy as the fold ladder (doc/plans/2026-09-10-meronomy-fold-ladder.md).

Phase 0: the Legacy move and the symbolic loop's ``forward`` / ``reverse``
entries, byte-identical to the previous ``compose`` / ``generate`` and to
the previous analysis cuts.
"""
import os
import sys
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("BASICMODEL_DEVICE", "cpu")
os.environ.setdefault("MODEL_COMPILE", "eager")

import pytest
import torch

_ROOT = Path(__file__).resolve().parent.parent
_BIN = _ROOT / "bin"
_DATA = _ROOT / "data"
if str(_BIN) not in sys.path:
    sys.path.insert(0, str(_BIN))

from Spaces import WholeSpace  # noqa: E402
import Legacy  # noqa: E402
from property_fixtures import property_reader  # noqa: E402


def _bytes(s):
    return torch.tensor([list(s.encode("ascii"))], dtype=torch.long)


# -- Phase 0: the analysis cuts route through Legacy, byte-identically ----------







def test_meronomy_cut_with_no_unity_stages_nothing():
    fake = property_reader(analysis_mode="meronomy")
    assert WholeSpace.stage_analysis_spans(fake, None) is None


# -- Phase 0: the symbolic loop is called as forward / reverse -----------------

def test_language_space_forward_and_reverse_are_the_entries():
    import inspect
    from Language import OperatorControl
    assert callable(getattr(OperatorControl, "forward", None))
    assert callable(getattr(OperatorControl, "reverse", None))
    # The legacy spellings delegate to the entries (no second implementation).
    assert "self.forward(" in inspect.getsource(OperatorControl.compose)
    assert "self.reverse(" in inspect.getsource(OperatorControl.generate)


def test_model_calls_the_symbolic_loop_as_forward():
    src = (_BIN / "Models.py").read_text()
    assert "languageSpace.compose(" not in src
    assert "languageSpace.generate(" not in src
    assert "languageSpace.forward(" not in src
    assert "attention.control.forward(" in src


def test_forward_equals_compose_on_a_live_snapshot(eager_reading):
    """The rename is byte-identical: the plan returned by ``forward`` equals
    the plan returned by the legacy ``compose`` on the same snapshot."""
    import Language
    from util import init_config
    from data import TheData
    import Models

    config = _DATA / "MM_text.xml"
    init_config(path=str(config), defaults_path=str(_DATA / "model.xml"))
    Language.TheGrammar._configured = False
    TheData.load("xor")
    torch.manual_seed(0)
    m, _ = Models.BaseModel.from_config(str(config), data=TheData)
    m = m.to("cpu").eval()
    ls = getattr(getattr(m, 'attention', None), 'control', None)
    if ls is None:
        pytest.skip("fixture has no OperatorControl")
    loader = m.inputSpace.data.data_loader(split="train", num_streams=2)
    inputs, _ = next(iter(loader))
    x = m.inputSpace.prepInput(inputs)
    # The live snapshot is the conceptual event handed to the symbols'
    # publication (the symbols' leg carries lanes, not an event the grammar
    # composes).
    published = []
    native_publish = m._publish_reading_symbols
    m._publish_reading_symbols = lambda carrier: (published.append(carrier.materialize()),
                                                  native_publish(carrier))[1]
    with torch.no_grad():
        m.forward(x)
    snap = published[-1] if published else None
    # This fixture starts in the dense signed event chart; the grammar
    # alias comparison consumes its corresponding native cube coordinates.
    if torch.is_tensor(snap):
        from Layers import cube_unchart
        snap = cube_unchart(snap)
    if not torch.is_tensor(snap):
        pytest.skip("no symbolic snapshot on this fixture")

    def _flat(plan):
        if torch.is_tensor(plan):
            return [plan]
        if isinstance(plan, (tuple, list)):
            return [t for item in plan for t in _flat(item)]
        return []

    with torch.no_grad():
        a = ls.forward(snap.clone())
        b = ls.compose(snap.clone())
    fa, fb = _flat(a), _flat(b)
    assert len(fa) == len(fb)
    for ta, tb in zip(fa, fb):
        assert torch.equal(ta, tb)


# -- Phase 1, step A: the ladder stem (units = staged wholes, atoms = bytes) --

def _build_ladder(dat=None, *, tmp_path=None, retained_presentations=0):
    import Language
    from util import init_config
    from data import TheData
    import Models

    config = _DATA / "MM_ladder.xml"
    if retained_presentations:
        # Each eight-word reading can name W*(4+2*K) journal identities;
        # add its cover, sentence entry and estimate. Six batches of eight
        # streams retain at most 48 * (8*(4+2*8) + 3) rows in these probes.
        capacity = int(retained_presentations) * (8 * (4 + 2 * 8) + 3)
        source = config.read_text().replace(
            '<SymbolSpace>', f'<SymbolSpace>\n    <ltmCapacity>{capacity}</ltmCapacity>', 1)
        config = tmp_path / 'MM_ladder_retained.xml'
        config.write_text(source)
    init_config(path=str(config), defaults_path=str(_DATA / "model.xml"))
    Language.TheGrammar._configured = False
    cfg = Models.BaseModel.load_config(str(config))
    TheData.load("math", dat=dict(cfg["architecture"]["data"], **(dat or {})))
    m, _ = Models.BaseModel.from_config(str(config), data=TheData)
    return m.to("cpu")


@pytest.fixture(scope="module")
def ladder():
    return _build_ladder()


@pytest.fixture(scope="module")
def taught_ladder():
    """A ladder model with the cut taught by the lesson of words first."""
    from taught_cut import taught
    return taught(_build_ladder)


@pytest.fixture(scope="module")
def trained_ladder():
    """One two-presentation training pass for utility and epoch-report reads."""
    from contextlib import redirect_stdout
    from io import StringIO
    from reading_fixtures import use_eager_reading
    output = StringIO()
    from taught_cut import taught
    with pytest.MonkeyPatch.context() as patch:
        use_eager_reading(patch)
        m = taught(_build_ladder)
        # Numeric labels retain the forward head (loop D4).
        m.answer_synthesis = False
        # Rule 20: MTM nominates a form after recurrence. The training
        # sentences' forms are read until nominated, so that the two
        # presentations below resolve their units to concepts.
        from nomination_fixtures import nominated_forms
        texts = [str(text) for text in m.inputSpace.data.train_input]
        nominated_forms(m, texts)
        optimizer = m.getOptimizer(lr=1e-3)
        with redirect_stdout(output):
            m.runEpoch(optimizer=optimizer, batchSize=1, split="train", max_batches=2)
    try:
        yield m, output.getvalue()
    finally:
        m.End()
        m.symbolSpace.soft_reset()


def _stage(m, surfaces, *, byte_witness=False):
    """Run the eager stem on raw surfaces; return (units, atom bytes per unit)."""
    ps = m.perceptualSpace
    x = m.inputSpace.prepInput(list(surfaces))
    with torch.no_grad():
        m._lex_embed_stem(x)
    units = ps._forward_input.get("word_texts")
    if units is None:
        # The word-major reading names its units by their byte extents.
        from WordSurfaces import unit_texts
        units, _ = unit_texts(ps._forward_input["sentence_bytes"], ps._forward_input["unit_spans"])
    ids, mask = m.inputSpace._ar_word_part_ids, m.inputSpace._ar_word_part_mask
    if byte_witness:
        fi = ps._forward_input
        native, spans = fi['native_indices'], fi['native_part_spans']
        word_ids, word_offsets = [], []
        for b, row in enumerate(units):
            start, values, positions = 0, [], []
            for unit in row:
                end = start + len(unit.encode('latin1'))
                keep = (spans[b, :, 0] >= start) & (spans[b, :, 1] <= end) & (spans[b, :, 1] > spans[b, :, 0])
                values.append(native[b, keep].tolist())
                positions.append(spans[b, keep, 0].tolist())
                start = end
            word_ids.append(values); word_offsets.append(positions)
        width = max(len(v) for row in word_ids for v in row)
        words = max(map(len, word_ids))
        ids = torch.full((len(units), words, width), -1, dtype=torch.long)
        mask = torch.zeros_like(ids, dtype=torch.bool)
        for b, row in enumerate(word_ids):
            for w, values in enumerate(row):
                ids[b,w,:len(values)] = torch.tensor(values)
                mask[b,w,:len(values)] = True
    atoms = [[[ps.percept_store.bytes_for(int(i)) for i in ids[b, w][mask[b, w]].tolist()]
              for w in range(ids.shape[1]) if bool(mask[b, w].any())]
             for b in range(ids.shape[0])]
    return units, atoms, ids, mask, m.inputSpace._ar_word_part_offsets


def test_ladder_stem_units_are_the_staged_wholes_and_atoms_are_bytes(taught_ladder):
    m = taught_ladder
    assert m.perceptualSpace._meronomy
    units, atoms, ids, mask, offsets = _stage(m, ["12 + 1", "hi? a"], byte_witness=True)
    # The units are the cut: all content is parsed and returned, a space and
    # a mark each a unit of their own, and what lies between them is one
    # unit (a number, a word); the atoms are the bytes.
    assert units[0] == ["12", " ", "+", " ", "1"]
    # The word-cut lesson teaches period and question mark as marks.
    assert units[1] == ["hi", "?", " ", "a"]
    assert atoms[0] == [[b"1", b"2"], [b" "], [b"+"], [b" "], [b"1"]]
    assert offsets[0, :5, 0].tolist() == [0, 2, 3, 4, 5]   # unit starts in bytes


@pytest.mark.parametrize("surface", ["21 + 1", "11 + 1", "1 + 12", "aab ba"])
def test_witness_replay_is_byte_exact(ladder, surface):
    m = ladder
    units, atoms, ids, mask, offsets = _stage(m, [surface], byte_witness=True)
    replay = b"".join(b"".join(unit) for unit in atoms[0])
    assert replay == surface.encode("ascii")             # whitespace units included
    # Every atom has its exact span; spans are in surface order.
    spans = m.perceptualSpace._forward_input["native_part_spans"][0]
    live = [tuple(sp) for sp in spans.tolist() if sp[1] > sp[0]]
    assert live == sorted(live) and all(e == s + 1 for s, e in live)


def test_long_unit_presents_every_atom(taught_ladder):
    """The eager stem never truncates a unit: a 20-letter word is 20 atoms
    (the compiled loop's fixed capacity keeps its own fail-loud contract)."""
    m = taught_ladder
    long_word = "abcdefghijklmnopqrst"
    units, atoms, ids, mask, offsets = _stage(m, [long_word + " y"], byte_witness=True)
    assert units[0] == [long_word, " ", "y"]
    assert len(atoms[0][0]) == 20
    assert b"".join(atoms[0][0]) == long_word.encode("ascii")
    assert not bool(m.inputSpace._ar_word_truncated_mask.any())


# -- Phase 1, step D-0: rung-0 admission by recurrence --------------------------

def test_recurring_units_are_admitted_at_rung_zero():
    from taught_cut import taught
    m = taught(_build_ladder)      # fresh store: no prior sightings
    ps = m.perceptualSpace
    store = ps.percept_store
    threshold = max(1, int(getattr(ps, "chunk_promotion_threshold", 2) or 2))
    assert store.get_id(b"plus") is None and store.get_id(b"12") is None
    for _ in range(threshold):
        _stage(m, ["12 plus 1"])
        ps.flush_pending_promotions()
    # Each recurring unit of the learned cut, a number as a word.
    assert store.get_id(b"plus") is not None and store.get_id(b"12") is not None
    row = store._basis.lookup_rows(torch.tensor([store.get_id(b"plus")]))[0]
    atoms = store._basis.lookup_rows(torch.tensor(
        list(store.identity.admit(b"plus")))).clamp(0.0, 1.0).amax(dim=0)
    assert torch.allclose(row[: atoms.shape[-1]], atoms)   # seeded with the rung-0 max
    # Evaluation freezes admission: a frozen read admits no form however
    # often it recurs (no admission in the stem, ea79693b8d; none at the
    # boundary while frozen, 8945332045; no word by reading, b6ee83f84e).
    object.__setattr__(ps, "_online_learning_frozen", True)
    try:
        for _ in range(threshold + 1):
            _stage(m, ["hello world"])
            ps.flush_pending_promotions()
        assert b"hello" not in store.identity.word_rows
        assert store.get_id(b"hello") is None
    finally:
        object.__setattr__(ps, "_online_learning_frozen", False)


# -- Phase 2, step 1: the descending tiling ladder (coarse over fine) -----------

@pytest.mark.usefixtures('property_wholes')
def test_tiling_ladder_nests_units_in_delimiter_bounded_wholes(tmp_path):
    # The test turns on the taught whitespace class, which exists only
    # without perceptsFromIgnoto (on by default since 077c6932c0).
    ws = _build_ladder_variant(tmp_path, "taught_classes", [(
        "<architecture>",
        "<architecture>\n    <propertySpace>true</propertySpace><perceptsFromIgnoto>false</perceptsFromIgnoto>")]).wholeSpace
    ws.stage_analysis_spans(_bytes("12 ab, ok"))
    clause, coarse, fine = ws._staged_tiling_ladder
    # The cold start: nothing is learned, so there is no delimiter; the row
    # is one unit of the fine rung, one whole and one clause.
    assert [tuple(x) for x in clause[0].tolist() if x[1] > x[0]] == [(0, 9)]
    assert [tuple(x) for x in coarse[0].tolist() if x[1] > x[0]] == [(0, 9)]
    assert [tuple(x) for x in fine[0].tolist() if x[1] > x[0]] == [(0, 9)]
    assert ws._staged_unit_parent[0, :1].tolist() == [0]
    assert ws._staged_unit_clause[0, :1].tolist() == [0]
    assert torch.equal(ws._staged_unit_spans, fine)
    # The whitespace row at the atom level cuts the fine rung there.
    A = ws._ATOMIC_COLUMNS
    space = A + ws.well_known_atoms["whitespace"]
    with torch.no_grad():
        ws.atom_level[space] = 8.
    ws._prime_predicate_masks()
    ws.stage_analysis_spans(_bytes("12 ab, ok"))
    assert [tuple(x) for x in ws._staged_unit_spans[0].tolist() if x[1] > x[0]] == \
        [(0, 2), (2, 3), (3, 6), (6, 7), (7, 9)]
    # The coarse wholes are the runs between the delimiters the cut learned.
    clause, coarse, fine = ws._staged_tiling_ladder
    assert [tuple(x) for x in coarse[0].tolist() if x[1] > x[0]] == [(0, 2), (3, 6), (7, 9)]
    assert ws._staged_unit_parent[0, :5].tolist() == [0, -1, 1, -1, 2]
    assert ws._staged_unit_clause[0, :5].tolist() == [0] * 5


# -- Phase 2b: chunk in the grammar, licensed by the tiling, admitted by utility --

def _present(m, surfaces):
    x = m.inputSpace.prepInput(list(surfaces))
    with torch.no_grad():
        m.forward(x)
    return x


def test_ladder_grammar_has_chunk_as_a_reduce_candidate(ladder):
    reducer = ladder._stm_reducer()
    assert reducer is not None and "synthesize" in list(reducer.op_names)
    assert ladder._chunk_op_index() == list(reducer.op_names).index("synthesize")


def test_chunk_is_licensed_only_inside_one_coarse_whole(ladder):
    """The licensing is read from the STM's fixed-shape provenance slab
    ``[B, capacity, 3]`` (whole, unit, clause), the state the compiled
    word loop carries; no host mirror exists."""
    m = ladder
    stm = m.conceptualSpace.stm
    m._ensure_chunk_machinery()
    B = int(stm._buffer.shape[0])
    on = torch.ones(B, dtype=torch.bool)
    # Two newest slots from different wholes: chunk forbidden.
    stm._wholes = torch.full_like(stm.ensure_whole_state(), -1)
    stm.note_whole_masked(on, [0] * B, unit=0, clauses=[0] * B)
    stm.note_whole_masked(on, [1] * B, unit=1, clauses=[1] * B)
    window = torch.zeros(B, 2, int(stm.concept_dim))
    prior = m._chunk_structural_prior(stm.ensure_whole_state(), B, window)
    idx = m._chunk_op_index()
    assert prior is not None and float(prior[0, 0, idx]) <= -1e3
    assert float(prior[0, 0].abs().sum()) == float(prior[0, 0, idx].abs())
    # Same whole: licensed with the learned prior (zero at init).
    stm._wholes = torch.full_like(stm.ensure_whole_state(), -1)
    stm.note_whole_masked(on, [3] * B, unit=0, clauses=[0] * B)
    stm.note_whole_masked(on, [3] * B, unit=1, clauses=[0] * B)
    prior = m._chunk_structural_prior(stm.ensure_whole_state(), B, window)
    assert float(prior[0, 0, idx]) == float(m._concept_owner().ensure_chunk_prior())
    assert bool(stm.same_whole_rows()[0])
    assert stm.newest_units(stm._wholes)[0].tolist() == [0, 1]
    # A fold keeps the whole when both operands shared it; a fold is no unit.
    stm.note_reduce_wholes(on)
    assert stm._wholes[0, 0].tolist() == [3, -1, 0]
    assert stm._wholes[0, 1].tolist() == [-1, -1, -1]
    # The same primitives, ungated, are bit-identical.
    before = stm._wholes.clone()
    stm.note_whole_masked(torch.zeros(B, dtype=torch.bool), [7] * B, unit=2)
    assert torch.equal(before, stm._wholes)


def _chunk_forced_ladder():
    """A fresh ladder model on the tensor word loop whose ``chunk`` prior is
    saturated and whose reduce fires at every word, so a same-whole pair
    (the two digits of ``12``) is chunked deterministically."""
    m = _build_ladder()
    m._tensor_peer_while_eager = True
    m._chart_compose_per_word = lambda: None
    m._ensure_chunk_machinery()
    with torch.no_grad():
        m._concept_owner().chunk_prior.fill_(20.0)
    return m


def _stage_tensor_peer(m, samples):
    from test_compiled_word_chunk import _stage_fullgraph_tensor_peer
    return _stage_fullgraph_tensor_peer(m, samples)


@pytest.mark.slow
def test_provenance_and_chunk_proposals_ride_the_fullgraph_word_loop(monkeypatch):
    """Alec (2026-09-11): compilation is essential, with fullgraph.  The
    STM provenance slab, the chunk licensing and the phrase proposals are
    loop-carried tensors: one graph, and the compiled forward's explicit
    chunk state equals the eager HOP's; ``Reset`` discards the transient proposals and the next compiled call reuses the graph."""
    m = _chunk_forced_ladder()
    cs = m._concept_owner()
    samples = ["12 plus 1", "34 plus 4"]
    from test_compiled_word_chunk import _prime_sentence_field
    from test_compiled_word_chunk import _kernel_cut
    from nomination_fixtures import nominated_sentences
    _kernel_cut(m, monkeypatch, digits=True)
    names = dict(nominated_sentences(m, ["1", "2", "3", "4"]))
    pairs = torch.tensor([[names[str(digit).encode()] for digit in pair]
                          for pair in ("12", "34")])
    _prime_sentence_field(m, len(samples))
    cs._clear_chunk_proposals()

    def kernel():
        # A standalone arrival scan does not issue grammar. Give its
        # two attended leaves one explicit same-whole reduction.
        result = m._forward_with_compiled_sentence_state(None)
        wholes, slab, count = result[8:11]
        prior = m._chunk_structural_prior(wholes, len(count), result[4])
        op = prior[:, 0].argmax(-1)
        folded, _, slab, count = m._chunk_reduce_provenance(
            wholes, op, result[5] == -2, slab, count, cs._chunk_row_table)
        return (*result[:8], folded, slab, count, *result[11:])

    def run(fn):
        from test_compiled_word_chunk import _stage_fullgraph_tensor_peer
        _stage_fullgraph_tensor_peer(m, samples, attend=2)
        with torch.no_grad():
            result = fn()
        m._publish_compiled_sentence_state(result)
        slab = cs._chunk_prop_slab.clone()
        count = cs._chunk_prop_count.clone()
        m.End(); m.symbolSpace.soft_reset()
        cs._clear_chunk_proposals()
        return slab, count

    eager_slab, eager_count = run(kernel)
    assert eager_count.tolist() == [1, 1]
    assert torch.equal(eager_slab[:, 0, :2], pairs)
    assert (eager_slab[:, 0, 2] == 0).all()

    torch._dynamo.reset()
    torch._dynamo.utils.counters.clear()
    compiled = torch.compile(
        kernel, backend="eager", fullgraph=True)
    try:
        slab, count = run(compiled)
        assert int(torch._dynamo.utils.counters["stats"]["unique_graphs"]) == 1
        assert torch.equal(slab, eager_slab) and torch.equal(count, eager_count)
        members = tuple(eager_slab[0, 0, :2].tolist())
        assert members not in cs.__dict__.get("_chunk_admitted", {})
        assert members not in cs.__dict__.get("_chunk_rows", {})
        assert not cs._chunk_prop_count.any()
        slab2, _ = run(compiled)
        assert int(torch._dynamo.utils.counters["stats"]["unique_graphs"]) == 1
        assert torch.equal(slab2[:, 0], eager_slab[:, 0])
    finally:
        torch._dynamo.reset()


def test_admitted_phrase_row_snaps_at_the_folded_slot():
    """Contract 7 inside the loop primitives: a chunk of an admitted pair
    references the phrase's row (activation one) at slot 0."""
    from Memory import ShortTermMemory
    from taught_cut import taught
    m = taught(_chunk_forced_ladder)
    cs = m._concept_owner()
    # Rule 20: MTM nominates a form after recurrence; a unit carries a
    # concept id once its form is nominated. The pair is the first two words
    # of the learned cut, 12 and plus, the delimiter between them no word;
    # their shared whole is supplied below.
    from nomination_fixtures import nominated_forms
    nominated_forms(m, ["12 plus 1", "1 2"])
    _stage_tensor_peer(m, ["12 plus 1"])
    stm = m.conceptualSpace.stm
    from PrependedSymbols import word_view
    ids = word_view(m.inputSpace, "concept_ids")
    assert int(ids[0, 1]) < 0
    members = (int(ids[0, 0]), int(ids[0, 2]))
    cs.__dict__["_chunk_rows"] = {members: 5}
    table = cs.chunk_row_table(ids.device)
    B = 1
    wholes = torch.full((B, int(stm.capacity), 3), -1, dtype=torch.long)
    on = torch.ones(B, dtype=torch.bool)
    for p in (0, 2):
        wholes = ShortTermMemory.functional_wholes_push(
            wholes, on, torch.tensor([0]), torch.tensor([p]), torch.tensor([0]))
    slab, count = cs.ensure_chunk_proposal_state(B, ids.device)
    op = torch.tensor([m._chunk_op_index()])
    wholes2, phrase_row, slab, count = m._chunk_reduce_provenance(
        wholes, op, on, slab, count, table=table)
    assert phrase_row.tolist() == [5] and count.tolist() == [1]
    assert wholes2[0, 0].tolist() == [0, -1, 0]
    state = (torch.zeros(B, int(stm.capacity), int(stm.concept_dim)),
             torch.tensor([1]), torch.full((B, int(stm.capacity)), -1),
             torch.full((B, int(stm.capacity)), -1),
             torch.full((B, int(stm.capacity)), -1),
             torch.zeros(B, int(stm.capacity)))
    from chunk_fixtures import from_stack
    state = from_stack(*state)
    snapped = cs.apply_phrase_rows(state, phrase_row, on)
    assert snapped[4][0, 0].item() == 5 and snapped[5][0, 0].item() == 1.0
    # Not applied: untouched.
    kept = cs.apply_phrase_rows(state, phrase_row, torch.zeros(B, dtype=torch.bool))
    assert kept[4][0, 0].item() == -1


# -- Word-unit assurance (Alec 2026-09-11): the tiling is learned, so the
# model reports how many whitespace words it actually stages as one unit.

def test_word_unit_fraction_is_one_on_plain_text(taught_ladder):
    m = taught_ladder
    m.reset_word_unit_stats()
    _stage(m, ["the quick brown fox", "jumps over it"])
    assert m.word_unit_fraction() == 1.0
    assert m.__dict__["_word_unit_stats"] == (7, 7, 7, 7)
    units = m.perceptualSpace._forward_input["word_texts"][0]
    assert [u for u in units if u.strip()] == ["the", "quick", "brown", "fox"]


def test_epoch_report_carries_the_word_unit_fraction(capsys, eager_reading, trained_ladder):
    m, report = trained_ladder
    print(report)
    assert m.word_unit_fraction() is not None
    out = capsys.readouterr().out
    if "Packed training throughput" in out:
        assert "word units" in out


def _build_ladder_variant(tmp_path, name, replacements, dataset="math"):
    import Language
    from util import init_config
    from data import TheData
    import Models
    src = (_DATA / "MM_ladder.xml").read_text()
    for old, new_ in replacements:
        assert old in src, old
        src = src.replace(old, new_, 1)
    config = tmp_path / f"MM_ladder_{name}.xml"
    config.write_text(src)
    init_config(path=str(config), defaults_path=str(_DATA / "model.xml"))
    Language.TheGrammar._configured = False
    cfg = Models.BaseModel.load_config(str(config))
    TheData.load(dataset, dat=dict(cfg["architecture"]["data"]))
    m, _ = Models.BaseModel.from_config(str(config), data=TheData)
    return m


def test_rows_are_laid_out_in_units_of_the_ladder(tmp_path):
    """Sentence staging budgets and lays out rows in the loop's own units
    (the learned delimiters included), so the staged unit mask agrees and
    the stem's alignment check passes."""
    from taught_cut import taught
    m = taught(lambda: _build_ladder_variant(tmp_path, "w16", [
        ("<occurrenceCapacity>8</occurrenceCapacity>", "<occurrenceCapacity>16</occurrenceCapacity>")]))
    isp = m.inputSpace
    m._install_unit_span_fn()
    assert isp._unit_span_fn is not None
    # Under the learned cut "12 + 1" is five units.
    assert isp.sentence_unit_count("12 + 1") == 5
    x = isp.prepInput(["12 + 1 3 + 4", "ab cd"])
    with torch.no_grad():
        m._lex_embed_stem(x)                     # the alignment check passes
    assert isp._sentence_present_mask.tolist() == [True, True]
    active = isp._word_active_mask
    assert active[0].tolist() == [True] * 11
    assert active[1].tolist() == [True] * 3 + [False] * 8
    units = m.perceptualSpace._forward_input["word_texts"]
    assert units[0] == ["12", " ", "+", " ", "1", " ", "3", " ", "+", " ", "4"]
    # A sentence that does not fit in units is refused, not clipped.
    import pytest
    from data import SentenceStreamDataset
    with pytest.raises(ValueError, match="exceeds the word capacity"):
        SentenceStreamDataset(["12 + 1 3 + 4 5 + 6"], 1).next_tick(
            max_words=16, word_counter=isp.sentence_unit_count)


def test_stem_stages_loop_constants_with_fixed_shapes(ladder):
    """The compiled word loop reads the staged unit maps and the chunk
    slabs as constants; their shapes must not follow the batch's unit
    count or the STM's construction-time seed (each variation cost one
    recompile of the loop; benchmark doc, "Where did the throughput go?")."""
    m = ladder
    _stage(m, ["12 + 1", "ab"])
    isp = m.inputSpace
    W = int(isp._ar_embedded_N.shape[1]); B = int(isp._ar_embedded_N.shape[0])
    ws = m.wholeSpace
    assert tuple(ws._staged_unit_parent.shape) == (B, W)
    assert tuple(ws._staged_unit_clause.shape) == (B, W)
    assert ws._staged_unit_parent[1, 2:].tolist() == [-1] * (W - 2)   # "ab" = 2 units, padded
    cs = m._concept_owner()
    assert tuple(cs._chunk_prop_slab.shape) == (B, cs.CHUNK_PROPOSAL_CAPACITY, 3)
    assert cs._chunk_prop_slab.device == isp._ar_embedded_N.device
    stm = m.conceptualSpace.stm
    assert tuple(stm._wholes.shape) == (B, int(stm.nodes), 3)  # a row for each place of the tree


def test_utility_counts_accrue_once_per_presentation(eager_reading, trained_ladder, monkeypatch):
    """Counts commit at the training path's sentence boundary, once per
    presentation (the bare per-row reset cascade is not the training path
    on this fixture; see the plan's open defects)."""
    m, _report = trained_ladder
    cs = m._concept_owner()
    cu = cs.utility_counts()
    assert cu["n"] == 2 and cu["n_c"] and cu["n_f"]
    assert all(1 <= v <= 2 for v in cu["n_c"].values())
    assert not cs.__dict__.get("_cu_proposals")      # drained at the boundary
    # Below the minimum evidence the utility is withheld; above it, defined.
    monkeypatch.setattr(cs, "utility_min_count", 3)
    assert all(cs.category_utility(c) is None for c in cu["n_c"])
    monkeypatch.setattr(cs, "utility_min_count", 1)
    defined = [cs.category_utility(c) for c in cu["n_c"]]
    assert any(v is not None for v in defined)       # units with features


@pytest.mark.slow
@pytest.mark.usefixtures('eager_reading')
def test_recurring_same_whole_pair_is_not_admitted_by_count(tmp_path):
    """Even licensed chunk actions do not allocate new phrase concepts."""
    m = _build_ladder(tmp_path=tmp_path, retained_presentations=6 * 8)
    cs = m._concept_owner()
    before = len(cs.__dict__.get("_chunk_admitted", {}))
    # Force the chooser toward chunk on licensed pairs so the mechanism fires
    # without training: a large structural prior.
    with torch.no_grad():
        cs.ensure_chunk_prior().fill_(50.0)
    opt = m.getOptimizer(lr=1e-3)
    m.runEpoch(optimizer=opt, batchSize=8, split="train", max_batches=6)
    admitted = cs.__dict__.get("_chunk_admitted", {})
    assert len(admitted) == before
    with torch.no_grad():
        cs.chunk_prior.zero_()


# -- Phase 2, step 2: learned boundary predicates ---------------------------------

def test_boundary_predicates_start_off_and_read_bytes(ladder):
    """Nothing about the cut is given: every atom weight starts off, only the absence of input (byte 0) is discarded, and the
    cold start reads a row of input as one unit."""
    ws = ladder.wholeSpace
    assert ws.boundary_types == "none"
    assert torch.is_tensor(ws.atom_level)
    atom_on, discard_on = ws._predicate_masks()
    assert not bool(atom_on.any())
    assert discard_on.nonzero().flatten().tolist() == [0]
    assert ws.unit_spans_of_bytes(b"hi, 12") == [(0, 6)]
    assert ws.unit_spans_of_bytes(b"hi\x00 12") == [(0, 2), (3, 6)]
    units, atoms, ids, mask, offsets = _stage(ladder, ["w0 ab1"])
    assert units[0] == ["w0 ab1"]


# -- Phase 2, step 3: the cold start learns space as the basic boundary ---------

@pytest.mark.trained('words')
@pytest.mark.usefixtures('eager_reading')
@pytest.mark.slow
def test_cold_start_learns_space_as_the_basic_boundary(tmp_path):
    """From the default cold start (no boundary given) with the learner on, a
    small varied text corpus (the idiom fixture's sentences) turns a
    whitespace boundary on within a few epochs: a space standing as a unit
    of its own leaves the words, which recur, while a letter standing so
    leaves fragments that do not."""
    import Language
    from util import init_config
    from data import TheData
    import Models
    from Layers import WHITESPACE
    import random, re
    src = (_DATA / "MM_ladder_idiom.xml").read_text()
    # A varied corpus: words recur, longer chunks rarely do.
    rng = random.Random(7)
    vocab = ["the", "cat", "dog", "saw", "a", "big", "red", "ball", "ran", "to", "old", "man"]
    sents = [" ".join(rng.choice(vocab) for _ in range(rng.randint(3, 6))) for _ in range(48)]
    labels = [str(i % 2) for i in range(len(sents))]
    src = re.sub(r'<input use="train">[^<]*</input>', '<input use="train">' + "|".join(sents) + "</input>", src)
    src = re.sub(r'<output use="train">[^<]*</output>', '<output use="train">' + "|".join(labels) + "</output>", src)
    src = re.sub(r'<input use="test">[^<]*</input>', '<input use="test">' + "|".join(sents[:8]) + "</input>", src)
    src = re.sub(r'<output use="test">[^<]*</output>', '<output use="test">' + "|".join(labels[:8]) + "</output>", src)
    config = tmp_path / "MM_ladder_learn.xml"
    config.write_text(src)
    init_config(path=str(config), defaults_path=str(_DATA / "model.xml"))
    Language.TheGrammar._configured = False
    cfg = Models.BaseModel.load_config(str(config))
    TheData.load("inline", dat=dict(cfg["architecture"]["data"]))
    torch.manual_seed(0)
    m, _ = Models.BaseModel.from_config(str(config), data=TheData)
    ws = m.wholeSpace
    A = ws._ATOMIC_COLUMNS
    space_cols = [A + r for r, cl in ws._predicate_rows.items() if WHITESPACE in cl]
    assert space_cols
    a0, _ = ws._predicate_masks()
    assert not bool(a0.any())
    opt = m.getOptimizer(lr=1e-3)
    from slow_budget import slow_count
    for _ in range(slow_count(6)):
        m.runEpoch(optimizer=opt, batchSize=4, split="train")
    a_on, _ = ws._predicate_masks()
    assert any(bool(a_on[c]) for c in space_cols + [ord(" ")]), ws.atom_level[space_cols].tolist()
    letter_bytes = list(range(ord("a"), ord("z") + 1))
    assert not any(bool(a_on[c]) for c in letter_bytes)
    units, atoms, ids, mask, offsets = _stage(m, ["the cat saw a dog"])
    # Words are units now, each space a unit of its own.
    assert "cat" in units[0] and "dog" in units[0]


# -- Phase 1 acceptance (c): digit identity, order, repetition, translation ------

def test_digit_identity_order_and_repetition_are_distinct_occurrences(taught_ladder):
    """``12``, ``21`` and ``11`` are three units of the learned cut over the
    same digit atoms, distinct as ordered occurrences of those atoms, while
    a unit's concept is the same at any position."""
    m = taught_ladder
    units, atoms, ids, mask, offsets = _stage(m, ["12 + 1", "21 + 1", "11 + 1"], byte_witness=True)
    assert [row[0] for row in units] == ["12", "21", "11"]
    # The ordered atoms distinguish the three numerals.
    assert [atoms[b][0] for b in range(3)] == [[b"1", b"2"], [b"2", b"1"], [b"1", b"1"]]
    # Same digit, same atom row (reusable), at any position.
    one_rows = {int(i) for b in range(3) for w in range(ids.shape[1])
                for i, a in zip(ids[b, w][mask[b, w]].tolist(), atoms[b][w] if w < len(atoms[b]) else ())
                if a == b"1"}
    assert len(one_rows) == 1
    # A unit's concept identity is the same at another position (translation).
    from PrependedSymbols import word_view
    from WordSurfaces import unit_texts
    def ones(text):
        with torch.no_grad():
            m._lex_embed_stem(m.inputSpace.prepInput([text]))
        cids = word_view(m.inputSpace, "concept_ids")[0].tolist()
        fi = m.perceptualSpace._forward_input
        read, _ = unit_texts(fi["sentence_bytes"], fi["unit_spans"])
        return [cids[w] for w, u in enumerate(read[0]) if u == "1"]
    # Reading creates no concept (b6ee83f84e): the units are declared words.
    from nomination_fixtures import nominated_sentences
    nominated_sentences(m, ["1 + 12"])
    first, last = ones("1 + 12"), ones("12 + 1")
    assert len(first) == len(last) == 1 and first == last and first[0] >= 0


# -- Phase 2b acceptance (mechanism): phrases on a text corpus ------------------

@pytest.mark.slow
@pytest.mark.usefixtures('eager_reading')
def test_recurring_phrases_train_candidates_without_count_based_admission():
    """Repeated presentations of the idiom and literal control update
    layer candidates without assigning an identity by recurrence."""
    import Language
    from util import init_config
    from data import TheData
    import Models
    config = _DATA / "MM_ladder_idiom.xml"
    init_config(path=str(config), defaults_path=str(_DATA / "model.xml"))
    Language.TheGrammar._configured = False
    cfg = Models.BaseModel.load_config(str(config))
    TheData.load("inline", dat=dict(cfg["architecture"]["data"]))
    m, _ = Models.BaseModel.from_config(str(config), data=TheData)
    cs = m._concept_owner()
    with torch.no_grad():
        cs.ensure_chunk_prior().fill_(50.0)
    opt = m.getOptimizer(lr=1e-3)
    before = [(layer, layer.candidate_weight.detach().clone())
              for layer in m._active_candidate_layers(cs)]
    for _ in range(4):
        m.runEpoch(optimizer=opt, batchSize=4, split="train")
    admitted = cs.__dict__.get("_chunk_admitted", {})
    gains = cs.__dict__.get("_chunk_utility_gain", {})
    assert not admitted and not gains
    assert any(not torch.equal(layer.candidate_weight, old) for layer, old in before)


# -- contracts 6-7: the counts, admissions and acquired predicates round-trip ----

@pytest.mark.slow
@pytest.mark.usefixtures('eager_reading')
def test_utility_state_and_predicates_round_trip_a_checkpoint(tmp_path):
    m = _build_ladder(tmp_path=tmp_path, retained_presentations=6 * 8)
    cs = m._concept_owner()
    ws = m.wholeSpace
    with torch.no_grad():
        cs.ensure_chunk_prior().fill_(50.0)
    opt = m.getOptimizer(lr=1e-3)
    m.runEpoch(optimizer=opt, batchSize=8, split="train", max_batches=6)
    ws.subspace.what.primitive_properties.teach(7, [ord("a"), ord("e")], [1., 1.])
    counts = cs.utility_counts()["n"]
    admitted = dict(cs.__dict__.get("_chunk_admitted", {}))
    rows = dict(cs.__dict__.get("_chunk_rows", {}))
    assert counts > 0 and not admitted
    path = tmp_path / "ladder.ckpt"
    m.save_weights(str(path))
    m2 = _build_ladder(tmp_path=tmp_path, retained_presentations=6 * 8)
    m2.load_weights(str(path), require_match=False)
    cs2 = m2._concept_owner(); ws2 = m2.wholeSpace
    assert cs2.utility_counts()["n"] == counts
    assert {tuple(k): v for k, v in cs2.__dict__.get("_chunk_admitted", {}).items()} == \
        {tuple(k): v for k, v in admitted.items()}
    assert {tuple(k): v for k, v in cs2.__dict__.get("_chunk_rows", {}).items()} == \
        {tuple(k): v for k, v in rows.items()}
    torch.testing.assert_close(ws2.subspace.what.primitive_properties.members,
                               ws.subspace.what.primitive_properties.members)
    assert "_row_bytes" not in ws2.__dict__
    # The learned boundary weights are parameters and round-trip too.
    assert torch.equal(ws2.atom_level.detach(), ws.atom_level.detach())
