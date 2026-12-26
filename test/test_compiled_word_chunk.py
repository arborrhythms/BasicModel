"""Focused parity contracts for the reusable aligned K=2 word cell."""

from __future__ import annotations

import os
import copy
import sys
import types
import warnings
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest
import torch
from torch import nn

os.environ.setdefault("BASICMODEL_DEVICE", "cpu")

_ROOT = Path(__file__).resolve().parent.parent
_BIN = _ROOT / "bin"
if str(_BIN) not in sys.path:
    sys.path.insert(0, str(_BIN))

from Layers import Error
from Memory import ShortTermMemory  # noqa: E402
import Language  # noqa: E402
import Models  # noqa: E402
import util  # noqa: E402
from bench_train_word_bucket import _profile_peer_legs  # noqa: E402
from Models import BasicModel  # noqa: E402
from Spaces import ConceptualSpace  # noqa: E402
from util import init_config, init_device  # noqa: E402


_STM_ATTRS = (
    "_buffer",
    "_depth",
    "_rule",
    "_live_block_ends",
    "_concept_rows",
    "_concept_activations",
)


def _concept_space(batch, capacity, dim):
    cs = ConceptualSpace.__new__(ConceptualSpace)
    nn.Module.__init__(cs)
    # A conceptual space with no model owns its STM as ``_local_stm``;
    # ``cs.stm`` alone holds a weak reference (6abb14078b).
    cs._local_stm = ShortTermMemory(
        batch=batch, capacity=capacity, concept_dim=dim)
    cs.symbolSpace = None
    cs.subspace = types.SimpleNamespace(name="test-cs")
    return cs


def _fake_word_body(self, word, p, gate_b_1, out_slot, active_host=True):
    """Small state-complete stand-in for the canonical word body.

    It deliberately reads every p-indexed surface through InputSpace, so the
    test also checks that the eager adapter's two-column swaps preserve global
    word order while the compiled cell sees only local positions 0 and 1.
    """
    del active_host
    cs = self.conceptualSpace
    stm = cs.stm
    idea = word[:, 0, :]
    isp = self.inputSpace
    order = isp._ar_word_concept_orders[:, p]
    concept_row = isp._ar_word_concept_rows[:, p]
    activation = gate_b_1.reshape(-1).to(idea.dtype) * 0.25
    stm.push_step_masked(
        idea, gate_b_1,
        orders=order,
        grammar_orders=order + 10,
        concept_row=concept_row,
        concept_activation=activation)
    if not self._compiled_word_chunk_replaying:
        stm._max_depth_host = int(stm._depth.max().item())

    contribution = torch.where(
        gate_b_1, idea, torch.zeros_like(idea))
    from Spaces import write_word_column
    write_word_column(out_slot, p, contribution)
    write_word_column(self._per_word_percept_contributions, p, contribution * 2.0)
    return cs.subspace, idea


def _harness(words, gates, *, chunk):
    batch, width, dim = words.shape
    model = BasicModel.__new__(BasicModel)
    nn.Module.__init__(model)
    cs = _concept_space(batch, capacity=3, dim=dim)
    model.conceptualSpace = cs

    part_ids = torch.arange(width).view(1, width, 1).expand(
        batch, -1, -1).clone()
    model.inputSpace = types.SimpleNamespace(
        _ar_embedded_N=words,
        _word_active_mask=gates,
        _ar_word_part_ids=part_ids,
        _ar_word_part_mask=torch.ones_like(part_ids, dtype=torch.bool),
        _ar_word_part_offsets=part_ids.clone(),
        _ar_word_concept_rows=(
            torch.arange(width).view(1, width).expand(batch, -1) + 20),
        _ar_word_concept_orders=(
            torch.arange(width).view(1, width).expand(batch, -1) + 2),
        _word_last_slot_mask=gates.clone(),
        _ar_percept_reference_codes=part_ids.expand(batch, width, 8).clone(),
        _ar_percept_reference_roles=torch.zeros(batch, width, 8, dtype=torch.long),
        _ar_part_reference_vectors=torch.zeros(batch, width, 8, dim),
        _ar_whole_reference_vectors=torch.zeros(batch, width, 8, dim),
        _ar_order_zero_reading=torch.ones(batch, width, 1),
        _ar_basic_percept_ids=part_ids[..., 0].clone(),
        _ar_whole_reference_presence=torch.ones(batch, width, 3, 8),
        # These sentence-wide surfaces must not be sliced by the adapter.
        _ar_concept_lookup_rows=torch.arange(8).view(1, 8).expand(batch, -1),
        _ar_concept_lookup_atoms=torch.randn(batch, 8, dim),
    )
    model._compiled_word_chunk_active = bool(chunk)
    model._compiled_word_chunk_replaying = False
    model._compiled_word_chunk_step = (
        model._aligned_word_chunk2 if chunk else None)
    model.attention = types.SimpleNamespace(trace=None)
    model._per_word_body_step = types.MethodType(_fake_word_body, model)
    model._per_word_contributions = torch.zeros(batch, width, dim)
    model._per_word_percept_contributions = torch.zeros(batch, width, dim)
    return model


def test_k2_adapter_matches_legacy_loop_stm_loss_and_gradients():
    """K=2 replay is parity-exact for all six STM tensors and their input gradients."""
    words = torch.rand(2, 4, 5, requires_grad=True)
    gates = torch.tensor([
        [True, True, True, True],
        [True, True, False, False],
    ])

    legacy = _harness(words, gates, chunk=False)
    other_words = words.detach().clone().requires_grad_()
    chunked = _harness(other_words, gates, chunk=True)

    for p in range(words.shape[1]):
        legacy._per_word_body_step(
            words[:, p:p + 1], p, gates[:, p:p + 1],
            legacy._per_word_contributions)

    bank_rows = chunked.inputSpace._ar_concept_lookup_rows
    bank_atoms = chunked.inputSpace._ar_concept_lookup_atoms
    result = chunked._run_aligned_word_chunk_loop(
        chunked._per_word_contributions, words.shape[1])
    assert result is chunked.conceptualSpace.subspace
    assert chunked.inputSpace._ar_concept_lookup_rows is bank_rows
    assert chunked.inputSpace._ar_concept_lookup_atoms is bank_atoms

    for name in _STM_ATTRS:
        torch.testing.assert_close(
            getattr(chunked.conceptualSpace.stm, name),
            getattr(legacy.conceptualSpace.stm, name), rtol=0, atol=0)
    assert (chunked.conceptualSpace.stm._max_depth_host
            == legacy.conceptualSpace.stm._max_depth_host)
    assert chunked.conceptualSpace.stm._max_depth_host > 0
    for got, expected in zip(
            chunked._per_word_contributions,
            legacy._per_word_contributions):
        torch.testing.assert_close(got, expected, rtol=0, atol=0)
    for got, expected in zip(
            chunked._per_word_percept_contributions,
            legacy._per_word_percept_contributions):
        torch.testing.assert_close(got, expected, rtol=0, atol=0)

    legacy_loss = legacy.conceptualSpace.stm._buffer.square().sum()
    chunk_loss = chunked.conceptualSpace.stm._buffer.square().sum()
    torch.testing.assert_close(chunk_loss, legacy_loss, rtol=0, atol=0)
    legacy_loss.backward()
    chunk_loss.backward()
    torch.testing.assert_close(other_words.grad, words.grad, rtol=0, atol=0)


def test_k2_adapter_maps_local_choice_trace_into_sentence_slots():
    """A reused local p=0/1 graph must not overwrite earlier word choices."""
    words = torch.randn(1, 4, 5)
    gates = torch.ones(1, 4, dtype=torch.bool)
    model = _harness(words, gates, chunk=True)
    trace = Language.SentenceTrace(batch=1)
    trace.prepare_choices(
        1, 3 * int(words.shape[1]) + 2, device=words.device,
        unary_rule_ids=(15, 16), binary_rule_ids=(5, 6))
    model.attention = types.SimpleNamespace(trace=trace)
    model.trace_scale = nn.Parameter(torch.tensor(0.25))
    original_body = model._per_word_body_step

    def traced_body(self, word, p, gate, out_slot, active_host=True):
        result = original_body(word, p, gate, out_slot, active_host)
        active = gate.reshape(-1).bool()
        trace.record_choice(
            3 * p, torch.full_like(active, 5 + p, dtype=torch.long),
            arity=2, mask=active,
            local_structural_loss=(self.trace_scale * float(p + 1)).expand(
                active.shape[0]))
        trace.record_choice(
            3 * p + 2,
            torch.full_like(active, 15 + p, dtype=torch.long),
            arity=1, mask=active,
            local_structural_loss=(self.trace_scale * float(p + 1)).expand(
                active.shape[0]))
        return result

    model._per_word_body_step = types.MethodType(traced_body, model)
    model._compiled_word_chunk_step = torch.compile(
        model._aligned_word_chunk2, backend="eager", fullgraph=True)
    result = model._run_aligned_word_chunk_loop(
        model._per_word_contributions, int(words.shape[1]))
    assert result is model.conceptualSpace.subspace

    ids, arities, mask = trace.choices()
    expected_ids = [5, -1, 15, 6, -1, 16] * 2
    expected_arities = [2, 0, 1, 2, 0, 1] * 2
    assert ids[0, :12].tolist() == expected_ids
    assert arities[0, :12].tolist() == expected_arities
    assert mask[0, :12].tolist() == [value >= 0 for value in expected_ids]
    local = trace.forward_loss()
    assert local is not None
    local.backward()
    torch.testing.assert_close(model.trace_scale.grad, torch.tensor(1.5))


def test_chunk_views_keep_one_graph_across_part_and_bucket_widths():
    """K=2 layouts avoid specialization by residual P or outer W."""
    words = torch.randn(2, 2, 5)
    gates = torch.ones(2, 2, dtype=torch.bool)
    model = _harness(words, gates, chunk=True)
    original_body = model._per_word_body_step

    def part_reading_body(self, word, p, gate, out_slot,
                          active_host=True):
        result = original_body(word, p, gate, out_slot, active_host)
        isp = self.inputSpace
        residual = (
            isp._ar_word_part_ids[:, p, :].to(word.dtype)
            * isp._ar_word_part_mask[:, p, :].to(word.dtype)
            + isp._ar_word_part_offsets[:, p, :].to(word.dtype)
        ).sum(dim=-1, keepdim=True)
        from Spaces import word_column, write_word_column
        write_word_column(out_slot, p, word_column(out_slot, p) + residual * 1e-6)
        write_word_column(self._per_word_percept_contributions, p,
            word_column(self._per_word_percept_contributions, p) + residual * 1e-6)
        return result

    model._per_word_body_step = types.MethodType(part_reading_body, model)
    graphs = []

    def record_graph(gm, _example_inputs):
        graphs.append(gm)
        return gm.forward

    def install_layout(n_words, part_width):
        batch, _, dim = words.shape
        isp = model.inputSpace
        isp._ar_embedded_N = torch.randn(batch, n_words, dim)
        isp._word_active_mask = torch.ones(
            batch, n_words, dtype=torch.bool)
        parts = torch.arange(part_width).view(1, 1, part_width).expand(
            batch, n_words, part_width).clone()
        isp._ar_word_part_ids = parts
        isp._ar_word_part_mask = torch.ones_like(
            parts, dtype=torch.bool)
        isp._ar_word_part_offsets = parts.clone()
        isp._ar_word_concept_rows = (
            torch.arange(n_words).view(1, n_words).expand(batch, -1) + 20)
        isp._ar_word_concept_orders = (
            torch.arange(n_words).view(1, n_words).expand(batch, -1) + 2)
        isp._word_last_slot_mask = isp._word_active_mask.clone()
        model._per_word_contributions = torch.zeros(batch, n_words, dim)
        model._per_word_percept_contributions = torch.zeros(batch, n_words, dim)

    try:
        model._compiled_word_chunk_step = torch.compile(
            model._aligned_word_chunk2,
            backend=record_graph,
            fullgraph=True)
        install_layout(2, 3)
        model._run_aligned_word_chunk_loop(
            model._per_word_contributions, 2)
        assert len(graphs) == 1

        install_layout(2, 5)
        model._run_aligned_word_chunk_loop(
            model._per_word_contributions, 2)
        assert len(graphs) == 1

        install_layout(4, 5)
        model._run_aligned_word_chunk_loop(
            model._per_word_contributions, 4)
        assert len(graphs) == 1
    finally:
        torch._dynamo.reset()


def _tiny_canonical_model(
        tmp_path, monkeypatch, *, input_width=128, batch_size=2,
        word_buckets="16,32,64,128,256", forward_grammar_weight=0.0,
        concept_rows=64, dimension=16, concept_meaning_width=0,
        chooser_depth=None, training_overrides=None, architecture_overrides=None,
        conceptual_overrides=None, language_overrides=None,
        part_rows=256, stm_capacity=None, ltm_capacity=None, episodic_concepts=None,
        form_capacity=None, grammar=None, data=None):
    """Build the real aligned serial model with 16-coordinate events."""
    tree = ET.parse(_ROOT / "data" / "BasicModel.xml")
    root = tree.getroot()

    def _set(path, value):
        node = root.find(path)
        assert node is not None, path
        node.text = str(value).lower() if isinstance(value, bool) else str(value)

    _set("./InputSpace/nOutput", input_width)
    _set("./InputSpace/nDim", 16)
    _set("./PartSpace/nInput", input_width)
    _set("./PartSpace/nInputDim", 16)
    _set("./PartSpace/nVectors", part_rows)
    _set("./PartSpace/nDim", 16)
    _set("./PartSpace/nOutputDim", 16)
    if stm_capacity is not None:
        _set("./ConceptualSpace/stmCapacity", stm_capacity)
        for path in ("./PartSpace/nOutput", "./ConceptualSpace/nInput",
                     "./ConceptualSpace/nOutput", "./WholeSpace/nInput",
                     "./WholeSpace/nOutput", "./OutputSpace/nInput"):
            _set(path, stm_capacity)
    _set("./ConceptualSpace/nInputDim", 16)
    _set("./ConceptualSpace/nVectors", concept_rows)
    _set("./ConceptualSpace/activeVectors", concept_rows // 2)
    _set("./ConceptualSpace/nDim", 16)
    _set("./ConceptualSpace/nOutputDim", 16)
    _set("./WholeSpace/nInputDim", 16)
    _set("./WholeSpace/nDim", 16)
    _set("./WholeSpace/nOutputDim", 16)
    _set("./OutputSpace/nInputDim", 16)
    if dimension != 16:
        for section in ("InputSpace", "PartSpace", "WholeSpace", "ConceptualSpace", "OutputSpace"):
            for tag in ("nInputDim", "nDim", "nOutputDim"):
                node = root.find(f"./{section}/{tag}")
                if node is not None and node.text == "16":
                    node.text = str(dimension)
    if concept_meaning_width:
        _set("./ConceptualSpace/nDim", dimension + concept_meaning_width)
        _set("./ConceptualSpace/nOutputDim", dimension + concept_meaning_width)
        _set("./ConceptualSpace/meaningWidth", concept_meaning_width)
        for section in ("ConceptualSpace", "WholeSpace", "OutputSpace"):
            _set(f"./{section}/nInputDim", dimension + concept_meaning_width)
    _set("./architecture/training/batchSize", batch_size)
    if ltm_capacity is not None:
        _set("./SymbolSpace/ltmCapacity", ltm_capacity)
    if episodic_concepts is not None:
        _set("./SymbolSpace/episodicConcepts", episodic_concepts)
    if form_capacity is not None:
        # The table of forms' rows (BasicModel.xml takes model.xml's).
        node = root.find("./PartSpace/formCapacity")
        if node is None:
            node = ET.SubElement(root.find("./PartSpace"), "formCapacity")
        node.text = str(form_capacity)
    if chooser_depth is not None:
        _set("./architecture/transformChooserDepth", chooser_depth)
    _set("./architecture/training/branchDiagnosticsEvery", 0)
    _set("./architecture/training/numWorkers", 0)
    _set("./architecture/training/autoload", False)
    _set("./architecture/training/autosave", False)
    # BasicModel's production Teacher configuration deliberately disables the
    # retired prediction head. This fixture tests the production HOP
    # parity, so opt that auxiliary back in explicitly.
    _occ_cap = max(int(value) for value in str(word_buckets).split(","))
    _set("./architecture/occurrenceCapacity", _occ_cap)
    _set("./architecture/weightsPath", tmp_path / "unused.ckpt")
    if grammar is not None:
        _set("./SymbolSpace/language/grammar", grammar)
    if not concept_meaning_width:
        # This point-only parity fixture has no meaning block for marker's
        # learned form-to-meaning map. Keep its dimensions and all other rules.
        name = root.find('./SymbolSpace/language/grammar').text
        source = Path(name)
        source = source if source.is_absolute() else _ROOT/'data'/source
        rules = ET.parse(source)
        removed = False
        for section in rules.getroot().iter():
            for rule in list(section):
                if rule.tag == 'rule' and '= marker(' in (rule.text or ''):
                    section.remove(rule)
                    removed = True
        if removed:
            grammar_path = tmp_path/'point-only.grammar'
            rules.write(grammar_path, encoding='unicode')
            _set('./SymbolSpace/language/grammar', grammar_path)
    for path, values in (("./ConceptualSpace", conceptual_overrides),
                         ("./architecture/training", training_overrides),
                         ("./architecture", architecture_overrides),
                         ("./SymbolSpace/language", language_overrides)):
        for tag, value in (values or {}).items():
            node = root.find(f"{path}/{tag}")
            if node is None:
                node = ET.SubElement(root.find(path), tag)
            node.text = str(value).lower() if isinstance(value, bool) else str(value)
    config = tmp_path / "tiny_chunk_model.xml"
    tree.write(config, encoding="unicode")

    init_device("cpu")
    init_config(
        path=str(config), defaults_path=str(_ROOT / "data" / "model.xml"))
    Language.TheGrammar._configured = False
    monkeypatch.setattr(
        Models.BaseModel, "load_weights", lambda self, *a, **k: False)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore")
        model, _ = Models.BasicModel.from_config(
            str(config), data=Models.Data() if data is None else data)
    model.train()
    return model


def _backward_sentence(model):
    # The public motor and perception reports are detached. The explicit
    # reconstruction state carries the differentiable sentence output.
    loss = model._tensor_final_end_slots.square().mean()
    loss.backward()
    grad = model.inputSpace._ar_word_concept_atoms.grad
    assert grad is not None and torch.isfinite(grad).all()
    assert grad.count_nonzero()


def _kernel_cut(model, monkeypatch, *, digits=False, width=8,
                endings=("delta", "zeta", "seven", "two")):
    """Specify the units independently of the boundary lesson.

    Trip-count probes include the separator in the preceding unit. The
    chunk probe needs two digit leaves in one enclosing numeric run, so
    only spaces break coarse runs and each digit is a fine unit.
    """
    from Meronomy import span_table
    # The priming read teaches the adaptive omission policy. These
    # graph probes require every nominated leaf to remain observable.
    monkeypatch.setattr(model.omission, "limit", 0.)
    ws = model.wholeSpace

    def fine(idx, *, padded):
        live = idx.ne(0)
        end = idx.eq(32)
        if digits:
            end = end | ((idx >= 48) & (idx <= 57)) | torch.nn.functional.pad(
                idx[:, 1:].eq(32), (0, 1))
        start = torch.nn.functional.pad(end[:, :-1], (1, 0), value=True)
        last = ~torch.nn.functional.pad(live[:, 1:], (0, 1))
        return span_table(live & start, live & (end | last), padded=padded)

    def spans(raw):
        idx = torch.tensor([list(raw)], dtype=torch.long)
        return [(a, b) for a, b in fine(idx, padded=False)[0].tolist() if b > a] if raw else []

    monkeypatch.setattr(ws, 'delimiter_values', lambda device=None: torch.arange(256, device=device) == 32)
    monkeypatch.setattr(ws, '_device_unit_tiling', fine)
    monkeypatch.setattr(ws, 'unit_spans_of_bytes', spans)
    model._install_unit_span_fn()
    if not digits:
        # Give both runtime lengths the same physical bucket. The production
        # eager stem normally allocates exactly the longest row.
        isp = model.inputSpace
        select = isp.select_occurrence_width

        def bucket(sub, capacity, *, perceptual_space=None):
            live = select(sub, capacity, perceptual_space=perceptual_space)
            assert live <= width <= capacity
            isp._occurrence_width = perceptual_space._occurrence_width = width
            return width

        monkeypatch.setattr(isp, 'select_occurrence_width', bucket)
        from nomination_fixtures import nominated_sentences
        nominated_sentences(model, endings)


def _prime_sentence_field(model, batch):
    """Prime the field on one leaf per lane, without a multiword parse.

    Since 1.8 §68.89 the answer head reads the field the driver publishes; a
    model that has never read has none, so a probe of the standalone kernel
    (:func:`_stage_fullgraph_tensor_peer`) reads once first, then starts clean.
    """
    peer = getattr(model, '_tensor_peer_while_eager', False)
    model._tensor_peer_while_eager = True
    try:
        with torch.no_grad():
            model(model.inputSpace.prepInput(["x"] * batch))
    finally:
        model.End()
        model.symbolSpace.soft_reset()
        model._tensor_peer_while_eager = peer
        model._staged_in_sub = None


def _stage_fullgraph_tensor_peer(model, samples, *, attend=None):
    """Mirror runBatch's eager sentence staging for a focused graph probe."""
    model.begin_reading()
    model._start_spaces_for_forward()
    raw = model.inputSpace.prepInput(samples)
    model._staged_in_sub = model._lex_embed_stem(raw)
    if attend is not None:
        # The standalone kernel has no Summit. Supply its accepted leaves
        # at the normal handoff, leaving all input columns in the scan.
        from ModelAttention import handoff
        isp = model.inputSpace
        selected = (isp._sentence_end_mask if attend == 'end' else
                    isp._word_active_mask & (torch.arange(isp._word_active_mask.size(1),
                                                          device=isp._word_active_mask.device) < attend))
        reading = model._attention_words._replace(accepted=selected.clone())
        # Explicit positive evidence for each supplied leaf.
        model._attention_native_poles = torch.stack(
            (selected, torch.zeros_like(selected)), -1).to(model._attention_native_poles)
        handoff(model, reading)
        if attend == 'end':
            # Local learning publishes detached bank rows. Differentiate
            # the standalone graph with respect to its staged leaf input.
            isp._ar_word_concept_atoms = isp._ar_word_concept_atoms.detach().requires_grad_()
    symbol = model.symbolSpace
    if not getattr(symbol, "_per_sentence_initialized", False):
        symbol.soft_reset()
        symbol._per_sentence_initialized = True
    model._stage_reconstruction_teacher()
    slab = model.inputSpace._ar_embedded_N
    Models._ensure_grad_anchors(slab.device, (slab.dtype,))
    model._prepare_reconstruction_choices(
        int(slab.shape[0]), int(slab.shape[1]), slab.device)
    model.conceptualSpace.stm.begin_forward(
        int(slab.shape[0]), device=slab.device, dtype=slab.dtype)
    model._stage_fixed_residual_part_capacity()
    return raw


@pytest.mark.slow
def test_real_aligned_loop_matches_prior_compiled_semantics_across_chunks(
        tmp_path, monkeypatch):
    """The real six-fold word cell agrees across a K=2 boundary.

    The prior monolithic compiled loop cannot execute the host chart callback
    embedded behind ``not torch.compiler.is_compiling()``.  Suppress that same
    callback in the eager reference so this test compares the semantics being
    replaced, including a mixed-length batch whose third word crosses the
    first K=2 boundary.
    """
    monkeypatch.setattr(util, "TheCompileBackend", "inductor")
    legacy = _tiny_canonical_model(tmp_path, monkeypatch, input_width=16, word_buckets="8",
        stm_capacity=3, chooser_depth=1)
    chunked = copy.deepcopy(legacy)
    legacy._chart_compose_per_word = lambda: None
    chunked._chart_compose_per_word = lambda: None

    from reading_fixtures import take_binary_rules
    for model in (legacy, chunked):
        take_binary_rules(model, monkeypatch)
    samples = ["a b c", "d"]
    legacy_input = legacy.inputSpace.prepInput(samples)
    chunk_input = chunked.inputSpace.prepInput(samples)

    draw_state = torch.get_rng_state()
    legacy_result = legacy.forward(legacy_input)
    chunked._compiled_word_chunk_active = True
    chunked._compiled_word_chunk_step = chunked._aligned_word_chunk2
    torch.set_rng_state(draw_state)
    chunk_result = chunked.forward(chunk_input)

    for got, expected in zip(chunk_result, legacy_result):
        if torch.is_tensor(expected):
            torch.testing.assert_close(got, expected, rtol=1e-6, atol=1e-7)
        else:
            assert got is expected is None
    for name in _STM_ATTRS:
        torch.testing.assert_close(
            getattr(chunked.conceptualSpace.stm, name),
            getattr(legacy.conceptualSpace.stm, name), rtol=0, atol=0)
    assert (chunked.conceptualSpace.stm._max_depth_host
            == legacy.conceptualSpace.stm._max_depth_host)

    from PrependedSymbols import lookup_view, word_view
    entries = chunked.inputSpace.symbol_entries
    capacity = entries.words
    assert entries.lookup_rows.shape[1] == entries.prepend + 2 * capacity
    lookup_rows = lookup_view(chunked.inputSpace, 'lookup_rows')
    words = int(word_view(chunked.inputSpace, 'concept_rows').shape[1])
    assert int(lookup_rows.shape[1]) == 2 * words
    torch.testing.assert_close(
        lookup_rows[:, :words],
        word_view(chunked.inputSpace, "concept_rows"))
    torch.testing.assert_close(
        lookup_rows[:, words:],
        word_view(chunked.inputSpace, "object_rows"))
    assert bool((entries.lookup_rows[:, entries.prepend + 2 * words:] == -1).all())


@pytest.mark.slow
def test_tensor_peer_while_runs_symbolic_reference_transaction_and_releases_owner_state(
        tmp_path, monkeypatch):
    """The production HOP promotes words, resolves objects, and is reusable."""
    tensor_loop = _tiny_canonical_model(tmp_path, monkeypatch)
    capacity_calls = 0

    def forbidden_capacity_choice(*_args, **_kwargs):
        nonlocal capacity_calls
        capacity_calls += 1
        raise AssertionError(
            "canonical CSLang evaluated its retired pre-capacity grammar")

    monkeypatch.setattr(
        tensor_loop.attention.control, "choose_capacity_binary",
        forbidden_capacity_choice, raising=False)
    tensor_loop._chart_compose_per_word = lambda: None
    tensor_loop._tensor_peer_while_eager = True

    samples = ["alpha beta gamma delta", "epsilon zeta"]
    _kernel_cut(tensor_loop, monkeypatch)
    _prime_sentence_field(tensor_loop, len(samples))
    tensor_input = _stage_fullgraph_tensor_peer(tensor_loop, samples, attend="end")
    actual = tensor_loop._publish_compiled_sentence_state(
        tensor_loop._forward_with_compiled_sentence_state(tensor_input))

    assert tensor_loop.conceptualSpace.CSLang is (
        tensor_loop.conceptualSpace.stm)
    assert not any(
        "CSLang" in key for key in tensor_loop.state_dict())
    assert int(tensor_loop._tensor_peer_trip_count) == 4
    assert capacity_calls == 0
    # The word-to-symbol handoff occurs once. The allowed concept order
    # controls the bank's types, not repeated symbolic interpretation.
    assert tensor_loop._tensor_symbolic_iterations == 1
    assert all(
        value is None or not torch.is_tensor(value)
        or bool(torch.isfinite(value).all())
        for value in actual)

    # The physical node pool is distinct from the eight-entry vine.
    # Its word-aligned handoff to SymbolSpace is the quantized sparse
    # reference: row identity, form presence and an evidence pair, never a duplicate
    # [B,W,D_c] concept history.
    stm_buffer = tensor_loop.conceptualSpace.stm._buffer
    assert tuple(stm_buffer.shape[1:]) == (
        tensor_loop.conceptualSpace.stm.nodes,
        tensor_loop.conceptualSpace.stm.concept_dim)
    symbol_activations = (
        tensor_loop.symbolSpace._word_reference_presences)
    symbol_rows = tensor_loop.symbolSpace._word_reference_rows
    active = tensor_loop.inputSpace._word_active_mask
    assert tuple(symbol_activations.shape) == (*active.shape, 1)
    assert tuple(symbol_rows.shape) == tuple(active.shape)
    assert bool((symbol_rows[~active] == -1).all())
    assert bool((symbol_activations[~active] == 0).all())
    assert bool(torch.isfinite(symbol_activations).all())

    _backward_sentence(tensor_loop)
    for parameter in tensor_loop.parameters():
        grad = parameter.grad
        if grad is None:
            continue
        values = grad.coalesce().values() if grad.is_sparse else grad
        assert bool(torch.isfinite(values).all())

    # The HOP returns a multi-output view family. Owner-boundary clones must
    # make the normal next-sentence in-place reset legal after backward.
    tensor_loop.symbolSpace.soft_reset()


@pytest.mark.usefixtures('taught_models')
@pytest.mark.usefixtures('property_wholes')
def test_tensor_peer_ws_stages_distinct_word_local_property_views(
        tmp_path, monkeypatch):
    """WS stages each word's primitive observations for its learned read."""
    # The canonical property rows are the taught inventory's; since
    # 077c6932c0 a new inventory starts from ignoto unless
    # ``perceptsFromIgnoto`` is false.
    model = _tiny_canonical_model(tmp_path, monkeypatch,
        architecture_overrides={'perceptsFromIgnoto': False, 'propertySpace': True})
    # A word's reference bank is staged for an identified word. Reading
    # creates no word (b6ee83f84e), so the fixture declares the ones it reads.
    from nomination_fixtures import nominated_sentences
    samples = ["Alpha 7 !", "lower case"]
    nominated_sentences(model, samples)
    _stage_fullgraph_tensor_peer(model, samples)
    counts = model.wholeSpace._staged_word_primitive_counts
    weights = model.wholeSpace.subspace.what.primitive_properties.on_counts(counts)
    active = model.inputSpace._word_active_mask

    assert tuple(weights.shape[:2]) == tuple(active.shape)
    assert counts.shape[-1] == 256
    assert tuple(weights.shape[2:]) == (
        int(model.wholeSpace.inputShape[0]),
        int(model.wholeSpace.subspace.what.getW().shape[0]))
    # Canonical property rows: letter=0, digit=1, capital=4. The taught cut
    # reads each space as a delimiter in its own slot: "7" is unit 2.
    assert bool(weights[0, 0, :, 0].any())
    assert bool(weights[0, 0, :, 4].any())
    assert not bool(weights[1, 0, :, 4].any())
    assert bool(weights[0, 2, :, 1].any())
    # This serial reference bank reads property rows, not the first eight
    # columns of the byte histogram (all zero for these ASCII words).
    presence = model.inputSpace._ar_whole_reference_presence
    assert float(presence.max()) > .5
    assert counts[..., :8].count_nonzero() == 0
    # The read is the property rows' own: nothing trains them through
    # autograd any more (4011121613), and with the rows emptied the same
    # words stage no presence.
    members = model.wholeSpace.subspace.what.primitive_properties.members
    assert not members.requires_grad
    held = presence.detach().clone()
    with torch.no_grad():
        kept = members.clone()
        members.zero_()
    _stage_fullgraph_tensor_peer(model, samples)
    emptied = model.inputSpace._ar_whole_reference_presence
    assert not emptied.clamp_min(0).any()
    with torch.no_grad():
        members.copy_(kept)
    _stage_fullgraph_tensor_peer(model, samples)
    torch.testing.assert_close(model.inputSpace._ar_whole_reference_presence, held, rtol=0, atol=0)
    model._tensor_peer_while_eager = True
    assert model._tensor_peer_while_ready(int(active.shape[1]))


def test_tensor_peer_word_loop_rejects_external_full_stm(
        tmp_path, monkeypatch):
    """The removed pre-capacity pass is protected by an entry invariant."""
    model = _tiny_canonical_model(tmp_path, monkeypatch)
    _stage_fullgraph_tensor_peer(model, ["alpha beta", "gamma"])
    stm = model.conceptualSpace.stm
    stm._depth.fill_(int(stm.capacity))

    with pytest.raises(RuntimeError, match='compose admission reached a full stack'):
        model._run_tensor_peer_word_pipeline(int(model.inputSpace._ar_embedded_N.shape[1]))


def test_peer_leg_profiler_executes_real_ps_ws_and_conceptual_bodies(
        tmp_path, monkeypatch):
    model = _tiny_canonical_model(tmp_path, monkeypatch, architecture_overrides={"propertySpace": True})
    capacity_calls = 0

    def forbidden_capacity_choice(*_args, **_kwargs):
        nonlocal capacity_calls
        capacity_calls += 1
        raise AssertionError(
            "canonical CSLang must not profile the retired pre-capacity pass")

    monkeypatch.setattr(
        model.attention.control, "choose_capacity_binary",
        forbidden_capacity_choice, raising=False)
    previous_backend = util.TheCompileBackend
    try:
        util.TheCompileBackend = "eager"
        result = _profile_peer_legs(
            torch, model, torch.device("cpu"),
            ["alpha beta", "gamma"], repeats=2)
    finally:
        torch._dynamo.reset()
        util.TheCompileBackend = previous_backend
    assert result["longest_perceptual_leg"] in ("PS", "WS")
    assert result["ps"]["median_s"] > 0
    assert result["ws"]["median_s"] > 0
    assert result["cs_sub_reduce"]["median_s"] > 0
    assert result["cs_sub"]["median_s"] > 0
    assert result["cs_sym"]["median_s"] > 0
    assert result["cs_lang"]["median_s"] > 0
    assert result["slowest_pipeline_stage"] in (
        "CSSub", "CSSym", "CSLang")
    assert result["serial_to_ideal_pipeline_ratio"] >= 1.0
    assert capacity_calls == 0


def _select_on_cuda(model, monkeypatch):
    """Run ``enable_compiled_step`` as on CUDA with Inductor and
    ``max-autotune``, without CUDA hardware: construction is complete on CPU,
    no module moves (the model's, and each concept store's symbol table,
    which the region path places on the device) and nothing is compiled
    (``util.compile`` records its calls). Returns ``(calls, tables)``."""
    previous_device = util.TheDevice.get()
    previous_backend = util.TheCompileBackend
    previous_mode = util.TheCompileMode
    compile_calls = []

    def fake_compile(source, **kwargs):
        compile_calls.append((source, kwargs))
        return source

    try:
        monkeypatch.setattr(
            model, "to",
            types.MethodType(lambda self, *_args, **_kwargs: self, model))
        tables = [space._concept_allocator.symbol_table() for space in model.conceptualSpaces
                  if getattr(space, "_concept_allocator", None) is not None]
        for table in tables:
            monkeypatch.setattr(
                table.pi, "to",
                types.MethodType(lambda self, *_args, **_kwargs: self, table.pi))
        monkeypatch.setattr(util, "compile", fake_compile)
        util.TheCompileBackend = "inductor"
        util.TheCompileMode = "max-autotune"
        util.TheDevice.set(util.DeviceHandle("cuda"))
        model.enable_compiled_step()
        return compile_calls, tables
    finally:
        util.TheDevice.set(previous_device)
        util.TheCompileBackend = previous_backend
        util.TheCompileMode = previous_mode


def test_cuda_selects_region_compile_for_a_sentence_composing_model(
        tmp_path, monkeypatch):
    """On CUDA a sentence-composing model compiles the whole-sentence tensor
    regions, each fullgraph, and keeps the outer scheduler eager; it does not
    take the fused W loop or its CUDAGraph policy. Since 4513eab804 the
    region path is taken where ``conceptLayers`` > 1 and the model composes
    sentences (``_composes_sentences``), word brackets or not (f29852d427
    brought the path, then for models without word brackets only). This
    pins what ``enable_compiled_step`` selects now."""
    model = _tiny_canonical_model(
        tmp_path, monkeypatch, word_buckets="16")
    assert model.concept_order_limit > 0 and model._composes_sentences()
    compile_calls, tables = _select_on_cuda(model, monkeypatch)
    assert model._compiled_sentence_regions_only
    assert model._compiled_step == model.forward
    assert model._compiled_word_steps == {}
    assert not model._compiled_word_loop_fullgraph
    assert model._compiled_word_loop_compile is None
    assert not model._brick_compiled
    assert model._brick_cuda_graph_mode is None
    regions = model._compiled_sentence_regions
    # Each conceptual space compiles its bank read and, since the sparse
    # graph (32c46e61ed, c9491be138), its two field pools, its activation
    # products, its Pi's way down and its window; since 0c936c264f and
    # 941865af1b its principal window and the two reductions of its descent.
    per_space = ("_compiled_cs_read_bank", "_compiled_field_pool_up", "_compiled_field_pool_down",
                 "_compiled_activation_products", "_compiled_sparse_pi_down", "_compiled_sparse_window",
                 "_compiled_principal", "_compiled_inverse_logs", "_compiled_updated_lanes")
    spaces = list(model.conceptualSpaces)
    assert len(spaces) == len(tables)
    # The sparse traversal keeps two regions native, and the chunk journal's
    # dynamic slice (``_enable_sentence_regions``) a third: they are held as
    # written, not compiled.
    import ChunkJournal
    import FieldReverse
    import SentenceAttends
    native = {name: source for name, source in (
        ("narrow", SentenceAttends.narrow), ("field_reverse", FieldReverse._reverse_core),
        ("chunk_journal_apply", ChunkJournal.ChunkJournal._apply_core))}
    assert all(regions[name] == source for name, source in native.items())
    # Attention compiles its units, its downward read and the focus it
    # issues (396c309a43), and its encoding's two reads; the cost critic,
    # the default chooser since d557574741, compiles its forward.
    network = model.attention.network
    assert network.downward is not None and network.critic is not None
    attention = (network._compiled_units, network._compiled_downward, network._compiled_highlight,
                 network.encoding._compiled_stm, network.encoding._compiled_roots,
                 network.critic._compiled_cost)
    assert regions and len(compile_calls) == (
        len(regions) - len(native) + len(per_space) * len(spaces) + len(attention))
    assert all(kwargs["fullgraph"] for _, kwargs in compile_calls)
    sources = {id(source) for source, _ in compile_calls}
    assert {id(source) for name, source in regions.items() if name not in native} <= sources
    assert not any(called == source for called, _ in compile_calls for source in native.values())
    assert all(id(getattr(space, name)) in sources for space in spaces for name in per_space)
    assert all(id(source) in sources for source in attention)


def test_cuda_selects_lazy_fullgraph_word_loop_and_cudagraph_policy_at_order_zero(
        tmp_path, monkeypatch):
    """A model of one concept layer (``conceptLayers`` 1, order zero only, as
    ``data/Animus.xml`` and the math configs) takes no region path: CUDA uses
    the complete fused W loop, lowered lazily on first use, with the
    CUDAGraph policy of a CUDAGraph-bearing compile mode."""
    model = _tiny_canonical_model(
        tmp_path, monkeypatch, word_buckets="16", architecture_overrides=dict(conceptLayers=1))
    assert model.concept_order_limit == 0
    compile_calls, _ = _select_on_cuda(model, monkeypatch)
    assert not model._compiled_sentence_regions_only
    assert model._compiled_word_loop_fullgraph
    assert model._compiled_word_loop_compile is util.compile
    assert model._compiled_word_steps == {}
    assert compile_calls == [], "fixed-W lowering must remain first-use lazy"
    assert model._brick_compiled
    assert model._brick_cuda_graph_mode == "max-autotune"


def test_compiled_sentence_state_is_an_explicit_result_not_a_side_effect():
    """Dead sentence products survive even if compiler side effects do not."""

    class _SentenceHarness(nn.Module):
        _forward_with_compiled_sentence_state = (
            BasicModel._forward_with_compiled_sentence_state)
        _publish_compiled_sentence_state = (
            BasicModel._publish_compiled_sentence_state)

        def __init__(self):
            super().__init__()
            self._spaces_started_for_forward = False
            self._stm_single_S = None
            self._stm_post_depth = None
            self._tensor_peer_trip_count = None

        def _start_spaces_for_forward(self):
            self._spaces_started_for_forward = True

        def _forward_per_stage(
                self, value, in_sub_override=None, *,
                return_sentence_state=False):
            del in_sub_override
            idea = value * 2
            post_depth = torch.ones(
                value.shape[0], dtype=torch.long, device=value.device)
            trip_count = torch.tensor(
                3, dtype=torch.long, device=value.device)
            public = (value, value + 1, value + 2, None)
            return ((*public, idea, post_depth, trip_count)
                    if return_sentence_state else public)

    harness = _SentenceHarness()
    compiled = torch.compile(
        harness._forward_with_compiled_sentence_state,
        backend="eager", fullgraph=True)
    explicit = compiled(torch.randn(2, 4))
    assert len(explicit) == 7

    # Simulate a compiler/runtime that does not replay Python attribute
    # assignments made inside the captured callable.
    harness._stm_single_S = None
    harness._stm_post_depth = None
    harness._tensor_peer_trip_count = None
    public = harness._publish_compiled_sentence_state(explicit)

    assert len(public) == 4
    torch.testing.assert_close(harness._stm_single_S, explicit[4])
    torch.testing.assert_close(harness._stm_post_depth, explicit[5])
    torch.testing.assert_close(harness._tensor_peer_trip_count, explicit[6])


def test_functional_soft_reset_clears_only_selected_owner_rows():
    """Packed sentence boundaries reset CS-owned STM without peer mutation."""
    batch, capacity, dim = 3, 4, 5
    state = (
        torch.arange(batch * capacity * dim, dtype=torch.float32).reshape(
            batch, capacity, dim),
        torch.tensor([4, 3, 2], dtype=torch.long),
        torch.arange(batch * capacity, dtype=torch.long).reshape(
            batch, capacity),
        torch.arange(batch * capacity, dtype=torch.long).reshape(
            batch, capacity) + 20,
        torch.arange(batch * capacity, dtype=torch.long).reshape(
            batch, capacity) + 40,
        torch.arange(batch * capacity, dtype=torch.float32).reshape(
            batch, capacity) / 10.0,
    )
    from chunk_fixtures import from_stack
    state = from_stack(*state)
    before = tuple(value.clone() for value in state)
    reset = Models.FunctionalPeerSTM.soft_reset_rows(
        state, torch.tensor([False, True, False]))

    # Functional owner update: the viewed source tensors are untouched.
    for got, expected in zip(state, before):
        torch.testing.assert_close(got, expected, rtol=0, atol=0)
    # Only row 1 is reset; row 0 and row 2 remain bitwise identical.
    for got, expected in zip(reset, before):
        torch.testing.assert_close(
            got[[0, 2]], expected[[0, 2]], rtol=0, atol=0)
    assert torch.count_nonzero(reset[0][1]) == 0
    assert reset[1][1].item() == 0
    for metadata in reset[2:5]:
        assert metadata[1].eq(-1).all()
    assert torch.count_nonzero(reset[5][1]) == 0


@pytest.mark.skipif(
    os.getenv("RUN_SLOW") != "1",
    reason="strict real-model fullgraph trace is ~15s; set RUN_SLOW=1",
)
def test_tensor_peer_complete_forward_is_one_graph_across_runtime_lengths(
        tmp_path, monkeypatch):
    """The real forward/backward reuses one graph as the trip count changes."""
    from Models import _ensure_grad_anchors
    _ensure_grad_anchors(torch.device("cpu"))
    model = _tiny_canonical_model(tmp_path, monkeypatch)
    _kernel_cut(model, monkeypatch)
    _prime_sentence_field(model, 2)
    model._compiled_word_loop_fullgraph = True
    raw = _stage_fullgraph_tensor_peer(
        model, ["alpha beta gamma delta", "epsilon zeta"], attend="end")
    torch._dynamo.reset()
    torch._dynamo.utils.counters.clear()
    compiled = torch.compile(
        lambda _unused: model._forward_with_compiled_sentence_state(None),
        backend="eager", fullgraph=True)
    try:
        first = model._publish_compiled_sentence_state(compiled(raw))
        assert int(model._tensor_peer_trip_count) == 4
        trace = model._reconstruction_stack()
        # The open-sentence journal is released at commit. Reconstruction
        # travels in the explicit compiled result, not attribute side effects.
        assert bool((model._tensor_final_end_depth > 0).all())
        assert bool(torch.isfinite(model._tensor_final_end_slots).all())
        assert bool((model._tensor_final_end_slots.abs().sum((1, 2)) > 0).all())
        assert torch.equal(trace._choice_actions >= 0, trace._choice_attempted)
        _backward_sentence(model)
        assert int(torch._dynamo.utils.counters["stats"]["unique_graphs"]) == 1

        model.zero_grad(set_to_none=True)
        model.End()
        model.symbolSpace.soft_reset()
        raw = _stage_fullgraph_tensor_peer(
            model,
            ["one two three four five six seven", "one two"], attend="end")
        second = model._publish_compiled_sentence_state(compiled(raw))
        assert int(model._tensor_peer_trip_count) == 7
        _backward_sentence(model)
        assert int(torch._dynamo.utils.counters["stats"]["unique_graphs"]) == 1
        assert all(
            parameter.grad is None
            or bool(torch.isfinite(
                parameter.grad.coalesce().values()
                if parameter.grad.is_sparse else parameter.grad).all())
            for parameter in model.parameters())
    finally:
        torch._dynamo.reset()


@pytest.mark.skipif(
    os.getenv("RUN_MPS_SLOW") != "1"
    or not torch.backends.mps.is_available(),
    reason="requires explicit slow MPS Inductor run",
)
def test_mps_while_loop_backward_accepts_padded_captured_view():
    """Inductor conforms reverse-body grads to Metal's saved-view stride."""
    previous_backend = util.TheCompileBackend
    previous_mode = util.TheCompileMode
    try:
        init_device("mps")
        util.TheCompileBackend = "inductor"
        util.TheCompileMode = "default"
        backing = torch.randn(1056, device="mps", requires_grad=True)
        captured = torch.as_strided(
            backing, (1, 1032), (1056, 1))
        carry = torch.zeros(
            1, 1032, device="mps", requires_grad=True)
        assert captured.stride() == (1056, 1)

        def source(initial, peer):
            index = torch.zeros(
                (), dtype=torch.int64, device=initial.device)

            def cond(tick, value):
                del value
                return tick < 3

            def body(tick, value):
                return tick + 1, value + peer

            _tick, result = torch.while_loop(
                cond, body, (index, initial))
            return result

        torch._dynamo.reset()
        torch._dynamo.utils.counters.clear()
        compiled = util.compile(source, verbose=False, fullgraph=True)
        result = compiled(carry, captured)
        result.square().mean().backward()
        torch.mps.synchronize()

        assert backing.grad is not None
        assert carry.grad is not None
        assert bool(torch.isfinite(backing.grad).all())
        assert bool(torch.isfinite(carry.grad).all())
        assert int(
            torch._dynamo.utils.counters["stats"]["unique_graphs"]) == 1
    finally:
        torch._dynamo.reset()
        util.TheCompileBackend = previous_backend
        util.TheCompileMode = previous_mode
        init_device("cpu")


@pytest.mark.skipif(
    os.getenv("RUN_MPS_SLOW") != "1"
    or not torch.backends.mps.is_available(),
    reason="requires explicit slow MPS Inductor run",
)
@pytest.mark.parametrize(
    ("first_words", "second_words", "expected_capacity", "input_width"),
    ((10, 14, 16, 128), (40, 50, 64, 512)),
)
def test_tensor_peer_mps_inductor_w16_w64_fullgraph_smoke(
        tmp_path, monkeypatch, first_words, second_words,
        expected_capacity, input_width):
    """MPS lowers real forward/backward once per static capacity."""
    previous_backend = util.TheCompileBackend
    previous_mode = util.TheCompileMode
    model = None
    try:
        model = _tiny_canonical_model(
            tmp_path, monkeypatch, input_width=input_width)
        _kernel_cut(model, monkeypatch, width=expected_capacity, endings=("a", "b"))
        model.to("mps")
        init_device("mps")
        _prime_sentence_field(model, 2)
        model._compiled_word_loop_fullgraph = True
        util.TheCompileBackend = "inductor"
        util.TheCompileMode = "default"

        def _sentences(words):
            return [
                " ".join(["a"] * int(words)),
                " ".join(["b"] * max(1, int(words) - 3)),
            ]

        raw = _stage_fullgraph_tensor_peer(
            model, _sentences(first_words), attend="end")
        assert int(model.inputSpace._ar_embedded_N.shape[1]) == (
            expected_capacity)
        torch._dynamo.reset()
        torch._dynamo.utils.counters.clear()
        source = (
            lambda _unused:
            model._forward_with_compiled_sentence_state(None))
        compiled = util.compile(source, verbose=False, fullgraph=True)
        assert compiled is not source

        for expected_trip, words in (
                (first_words, first_words),
                (second_words, second_words)):
            if words != first_words:
                model.zero_grad(set_to_none=True)
                model.End()
                model.symbolSpace.soft_reset()
                raw = _stage_fullgraph_tensor_peer(
                    model, _sentences(words), attend="end")
            result = model._publish_compiled_sentence_state(compiled(raw))
            _backward_sentence(model)
            torch.mps.synchronize()
            assert int(model._tensor_peer_trip_count) == expected_trip
            assert all(
                parameter.grad is None
                or bool(torch.isfinite(
                    parameter.grad.coalesce().values()
                    if parameter.grad.is_sparse else parameter.grad).all())
                for parameter in model.parameters())
        assert int(torch._dynamo.utils.counters["stats"]["unique_graphs"]) == 1
    finally:
        torch._dynamo.reset()
        util.TheCompileBackend = previous_backend
        util.TheCompileMode = previous_mode
        init_device("cpu")






def test_no_grad_fallback_retains_eager_stm_depth_semantics(
        tmp_path, monkeypatch, eager_reading):
    """A configured chunk must not alter an intentionally eager eval pass."""
    legacy = _tiny_canonical_model(tmp_path, monkeypatch, input_width=16, word_buckets="8")
    chunked = copy.deepcopy(legacy)
    legacy._chart_compose_per_word = lambda: None
    chunked._chart_compose_per_word = lambda: None
    # The model's loop forces no enqueue (item 1.4): the words reach each
    # model's own tree by the enqueue supplied after each look.
    from reading_fixtures import take_binary_rules
    for model in (legacy, chunked):
        take_binary_rules(model, monkeypatch)

    samples = ["a b c", "d"]
    legacy_input = legacy.inputSpace.prepInput(samples)
    chunk_input = chunked.inputSpace.prepInput(samples)
    chunked._compiled_word_chunk_active = True
    chunked._compiled_word_chunk_step = chunked._aligned_word_chunk2

    closing = [[], []]
    end = BasicModel._clause_end_state
    for model, seen in zip((legacy, chunked), closing):
        def capture(state, sid, clauses, row_addresses, written, seen=seen, model=model):
            seen.append(tuple(value.detach().clone() for value in state[0]))
            return end(model, state, sid, clauses, row_addresses, written)
        monkeypatch.setattr(model, '_clause_end_state', capture)

    with torch.no_grad():
        draw_state = torch.get_rng_state()
        legacy_result = legacy.forward(legacy_input)
        torch.set_rng_state(draw_state)
        chunk_result = chunked.forward(chunk_input)

    for got, expected in zip(chunk_result, legacy_result):
        if torch.is_tensor(expected):
            torch.testing.assert_close(got, expected, rtol=1e-6, atol=1e-7)
        else:
            assert got is expected is None
    for name in _STM_ATTRS:
        torch.testing.assert_close(
            getattr(chunked.conceptualSpace.stm, name),
            getattr(legacy.conceptualSpace.stm, name), rtol=0, atol=0)
    assert (chunked.conceptualSpace.stm._max_depth_host
            == legacy.conceptualSpace.stm._max_depth_host)
    # Compare the live STM before it dissolves; an ended sentence must not
    # leave a working identity for the next sentence to inherit.
    assert closing[0] and len(closing[0]) == len(closing[1])
    assert any(bool(state[1].gt(0).any()) for state in closing[1])
    for got, expected in zip(closing[1], closing[0]):
        for value, target in zip(got, expected):
            torch.testing.assert_close(value, target, rtol=0, atol=0)
    # A kept close leaves the end of the vine as the tree's one node, the
    # vine's one entry (STMChunks.keep_close).
    assert chunked.conceptualSpace.stm._max_depth_host == 1
    stm = chunked.conceptualSpace.stm
    assert stm.state[9].ge(0).sum(-1).le(1).all()
    assert stm.state[10].gt(0).any()
    # The close writes nothing over the idea it keeps: no wire of the kept
    # node holds what the tree did not hold before the close.
    before = closing[1][-1][0]
    assert not bool((stm._buffer.ne(0).any(1) & ~before.ne(0).any(1)).any())
