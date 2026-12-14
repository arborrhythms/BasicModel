"""Word-admission acceptance tests 23, 26, 29, 30 and 33."""
import inspect
from pathlib import Path
import pytest
import torch
from nomination_fixtures import recurrent_word, nominated_forms, recurrent_interpretation


def snapshot(cs):
    from Spaces import _concept_alloc_of
    alloc = _concept_alloc_of(cs)
    store = alloc.layer()
    return (alloc.next_id, dict(alloc.concepts), dict(cs.interpret.objectless()),
            {key: tuple(value) for key, value in store._constituents.items()},
            tuple(cs.order_zero_reads()),
            dict(store._tensor_rows), dict(store._index))


def test_23_fuse_parts_before_word_admission(tmp_path):
    from test_grounded_xor import grounded_model
    model, _ = grounded_model(tmp_path, 8)
    cs, ps, ws = model.conceptualSpaces[0], model.perceptualSpace, model.wholeSpace
    parts = ps.percept_store.spell_out(b'love')
    ps.percept_store.observe_chunk(b'love')
    assert ps.percept_store.observe_chunk(b'love') is None
    ps.flush_pending_promotions()
    fused = ps.percept_store.get_id(b'love')
    assert ps.fuse_parts(parts) == [fused]
    word = recurrent_word(cs.interpret, parts, ws.property_rows_for_bytes('love'), form='love')
    assert set(cs.concept_parts(word)) == set(ps.percept_store.identity.admit(b'love'))
    cs.interpret.forward(word)
    assert cs.interpret.word_for_form('love') == word
    assert cs.interpret.objectless()[word]['identity_key'] == ps.percept_store.identity.word_rows[b'love']
    assert not cs.definitions.objects(word)


def test_23_same_parts_after_property_change_write_nothing():
    from test_cs_sparse_weights import _cs
    cs = _cs()
    word = recurrent_word(cs.interpret, [7], [1], form='word', word_reading=True)
    before = snapshot(cs)
    assert recurrent_word(cs.interpret, [7], [2], form='word', word_reading=True) == word
    assert snapshot(cs) == before


def test_26_full_row_inventory_leaves_no_word_identity():
    from test_concept_capacity_policy import _cs
    cs = _cs(8)
    from order_fixtures import force_order
    # Word admission needs a seat in order zero; higher blocks cannot spill
    # into it. Fill its constructed capacity, keeping the total eight rows.
    for row in range(cs.order_slice(0)[1]):
        force_order(cs, 1000 + row, 0)
        assert cs._csw_concept_row(0, 1000 + row) == row
    before = snapshot(cs)
    try:
        word = recurrent_word(cs.interpret, [7], [1], form='unseated', word_reading=True)
    except RuntimeError as error:
        assert 'capacity' in str(error) or 'exhausted' in str(error)
    else:
        assert word is None
    assert snapshot(cs) == before


def test_29_shared_whole_does_not_evidence_an_absent_word():
    from test_cs_sparse_weights import _cs
    from basic_fixtures import with_own_codes
    from PerceptProperties import PrimitiveProperties
    cs = with_own_codes(_cs(), (7, 8))
    word = recurrent_word(cs.interpret, [7], [0], form='word', word_reading=True)
    primitive = PrimitiveProperties(1)
    primitive.teach(0, [65], [1.])
    raw = torch.tensor([[65, 65]])
    ids = torch.tensor([[7, 8]])
    spans = torch.tensor([[[0, 1], [1, 2]]])
    field = cs.cs_read_memberships((ids, spans, primitive, raw, spans), spans)
    # The word has no object and stands for itself.
    assert cs.interpret.forward(word) is None
    obj = word
    # The word's concept reads its own row: its weight there written at one
    # by hand (the model begins it at random).
    from symbol_fixtures import brought_at_one
    brought_at_one(cs)
    # Re-read with the object now occupying the word's inventory seat.
    field = cs.cs_read_memberships((ids, spans, primitive, raw, spans), spans)
    row = cs._concept_row_of(obj)
    addresses = cs._field_inventory_rows()
    slot = int((addresses == row).nonzero()[0])
    assert field[slot, 0, 0, 0] > 0
    assert field[slot, 0, 1].count_nonzero() == 0
    assert cs.concept_wholes(word) == [0]


@pytest.mark.usefixtures('eager_reading')
@pytest.mark.parametrize('configuration', ['MM_text.xml', 'MM_grammar.xml', 'XOR_grammar.xml'])
def test_29_each_reading_publishes_only_its_words(configuration, monkeypatch):
    from reading_fixtures import keep_existing_references
    keep_existing_references(monkeypatch)
    from test_mm_xor import _fresh_model, _PROJECT
    from contextlib import nullcontext
    from reading_fixtures import field_text_config
    from Models import TheData
    # _fresh_model loads XOR into the shared TheData, which marks it
    # supervised; give the flag back as it was when this test ends.
    monkeypatch.setattr(TheData, 'has_supervised_outputs', TheData.has_supervised_outputs)
    # This parameter tests the former field-only word read at the same
    # dimensions; §3.1 now requires its operations to declare that path.
    path = str(Path(_PROJECT) / 'data' / configuration)
    context = field_text_config() if configuration == 'MM_text.xml' else nullcontext(path)
    from taught_cut import install, taught_cut
    cut = taught_cut()
    with context as path:
        model, _, data = _fresh_model(path)
    install(model, cut)
    model.eval()
    texts = ['hello world', 'hello there', 'loving world', 'loving there']
    inp = model.inputSpace.prepInput(texts)
    # Compare the same declared vocabulary at each reading.
    nominated_forms(model, texts)
    # The concept field read here is the carrier handed to the symbols'
    # publication (the symbols' leg itself holds no concept).
    published = []
    # Capture the input at the actual Sigma read. The published field can
    # include proprioception and the previous step's delayed activations.
    cs = model._concept_owner()
    reads = []
    def capture(fn):
        def read(lanes, inputs, rows):
            result = fn(lanes, inputs, rows)
            reads.append((fn, lanes.detach().clone(), inputs))
            return result
        return read
    for name in ('order_zero_field', '_order_zero_filtered'):
        monkeypatch.setattr(cs, name, capture(getattr(cs, name)))
    native_publish = model._publish_reading_symbols
    monkeypatch.setattr(model, '_publish_reading_symbols',
                        lambda carrier: (published.append(carrier), native_publish(carrier))[1])
    with torch.no_grad():
        _, symbols, _, _ = model(inp)
    # §68.73: these are the starting source's staged brackets, the
    # word-major delimiter's among them (it is read with its place), and the
    # whole-slab word ordinals.
    expected = torch.zeros_like(model._attention_spans)
    second = 1 if configuration == 'MM_text.xml' else 2
    for b in range(4):
        length = 5 if b < 2 else 6
        expected[b, 0] = expected.new_tensor((0, length))
        if second == 2:
            expected[b, 1] = expected.new_tensor((length, length + 1))
        expected[b, second] = expected.new_tensor((length + 1, length + 6))
    torch.testing.assert_close(model._attention_spans, expected)
    cs = model._concept_owner()
    carrier = published[-1]
    rows = carrier._concept_inventory_rows
    evidence = carrier._concept_activations
    where = carrier._concept_where
    words = ('hello', 'loving', 'world', 'there')
    # A concept of order zero reads every reading by its entries in the
    # order-zero Sigma, on the rows' presences (rule 62). Where its word is
    # absent, what is published for it is what its entries read of the rows
    # present there, and no more; untaught, its entries are at the random
    # start, signed, so it reads a little of every row present, for or
    # against. A concept above order zero publishes nothing there.
    sigma = cs.order_zero
    n0 = sigma.nOutput
    fn, read, at = next(item for item in reads if item[1].shape[1:3] == evidence.shape[1:3])
    checked = 0
    for b, text in enumerate(texts):
        reading = bytes(inp[b].reshape(-1).long().tolist()).split(b'\0', 1)[0]
        for word in words:
            for cid in cs.word_concepts(word):
                address = cs._concept_row_of(cid)
                if address is None:
                    continue
                indices = (rows[:, b] if rows.ndim == 2 else rows) == address
                if address >= n0:
                    for e, (lo, hi) in enumerate(where[b].tolist()):
                        if word.encode() not in reading[lo:hi]:
                            assert not evidence[indices, b, e].any(), (configuration, text, word, lo, hi)
                            checked += 1
                    continue
                # An untaught concept reads every row at the random start,
                # the row that brought it and its row one step back with the
                # unit delay (item 1.4) among them: nothing gives it one (its
                # diagonal begins at one plus the random start, every other
                # entry at the random start).
                own = [p for p, r in cs._concept_allocator.brought.items() if r == address]
                entries = dict(sigma.entries(address))
                assert own and all(w != 1. for w in entries.values())
                for e, (lo, hi) in enumerate(where[b].tolist()):
                    if word.encode() not in reading[lo:hi]:
                        presence = read[:, b:b + 1, e:e + 1]
                        expected = fn(presence, at, [address])[0, 0, 0].detach()
                        torch.testing.assert_close(evidence[indices, b, e].reshape(-1, 2),
                            expected.expand(int(indices.sum()), 2), msg=str((configuration, text, word, lo, hi)))
                        checked += 1
    assert checked > 0
    for left, right in ((0, 1), (0, 2), (1, 2)):
        assert not torch.equal(symbols[left], symbols[right])
    model.End()


def test_property_read_selects_rows_and_in_bracket_events(monkeypatch):
    """The lookup reads a property's evidence once, for the wholes its rows
    name and at the bank's occurrences only (a padded bracket is none)."""
    from types import SimpleNamespace as NS
    from BasicPercepts import BasicPercepts
    from PerceptProperties import PrimitiveProperties
    from Spaces import Codebook
    primitive = PrimitiveProperties(8192)
    primitive.teach(17, [65], [1.])
    seen = []
    original = primitive.evidence_on_counts
    def observed(counts, *, rows=None):
        assert rows is not None and rows.tolist() == [17], 'unreferenced property rows evaluated'
        assert counts.reshape(-1, 256).shape[0] == 1, 'events outside the occurrences evaluated'
        seen.append(True)
        return original(counts, rows=rows)
    monkeypatch.setattr(primitive, 'evidence_on_counts', observed)
    book = Codebook()
    book.W = torch.nn.Parameter(torch.zeros(1, 3))
    basic = BasicPercepts(NS(_basis=book), 3, 8, 4)
    cut = torch.zeros(8)
    cut[17 % 4::4] = 1.
    basic.bind(NS(lookup_rows=lambda ids: torch.cat((torch.zeros(*torch.as_tensor(ids).shape, 3),
                                                     (1 - cut).expand(*torch.as_tensor(ids).shape, 8)), -1)))
    row = basic.reserve((0,), (17,))
    raw = torch.tensor([[65, 65, 65, 65]])
    spans = torch.tensor([[[0, 1], [1, 2], [2, 3], [3, 4]]])
    occurrence = torch.cat((spans[:, 1:2], torch.zeros(1, 1, 2, dtype=torch.long)), 1)
    field = basic.read((raw[:, :0], spans[:, :0], primitive, raw, spans[:, 1:2]), occurrence, (row,))
    assert seen == [True]
    assert field.spans[0].tolist() == [[1, 2]]
    torch.testing.assert_close(field.values[0, 0, 0], torch.tensor([1., 0.]))
    assert not field.values[0, 0, 1].any()


@pytest.mark.parametrize('trial', range(3))
@pytest.mark.parametrize('pool', [4, 8])
def test_33_grounded_xor_with_word_boundary(tmp_path, trial, pool):
    # Numeric learning is covered here; the verbal admission boundary is
    # retained by test_definition_integrity::test_repeated_grounded_readings_do_not_create_lexical_concepts.
    from test_grounded_xor import test_native_unseeded_xor
    test_native_unseeded_xor(tmp_path,pool,trial)


def test_training_admission_reads_the_period_as_a_delimiter_and_no_word(monkeypatch, taught_models):
    """A mark is a delimiter and no word (Alec, 2026-11-29): taught the cut,
    ``alpha.`` reads as the word ``alpha`` and the delimiter ``.``, and no
    word concept is admitted for ``.``."""
    from Models import BaseModel
    from data import TheData
    import util
    monkeypatch.setattr(util, 'TheCompileBackend', 'none')
    TheData.processLM({s: dict(text=['alpha.'] if s == 'train' else [], label=[])
                      for s in ('train', 'validation', 'test')})
    model = BaseModel.from_config('data/MM_corpus_orders.xml', data=TheData)[0]
    try:
        owner = model._concept_owner()
        ws = model.wholeSpace
        assert ws.unit_spans_of_bytes(b'alpha.') == [(0, 5), (5, 6)]
        assert ws.delimiter_values('cpu')[ord('.')] and not ws.delimiter_values('cpu')[ord('a')]
        forms = dict(nominated_forms(model, ['alpha.']))
        assert set(forms) == {b'alpha'} and forms[b'alpha'] is not None
        assert owner.interpret.word_for_form('alpha') == forms[b'alpha']
        # The mark is admitted to perception, as every unit is, and no word
        # concept is admitted for it.
        assert owner.interpret.word_for_form('.') is None
    finally:
        model.End()


@pytest.mark.parametrize('surface', [''])
def test_eager_admission_never_looks_up_nonlexical_forms(monkeypatch, surface):
    from test_concept_capacity_policy import _cs, _property_ws, _D
    cs = _cs(32)
    calls = []
    lookup = cs.interpret.lookup_word
    def observed(parts, wholes, **kw):
        calls.append(kw.get('form'))
        return lookup(parts, wholes, **kw)
    monkeypatch.setattr(cs.interpret, 'lookup_word', observed)
    assert recurrent_interpretation(cs, [10], (), key=surface) is None
    if isinstance(surface, str):
        cs._autobind_property_concepts(torch.tensor([[10]]), torch.zeros(1, 1, _D),
            torch.tensor([[0]]), [[surface]], [[surface]], percept_where=None,
            percept_when=None, tile_spans=None, percept_store=None, ws=_property_ws())
    assert calls == []
    assert cs.interpret.word_for_form(surface) is None


def test_grammar_word_admission_stages_an_empty_bank_when_no_word_is_observed():
    from types import SimpleNamespace
    from Models import BasicModel
    raw = torch.tensor([[97, 98]])
    ids, spans = torch.tensor([[-1]]), torch.tensor([[[0, 2]]])
    staged = []
    model = SimpleNamespace(inputSpace=SimpleNamespace(_last_sentences=['ab']),
        perceptualSpace=SimpleNamespace(_forward_input={'native_indices':ids,'native_part_spans':spans}),
        # The model's own cut, with nothing learned: the row is one unit.
        wholeSpace=SimpleNamespace(unit_spans_of_bytes=lambda data: [(0, len(data))]), _staged_concepts_in=raw,
        _concept_owner=lambda: None, _aligned_serial_word_mode=lambda: False,
        _stage_mixing_grammar_leaf_mask=lambda: None,
        _stage_reading_grammar_references=lambda words, fi: staged.append(words))
    BasicModel._stage_reading_word_concepts(model)
    assert staged == [[]]
    assert model._reading_word_percepts is None
    assert model._reading_word_extents is None


def test_grammar_word_admission_keeps_nonlexical_percept_extent(monkeypatch):
    from types import SimpleNamespace
    from Models import BasicModel
    import Meronomy
    lookups = []
    owner = SimpleNamespace(interpret=SimpleNamespace(lookup_word=lambda *a, **kw: lookups.append(kw)))
    raw = torch.tensor([[32]])
    ids, spans = torch.tensor([[0]]), torch.tensor([[[0, 1]]])
    # Exercise the delimiter guard independently of the learned splitter:
    # even a unit the cut supplies cannot be admitted as a word where the
    # cut learned it to stand alone (plan 9.17.5.13: a delimiter is no word).
    monkeypatch.setattr(Meronomy, 'percept_spans', lambda data: [(0, 1)])
    learned = torch.zeros(256, dtype=torch.bool)
    learned[int(raw[0, 0])] = True
    captured = []
    model = SimpleNamespace(inputSpace=SimpleNamespace(_last_sentences=[' ']),
        perceptualSpace=SimpleNamespace(_forward_input={'native_indices':ids,'native_part_spans':spans}),
        wholeSpace=SimpleNamespace(inputShape=(1,), property_rows_for_bytes=lambda raw: (),
            unit_spans_of_bytes=lambda data: [(0, 1)],
            delimiter_values=lambda: learned,
            concept_evidence_layout=lambda raw, width: (spans,None), subspace=SimpleNamespace(what=None)),
        _staged_concepts_in=raw, _concept_owner=lambda: owner,
        _aligned_serial_word_mode=lambda: False, _stage_mixing_grammar_leaf_mask=lambda: None,
        _stage_reading_grammar_references=lambda words, fi: captured.extend(words))
    BasicModel._stage_reading_word_concepts(model)
    assert not lookups and not captured
    torch.testing.assert_close(model._reading_word_extents, spans)


@pytest.mark.parametrize('surface, expected', [('', False), (b'', False), (' \t', True),
    ('\u2014\u3002', True), (' \u2014 ', True), (b'\xe2\x80\x94', True),
    ('alpha', True), ('alpha.', True), ('2', True), ('+', True)])
def test_lexical_form_predicate_uses_unicode_categories(surface, expected):
    from WordSurfaces import is_lexical_form
    assert is_lexical_form(surface) is expected


def test_device_mixing_witnesses_keep_fixation_coverage_clipping_and_pre_nul_extent():
    from WordSurfaces import reading_witnesses
    read = torch.compile(reading_witnesses, fullgraph=True, backend='eager')
    raw = torch.tensor([list(b'a 99!x'), list(b'Bx\x00yz!')])
    # Multiple events can occupy one unit; absent bytes cannot complete one.
    ids = torch.tensor([[7, 11, 8, 9, 10], [7, -1, 8, 9, 10]])
    events = torch.tensor([[[0, 1], [1, 2], [2, 3], [3, 4], [5, 6]],
                           [[0, 2], [0, 1], [2, 3], [3, 4], [4, 6]]])
    attention = (torch.tensor([[[2, 4], [1, 2], [5, 6]], [[0, 2], [3, 5], [0, 0]]]),
                 torch.ones(2, 3, dtype=torch.bool))
    signatures = torch.arange(256, dtype=torch.long)
    # The units are the cut's, a delimiter among them; none is found by a
    # class of character.
    staged = torch.tensor([[[0, 1], [1, 2], [2, 4], [4, 5], [5, 6]],
                           [[0, 2], [0, 0], [0, 0], [0, 0], [0, 0]]])
    delimiters = torch.tensor([[False, True, False, False, False], [False] * 5])
    units, seats = read(raw, ids, events, staged, delimiters, signatures, 0, torch.tensor([True, False]), attention)
    present = units[..., 1] > units[..., 0]
    # The delimiter is witnessed and is no word (its third field); a run of
    # digits is a word as any other unit is.
    assert units[present].tolist() == [[1, 2, 0, raw[0, 1].item()], [2, 4, 1, ord('9')],
                                       [0, 2, 1, ord('B') & ord('x')]]
    assert seats.tolist() == [[-1, 1, 2, 2, -1], [0, -1, -1, -1, -1]]
