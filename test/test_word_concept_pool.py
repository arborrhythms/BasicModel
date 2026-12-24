"""Read named words without turning repeated forms into concepts."""
import copy
import random

import pytest
import torch

from WordIdentity import WordIdentity


def form_index(capacity, *, device):
    from Layers import RadixLayer
    store = RadixLayer(8, initial_cap=max(16, capacity), promotion_threshold=2)
    identity = WordIdentity(store, pair_dim=8)
    identity.index_forms(capacity, device=device)
    return identity


@pytest.fixture(params=['cpu', 'mps'])
def device(request):
    if request.param == 'mps' and not torch.backends.mps.is_available():
        pytest.skip('requires Metal')
    return torch.device(request.param)


def test_names_are_visible_only_after_a_definition(device):
    pool = form_index(32, device=device)
    forms = torch.tensor([[4, 4, -1], [4, 8, 8], [4, 8, -1]], device=device)
    for _ in range(8):
        assert pool.read_forms(forms)[0].eq(-1).all()
    pool.form_names[4] = 71
    words, seats = pool.read_forms(forms)
    assert words.tolist() == [[71, 71, -1], [71, -1, -1], [71, -1, -1]]
    assert seats.eq(-1).all()


def test_pool_matches_sequential_readings_including_capacity(device):
    pool = form_index(20, device=device)
    pool.form_names[:4] = torch.arange(51, 55, device=device)
    for _ in range(15):
        forms = torch.randint(-1, 20, (4, 9), device=device)
        expected = torch.where((forms >= 0) & (forms < 4), 51 + forms, -1)
        assert torch.equal(pool.read_forms(forms)[0], expected)


def test_checkpoint_retains_known_names_only(device):
    pool = form_index(20, device=device)
    pool.form_names[3] = 51
    # Derived addresses do not participate in strict model state.
    restored = form_index(20, device=device)
    restored.load_state_dict(pool.state_dict(), strict=True)
    assert not {'form_names', 'form_seats', 'seat_forms'}.intersection(pool.state_dict())
    assert restored.read_forms(torch.tensor([3, 4], device=device))[0].eq(-1).all()
    # A legacy name belongs to a live definition. Obsolete reservations
    # without a definition cannot mint a name on restore.
    from WordIdentity import WordLexicon
    from FormLinks import FormLinks
    from types import SimpleNamespace
    table = FormLinks(512, longest=3, rounds=0).to(device)
    restored.bind_forms(table)
    names = table.left.new_full((512,), -1)
    names[3:5] = names.new_tensor([51, 52])
    lex = WordLexicon()
    lex.restore(dict(version=2, word_pool=dict(tensors=dict(words=names))))
    matrix = SimpleNamespace(concept_rows=lambda ids: torch.where(ids == 51, 1, -1))
    owner = SimpleNamespace(nVectors=4, _lexicon=lambda: lex,
        _concept_allocator=SimpleNamespace(layer=lambda: matrix, word_descriptions={}),
        definitions=SimpleNamespace(word_ids=(51,)),
        interpret=SimpleNamespace(objectless=lambda: (), _description_revision=0))
    model = SimpleNamespace(perceptualSpace=SimpleNamespace(form_links=table),
                            _concept_owner=lambda: owner, word_brackets=True)
    restored.prepare_forms(model)
    words, seats = restored.read_forms(names.new_tensor([3, 4]))
    assert words.tolist() == [51, -1] and seats.tolist() == [1, -1]
    assert lex.restored_names is None and 'word_pool' not in lex.state()


def test_fullgraph_pool_reads_match_eager(device):
    pool = form_index(20, device=device)
    compiled = torch.compile(pool.read_forms, backend='eager', fullgraph=True)
    for value in (-1, 52, 53):
        pool.form_names[1] = value
        forms = torch.tensor([[1, 1, -1], [1, 4, 5]], device=device)
        assert all(torch.equal(x, y) for x, y in zip(compiled(forms), pool.read_forms(forms)))


def test_empty_or_unknown_forms_have_no_seats(device):
    pool = form_index(20, device=device)
    forms = torch.empty(2, 0, device=device, dtype=torch.long)
    assert all(x.shape == forms.shape for x in pool.read_forms(forms))
    assert all(x.eq(-1).all() for x in pool.read_forms(forms.new_tensor([[1, -1]])))


@pytest.mark.usefixtures('eager_reading')
@pytest.mark.parametrize('text', ['love', 'ab' * 20])
def test_sentence_reads_a_native_form_without_a_word_concept(monkeypatch, text):
    from test_mm_xor import _fresh_model, _PROJECT
    from pathlib import Path
    model = _fresh_model(str(Path(_PROJECT) / 'data/XOR_grammar.xml'))[0]
    # Exercise intake and reset on every occurrence independently of an
    # untrained grammar's choice of binary reductions.
    from reading_fixtures import take_no_rule
    take_no_rule(model, monkeypatch)
    owner = model._concept_owner()
    with torch.no_grad():
        for _ in range(2):
            with monkeypatch.context() as patch:
                patch.setattr(owner.interpret, 'lookup_word', lambda *a, **kw: pytest.fail('sentence used spelling lookup'))
                model.understand(model.inputSpace.prepInput([text] * 4))
            fi = model.perceptualSpace._forward_input
            assert fi['pool_word_ids'].eq(-1).all() and fi['pool_concept_rows'].eq(-1).all()
            assert int(fi['word_part_mask'][0, 0].sum()) > 0
            with monkeypatch.context() as patch:
                def forbidden(*args, **kwargs):
                    pytest.fail('reset repeated the spelling or name lookup')
                patch.setattr(owner.interpret, 'lookup_word', forbidden)
                patch.setattr(owner.interpret, 'word_for_form', forbidden)
                patch.setattr('WordSurfaces.unit_texts', forbidden)
                model.End()
                model.dispatch_per_row_reset([True] * 4)
            model.perceptualSpace.admit_counted_forms()
    assert owner.interpret.word_for_form(text) is None


def test_legacy_checkpoint_restores_names_and_discards_pending_readings(device):
    from WordIdentity import WordLexicon
    names = torch.tensor([-1, 77, -1], device=device)
    state = dict(version=1, sightings=[(('form', 'love'), (1, 2))],
                 word_pool=dict(threshold=3, tensors=dict(words=names, counts=names.new_tensor([2, 0, 2]),
                               symbols=names.new_tensor([77, 78]), used=names.new_tensor(1))))
    lex = WordLexicon()
    lex.restore(state, device=device)
    for _ in range(5):
        assert torch.equal(lex.restored_names, names)
    output = lex.state()
    assert output['version'] == 3 and 'sightings' not in output
    assert 'word_pool' not in output


def test_legacy_sightings_alone_do_not_create_a_pool():
    from WordIdentity import WordLexicon
    lex = WordLexicon()
    lex.restore(dict(version=1, sightings=[(('form', 'love'), (1, 2, 3))]))
    assert not hasattr(lex, 'word_pool') and 'sightings' not in lex.state()


def test_missing_seat_does_not_allocate_on_read(device):
    pool = form_index(20, device=device)
    pool.form_names[2] = 71
    forms = torch.tensor([[2, 3]], device=device)
    words, seats = pool.read_forms(forms)
    assert words.tolist() == [[71, -1]] and seats.tolist() == [[-1, -1]]


def test_word_poles_read_pool_names_and_all_denotations_without_host_lookup(device):
    from ModelAttention import word_object_poles
    objects = {31: (42, 45), 32: (43,), 34: ()}
    names = torch.tensor([31, 32, 34], device=device)
    values = torch.tensor([[42, 45], [43, -1], [-1, -1], [-1, -1]], device=device)
    operations = []
    def backend(graph, inputs):
        operations.append(sum(node.op == 'call_function' for node in graph.graph.nodes))
        return graph.forward
    for batch in (4, 16):
        native = torch.tensor([31, 42, 45, 43, -1, 34], device=device)[:, None].expand(-1, batch).clone()
        native[1, ::2] = -1
        words = torch.tensor([31, 32, 34, 88, -1], device=device)[None].expand(batch, -1)
        field = torch.rand(6, batch, 5, 2, device=device)
        captured = torch.compile(word_object_poles, backend=backend, fullgraph=True, dynamic=False)
        actual = captured(native, field, words, names, values)
        expected = torch.zeros_like(actual)
        for b in range(batch):
            for w, word in enumerate(words[b].tolist()):
                if word < 0:
                    continue
                wanted = {word, *objects.get(word, ())}
                seats = [i for i, name in enumerate(native[:, b].tolist()) if name in wanted]
                if seats:
                    expected[b, w] = field[seats, b, w].amax(0)
        assert torch.equal(actual, expected)
    assert operations[0] == operations[1]
    # An empty denotation index still reads the word's own concept.
    assert torch.equal(word_object_poles(native, field, words, names[:0], values[-1:])[:, 2],
                       field[5, :, 2])


def test_seated_reads_follow_definition_changes_across_captured_calls(device):
    pool = form_index(12, device=device)
    read = torch.compile(pool.read_forms, backend='eager', fullgraph=True)
    forms = torch.tensor([[3, 3, 4]], device=device)
    for seat in (5, 9, -1):
        pool.form_names[3] = 31
        pool.form_seats[3] = seat
        assert read(forms)[1].tolist() == [[seat, seat, -1]]


def test_native_field_reads_only_complete_visible_pool_occurrences(device):
    from types import SimpleNamespace
    from ReadingMemory import covered_units, named_extents
    units = torch.tensor([[[0, 3], [3, 6], [6, 8], [8, 9], [9, 10]]], device=device)
    spans = torch.tensor([[[0, 1], [0, 0], [1, 3], [3, 4], [5, 6],
                           [6, 8], [8, 9], [9, 10]]], device=device)
    ids = torch.tensor([[1, -1, 2, 3, 4, 5, 6, 7]], device=device)
    covered = torch.compile(covered_units, backend='eager', fullgraph=True)
    assert covered(ids, spans, units).tolist() == [[True, False, True, True, True]]
    fi = dict(unit_spans=units, pool_visible=ids.new_tensor([[1, 1, 0, 1, 1]]).bool(),
              pool_word_ids=ids.new_tensor([[71, 72, -1, -1, 73]]))
    model = SimpleNamespace(perceptualSpace=SimpleNamespace(_forward_input=fi), _concept_owner=lambda: None)
    extents, names = named_extents(model, (ids, spans))
    assert extents.tolist() == [[[0, 3], [8, 9], [9, 10]]]
    assert names.tolist() == [[71, -1, 73]]


def test_reserved_places_match_the_scalar_allocator_and_leave_rng_untouched(device):
    from ConceptPlacement import reserved_seeds, seed
    for width in (7, 128, 375):
        like = torch.empty(width, device=device)
        symbols = [17, 2003, 2027]
        state = torch.get_rng_state()
        assert torch.equal(reserved_seeds(symbols, like), torch.stack([seed(i, like) for i in symbols]))
        assert torch.equal(torch.get_rng_state(), state)


def test_sentence_denotations_use_each_streams_expected_order_and_score(device):
    from Interpret import preferred_ids
    ids = torch.tensor([[11, 20, 30], [9, 3, -1]], device=device)
    orders = ids.new_tensor([[0, 2, 2], [1, 1, -1]])
    rows = ids.new_tensor([[0, 1, 2], [3, -1, -1]])
    scores = torch.tensor([[.9, 0., 0., 0.], [0., .5, .6, .3],
                           [0., float('nan'), 0., -1.]], device=device)
    read = torch.compile(preferred_ids, backend='eager', fullgraph=True)
    assert read(ids, orders, rows, scores).tolist() == [[11, 3], [30, 9], [20, 3]]
    assert read(ids, orders, rows, scores[:, :0]).tolist() == [[20, 3]] * 3


def test_word_seat_spells_its_stored_form_from_the_existing_definition(device):
    from FormLinks import FormLinks
    table = FormLinks(512, longest=3, rounds=0).to(device)
    raw = "café".encode()
    forms = table.insert(torch.tensor([list(raw), list(b"hello")], device=device),
                         torch.tensor([len(raw), 5], device=device))
    pool = form_index(512, device=device)
    pool.form_names[forms] = forms.new_tensor([91, 92])
    pool.seat_forms = forms.new_full((9,), -1)
    pool.form_seats[forms] = forms.new_tensor([2, 6])
    _, seats = pool.read_forms(forms[None])
    pool.seat_forms[seats[0]] = forms
    assert seats.tolist() == [[2, 6]]
    read = torch.compile(WordIdentity.candidate_bytes, backend='eager', fullgraph=True)
    wanted = forms.new_tensor([[6, 2, 6], [8, -1, 75]])
    active = forms.new_tensor([[1, 1, 0], [1, 1, 1]], dtype=torch.bool)
    data, valid = read(pool, table, wanted, active, capacity=5, longest=8)
    assert data.shape == valid.shape == (2, 3, 6)
    assert [bytes(value[mask].tolist()) for value, mask in zip(data[0], valid[0])] == [b'hello', raw, b'']
    assert not valid[1].any() and not valid[..., -1].any()


def test_word_property_meet_keeps_tied_gradients_and_empty_rows(device):
    from types import SimpleNamespace
    from BasicPercepts import BasicPercepts
    groups = [(0, 2), (), (1,), (-1, 0)]
    # Three properties over the bytes, each run's bytes given by counts.
    weights = (torch.rand(3, 256, device=device) * .5 + .25).requires_grad_()
    basic = SimpleNamespace(index={i: i for i in range(4)},
        occurrences=[((), group) for group in groups], is_value=lambda row: False,
        whole=SimpleNamespace(primitive_properties=SimpleNamespace(coefficients=lambda: weights)))
    primitive = (torch.rand(2, 3, 4, 256, device=device) < 2.**-5).int()
    primitive[0, 0, 1] = 0  # a run with no byte
    rows = torch.tensor([[[0, 0], [1, 2], [2, -1]], [[3, 0], [7, 2], [0, 1]]], device=device)
    result = BasicPercepts.property_presence(basic, primitive, rows, uses_wholes=True)
    # A property's read of a run is its least coefficient over the run's
    # bytes, and nothing of a run with no byte.
    present = primitive > 0
    read = torch.where(present.unsqueeze(-2), weights, 1.).amin(-1) * present.any(-1, keepdim=True)
    reference = torch.zeros_like(result)
    for row, group in enumerate(groups):
        presence = read[..., list(group)].amin(-1) if group else torch.ones_like(read[..., 0])
        reference = reference + presence[..., None] * (rows == row).unsqueeze(-2)
    assert torch.equal(result, reference)
    scale = torch.arange(result.numel(), device=device, dtype=result.dtype).reshape_as(result)
    got, = torch.autograd.grad((scale * result).sum(), weights)
    expected, = torch.autograd.grad((scale * reference).sum(), weights)
    assert torch.equal(got, expected)
    empty = BasicPercepts.property_presence(basic, primitive, -torch.ones_like(rows))
    assert not empty.requires_grad and not empty.any()


def test_nominated_characters_follow_form_rows_in_first_occurrence_order(device):
    from FormLinks import FormLinks
    from WordIdentity import registration_witnesses
    from WordIdentity import base_atoms, bytes_of
    words = ['é🍋é!'.encode(), b'\x80\xe2\x82\x80\x80', b'\xf0\x9f', b'']
    lengths = torch.tensor(list(map(len, words)), device=device)
    data = lengths.new_tensor([list(word.ljust(max(map(len, words)), b'\0')) for word in words])
    table = FormLinks(512, longest=data.shape[1], rounds=0).to(device)
    forms = table.insert(data, lengths)
    read = torch.compile(registration_witnesses, backend='eager', fullgraph=True)
    characters, contained = read(table, forms, data, lengths)
    for word, rows, addresses in zip(words, characters.tolist(), contained.tolist(), strict=True):
        expected = [bytes_of(char) for _, char in base_atoms(word)]
        result = [(word[pos:pos + size], row) for pos, (row, size) in enumerate(rows) if size]
        assert [text for text, _ in result] == expected
        for text, row in result:
            assert table.read(data.new_tensor([list(text)]), lengths.new_tensor([len(text)]),
                              admit=False).item() == row
        plain = word.decode('utf8', 'surrogateescape')
        all_bytes = {word[i:j] for i in range(len(word)) for j in range(i + 1, len(word) + 1)}
        aligned = {bytes_of(plain[i:j]) for i in range(len(plain)) for j in range(i + 1, len(plain) + 1)}
        for octets in all_bytes:
            row = table.read(data.new_tensor([list(octets)]), lengths.new_tensor([len(octets)]),
                             admit=False).item()
            assert any(address // 2 == row for address in addresses)
            assert (2 * row + 1 in addresses) == (octets in aligned)
    assert read(table, forms, data[:, :0], lengths * 0)[0].shape == (len(words), 0, 2)


def test_contained_rows_preserve_admission_order_and_taught_runs():
    from FormLinks import FormLinks
    from Layers import RadixLayer
    from WordIdentity import registration_holders, registration_witnesses
    from WordIdentity import WordIdentity
    words = [b'cab', b'ab', b'abcab', b'bc', 'éab'.encode(), b'\xa9a', b'\xa9ab']
    table = FormLinks(1024, longest=5, rounds=0)
    lengths = torch.tensor(list(map(len, words)))
    data = lengths.new_tensor([list(word.ljust(5, b'\0')) for word in words])
    forms = table.insert(data, lengths)
    characters, parts = registration_witnesses(table, forms, data, lengths)
    catalogs = []
    for _ in range(2):
        store = RadixLayer(64, initial_cap=512)
        identity = store.identity = WordIdentity(store)
        identity.bind_forms(table)
        catalogs.append(identity)
    reference, native = catalogs
    for i, raw in enumerate(words):
        if i == 2:
            for identity in catalogs:
                identity.admit_part('ca')
        reference.admit(raw)
        if i == 0:
            native.admit(raw)
        else:
            elements = [(raw[pos:pos + n], row) for pos, (row, n) in
                        enumerate(characters[i].tolist()) if n]
            known, longest = native.registered_roots()
            held = registration_holders(table, known, longest, forms[i:], data.shape[1], batch_bound=len(forms) - i)
            native.admit(raw, form_row=forms[i].item(), witnesses=(elements, parts[i].tolist()),
                         holder_rows=held[0].tolist())
            assert native.holders == reference.holders and native.inside == reference.inside
        assert native.vocab_extras() == reference.vocab_extras()
        seats = sorted(set(native.atoms.values()) | set(native.word_rows.values()))
        for column in ('W', 'fixed_row_codes', 'fixed_form_rows', 'fixed_row_mask'):
            assert torch.equal(getattr(native.store._basis, column)[seats],
                               getattr(reference.store._basis, column)[seats]), column


def test_nominations_keep_encounter_order_when_a_stored_holder_needs_no_registration():
    from FormLinks import FormLinks
    from WordIdentity import nomination_records
    table = FormLinks(512, longest=3, rounds=0)
    data = torch.tensor([[97, 98, 0], [99, 97, 98], [98, 0, 0]])
    lengths = torch.tensor([2, 3, 1])
    roots = table.insert(data, lengths)
    records = torch.zeros(4, 5, dtype=torch.long)
    records[:, 0] = torch.cat((roots, roots.new_tensor([-1])))
    runs = torch.stack((roots[1:2], torch.zeros_like(roots[1:2])))
    headers, registrations, contained, added = nomination_records(table, roots[1:2], 3, records, 3, runs)
    assert not len(contained) and added.tolist() == [roots[0]]
    assert torch.equal(headers[:, 0], roots)
    assert headers[:, -1].tolist() == [0, 1, 0]
    assert registrations[:, 0].tolist() == [2, 1]
    # The seated "cab" holds both new roots. The new "ab" also holds "b".
    assert registrations[:, -3:].tolist() == [[roots[1], -1, -1], [roots[1], roots[0], -1]]
    _, empty, _, _ = nomination_records(table, roots.sort().values, 3, records, 3, runs)
    assert len(empty) == 0


def test_wide_containment_uses_one_address_per_form():
    from FormLinks import FormLinks
    from WordIdentity import registration_witnesses
    table = FormLinks(512, longest=48, rounds=0)
    raw = ('é' * 19).encode() + b'\xa9'
    data = torch.tensor([list(raw)])
    length = torch.tensor([len(raw)])
    roots = table.insert(data, length)
    chars, addresses = registration_witnesses(table, roots, data, length)
    assert addresses.shape == (1, table.capacity)
    # A lone continuation byte is both an interior byte and the final
    # escaped character. The character-aligned occurrence takes precedence.
    assert addresses[0, 0xa9].item() == 2 * 0xa9 + 1
    assert chars[0, -1].tolist() == [0xa9, 1]


def test_native_word_support_retiles_formed_parts_before_membership(device):
    from ModelAttention import canonical_word_parts
    from WordIdentity import supported_parts
    leaves = {7: (1, 2), 8: (2, 3), 9: (1, 2, 1)}
    words = torch.tensor([[[7, 8, -1], [1, -1, 8]], [[7, 1, 2], [-1, -1, -1]]], device=device)
    def read(parts, seats, entries):
        current = canonical_word_parts(parts, leaves)
        return current, supported_parts(current, seats, entries, 16)
    seats = words.new_tensor([[0, 0], [1, -1]])
    allowed = words.new_tensor([3, 7, 8, 16 + 9])
    canonical, known = torch.compile(read, backend='eager', fullgraph=True)(words, seats, allowed)
    assert [[r[r >= 0].tolist() for r in page] for page in canonical] == [[[7, 8], [7, 3]], [[9, 2], []]]
    assert known.tolist() == [[True, True], [False, True]]


def test_mixing_columns_require_one_active_ending_within_the_word(device):
    from WordSurfaces import mixing_columns
    units = torch.tensor([[[0, 3], [4, 7], [8, 10], [0, 0]]], device=device)
    spans = units.new_tensor([[[0, 3], [1, 3], [3, 7], [4, 7], [8, 10]]])
    active = units.new_tensor([[1, 1, 1, 1, 0]]).bool()
    seats = units.new_tensor([[0, 0, -1, 1, 2]])
    assert mixing_columns(units, seats, spans, active, False).tolist() == [[-1, 3, -1, -1]]
    assert mixing_columns(units, seats, None, active, False).tolist() == [[1, 3, 4, -1]]


def test_counted_forms_reuse_seats_only_at_reset(monkeypatch):
    from types import SimpleNamespace
    from FormLinks import FormLinks
    from Layers import RadixLayer
    from Spaces import PartSpace
    from WordIdentity import WordIdentity, text_of
    table = FormLinks(512, longest=3, rounds=0)
    store = RadixLayer(64, initial_cap=512)
    identity = store.identity = WordIdentity(store)
    identity.bind_forms(table)
    forms = [b'cab', b'ab', b'ca']
    data = torch.tensor([list(raw.ljust(3, b'\0')) for raw in forms])
    rows = table.insert(data, torch.tensor(list(map(len, forms))))
    for raw in (forms[0], forms[2]):
        identity.admit(raw)
    space = SimpleNamespace(form_links=table, percept_store=store,
                            form_word_rows=torch.full((table.capacity,), -1),
                            form_part_rows=torch.full((table.capacity,), -1))
    for name in ('retire_delimiter_ephemerals', '_order_zero_cleanup_helpers', '_owning_model'):
        setattr(space, name, getattr(PartSpace, name).__get__(space))
    table.count.zero_()
    table.count[rows[:2]] = table.threshold
    table.count[rows[2]] = table.threshold - 1
    previous = identity.admit
    admitted = []
    def admit(raw, **kwargs):
        admitted.append(raw)
        return previous(raw, **kwargs)
    monkeypatch.setattr(identity, 'admit', admit)
    space._online_learning_frozen = True
    PartSpace.admit_counted_forms(space)
    assert (space.form_word_rows == -1).all() and not admitted
    space._online_learning_frozen = False
    PartSpace.admit_counted_forms(space)
    assert admitted == [b'ab']
    assert space.form_word_rows[rows].tolist() == [identity.word_rows[raw] for raw in forms[:2]] + [-1]
    assert space.form_part_rows[rows].tolist() == [identity.atoms['part', text_of(raw)] for raw in forms[:2]] + [-1]
    table.count[rows[2]] += 1
    PartSpace.admit_counted_forms(space)
    assert admitted == [b'ab'] and space.form_word_rows[rows[2]] == identity.word_rows[b'ca']


def test_registration_parts_sees_only_earlier_words_and_orders_taught_runs(device):
    from FormLinks import FormLinks
    from WordIdentity import registration_parts, registration_witnesses
    from WordIdentity import text_of
    known = [b'b', b'cab']
    taught = [b'ca', b'cab', b'\xa9a']
    new = [b'ab', b'abcab', 'é'.encode(), 'éabcab'.encode(), b'\xa9abcab']
    forms = list(dict.fromkeys(known + taught + new))
    width = max(map(len, forms))
    lengths = torch.tensor(list(map(len, forms)), device=device)
    data = lengths.new_tensor([list(raw.ljust(width, b'\0')) for raw in forms])
    table = FormLinks(1024, longest=width, rounds=0).to(device)
    ids = table.insert(data, lengths)
    by_form = dict(zip(forms, ids.tolist(), strict=True))
    index = ids.new_tensor([forms.index(raw) for raw in new])
    roots = ids[index]
    characters, parts = registration_witnesses(table, roots, data[index], lengths[index])
    existing = ids.new_tensor(sorted(by_form[raw] for raw in known))
    run_ranks = ids.new_tensor(sorted((by_form[raw], i) for i, raw in enumerate(taught))).T.contiguous()
    counts, words, runs = registration_parts(parts, roots, lengths[index], characters, existing, run_ranks)
    for raw, inside, held in zip(new, words.split(counts[:, 0].tolist()), runs.split(counts[:, 1].tolist()), strict=True):
        text = text_of(raw)
        if len(text) > 1 and raw not in taught:
            taught.append(raw)
        assert set(inside.tolist()) == {by_form[w] for w in known if w in raw}
        assert held.tolist() == [by_form[w] for w in taught if text_of(w) in text]
        known.append(raw)
