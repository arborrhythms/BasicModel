"""Read existing word names and register native percepts independently.

A reading never assigns a symbol. Only definitions and their checkpoint
restoration supply the word index. Candidate rows read the sensory bank.
"""
import torch
from torch import nn


class WordLexicon:
    """Host-side lexicon state owned by ``ConceptualSpace`` (moved off MTM):
    ``word_pool``, ``word_ties``, and ``placement_contexts``.
    """

    def __init__(self):
        self.word_pool = None
        self.word_ties = None
        self.placement_contexts = {}

    def record_placement_context(self, batch, context, key):
        self.placement_contexts[int(batch)] = (context, key)

    @staticmethod
    def _snapshot(value):
        if not torch.is_tensor(value):
            return value
        return value.detach().cpu().clone()

    def state(self):
        return dict(
            version=2,
            word_pool=None if self.word_pool is None else dict(
                tensors={name: self._snapshot(value) for name, value in self.word_pool.state_dict().items()},
            ),
            word_ties=None if self.word_ties is None else self.word_ties.state(),
        )

    def restore(self, state, *, device=None):
        held_pool = None if state is None else state.get('word_pool')
        if held_pool is None:
            self.word_pool = None
        else:
            tensors = held_pool['tensors']
            # A v1 checkpoint also held pending counts, unused symbol
            # reservations and a threshold. Keep only actual word names.
            pool = WordConceptPool(len(tensors['words']), device=tensors['words'].device)
            pool.load_state_dict({'words': tensors['words']})
            if device is not None:
                pool.to(device=device)
            self.word_pool = pool
        held_ties = None if state is None else state.get('word_ties')
        if held_ties is None:
            self.word_ties = None
        else:
            from WordTies import WordTies
            self.word_ties = WordTies.restored(held_ties)


class WordConceptPool(nn.Module):
    """A read-only index from native form rows to established word names."""

    def __init__(self, form_capacity, *, device=None):
        super().__init__()
        if form_capacity < 1:
            raise ValueError('form capacity must be positive')
        self.register_buffer('words', torch.full((form_capacity,), -1, dtype=torch.long, device=device))
        self.register_buffer('form_seats', torch.full_like(self.words, -1), persistent=False)
        self.register_buffer('seat_forms', self.words.new_empty(0), persistent=False)

    def read(self, forms):
        from Meaning import require_sentence_tensor
        require_sentence_tensor(((forms >= -1) & (forms < len(self.words))).all(),
                                'word pool form row outside the table', IndexError)
        indices = forms.clamp_min(0).long()
        return (torch.where(forms >= 0, self.words[indices], -1),
                torch.where(forms >= 0, self.form_seats[indices], -1))


def candidate_bytes(pool, table, seats, active, capacity, longest):
    """Spell nominated word seats from stored form links with one spare EOS byte."""
    from Meaning import require_sentence_tensor
    valid = active & (seats >= 0) & (seats < len(pool.seat_forms))
    forms = torch.nn.functional.pad(pool.seat_forms, (0, 1), value=-1)
    rows = forms[torch.where(valid, seats, len(pool.seat_forms))].flatten()
    width = min(longest, capacity)
    data, lengths = table.spell(rows, longest=width)
    require_sentence_tensor((lengths <= capacity).all(),
                            f'word surface exceeds wordSurfaceCapacity {capacity}')
    require_sentence_tensor((lengths <= width).all(), 'stored word exceeds its delivered unit bound')
    data = torch.nn.functional.pad(data, (0, capacity + 1 - width), value=-1)
    data = data.reshape(*seats.shape, capacity + 1)
    return data.clamp_min(0).to(torch.uint8), data >= 0


def prepare(model):
    """Index definitions, never allocating symbols for an incoming form."""
    from WordIdentity import bytes_of
    ps, owner = model.perceptualSpace, model._concept_owner()
    table = getattr(ps, 'form_links', None)
    if table is None or not model.word_brackets:
        return
    alloc = owner._concept_allocator
    pool = getattr(owner, 'word_pool', None)
    frozen = getattr(owner, '_online_learning_frozen', False)
    matrix = alloc.layer()
    if pool is None:
        pool = owner.word_pool = WordConceptPool(table.capacity, device=table.left.device)
    pool.to(device=table.left.device)
    known = set(owner.definitions.word_ids) | set(owner.interpret.objectless())
    stamp = (frozen, owner.interpret._description_revision, ps.percept_store.identity.revision,
             tuple(sorted(known)))
    if getattr(pool, '_definitions_stamp', None) == stamp:
        ps.percept_store.identity.registered_roots()
        return
    pool.labels = {word: next(iter(value['forms']), '')
                   for word, value in alloc.word_descriptions.items() if word in known}
    raw, words, unique = [], [], []
    for word, description in alloc.word_descriptions.items():
        if word not in known:
            continue
        for form in description['forms']:
            if not isinstance(form, (str, bytes)):
                continue
            value = bytes_of(form) if isinstance(form, str) else form
            if value:
                raw.append(value)
                words.append(word)
                unique.append(len(description['forms']) == 1)
    pool.form_labels = {}
    pool.longest_spelling = max(map(len, raw), default=1)
    pool.stored_spellings = True
    mapping = torch.full_like(pool.words, -1)
    # The inverse is only for the spelling of a word seat. A word with
    # several forms identifies input but cannot spell one unique candidate.
    pool.seat_forms = pool.words.new_full((owner.nVectors,), -1)
    if raw:
        width = max(map(len, raw))
        data = table.left.new_tensor([list(value) + [0] * (width-len(value)) for value in raw])
        lengths = table.left.new_tensor(list(map(len, raw)))
        rows = table.read(data, lengths, admit=False) if frozen else table.insert(data, lengths)
        # A restored frozen model can have definitions predating its form
        # table. Its missing form remains unknown; inference admits nothing.
        pool.form_labels = {row: spelling.decode('latin1') for row, spelling in zip(rows.tolist(), raw)
                            if row >= 0}
        valid = rows >= 0
        word_ids = rows.new_tensor(words)
        mapping.scatter_reduce_(0, rows.clamp_min(0), torch.where(valid, word_ids, -1), 'amax')
        seats = matrix.concept_rows(word_ids)
        if frozen:
            # Older checkpoints can carry a definition whose spelling was
            # never in FormLinks. Its inverse still reads that definition.
            pool.stored_spellings = bool((valid & (seats >= 0)).all())
        spelled = valid & (seats >= 0) & rows.new_tensor(unique, dtype=torch.bool)
        pool.seat_forms.scatter_reduce_(0, seats.clamp_min(0), torch.where(spelled, rows, -1), 'amax')
    pool.words.copy_(mapping)
    pool.form_seats.copy_(matrix.concept_rows(mapping))
    pool._definitions_stamp = stamp
    ps.percept_store.identity.registered_roots()


def read_units(pool, table, surface, units, longest, chart, discard, *, learn):
    """Read native word names, physical seats and their property witnesses together."""
    from WordSurfaces import bytes_at, reading_property_signatures
    lengths = (units[..., 1] - units[..., 0]).clamp_min(0)
    data, valid = bytes_at(surface, units, lengths > 0, longest)
    visible = (lengths > 0) & ((data != 0) | ~valid).all(-1)
    read = table.read(data.flatten(0, 1), torch.where(visible, lengths, 0).flatten(),
                      admit=False).reshape_as(lengths)
    forms = read
    words, seats = pool.read(forms)
    properties = reading_property_signatures(surface, units, chart, discard, latin1_text=False)
    records = torch.stack((torch.where(visible & (words < 0), forms, -1), properties), -1)
    return words, seats, forms, units, visible, properties, records


def registration_witnesses(table, roots, data, lengths):
    """Character rows in encounter order, and all contained form addresses.

    The low bit of a contained address marks a complete character span.
    For long units collect one address per table row to bound live storage.
    """
    from BasicPercepts import utf8_boundaries
    width = data.shape[1]
    remaining = lengths[:, None] - torch.arange(width, device=data.device)
    cuts, stride = utf8_boundaries(data, remaining, with_stride=True)
    if not width:
        return roots.new_empty((len(data), 0, 2)), roots.new_empty((len(data), 0))
    dense = width * (width + 1) // 2 > table.capacity
    if dense:
        found = lengths.new_full((len(data), table.capacity + 1), -1)
    else:
        levels = []
    elements = roots.new_full(data.shape, -1)
    current = roots.new_full((len(roots), 1), -1)
    for size in reversed(range(1, width + 1)):
        span = width - size + 1
        # Install each root at its actual length. Its left and right links
        # cover every substring one byte shorter, including overlapping runs.
        first = torch.where(lengths == size, roots, current[:, 0])
        current = torch.cat((first[:, None], current[:, 1:]), 1)
        aligned = cuts[:, :span] & cuts[:, size:]
        encoded = torch.where(current >= 0, 2 * current + aligned, -1)
        if size <= 4:
            match = aligned & (stride[:, :span] == size) & (current >= 0)
            elements[:, :span] = torch.where(match, current, elements[:, :span])
        if dense:
            found.scatter_reduce_(1, torch.where(current >= 0, current, table.capacity),
                                  encoded, reduce='amax')
        else:
            levels.append(encoded)
        if size > 1:
            index = current.clamp_min(0)
            left = torch.where(current >= 0, table.left[index], -1)
            right = torch.where(current >= 0, table.right[index], -1)
            current = torch.maximum(torch.nn.functional.pad(left, (0, 1), value=-1),
                                    torch.nn.functional.pad(right, (1, 0), value=-1)).long()
    ordered, order = elements.sort(dim=-1, stable=True)
    first = torch.nn.functional.pad(ordered[:, 1:] != ordered[:, :-1], (1, 0), value=True)
    keep = torch.empty_like(first).scatter(1, order, first & (ordered >= 0))
    characters = torch.stack((torch.where(keep, elements, -1), torch.where(keep, stride, 0)), -1)
    return characters, found[:, :-1] if dense else torch.cat(levels, dim=1)


def form_holders(table, roots, wanted, longest):
    """Which stored roots strictly contain each wanted form, by link address."""
    matches = roots.new_zeros((len(wanted), len(roots)), dtype=torch.int32)
    level = roots[:, None]
    for _ in range(1, longest):
        # At a given depth the left child at each start and the last
        # right child enumerate every shorter run, including overlaps.
        level = torch.cat((table.left[level.clamp_min(0)], table.right[level[:, -1:].clamp_min(0)]), 1).long()
        # Row zero is a leaf. Its links, like those of an absent row, are -1.
        matched = (wanted[:, None, None] == level).int().amax(-1)
        matches = torch.maximum(matches, matched)
    return (matches > 0) & (wanted[:, None] >= 0) & (roots >= 0)


def registration_holders(table, known, longest, nominations, width, *, batch_bound):
    """Existing and simultaneously nominated roots, resolved in bounded slabs."""
    # A static bound also works when a captured nomination count is zero.
    group = max(1, (1 << 20) // max(1, longest * batch_bound))
    held = []
    for slab in known.split(group) if len(known) else ():
        links = form_holders(table, slab, nominations, longest)
        held.append(torch.where(links, slab, -1))
    links = form_holders(table, nominations, nominations, width)
    held.append(torch.where(links, nominations, -1))
    return torch.cat(held, 1)


def registration_parts(parts, roots, lengths, characters, known, runs):
    """The stored words and character-aligned runs held at each actual nomination."""
    encoded = parts.sort(dim=1).values
    forms = encoded // 2
    # The last occurrence of a form preserves a character-aligned witness
    # whenever it had one, even if it also occurred inside a UTF-8 character.
    following = torch.nn.functional.pad(forms, (0, 1), value=-1)[:, 1:]
    last = (encoded >= 0) & (forms != following)
    sorted_roots, order = roots.sort()
    earlier = basic_word_rows(forms, sorted_roots, order)
    page = torch.arange(len(roots), device=roots.device)[:, None]
    old = basic_word_rows(forms, known, known)
    inside = last & (forms != roots[:, None]) & ((old >= 0) | ((earlier >= 0) & (earlier < page)))

    names, ranks = runs.unbind()
    rank = basic_word_rows(forms, names, ranks)
    # A multi-character root becomes a run on its own admission. Taught
    # runs retain their original rank when they later acquire a word.
    first_size = torch.nn.functional.pad(characters[..., 1], (0, 1))[:, 0]
    several = torch.nn.functional.pad(lengths > first_size, (0, 1))
    added = (earlier >= 0) & (earlier <= page) & several[torch.where(earlier >= 0, earlier, len(roots))]
    next_rank = torch.nn.functional.pad(ranks, (0, 1), value=-1).amax() + 1
    rank = torch.where((rank < 0) & added, next_rank + earlier, rank)
    held = last & (encoded % 2 == 1) & (rank >= 0)
    by_rank = torch.where(held, rank, torch.iinfo(rank.dtype).max).argsort(dim=1)
    counts = torch.stack((inside.sum(1), held.sum(1)), 1)
    return counts, forms[inside], forms.gather(1, by_rank)[held.gather(1, by_rank)]


def nomination_records(table, known, longest, records, width, runs):
    """Read each new word's directly usable catalog witnesses in encounter order."""
    new = records[records[:, 0] >= 0]
    forms = new[:, 0].contiguous()
    seated = basic_word_rows(forms, known, known) >= 0
    roots = forms[~seated]
    headers = torch.cat((new, seated[:, None]), 1)
    data, lengths = table.spell(roots, longest=width)
    elements, parts = registration_witnesses(table, roots, data, lengths)
    counts, contained, added = registration_parts(parts, roots, lengths, elements, known, runs)
    holders = registration_holders(table, known, longest, roots, width, batch_bound=len(records))
    registered = torch.cat((lengths[:, None], counts, data, elements.flatten(1), holders), 1)
    return headers, registered, contained, added


def basic_word_rows(words, names, rows):
    """Each nominated word's live basic percept, with -1 for absent words."""
    at = torch.searchsorted(names, words.contiguous())
    keys = torch.nn.functional.pad(names, (0, 1), value=-1)
    values = torch.nn.functional.pad(rows, (0, 1), value=-1)
    return torch.where((words >= 0) & (keys[at] == words), values[at], -1)


def supported_parts(parts, seats, entries, capacity):
    """Test every observed part against the stored membership of its own word."""
    keys = seats[..., None] * capacity + parts
    at = torch.searchsorted(entries, keys.contiguous())
    stored = torch.nn.functional.pad(entries, (0, 1), value=-1)
    valid = (seats >= 0)[..., None] & (parts < capacity) & (stored[at] == keys)
    return ((parts < 0) | valid).all(-1)


def raw_part_ids(refs):
    raw = set()
    for ref in refs:
        if not isinstance(ref, tuple):
            try:
                raw.add(int(ref))
            except (ValueError, TypeError):
                continue
    return raw


def word_membership(owner, store, like):
    """The sorted (word seat, canonical native part) index of the live schema."""
    matrix = owner._concept_allocator.layer(0)
    basic = owner.basic_percepts
    capacity = store.capacity
    stamp = (getattr(matrix, '_record_revision', 0), id(matrix._constituents), len(matrix._tensor_row_keys),
             id(basic.words), len(basic.words), capacity, like.device)
    cached = vars(matrix).get('_word_membership')
    groups = store._canonical_group_cache
    if cached is None or cached[0] != stamp or cached[1] is not groups:
        entries = []
        for name in basic.words:
            seat = owner._concept_row_of(name)
            if seat is None:
                continue
            # Added structural relations have tagged endpoints. Only the
            # native records supply raw percept ids. Preserve concept_parts'
            # ordering before it hands those ids to the recurrent retile.
            refs = {ref for role, ref in matrix.iter_constituents(name) if role == 'part'}
            raw = raw_part_ids(sorted(refs, key=repr))
            canonical = set(store.canonical_parts(raw))
            entries.extend(seat * capacity + part for part in canonical if 0 <= part < capacity)
        cached = stamp, groups, like.new_tensor(sorted(entries), dtype=torch.long)
        matrix._word_membership = cached
    return cached[2]


class WordLabels:
    """Display labels of the nominated words, materialized by a text reader."""
    def __init__(self, words, labels):
        self.words = words
        self.labels = labels
        self._rows = None

    def __len__(self):
        return len(self.words)

    def __getitem__(self, index):
        if self._rows is None:
            self._rows = [[self.labels.get(word, '') for word in stream]
                          for stream in self.words.tolist()]
        return self._rows[index]


def stage(model, fi):
    """Register perceptual witnesses for unnamed forms, independent of MTM."""
    owner, ps = model._concept_owner(), model.perceptualSpace
    pool = getattr(owner, 'word_pool', None)
    if pool is None or 'form_rows' not in fi:
        return False
    table = ps.form_links
    pool.to(device=table.left.device)
    surface, units = fi['sentence_bytes'], fi['unit_spans']
    longest = min(fi['unit_longest'], surface.shape[1])
    from Spaces import _analysis_property_signature
    chart, discard = _analysis_property_signature(model.wholeSpace, device=surface.device)
    learn = not getattr(owner, '_online_learning_frozen', False)
    words, seats, forms, spans, visible, properties, records = read_units(
        pool, table, surface, units, longest, chart, discard,
        learn=learn)
    fi.update(pool_visible=visible, pool_concept_rows=seats, pool_word_ids=words,
              pool_form_rows=forms, pool_spans=spans, pool_properties=properties)
    if learn:
        records = records.flatten(0, 1)
        # Only unseen native form rows need their percept assembled.
        # Duplicates within a batch share one registration.
        ids, order = records[:, 0].sort(stable=True)
        first = (ids >= 0) & (ids != torch.nn.functional.pad(ids, (1, 0), value=-1)[:-1])
        records = records[order[first]]
        width = longest
        property_count = min(int(model.wholeSpace.nVectors), 63)
        part_width = min(width * (width + 1) // 2, table.capacity)
        end = 3 * width + part_width
        identity = ps.percept_store.identity
        from math import isqrt
        from itertools import islice
        from WordIdentity import StoredParts
        # At most one new catalog word per occurrence, including groups
        # installed earlier in this call. The simultaneously nominated
        # holders also have a [group, group, width] link frontier.
        columns = end + 6 + len(identity.words) + len(records)
        group_size = max(1, min((1 << 20) // columns, isqrt((1 << 20) // max(1, width))))
        # The width of the input bounds the scratch. Only actual nominations
        # cross to the catalog, with their physical addresses already resolved.
        derived = getattr(owner.similarity_codebook, 'mereology', None)
        prev_resync = getattr(derived, '_auto_resync', False) if derived is not None else False
        if derived is not None:
            derived._auto_resync = False
        nominated = False
        try:
            for group in records.split(group_size):
                if not torch.compiler.is_compiling() and not bool((group[:, 0] >= 0).any()):
                    continue
                nominated = True
                known, longest_stored, runs = identity.nomination_inventory()
                headers, registrations, inside, added = nomination_records(
                    table, known, longest_stored, group, width, runs)
                # The remaining host catalog reads one transfer. The two compact
                # membership columns have one entry per actual stored relation.
                packet = torch.cat((headers.flatten(), registrations.flatten(), inside, added)).tolist()
                values = iter(packet)
                head_rows = [tuple(islice(values, headers.shape[1])) for _ in range(len(headers))]
                witnesses = iter([tuple(islice(values, registrations.shape[1])) for _ in range(len(registrations))])
                contained = iter(tuple(islice(values, len(inside))))
                for form, bits, seated in head_rows:
                    parts = holders = None
                    if seated:
                        raw = identity._row_spellings[form]
                    else:
                        length, n_words, n_runs, *payload = next(witnesses)
                        raw = bytes(payload[:length])
                        addresses = zip(payload[width:3 * width:2], payload[width + 1:3 * width:2], strict=True)
                        characters = [(raw[pos:pos + size], row)
                                      for pos, (row, size) in enumerate(addresses) if size]
                        stored = StoredParts(tuple(islice(contained, n_words)), tuple(islice(values, n_runs)))
                        parts, holders = (characters, stored), payload[3 * width:]
                    wholes = tuple(i for i in range(property_count) if bits & (1 << i))
                    native = identity.admit(raw, form_row=form, witnesses=parts, holder_rows=holders)
                    owner.interpret._sync_identity(identity)
                    owner.basic_percepts.reserve(native, wholes)
        finally:
            if derived is not None:
                derived._auto_resync = prev_resync
        if nominated and hasattr(model, '_refresh_invalidated_form_charts'):
            model._refresh_invalidated_form_charts()
    fi['pool_word_texts'] = WordLabels(words, pool.labels)
    return True
