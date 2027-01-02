"""Store rows and ordered parts of lexical forms.

A stored form is known by its row. In a configured text model its parts
coordinates are read live from FormLinks, including subsequent pull steps;
the code is not its identity. Atom and word rows belong to the existing
RadixLayer. Standalone stores without a form table retain the legacy atom
codes for their independent callers.
"""
import hashlib
from functools import lru_cache
from itertools import groupby
from typing import NamedTuple

import numpy as np
import torch
from torch import nn


def resolve_identity_layout(config):
    """Resolve text form storage before constructing any spaces.

    A form's code is a parts half and a wholes half (sigma-pi rule 50):
    ``identityPairDim`` coordinates for the parts, spread over all of them,
    and ``propertyDim`` for the wholes. Preserve the declared meaning
    complement and live slot/row counts; numeric configurations are
    untouched.
    """
    from architecture import canonical_shape
    arch = config.get('architecture', {})
    if arch.get('data', {}).get('dataType', arch.get('dataType')) != 'embedding':
        return
    ps = config.setdefault('PartSpace', {})
    if not ps.get('identityByParts', True):
        return
    if 'identityLengthDim' in ps:
        raise ValueError('identityLengthDim is retired: the parts half has no block of 32')
    pair = int(ps.setdefault('identityPairDim', 64))
    ones = int(ps.setdefault('identityOnes', 3))
    property_width = int(ps.setdefault('propertyDim', 64))
    if pair < ones or ones < 1:
        raise ValueError('identity requires D >= s > 0')
    if property_width < 1:
        raise ValueError('property codes require propertyDim > 0')
    width = pair + property_width
    old_ps = int(ps.get('nDim', 0))
    old_cs = int(config.get('ConceptualSpace', {}).get('nDim', old_ps)) or old_ps
    form_event = width + sum(canonical_shape('PartSpace'))
    complement = max(0, old_cs - old_ps)
    # Recurrent WS and the output head consume CS events, not their own
    # native form width. Retain deliberately inconsistent declarations so
    # normal configuration validation still rejects them.
    for section in ('WholeSpace', 'OutputSpace'):
        item = config.get(section, {})
        if int(item.get('nInputDim', 0) or 0) == old_cs and old_cs > 0:
            item['nInputDim'] = form_event + complement
    for section, event in (('InputSpace', form_event), ('PartSpace', form_event),
                           ('WholeSpace', form_event),
                           ('ConceptualSpace', form_event + complement)):
        item = config.setdefault(section, {})
        old = int(item.get('nDim', 0))
        item['nDim'] = event
        for key in ('nInputDim', 'nOutputDim'):
            if int(item.get(key, 0) or 0) == old and old > 0:
                item[key] = event


def text_of(raw):
    return bytes(raw).decode('utf8', 'surrogateescape')


def bytes_of(text):
    return text.encode('utf8', 'surrogateescape')


@lru_cache(maxsize=16384)
def bit_stream(atom, dimension):
    seed = int.from_bytes(hashlib.sha256(atom).digest()[:8], 'little')
    return tuple(map(int, np.random.default_rng(seed).permutation(dimension)))


def base_atoms(raw):
    """A form's characters, each once, in order; the space is one of them."""
    return tuple(dict.fromkeys(('part', ch) for ch in text_of(raw)))


def runs(text, size):
    return {text[i:i+size] for i in range(len(text)-size+1)}


def distinguishing_run(left, right, *, one_sided=False):
    """The shortest run that ``left`` holds and ``right`` does not, or, by
    default, that one of the two holds and the other does not. Of runs of
    one length the first in code-point order is taken; ``None`` if none."""
    a, b = text_of(left), text_of(right)
    for size in range(1, max(len(a), len(b))+1):
        held, other = runs(a, size), runs(b, size)
        found = held - other if one_sided else held ^ other
        if found:
            return min(found)
    return None


class StoredParts(NamedTuple):
    """Proper stored word rows and character-aligned runs in addition order."""
    words: tuple
    runs: tuple


class WordIdentity(nn.Module):
    PREFIX = b'\x00identity/atom/'
    WORD_PREFIX = b'\x00identity/form/'

    def index_forms(self, capacity, *, device):
        """Derived indices only. Definitions are the checkpoint authority."""
        if self.form_names.numel() != capacity or self.form_names.device != device:
            self.form_names = torch.full((capacity,), -1, dtype=torch.long, device=device)
            self.form_seats = torch.full_like(self.form_names, -1)
            self._definitions_stamp = None
            self.stored_spellings = False

    def read_forms(self, forms):
        from Meaning import require_sentence_tensor
        require_sentence_tensor(((forms >= -1) & (forms < len(self.form_names))).all(),
                                'word identity form row outside the table', IndexError)
        indices = forms.clamp_min(0).long()
        return (torch.where(forms >= 0, self.form_names[indices], -1),
                torch.where(forms >= 0, self.form_seats[indices], -1))

    def candidate_bytes(self, table, seats, active, capacity, longest):
        """Spell nominated word seats from stored form links with one spare EOS byte."""
        from Meaning import require_sentence_tensor
        valid = active & (seats >= 0) & (seats < len(self.seat_forms))
        forms = torch.nn.functional.pad(self.seat_forms, (0, 1), value=-1)
        rows = forms[torch.where(valid, seats, len(self.seat_forms))].flatten()
        width = min(longest, capacity)
        data, lengths = table.spell(rows, longest=width)
        require_sentence_tensor((lengths <= capacity).all(),
                                f'word surface exceeds wordSurfaceCapacity {capacity}')
        require_sentence_tensor((lengths <= width).all(), 'stored word exceeds its delivered unit bound')
        data = torch.nn.functional.pad(data, (0, capacity + 1 - width), value=-1)
        data = data.reshape(*seats.shape, capacity + 1)
        return data.clamp_min(0).to(torch.uint8), data >= 0

    def prepare_forms(self, model):
        """Index definitions, never allocating symbols for an incoming form."""
        ps, owner = model.perceptualSpace, model._concept_owner()
        table = getattr(ps, 'form_links', None)
        if table is None or not model.word_brackets:
            return
        alloc = owner._concept_allocator
        frozen = getattr(owner, '_online_learning_frozen', False)
        matrix = alloc.layer()
        self.index_forms(table.capacity, device=table.left.device)
        known = set(owner.definitions.word_ids) | set(owner.interpret.objectless())
        stamp = (frozen, owner.interpret._description_revision, self.revision,
                 tuple(sorted(known)))
        if getattr(self, '_definitions_stamp', None) == stamp:
            self.registered_roots()
            return
        self.labels = {word: next(iter(value['forms']), '')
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
        self.form_labels = {}
        self.longest_spelling = max(map(len, raw), default=1)
        self.stored_spellings = True
        mapping = torch.full_like(self.form_names, -1)
        lexicon = owner._lexicon()
        if lexicon.restored_names is not None:
            legacy = lexicon.restored_names.to(mapping)
            if legacy.shape == mapping.shape:
                mapping.copy_(torch.where(torch.isin(legacy, mapping.new_tensor(sorted(known))), legacy, -1))
            lexicon.restored_names = None
        # The inverse is only for the spelling of a word seat. A word with
        # several forms identifies input but cannot spell one unique candidate.
        self.seat_forms = self.form_names.new_full((owner.nVectors,), -1)
        if raw:
            width = max(map(len, raw))
            data = table.left.new_tensor([list(value) + [0] * (width-len(value)) for value in raw])
            lengths = table.left.new_tensor(list(map(len, raw)))
            rows = table.read(data, lengths, admit=False) if frozen else table.insert(data, lengths)
            # A restored frozen model can have definitions predating its form
            # table. Its missing form remains unknown; inference admits nothing.
            self.form_labels = {row: spelling.decode('latin1') for row, spelling in zip(rows.tolist(), raw)
                                if row >= 0}
            valid = rows >= 0
            word_ids = rows.new_tensor(words)
            mapping.scatter_reduce_(0, rows.clamp_min(0), torch.where(valid, word_ids, -1), 'amax')
            seats = matrix.concept_rows(word_ids)
            if frozen:
                # Older checkpoints can carry a definition whose spelling was
                # never in FormLinks. Its inverse still reads that definition.
                self.stored_spellings = bool((valid & (seats >= 0)).all())
            spelled = valid & (seats >= 0) & rows.new_tensor(unique, dtype=torch.bool)
            self.seat_forms.scatter_reduce_(0, seats.clamp_min(0), torch.where(spelled, rows, -1), 'amax')
        self.form_names.copy_(mapping)
        self.form_seats.copy_(matrix.concept_rows(mapping))
        self._definitions_stamp = stamp
        self.registered_roots()

    def stage_forms(self, model, fi):
        """Read the form inventory published at the previous boundary."""
        if not self.form_names.numel() or 'form_rows' not in fi:
            return False
        surface, units = fi['sentence_bytes'], fi['unit_spans']
        longest = min(fi['unit_longest'], surface.shape[1])
        from Spaces import _analysis_property_signature
        properties = getattr(model, 'propertySpace', None)
        chart, discard = ((None, None) if properties is None else
                          _analysis_property_signature(properties, device=surface.device))
        words, seats, forms, spans, visible, properties = read_units(
            self, fi['form_rows'], surface, units, longest, chart, discard)
        fi.update(pool_visible=visible, pool_concept_rows=seats, pool_word_ids=words,
                  pool_form_rows=forms, pool_spans=spans, pool_properties=properties)
        fi['pool_word_texts'] = WordLabels(words, self.labels)
        return True

    def __init__(self, store, pair_dim=64, ones=3, property_width=0, basic_capacity=None):
        super().__init__()
        for name in ('form_names', 'form_seats', 'seat_forms'):
            self.register_buffer(name, torch.empty(0, dtype=torch.long), persistent=False)
        object.__setattr__(self, 'store', store)
        self.pair_dim, self.ones = int(pair_dim), int(ones)
        self.width = self.pair_dim
        self.property_width = int(property_width)
        if (store.dim != self.width + self.property_width or self.property_width < 0
                or not 0 < self.ones <= self.pair_dim):
            raise ValueError('Radix bank width must be identity + property, with 0 < s <= D')
        object.__setattr__(self, 'properties', None)
        self._fixed_bytes = {}
        self._codes = {}
        # A stored form is known by its bytes: one row of the store for each
        # spelling, as the table of forms has one row for each. Its code is
        # read from its parts and names nothing; two forms may have one code.
        self.atoms, self.words, self.word_rows = {}, {}, {}
        # Each stored form's links, written when it is admitted and saved:
        # the stored forms that hold it as a run (its holders, its wholes
        # among the forms) and those it holds as a run (its parts among the
        # forms). A form that holds another's characters and not the run is
        # neither.
        self.holders = {}
        self.inside = {}
        # Each stored form's place in the order of admission.
        self.order = {}
        self._atom_rows = {}
        self._catalog = {}
        # Each added part, in the order added: a stored form of several
        # characters, or a taught run.
        self.added = {}
        self.nested = {}
        self.revision = 0
        from BasicPercepts import BasicPercepts
        self.basic = BasicPercepts(store, self.width, self.property_width,
            store._capacity if basic_capacity is None else basic_capacity)
        basis = store._basis
        if not hasattr(basis, 'fixed_row_mask'):
            basis.register_buffer('fixed_row_mask', torch.zeros(store._capacity, dtype=torch.bool, device=basis.W.device))
            basis.register_buffer('fixed_row_codes', torch.zeros_like(basis.W, requires_grad=False))

    #: Whether the parts half of a code is read live from the table of forms
    #: (item 1.5, ``53825210c5``). A table row is a point, placed between its
    #: links and its holders, with every coordinate lit; the first Pi asks
    #: whether a percept holds every part of a row, which is a question of
    #: sets. Read through it, every row answered alike (on the lesson a word
    #: read 0.77 at itself and 0.85 at another word), so the Pi reads a form
    #: as the set of its parts again, the OR of its parts' codes, as the
    #: wholes half is the OR of its groups. The table still names the forms,
    #: their links and their holders, and keeps its points for nearness.
    LIVE_TABLE_CODES = False

    def _reads_table(self):
        return self.LIVE_TABLE_CODES and getattr(self, 'forms_table', None) is not None

    def atom_code(self, atom):
        """A part's fixed bits, drawn over every coordinate of the parts half
        (its live table point where ``LIVE_TABLE_CODES``)."""
        if self._reads_table():
            return self._table_code(bytes_of(atom[1]))
        if atom not in self._codes:
            result = torch.zeros(self.width, device='cpu')
            result[list(bit_stream(bytes_of(atom[1]), self.pair_dim)[:self.ones])] = 1
            self._codes[atom] = result
        return self._codes[atom]

    def bind_forms(self, table):
        """Read form coordinates live from the table owned by PartSpace."""
        self._definitions_stamp = None
        object.__setattr__(self, 'forms_table', table)
        self._table_rows = {}
        self._row_spellings = None
        self.__dict__.pop('_registered_roots', None)
        basis = self.store._basis
        object.__setattr__(basis, 'form_links', table)
        # The codebook reads the table's points live only where the codes are the table's.
        object.__setattr__(basis, 'form_codes_live', bool(self.LIVE_TABLE_CODES))
        basis.fixed_parts_width = self.width
        if not hasattr(basis, 'fixed_form_rows'):
            basis.register_buffer('fixed_form_rows', torch.full((self.store._capacity,), -1,
                                  dtype=torch.long, device=basis.W.device))
        for row, raw in self._fixed_bytes.items():
            basis.fixed_form_rows[row] = self._table_row(raw)

    def _table_row(self, raw):
        raw = bytes(raw)
        if len(raw) == 1:
            return raw[0]  # FormLinks seats every byte at its integer value.
        if raw not in self._table_rows:
            table = self.forms_table
            batch = table.left.new_tensor([len(raw), *raw])
            data, lengths = batch[None, 1:], batch[:1]
            row = int(table.read(data, lengths, admit=False)[0])
            if row < 0:
                row = int(table.insert(data, lengths)[0])
            self._remember_form(raw, row)
        return self._table_rows[raw]

    def _remember_form(self, raw, row):
        if self._table_rows.setdefault(raw, row) != row:
            raise ValueError('nomination disagrees with its stored form row')
        if self._row_spellings is not None:
            self._row_spellings[row] = raw
            self._unseated.discard(raw)

    def _registration_index(self):
        """Restore the form-address index once, including pre-table spellings."""
        if self._row_spellings is None:
            self._row_spellings = {byte: bytes([byte]) for byte in range(256)}
            self._row_spellings.update((row, spelling) for spelling, row in self._table_rows.items())
            # Old vocabularies can have forms which predate the form table.
            # Read their row when present and retain the old membership for
            # any missing form. This lookup never inserts or counts a reading.
            known = set(self.words) | {bytes_of(run) for run in self.added}
            missing = [word for word in known if len(word) > 1 and word not in self._table_rows]
            self._unseated = set()
            if missing:
                table = self.forms_table
                width = max(map(len, missing))
                batch_size = max(1, (1 << 20) // width)
                for start in range(0, len(missing), batch_size):
                    group = missing[start:start + batch_size]
                    data = table.left.new_tensor([list(word.ljust(width, b'\0')) for word in group])
                    rows = table.read(data, table.left.new_tensor(list(map(len, group))), admit=False)
                    for word, row in zip(group, rows.tolist(), strict=True):
                        if row >= 0:
                            self._remember_form(word, row)
                        else:
                            self._unseated.add(word)

    def registered_form_seats(self, *, host=False):
        """Sorted form addresses and the word and own-part store rows they occupy."""
        self._registration_index()
        table = self.forms_table
        if host:
            seated = sorted((raw[0] if len(raw) == 1 else self._table_rows[raw], raw)
                            for raw in self.words if raw not in self._unseated)
            columns = [(row, self.word_rows[raw], self.atoms.get(('part', text_of(raw)), -1))
                       for row, raw in seated]
            return (*torch.tensor(columns, device='cpu', dtype=torch.long).reshape(-1, 3).T.unbind(),
                    max((len(raw) for _, raw in seated), default=0))
        stamp = len(self.words), len(self.atoms), len(self.added), len(self._unseated), table.left.device
        cached = self.__dict__.get('_registered_roots')
        if cached is None or cached[0] is not self.words or cached[1] != stamp:
            seated = sorted((raw[0] if len(raw) == 1 else self._table_rows[raw], raw)
                            for raw in self.words if raw not in self._unseated)
            columns = [(row, self.word_rows[raw], self.atoms.get(('part', text_of(raw)), -1))
                       for row, raw in seated]
            longest = max((len(raw) for _, raw in seated), default=0)
            # An explicitly taught run can be a part before it is a word.
            ordered_runs = []
            for rank, run in enumerate(self.added):
                raw = bytes_of(run)
                row = raw[0] if len(raw) == 1 else self._table_rows.get(raw)
                if row is not None:
                    ordered_runs.append((row, rank))
            seats = torch.tensor(columns, device='cpu', dtype=torch.long).reshape(-1, 3).T
            runs = torch.tensor(sorted(ordered_runs), device='cpu', dtype=torch.long).reshape(-1, 2).T
            packet = torch.cat((seats.flatten(), runs.flatten())).to(table.left.device, non_blocking=True)
            roots, words, parts = packet[:seats.numel()].view_as(seats).unbind()
            runs = packet[seats.numel():].view_as(runs)
            cached = self.words, stamp, (roots, words, parts, longest), runs
            self.__dict__['_registered_roots'] = cached
        return cached[2]

    def registered_roots(self):
        """Sorted device form addresses and the longest seated spelling."""
        roots, _, _, longest = self.registered_form_seats()
        return roots, longest

    def nomination_inventory(self):
        roots, _, _, longest = self.registered_form_seats()
        return roots, longest, self.__dict__['_registered_roots'][3]

    def _registered_parts(self, raw, part_rows):
        """Resolve device containment against the inventory at this nomination."""
        self._registration_index()
        if isinstance(part_rows, StoredParts):
            inside = {self._row_spellings[row] for row in part_rows.words}
            ordered = tuple(('part', text_of(self._row_spellings[row])) for row in part_rows.runs)
            if not self._unseated:
                return inside, ordered
            runs = {run for _, run in ordered}
        else:
            inside, runs = set(), set()
            for address in set(part_rows):
                if address < 0:
                    continue
                spelling = self._row_spellings.get(address // 2)
                if spelling is None:
                    continue
                if spelling != raw and spelling in self.inside:
                    inside.add(spelling)
                if address % 2:
                    run = text_of(spelling)
                    if run in self.added:
                        runs.add(run)
        if self._unseated:
            text = text_of(raw)
            for spelling in self._unseated:
                if spelling != raw and spelling in self.inside and spelling in raw:
                    inside.add(spelling)
                run = text_of(spelling)
                if run in self.added and run in text:
                    runs.add(run)
        rank = self._added_rank()
        return inside, tuple(('part', run) for run in sorted(runs, key=rank.__getitem__))

    def _table_code(self, raw):
        return self._table_codes(self._table_row(raw))

    def _table_codes(self, rows):
        table = self.forms_table
        half = min(self.width, table.code.shape[-1] // 2)
        code = table.code[rows, :half]
        return torch.nn.functional.pad(code, (0, self.width - half))

    def _wholes_table(self):
        """The table of wholes the catalog reads, or ``None`` where none is bound."""
        properties = self.properties
        if properties is None:
            properties = getattr(getattr(self.basic, 'whole', None), 'primitive_properties', None)
        return properties if properties is not None and properties.property_width == self.property_width else None

    def _layout(self):
        """The table's count of byte regroupings; -1 with no table."""
        properties = self._wholes_table()
        return -1 if properties is None else properties.layout

    def catalog_code(self, atom):
        """A part's code in the wholes half: the OR of its bytes' codes in the
        table of wholes, a byte one at its group's coordinate (every byte at
        the first where no table is bound)."""
        structural = getattr(self, 'structural_wholes', None)
        if structural is not None:
            return structural.bound(self, self.atoms.get(atom))
        properties = self._wholes_table()
        result = torch.zeros(self.property_width, device='cpu')
        raw = bytes_of(atom[1])
        result[[0] * len(raw) if properties is None else [properties.byte_coordinate[b] for b in raw]] = 1
        return result

    def _row_atoms(self, rows):
        """The parts these store rows stand for, a part's row for itself and
        a stored form's row for its parts. ``None`` where a row is no part or
        form of this catalog."""
        if len(self._atom_rows) != len(self.atoms) + len(self.word_rows):
            self._atom_rows = {row: (atom,) for atom, row in self.atoms.items()}
            self._atom_rows.update({row: raw for raw, row in self.word_rows.items()})
        atoms = set()
        for row in map(int, rows):
            held = self._atom_rows.get(row)
            if held is None:
                return None
            atoms.update(held if isinstance(held, tuple) else self.part_atoms(held))
        return atoms

    def tightest(self, rows):
        """The tightest whole of the form whose parts are these store rows:
        the OR of their catalog codes in the wholes half. ``None`` where a
        row is no part or form of this catalog."""
        if not self.property_width:
            return None
        key = (tuple(map(int, rows)), self.revision, len(self.added), len(self.atoms), len(self.word_rows),
               self._layout())
        if key in self._catalog:
            return self._catalog[key]
        atoms = self._row_atoms(rows)
        if atoms is None:
            return None
        result = torch.stack([self.catalog_code(atom) for atom in atoms]).amax(0) if atoms else None
        self._catalog[key] = result
        return result

    def escaped_elements(self, device):
        return self._occurrences(device, False) is None

    def occurrence_bank(self, device, *, escaped_elements=None):
        if escaped_elements is None:
            escaped_elements = self.escaped_elements(device)
        bank = self._occurrences(device, escaped_elements)
        return None if bank is None else bank[:4]

    def _occurrences(self, device, escaped_elements):
        """Group native part references by spelling length for the occurrence read.

        The cache holds addresses and fixed catalog coordinates. Native part
        codes are read through the actual basis on each differentiable forward.
        """
        stamp = (len(self.atoms), len(self.added), len(self.word_rows), self.revision, self._layout(), device)
        key = ('occurrence_bank', escaped_elements)
        cached = self._catalog.get(key)
        if cached is not None and cached[0] == stamp:
            return cached[1]
        groups = {}
        for atom, row in self.atoms.items():
            text = atom[1]
            if atom[0] != 'part' or (len(text) != 1 and text not in self.added):
                continue
            try:
                raw = text.encode('utf-8')
            except UnicodeEncodeError:
                # A surrogateescape byte may be part of a valid character in
                # another span. Its interpretation depends on the span's edges.
                if not escaped_elements:
                    self._catalog[key] = stamp, None
                    return None
                raw = bytes_of(text)
            groups.setdefault(len(raw), []).append((raw, row, atom))
        spellings, rows, catalogs, ranks, forms = [], [], [], [], []
        added_rank = self._added_rank()
        for size in sorted(groups):
            entries = groups[size]
            spellings.append(torch.tensor([list(raw) for raw, _, _ in entries],
                                          dtype=torch.uint8, device='cpu'))
            rows.extend(row for _, row, _ in entries)
            forms.extend(self.word_rows.get(raw, -1) for raw, _, _ in entries)
            ranks.extend(-1 if len(atom[1]) == 1 else added_rank[atom[1]] for _, _, atom in entries)
            if self.property_width:
                catalogs.extend(self.catalog_code(atom) for _, _, atom in entries)
        # Group the three parallel address vectors into one device transfer.
        addresses = torch.tensor([rows, ranks, forms], dtype=torch.long, device='cpu')
        if torch.device(device).type != 'cpu':
            from BrickBreak import pack, unpack
            slab, layout = pack([addresses, *spellings])
            addresses, *spellings = unpack(slab.to(device, non_blocking=True), layout)
        addresses, ranks, forms = addresses.unbind()
        catalog = (torch.stack(catalogs).to(device) if catalogs else
                   torch.empty(len(rows), self.property_width, device=device))
        bank = tuple(spellings), addresses, catalog, ranks, forms
        self._catalog[key] = stamp, bank
        return bank

    def ordered_cover(self, raw):
        """Proper constituents and byte intervals at the host lesson/checkpoint boundary."""
        nested = self.nested.get(raw, ())
        if (nested and nested[0][1] == 0 and nested[-1][2] == len(raw)
                and all(left[2] == right[1] for left, right in zip(nested, nested[1:]))
                and all(0 <= lo < hi <= len(raw) and hi - lo == len(part) and part != raw
                        for part, lo, hi in nested)):
            return [(part, start, end) for part, start, end in nested]
        text = text_of(raw)
        candidates = {atom[1] for atom in self.atoms_of(raw) if 1 < len(atom[1]) < len(text)}
        result = []
        at = start = 0
        while at < len(text):
            part = max((part for part in candidates if text.startswith(part, at)),
                       key=len, default=text[at])
            end = start + len(bytes_of(part))
            result.append((('part', part), start, end))
            at += len(part)
            start = end
        return result

    def retain_spelling(self, raw):
        """Keep ordered native references on a form and on its non-element parts."""
        groups = self.store.part_groups
        row = self.word_rows[raw]
        text = text_of(raw)
        if len(text) < 2:
            return
        if self.nested.get(raw):
            cover = self.ordered_cover(raw)
            if not isinstance(cover[0][0], bytes):
                # Older overlapping definitions retain their original inverse.
                return
            groups[row] = tuple(self.word_rows[part] for part, _, _ in cover)
            self.store._canonical_group_cache = None
            return
        children = tuple(self.atoms[part] for part, _, _ in self.ordered_cover(raw))
        for child in children:
            if child not in groups:
                part = text_of(self._fixed_bytes[child])
                if len(part) > 1:
                    groups[child] = tuple(self.atoms['part', char] for char in part)
        groups[row] = children
        self.store._canonical_group_cache = None

    def _link(self, raw, *, inside=None, holders=None):
        """Link a new stored form to the stored forms it holds as a run (its
        parts among the forms) and to those that hold it (its holders), on
        both sides of each link."""
        text = bytes(raw)
        if inside is None:
            inside = {text[start:start + size] for size in range(1, len(text))
                      for start in range(len(text) - size + 1)
                      if text[start:start + size] in self.inside}
        if holders is None:
            by_byte = self._forms_by_byte(text)
            lists = [self.holders[run] for run in inside]
            lists.extend(by_byte[byte] for byte in set(text))
            shortest = min(lists, key=len)
            holders = {word for word in shortest if word != text and text in word}
        self.inside[text], self.holders[text] = inside, holders
        for run in self.inside[text]:
            self.holders[run].add(text)
        for holder in self.holders[text]:
            self.inside[holder].add(text)

    def _forms_by_byte(self, new):
        """The stored forms by each character they hold, with ``new`` (a
        form just stored) among them; rebuilt when it does not follow the
        stored forms (after a load)."""
        index = self.__dict__.get('_by_byte')
        if index is None or self.__dict__.get('_by_byte_count') != len(self.words) - 1:
            index = {}
            for word in self.words:
                if word != new:
                    for byte in set(word):
                        index.setdefault(byte, set()).add(word)
        for byte in set(new):
            index.setdefault(byte, set()).add(new)
        self.__dict__['_by_byte'] = index
        self.__dict__['_by_byte_count'] = len(self.words)
        return index

    def nearest_holders(self, raw):
        """The nearest of a form's holders: those that add the fewest
        characters to it."""
        holders = self.holders.get(bytes(raw), ())
        if not holders:
            return ()
        least = min(map(len, holders))
        return tuple(sorted(h for h in holders if len(h) == least))

    def atoms_of(self, raw):
        """The parts of a form: its characters and the added parts inside it
        (a stored form being one), in the order the parts were added."""
        text = text_of(raw)
        added = self.added
        n = len(text)
        if n * (n + 1) // 2 < len(added):
            rank = self._added_rank()
            found = {text[i:j] for i in range(n) for j in range(i + 1, n + 1)}.intersection(added)
            inside = sorted(found, key=rank.__getitem__)
        else:
            inside = [run for run in added if run in text]
        return base_atoms(raw) + tuple(('part', run) for run in inside)

    def _added_rank(self):
        """Each added part's place in the order of addition."""
        stamp = (id(self.added), len(self.added))
        if self.__dict__.get('_rank_stamp') != stamp:
            self.__dict__['_rank'] = {run: i for i, run in enumerate(self.added)}
            self.__dict__['_rank_stamp'] = stamp
        return self.__dict__['_rank']

    @torch.no_grad()
    def _fixed(self, row, value, raw=None):
        basis = self.store._basis
        value = value.to(basis.W)
        if raw is not None:
            self._fixed_bytes[int(row)] = bytes(raw)
            if hasattr(basis, 'fixed_form_rows'):
                basis.fixed_form_rows[row] = self._table_row(raw)
        if self.property_width:
            value = torch.nn.functional.pad(value[:self.width], (0, self.property_width))
        basis.fixed_row_mask[row] = True
        basis.fixed_row_codes[row].copy_(value)
        basis.W[row].copy_(value)

    @torch.no_grad()
    def refresh_property_fills(self, properties=None):
        if properties is not None:
            if properties.property_width != self.property_width:
                raise ValueError('identity and property layout widths differ')
            object.__setattr__(self, 'properties', properties)
        if not self.property_width or self.properties is None:
            return
        # BasicPercepts reads the property lanes live; identity atoms own no fill.
        _ = self.properties.revision  # Observe writes at the same boundary as the live property reader.

    def _storage_code(self, identity_code):
        """Admission reserves both subspaces; _fixed writes the property fill."""
        return torch.nn.functional.pad(identity_code, (0, self.property_width))

    def _atom_name(self, atom):
        """An opaque identity independent of unrelated byte admissions."""
        from base64 import urlsafe_b64encode
        return self.PREFIX + b'#' + urlsafe_b64encode(hashlib.sha256(bytes_of(atom[1])).digest()[:12])

    def _atom(self, atom):
        code = self.atom_code(atom)
        if atom not in self.atoms:
            key = self._atom_name(atom)
            self.atoms[atom] = self.store.insert(key, init_vector=self._storage_code(code))
        self._fixed(self.atoms[atom], code, bytes_of(atom[1]))
        return self.atoms[atom]

    @torch.no_grad()
    def _admit_atoms(self, atoms):
        """Refresh established part rows together, in between new radix admissions."""
        basis = self.store._basis
        for seated, group in groupby(atoms, key=self.atoms.__contains__):
            if not seated:
                for atom in group:
                    self._atom(atom)
                continue
            members = tuple(group)
            rows = [self.atoms[atom] for atom in members]
            if len(members) == 1 or len(set(rows)) != len(rows):
                for atom in members:
                    self._atom(atom)
                continue
            # Stage both index vectors in one transfer, after table admission.
            indices = [rows]
            if getattr(self, 'forms_table', None) is not None:
                indices.append([self._table_row(bytes_of(atom[1])) for atom in members])
            packed = torch.tensor(indices, device='cpu', dtype=torch.long).to(
                basis.W.device, non_blocking=True)
            addresses = packed[0]
            forms = packed[1] if len(indices) == 2 else None
            if self._reads_table():
                codes = self._table_codes(forms).to(basis.W)
            else:
                codes = torch.stack([self.atom_code(atom) for atom in members]).to(basis.W)
            codes = torch.nn.functional.pad(codes, (0, self.property_width))
            basis.fixed_row_mask.index_fill_(0, addresses, True)
            basis.fixed_row_codes.index_copy_(0, addresses, codes)
            basis.W.index_copy_(0, addresses, codes)
            self._fixed_bytes.update((row, bytes_of(atom[1])) for row, atom in zip(rows, members))
            if forms is not None:
                basis.fixed_form_rows.index_copy_(0, addresses, forms)

    def _seat_stored_form(self, raw, carriers):
        """Write the nominated word, its parts and its holders from their chart rows."""
        members = tuple(dict.fromkeys(self.words[raw]))
        spellings = [bytes_of(atom[1]) for atom in members]
        keys = [self.atoms[atom] if atom in self.atoms else self._atom_name(atom)
                for atom in members]
        spellings.extend((raw, *carriers))
        keys.append(self.WORD_PREFIX + raw)
        keys.extend(self.word_rows[holder] for holder in carriers)
        forms = self.forms_table.left.new_tensor([self._table_row(word) for word in spellings], dtype=torch.long)
        if self._reads_table():
            points = self._table_codes(forms)
        else:
            # The set of parts: each atom's own bits, each form the OR of its parts'.
            points = torch.stack([self.atom_code(atom) for atom in members]
                                 + [self.form(word) for word in (raw, *carriers)])
        codes = self._storage_code(points).to(self.store._basis.W)
        rows = self.store.write_fixed_forms(keys, forms, codes)
        self.atoms.update(zip(members, rows[:len(members)], strict=True))
        self._fixed_bytes.update(zip(rows, spellings, strict=True))
        return rows[len(members)]

    def form(self, raw):
        """The fold of a form's parts' codes in the fixed width: the OR of
        them (its live table point where ``LIVE_TABLE_CODES``)."""
        raw = bytes(raw)
        if self._reads_table():
            return self._table_code(raw)
        atoms = self.words.get(raw) or self.atoms_of(raw)
        return torch.stack([self.atom_code(a) for a in atoms]).amax(0)

    def definition_key(self, raw):
        """A stored form's identity for its word's definition: its row of the store."""
        return self.word_rows[bytes(raw)]

    @torch.no_grad()
    def _write_forms(self, words):
        """Write the store rows of these stored forms from their parts' codes, in one indexed write."""
        words = list(words)
        if not words:
            return
        basis = self.store._basis
        if getattr(self, 'forms_table', None) is not None:
            rows, forms = torch.tensor([(self.word_rows[word], self._table_row(word)) for word in words],
                                       device=basis.W.device).unbind(1)
        else:
            rows = torch.tensor([self.word_rows[word] for word in words], device=basis.W.device)
            forms = None
        if self._reads_table():
            value = self._table_codes(forms).to(basis.W)
        else:
            value = torch.stack([self.form(word) for word in words]).to(basis.W)
        value = torch.nn.functional.pad(value, (0, self.property_width))
        basis.fixed_row_mask[rows] = True
        basis.fixed_row_codes[rows] = value
        basis.W[rows] = value
        if forms is not None:
            basis.fixed_form_rows.index_copy_(0, rows, forms)

    def _record_added(self, run):
        count = len(self.added)
        self.added[run] = None
        if self.__dict__.get('_rank_stamp') == (id(self.added), count):
            self._rank[run] = count
            self._rank_stamp = id(self.added), len(self.added)

    def _add_part(self, run):
        self._record_added(run)
        atom = ('part', run)
        self._atom(atom)
        for word in self.words:
            if run in text_of(word):
                self.words[word] = self.atoms_of(word)
        return atom

    def _holders(self, atoms):
        atoms = set(atoms)
        return [word for word, parts in self.words.items() if atoms.intersection(parts)]

    def admit(self, raw, *, form_row=None, witnesses=None, holder_rows=None):
        raw = bytes(raw)
        if not raw:
            raise ValueError('a word identity requires nonempty bytes')
        if form_row is not None:
            table = self.forms_table
            if not 0 <= form_row < table.capacity:
                raise IndexError('word nomination is outside the table of forms')
            self._remember_form(raw, form_row)
        if raw not in self.words:
            # A stored form of several characters is a part of its own,
            # carried by itself and by every stored form that holds it as a
            # run, those admitted before it and those admitted after.
            text = text_of(raw)
            own = ('part', text)
            if len(text) > 1 and text not in self.added:
                self._record_added(text)
            inside = None
            if witnesses is None:
                self.words[raw] = self.atoms_of(raw)
            else:
                characters, part_rows = witnesses
                base = tuple(('part', text_of(octets)) for octets, _ in characters)
                for octets, row in characters:
                    self._remember_form(octets, row)
                inside, added = self._registered_parts(raw, part_rows)
                self.words[raw] = base + added
            holders = None
            if holder_rows is not None:
                # Other new roots from this batch may become words later.
                # A reading can update only a holder already in the catalog.
                holders = {self._row_spellings[row] for row in holder_rows
                           if self._row_spellings.get(row) in self.inside}
                holders.update(holder for holder in self._unseated if holder in self.inside and raw in holder)
            self._link(raw, inside=inside, holders=holders)
            carriers = [holder for holder in sorted(self.holders[raw], key=self.order.__getitem__)
                        if own not in self.words[holder]] if len(text) > 1 else []
            for holder in carriers:
                self.words[holder] = self.words[holder] + (own,)
            # A counted form already has a chart address. Seat it and
            # its atoms together using the same indexed writer as nominations.
            chart = witnesses is not None or (form_row is not None and hasattr(self.store, 'write_fixed_forms'))
            if not chart:
                self._admit_atoms(self.words[raw])
                row = self.store.insert(self.WORD_PREFIX + raw, init_vector=self._storage_code(self.form(raw)))
            else:
                row = self._seat_stored_form(raw, carriers)
            self.order[raw] = len(self.order)
            self.word_rows[raw] = row
            self.store.inverse_table[row] = raw
            self._fixed_bytes[row] = raw
            # Keep byte rows distinct for one-letter words/descent.
            if len(raw) > 1:
                self.store.hash_map[raw] = row
                self.store.radix_trie.insert(raw, row)
            # The forms that hold the new one carry its part: their rows are
            # written again, and the basic percepts follow.
            if not chart:
                self._write_forms(carriers + [raw])
            if carriers:
                self.revision += 1
            self.basic.follow_forms(set(carriers) | {raw}, raw)
            self.retain_spelling(raw)
        return self.parts(raw)

    def admit_part(self, run):
        """Add a run of characters as a part. Every form held that contains
        it takes it and its row is written again. A part that exists, or a
        single character, changes nothing. Returns the forms that took it."""
        run = text_of(run) if isinstance(run, (bytes, bytearray)) else str(run)
        if len(run) < 2 or run in self.added:
            return ()
        atom = self._add_part(run)
        holders = self._holders([atom])
        self._write_forms(holders)
        self.basic.follow_forms(set(holders))
        self.revision += 1
        return tuple(holders)

    def part_between(self, string, word):
        """The part that tells a string from a word read in its place: the
        shortest run the string holds and the word does not."""
        return distinguishing_run(string, word, one_sided=True)

    def parts(self, raw):
        """The form's part rows and its witnessed nested wholes."""
        return (tuple(self.atoms[a] for a in self.words[raw]) +
                tuple(self.word_rows[part] for part, _lo, _hi in self.nested.get(raw, ())))

    def part_atoms(self, raw):
        atoms = set(self.words[raw])
        for part, _lo, _hi in self.nested.get(raw, ()):
            atoms.update(self.part_atoms(part))
        return atoms

    def spelling_row(self, rows):
        """The row of the stored form whose parts these store rows are: the
        form of the longest part among them, where its parts are exactly
        theirs. ``None`` where a row is no part or form of this catalog, or
        the parts are no stored form's."""
        atoms = self._row_atoms(rows)
        if not atoms:
            return None
        raw = bytes_of(max(atoms, key=lambda atom: len(atom[1]))[1])
        return self.word_rows[raw] if raw in self.word_rows and atoms == self.part_atoms(raw) else None

    def spelling(self, rows):
        root = self.spelling_row(rows)
        return None if root is None else self.store.bytes_for(root)

    def vocab_extras(self):
        return dict(atoms=self.atoms, words=self.words, word_rows=self.word_rows, added=self.added,
                    revision=self.revision, nested=self.nested,
                    holders={word: tuple(sorted(found)) for word, found in self.holders.items()},
                    inside={word: tuple(sorted(found)) for word, found in self.inside.items()})

    def _relink(self):
        """The links of every stored form, from the forms alone, for a
        vocabulary saved without them."""
        self.holders = {word: set() for word in self.words}
        self.inside = {word: set() for word in self.words}
        for word in self.words:
            for size in range(1, len(word)):
                for start in range(len(word) - size + 1):
                    run = word[start:start + size]
                    if run in self.holders:
                        self.inside[word].add(run)
                        self.holders[run].add(word)

    def load_vocab_extras(self, value):
        if value.get('given') or value.get('bits'):
            import warnings
            warnings.warn('this vocabulary was saved with coordinates given to its forms to tell their codes '
                          'apart; a stored form is now known by its row, and those codes are dropped')
        for name in ('atoms', 'words', 'word_rows', 'added', 'revision'):
            setattr(self, name, value[name])
        self.__dict__.pop('_by_byte', None)
        self.__dict__.pop('_registered_roots', None)
        if getattr(self, 'forms_table', None) is not None:
            self._row_spellings = None
            self._table_rows = {}
        self._codes = {}
        self.nested = value.get('nested', {})
        self._fixed_bytes = {row: bytes_of(atom[1]) for atom, row in self.atoms.items()}
        self._fixed_bytes.update({row: raw for raw, row in self.word_rows.items()})
        self._atom_rows, self._catalog = {}, {}
        if 'holders' in value and 'inside' in value:
            self.holders = {word: set(found) for word, found in value['holders'].items()}
            self.inside = {word: set(found) for word, found in value['inside'].items()}
        else:
            self._relink()
        self.order = {word: index for index, word in enumerate(self.words)}
        for word, row in self.word_rows.items():
            if row not in self.store.part_groups:
                self.retain_spelling(word)

    def audit(self):
        words = sorted(self.words)
        forms = {w: self.form(w) for w in words}
        postings = {}
        for word in words:
            for atom in self.words[word]:
                postings.setdefault(atom, set()).add(word)
        comparable = []
        for word in words:
            lists = sorted((postings[a] for a in self.words[word]), key=len)
            supersets = lists[0].intersection(*lists[1:])
            comparable.extend((word, other) for other in sorted(supersets) if other != word)
        # Forms may share a parts half: a form is known by its row. Reported, not an error.
        return dict(vocabulary=[text_of(w) for w in words], pair_dim=self.pair_dim,
            ones=self.ones,
            shared_codes=len(words)-len({tuple(v.tolist()) for v in forms.values()}),
            containment_pairs=[(text_of(a), text_of(b)) for a, b in comparable],
            containment_violations=sum(bool((forms[a] > forms[b]).any()) for a,b in comparable),
            reconstruction_errors=sum(self.spelling(self.parts(w)) != w for w in words), added=self.added)


class WordLexicon:
    """Host-side lexicon state owned by ``ConceptualSpace`` (moved off MTM):
    ``word_ties``.
    """

    def __init__(self):
        self.restored_names = None
        self.word_ties = None

    def state(self):
        return dict(version=3, word_ties=None if self.word_ties is None else self.word_ties.state())

    def restore(self, state, *, device=None):
        # v1/v2 stored an index derived from definitions. Preserve the names
        # until the next preparation, never the obsolete reservations.
        old = (state or {}).get('word_pool')
        self.restored_names = None if old is None else old['tensors']['words'].to(device=device).clone()
        held_ties = None if state is None else state.get('word_ties')
        if held_ties is None:
            self.word_ties = None
        else:
            from WordTies import WordTies
            self.word_ties = WordTies.restored(held_ties)


def read_units(identity, form_rows, surface, units, longest, chart, discard):
    """Read native word names, physical seats and their property witnesses together."""
    from WordSurfaces import bytes_at, reading_property_signatures
    lengths = (units[..., 1] - units[..., 0]).clamp_min(0)
    data, valid = bytes_at(surface, units, lengths > 0, longest)
    visible = (lengths > 0) & ((data != 0) | ~valid).all(-1)
    # PartSpace already resolved each complete chunk against this
    # inventory. Respect omissions even when the input held a known row.
    forms = torch.where(visible, form_rows, -1)
    words, seats = identity.read_forms(forms)
    properties = (torch.zeros_like(lengths) if chart is None else
                  reading_property_signatures(surface, units, chart, discard, latin1_text=False))
    return words, seats, forms, units, visible, properties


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
            seat = owner.symbol_seat(name)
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
