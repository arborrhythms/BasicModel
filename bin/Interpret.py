"""Unary word-to-object interpretation, with definitions in the common store."""

from ReadingIndex import steps as recorded_steps
import torch
from Layers import GrammarLayer, UnaryOperation
from Definitions import form_key
from Memory import NULL_CONCEPT


def preferred_ids(ids, orders, rows, scores):
    """Choose among each word's denotations for all streams' expectations."""
    live = ids >= 0
    valid = (rows >= 0) & (rows < scores.shape[1])
    padded = torch.nn.functional.pad(scores, (0, 1))
    values = padded[:, torch.where(valid, rows, scores.shape[1])]
    positive = live & (values > 0)
    eligible = live & (positive == positive.any(-1, keepdim=True))
    highest = orders.masked_fill(~eligible, torch.iinfo(orders.dtype).min).amax(-1, keepdim=True)
    eligible &= orders == highest
    first = eligible.int().argmax(-1, keepdim=True)
    usable = eligible & ~values.isnan()
    best = values.masked_fill(~usable, -torch.inf).amax(-1, keepdim=True)
    winner = ids.masked_fill(~(usable & (values == best)), torch.iinfo(ids.dtype).max).amin(-1)
    # Match the ordinary comparison when the first contender's score is NaN.
    first_id = ids.expand_as(values).gather(-1, first).squeeze(-1)
    return torch.where(values.gather(-1, first).squeeze(-1).isnan(), first_id, winner)


def positive_evidence(presence):
    """A native positive identification, before any conceptual pole operation."""
    return torch.stack((presence.clamp(0, 1), torch.zeros_like(presence)), -1)


def activate_code(atoms, presence, form_width, *, evidence):
    """One signless code, two independent positive evidence lanes.

    Identification presence belongs only to form. The dictionary's for block
    is the concept's signless context code; its two occurrences have their own
    magnitudes. In particular both never becomes neither.
    """
    if evidence.shape != (*atoms.shape[:-1], 2):
        raise ValueError('interpretation requires an aligned evidence pair')
    torch._assert_async((presence >= 0).all(), 'identification presence must be nonnegative')
    width = (atoms.shape[-1] - form_width) // 2
    code = atoms[..., form_width:form_width + width]
    return torch.cat((atoms[..., :form_width] * presence.unsqueeze(-1),
                      code * evidence[..., :1], code * evidence[..., 1:2]), -1)


def leaf_readings(language, actions, count, *, forced):
    """Read the two leaf decisions from the actual compose journal.

    A stack entry retains a leaf only until its first non-reading operation.
    The symbol and no-op are abstentions, so neither needs a grammar rule.
    """
    return _read_leaves(language, actions, count, forced=forced)[0]


def well_formed(language, actions, count, *, forced):
    """Whether every word left uninterpreted entered the tree as a literal:
    taken as an operand by a rule of the grammar. A word that no rule took
    stands alone, and the sentence is not well formed."""
    readings, stack = _read_leaves(language, actions, count, forced=forced)
    return not any(leaf is not None and readings[leaf] == 'no_op' for leaf in stack)


def _read_leaves(language, actions, count, *, forced):
    from ParseForest import native
    parse = native(actions)
    # The leaves a ``symbolize`` is above, each waiting for its ``interpret``.
    symbolized = set()
    if parse is not None:
        readings = ['symbol' if forced else 'no_op'] * count
        # Each journal edge reads its own child's stage. Sibling
        # operations may refer to the same leaf, so the aggregate result
        # for that word cannot also serve as a mutable operand.
        heads = {}
        for at in parse.visits:
            kind, local, word = parse.steps[at]
            if kind == 0:
                heads[at] = word, 'symbol' if forced else 'no_op'
                continue
            children = parse.operands[at]
            leaf, stage = heads[children[0]] if len(children) == 1 else (None, None)
            rule = (language._compose_binary_rules if kind == 1 else language._compose_unary_rules)[local]
            if rule.method_name == 'symbolize':
                if stage != 'no_op':
                    raise ValueError('symbolize requires an uninterpreted leaf')
                stage = 'symbolized'
            elif rule.method_name == 'interpret':
                if stage != 'symbolized':
                    raise ValueError('interpret requires a symbolized leaf')
                stage = 'symbol'
                if readings[leaf] != 'sign':
                    readings[leaf] = stage
            elif rule.method_name == 'sign':
                if stage != 'symbol':
                    raise ValueError('sign requires an interpreted leaf')
                readings[leaf] = 'sign'
                leaf, stage = None, None
            else:
                leaf, stage = None, None
            heads[at] = leaf, stage
        return tuple(readings), tuple(heads[root][0] for root in parse.roots)
    stack, readings, shifted = [], ['symbol' if forced else 'no_op'] * count, set()
    for kind, local, position in recorded_steps(actions):
        if kind < 0:
            break
        if kind == 0:
            if position in shifted or not 0 <= position < count:
                raise ValueError('a reading must shift each leaf exactly once')
            shifted.add(position)
            stack.append(position)
            continue
        if kind == 3:
            stack[-2:] = reversed(stack[-2:])
            continue
        rules = language._compose_binary_rules if kind == 1 else language._compose_unary_rules
        rule = rules[local]
        name = getattr(rule, 'method_name', None)
        arity = 2 if kind == 1 and name != 'bind' else 1
        at = max(0, position) if kind == 2 else 0
        if at:
            stack.append(stack.pop(-1-at))
        operands = stack[-arity:]
        del stack[-arity:]
        leaf = operands[0] if arity == 1 else None
        if name == 'symbolize':
            if leaf is None or readings[leaf] != 'no_op' or leaf in symbolized:
                raise ValueError('symbolize requires an uninterpreted leaf')
            symbolized.add(leaf)
        elif name == 'interpret':
            if leaf is None or readings[leaf] != 'no_op' or leaf not in symbolized:
                raise ValueError('interpret requires a symbolized leaf')
            readings[leaf] = 'symbol'
        elif name == 'sign':
            if leaf is None or readings[leaf] != 'symbol':
                raise ValueError('sign requires an interpreted leaf')
            readings[leaf] = 'sign'
            leaf = None
        else:
            leaf = None
        stack.append(leaf)
        if at:
            stack.insert(len(stack)-1-at, stack.pop())
    if len(shifted) != count or forced and any(value == 'no_op' for value in readings):
        raise ValueError('every forced reading leaf must be a sign or a symbol')
    return tuple(readings), tuple(stack)


class SilenceLayer(GrammarLayer):
    """S -> NULL: the sentence whose read gives no well-formed formula.

    In no grammar file and chosen by nothing: the closing applies it where
    a sentence's trees did not reduce to one. Its row holds no word and no
    concept, and what it puts back is NULL at every place.
    """
    rule_name = 'silence'
    arity = 0
    space_role = 'SS'
    invertible = True
    mandatory = False

    def __init__(self, nInput=0, nOutput=0):
        super().__init__(nInput=nInput, nOutput=nOutput)

    def forward(self, like):
        """The empty sentence: NULL in the shape of ``like``."""
        return torch.zeros_like(like)

    compose = forward

    def reverse(self, like):
        """NULL put back at every place of ``like``."""
        return torch.zeros_like(like)

    @staticmethod
    def silent(depths, active):
        """The rows whose closing published no tree: depth below zero."""
        return active & (depths < 0)

    @staticmethod
    @torch.no_grad()
    def write_masked(store, silent):
        """Append NULL occurrences in lane order, without reading the name floor."""
        return SilenceLayer._append(store, silent[:, None], None)

    @staticmethod
    @torch.no_grad()
    def write_packed(store, slots, depth, active, partial):
        """Publish the resident points of the closing, oldest operand first.

        Slots are newest first. A partial forest keeps its operands, a
        silent lane takes one NULL row, and an absent lane takes no name.
        The last point of each sequence supplies its head.
        """
        count = torch.where(depth < 0, partial.clamp_min(1), depth)
        index = torch.arange(slots.size(1), device=slots.device)
        keep = active[:, None] & (index < count[:, None])
        silence = (depth < 0) & (partial == 0)
        points = torch.where(silence[:, None, None], 0., slots)
        from Meaning import require_sentence_tensor
        require_sentence_tensor(~active | (count <= slots.size(1)),
                                'sentence exceeds its resident slot bound', OverflowError)
        return SilenceLayer._append(store, keep.flip(1), points.flip(1))

    @staticmethod
    def _append(store, keep, points):
        from Meaning import require_sentence_tensor
        from RowTime import HORIZON
        obs_valid = store._append_cache_state()
        counts = keep.long().sum(1)
        names = store.names_issued + counts.cumsum(0)
        count = counts.sum()
        room = store.count + count <= store.capacity
        clock = store.names_issued + count <= HORIZON
        require_sentence_tensor(room, 'LTM0 construction capacity exhausted', OverflowError)
        require_sentence_tensor(clock, 'an occurrence time must fit the declared time ladder')
        valid = room & clock
        # Wrap padding only. Destinations are unique even with a full
        # store and a zero-length append. No dynamic slice or scalar index.
        width = min(keep.numel(), store.capacity)
        step = torch.arange(width, device=keep.device)
        seats = (store.count + step) % max(1, store.capacity)
        if points is not None:
            position = torch.arange(keep.numel(), device=keep.device)
            order = torch.where(keep.flatten(), position, position + keep.numel()).argsort()[:width]
            packed = points.flatten(0, 1).index_select(0, order).to(store.slots)
            finite = (packed.isfinite().all(1) | (step >= count)).all()
            require_sentence_tensor(finite, 'non-finite packed idea', FloatingPointError)
            valid = valid & finite
        live = valid & (step < count)
        def write(column, fill):
            rows = column.index_select(0, seats)
            gate = live.reshape(-1, *([1] * (column.ndim - 1)))
            column.index_copy_(0, seats, torch.where(gate, fill, rows))
        write(store.slots, 0. if points is None else packed)
        write(store.trust, 0.)
        ref_key = (store.referent.device, store.referent.dtype)
        empty_ref = store.__dict__.get('_empty_referent')
        if empty_ref is None or (empty_ref.device, empty_ref.dtype) != ref_key:
            empty_ref = store.referent.new_tensor([0, -1])
            store.__dict__['_empty_referent'] = empty_ref
        write(store.referent, empty_ref)
        write(store.activity, store.activity_config.default)
        write(store.row_names, store.names_issued + step + 1)
        if hasattr(store, 'tree_links'):
            write(store.tree_links, 0)
            write(store.tree_bands, 0.)
        if store.episodic_capacity:
            write(store.episodic_concepts, -1)
            write(store.episodic_values, 0.)
        added = torch.where(valid, count, 0)
        store.names_issued.add_(added)
        store.count.add_(added)
        if obs_valid:
            if points is not None:
                # These unbound observations have no referent or episode.
                support = ((packed >= .3) & live[:, None]).float()
                store._coordinate_counts[0].add_(support.sum(0))
                store._coordinate_joint[0].add_(support.T @ support)
            store._observation_revision = store._idea_revision
        return torch.where(valid & (counts > 0), -names - 2, -1)

    @staticmethod
    def write(store, like):
        """The silent sentence's row: no word, no concept, no trust; it
        carries only the present's stamp."""
        return store.append_idea(torch.zeros_like(like), trust=0.)


class SignLayer(UnaryOperation):
    """Keep the lexical carrier for generation. The kept site opens the percept."""
    rule_name = 'sign'
    space_role = 'SS'
    invertible = True
    mandatory = False

    def __init__(self, nInput=0, nOutput=0):
        super().__init__(nInput=nInput, nOutput=nOutput)

    def forward(self, word):
        return word

    compose = forward

    def reverse(self, word):
        return word


class Symbol(tuple):
    """What ``symbolize`` finds: the symbol that holds ``source``, as the
    concepts tied through it (a word and its objects, each reading the
    other through its column) and the one it was reached from."""
    __slots__ = ()

    def __new__(cls, source, concepts):
        return super().__new__(cls, (int(source), tuple(int(c) for c in concepts)))

    source = property(lambda self: self[0])
    concepts = property(lambda self: self[1])


class SymbolizeLayer(UnaryOperation):
    """A concept's symbol (the book's symbolization, from a concept to its
    reference). The symbol is the concept's pass-through: the node holds
    what is under it, and ``interpret`` above it reads the other concept
    the symbol holds."""
    rule_name = 'symbolize'
    space_role = 'SS'
    invertible = True
    mandatory = False

    def __init__(self, nInput=0, nOutput=0):
        super().__init__(nInput=nInput, nOutput=nOutput)

    def forward(self, concept):
        return concept

    compose = forward

    def reverse(self, symbol):
        return symbol


class InterpretLayer(UnaryOperation):
    rule_name = 'interpret'
    space_role = 'SS'
    invertible = True
    mandatory = True

    def __init__(self, nInput=0, nOutput=0, conceptualSpace=None):
        super().__init__(nInput=nInput, nOutput=nOutput)
        object.__setattr__(self, '_conceptual_space', conceptualSpace)
        self._description_revision = 0

    @property
    def owner(self):
        if self._conceptual_space is None:
            raise RuntimeError('interpret requires its shared ConceptualSpace')
        return self._conceptual_space

    def objectless(self):
        """Each admitted word that names no object, with its description
        (its forms, parts and wholes): no concept reads it and is read by
        it (:meth:`Layers.ConceptStore.mutual`)."""
        from Spaces import _concept_alloc_of
        alloc, index = _concept_alloc_of(self.owner), self.owner.definitions
        named = index.word_ids
        return {word: value for word, value in alloc.word_descriptions.items()
                if word not in named and word in alloc.concepts and word not in alloc.retired}

    def no_object(self, word):
        """An admitted word with no object: read, it stands for itself."""
        return int(word) in self.objectless()

    def _word(self, word):
        """``word`` as an int, refused where it is no admitted word:
        interpret reads words only."""
        word, alloc = int(word), self.owner._concept_allocator
        if word not in alloc.word_descriptions and 'word' not in alloc.symbol_types.get(word, ()):
            raise ValueError(f'interpret reads words only: {word} is no admitted word')
        return word

    def _described(self):
        """A word's description changed: the index reads it again."""
        self._description_revision += 1
        self.owner.definitions.touch()

    def word_for_form(self, form):
        """Read an admitted form, including one with no object yet."""
        form = form_key(form)
        word = self.owner.definitions.word(form=form)
        if word is not None:
            return word
        return next((word for word, value in self.objectless().items()
                     if form in value['forms']), None)

    def lexical_identities(self):
        """The current object meanings and objectless forms that can emit."""
        return tuple(dict.fromkeys((*self.owner.definitions.object_ids, *self.objectless())))

    def symbolize(self, concept):
        """The symbol that holds ``concept``: the concepts that it reads and
        that read it, each through its column, and itself. A word's are its
        objects and an object's are its words; a concept tied to none is
        alone in its symbol."""
        concept, index = int(concept), self.owner.definitions
        tied = index.objects(concept) if concept in index.word_ids else index.words(concept)
        return Symbol(concept, (concept, *tied))

    def interpret(self, symbol, *, batch=0, order=None):
        """The concept ``symbol`` holds other than the one it was reached
        from: a word's expected object (:meth:`preferred_objects`), an
        object's word (the one it is said by where it has several). The
        source itself where the symbol holds it alone, and ``None`` where
        several remain."""
        others = tuple(c for c in symbol.concepts if c != symbol.source)
        if not others:
            return symbol.source
        if symbol.source in self.owner.definitions.word_ids:
            others = self.preferred_objects(others, batch=batch, order=order)
        else:
            from PerceptCollections import said_by
            others = said_by(self.owner, symbol.source, others)
        return others[0] if len(others) == 1 else None

    def denotations(self, word):
        """All admitted objects of the word, without discarding lower orders."""
        return self.owner.definitions.objects(int(word))

    def preferred(self, word, *, batch=0, order=None):
        return self.preferred_objects(self.denotations(word), batch=batch, order=order)

    def preferred_objects(self, candidates, *, batch=0, order=None):
        """Choose within the highest expected order, or the highest order."""
        cs = self.owner
        candidates = tuple(candidates) if candidates is not None else ()
        if len(candidates) <= 1:
            return candidates
        if order is not None:
            matching = tuple(cid for cid in candidates if cs._concept_source_order(cid) == int(order))
            candidates = matching or candidates
            if len(candidates) == 1:
                return candidates
        scores = InterpretLayer._expected_objects(self, batch)
        if scores is None:
            return (max(candidates, key=lambda cid: (cs._concept_source_order(cid), -cid)),)
        return (int(InterpretLayer._preferred_id(self, candidates, scores)),)

    def _expected_objects(self, batch):
        expected = getattr(self.owner, '_expected_knowing', None)
        if (batch is None or not torch.is_tensor(expected) or not 0 <= batch < len(expected)
                or not expected.shape[1]):
            return None
        return expected[batch, :, 0].detach()

    def _preferred_id(self, candidates, scores):
        """Choose an object by positive expectation, order, score, then smallest ID."""
        cs = self.owner
        ids = torch.tensor(candidates, dtype=torch.long, device=scores.device)
        orders = ids.new_tensor([cs._concept_source_order(cid) for cid in candidates])
        rows = [cs._concept_row_of(cid) for cid in candidates]
        rows = ids.new_tensor([r if r is not None and 0 <= r < len(scores) else -1 for r in rows])
        return preferred_ids(ids[None], orders[None], rows[None], scores[None])[0, 0]

    def denoted_ids(self, ids, *, batch=0):
        """Resolve a field's word references in the current stream's expected context."""
        cs = self.owner
        words, objects, seats, alternatives = cs.definitions.object_table(ids.device)
        if not len(words):
            return ids
        if alternatives:
            scores = self._expected_objects(batch)
            if scores is None:
                chosen = ids.new_tensor([self.preferred_objects(group, batch=batch)[0] for group in alternatives])
            else:
                chosen = torch.stack([self._preferred_id(group, scores) for group in alternatives])
            objects = objects.index_copy(0, seats, chosen.to(objects))
        at = torch.searchsorted(words, ids.contiguous()).clamp_max(len(words) - 1)
        return torch.where(words[at] == ids, objects[at], ids)

    def lexical_form(self, identity):
        if self.no_object(identity):
            value = self.objectless()[int(identity)]
        elif int(identity) in self.owner.definitions.word_ids:
            value = self.owner.definitions.description(int(identity))
        else:
            words = self.owner.definitions.words(int(identity))
            from PerceptCollections import said_by
            words = said_by(self.owner, identity, words)
            if len(words) != 1:
                return None
            value = self.owner.definitions.description(words[0])
        forms = value['forms']
        return forms[0] if len(forms) == 1 else None

    def spelling_seats(self, seats):
        """Follow each live object's emitting word. Direct word seats spell themselves."""
        cached = self.__dict__.get('_spelling_seats')
        if torch.compiler.is_compiling() and cached is not None:
            _, objects, words = cached
            if objects.device != seats.device:
                objects, words = objects.to(seats.device), words.to(seats.device)
        else:
            cs = self.owner
            defined = cs.definitions
            # Different words can denote one object. Percept collections can
            # choose among them by their current ties, even without a new DEF.
            # Only the compact list of defined objects needs such a decision.
            pairs = []
            words = cs._word_definition_ids()
            for obj in defined.bound_objects():
                if obj in words:
                    continue
                row = cs._concept_row_of(obj)
                if row is not None:
                    word = cs.word_concept_of_object(obj)
                    word_row = None if word is None else cs._concept_row_of(word)
                    pairs.append((row, -1 if word_row is None else word_row))
            signature = tuple(sorted(pairs))
            if cached is None or cached[0] != signature or cached[1].device != seats.device:
                # Trailing large sentinels keep objects[:-1] sorted for searchsorted
                # while keeping a fixed preallocated shape on device.
                cap = max(32, len(signature) + 2, int(cs.nVectors) + 2)
                pad_n = cap - 1 - len(signature)
                sentinel = 1 << 60
                # Upload only live pairs. Build the fixed search tail on device.
                table = torch.tensor([(-1, -1), *signature], device='cpu', dtype=seats.dtype)
                table = table.T.contiguous().to(seats.device, non_blocking=True)
                objects = torch.nn.functional.pad(table[0], (0, pad_n), value=sentinel)
                words = torch.nn.functional.pad(table[1], (0, pad_n), value=-1)
                cached = signature, objects, words
                self.__dict__['_spelling_seats'] = cached
            _, objects, words = cached
        at = torch.searchsorted(objects[:-1], seats.contiguous())
        return torch.where((seats >= 0) & (objects[at] == seats), words[at], seats)

    def recognized_objects(self, field, *, batch=0, position=None):
        """Read a percept's fully present classes, without a word or code search."""
        ids = field.concept_ids if field.concept_ids.ndim == 1 else field.concept_ids[:, batch]
        evidence = field.evidence[:, batch, :, 0]
        presence = evidence.amax(-1) if position is None else evidence[:, position]
        objects = self.owner.definitions.object_ids
        return tuple(int(cid) for cid, value in zip(ids.tolist(), presence.detach())
                     if cid in objects and float(value) >= 1. and self.lexical_form(cid) is not None)

    def lexical_atoms(self, rows, atoms, *, word_ids=None, stream=None):
        """Read a higher-order object's word form into an ephemeral lexical view.

        Concept rows keep only their own meaning. An observed word may name
        the chosen form explicitly; a free read requires its unique mapping.
        Order-zero percept collections retain their own native coordinates.
        """
        owner = self.owner
        derived = getattr(owner.similarity_codebook, 'mereology', None)
        if derived is None:
            return atoms
        def form_row(row, observed):
            if row < 0 or owner._row_order(row) <= 0:
                return None
            if observed is None:
                identity = owner.concept_id_at_row(row)
                candidates = () if identity is None else owner.definitions.words(identity)
                if len(candidates) != 1:
                    return None
                observed = candidates[0]
            return owner._concept_row_of(observed) if observed > 0 else None

        width = derived.percept_event_width
        if isinstance(rows, int) and (word_ids is None or isinstance(word_ids, int)):
            # The grammar has already resolved both references for this leaf.
            if atoms.ndim != 1:
                raise ValueError('lexical rows must align with their atom bank')
            row = form_row(rows, word_ids)
            if row is None:
                return atoms
            form = owner.similarity_codebook.lookup_rows(row, stream=0 if stream is None else stream)
            return torch.cat((form[:width], atoms[width:]))
        rows = torch.as_tensor(rows, device=atoms.device, dtype=torch.long)
        if tuple(rows.shape) != tuple(atoms.shape[:-1]):
            raise ValueError('lexical rows must align with their atom bank')
        if word_ids is not None and tuple(word_ids.shape) != tuple(rows.shape):
            raise ValueError('observed lexical identities must align with their rows')
        if word_ids is not None:
            # The observed lexical identity names the word directly. Its
            # coordinates are read only for a seated object above order zero.
            from Meaning import require_sentence_tensor
            require_sentence_tensor((rows < owner.nVectors).all(),
                                    'concept row is outside the constructed inventory', IndexError)
            words = word_ids.to(rows)
            word_rows = owner._concept_allocator.layer(0).concept_rows(words)
            mapped = torch.where((rows >= owner._order_caps()[0]) & (words > 0), word_rows, -1)
        else:
            # A free read can use only an unambiguous name of this object.
            mapped = [form_row(row, None) for row in rows.detach().reshape(-1).tolist()]
            mapped = rows.new_tensor([-1 if row is None else row for row in mapped]).reshape_as(rows)
        if not torch.compiler.is_compiling() and not bool((mapped >= 0).any()):
            return atoms
        options = (dict(streams=True) if rows.ndim > 1 and stream is None else
                   {} if stream is None else dict(stream=stream))
        forms = owner.similarity_codebook.lookup_rows(mapped.clamp_min(0), **options)
        form = torch.where((mapped >= 0)[..., None], forms[..., :width], atoms[..., :width])
        return torch.cat((form, atoms[..., width:]), -1)

    def _preflight(self, *, inventory=True):
        from Spaces import _concept_alloc_of
        alloc = _concept_alloc_of(self.owner)
        store = alloc.parts
        needed = 3 if inventory else 1  # handles, which relations share
        if (len(store) >= store.capacity
                or alloc.next_id + needed > store.capacity):
            raise RuntimeError('definition store capacity exhausted; no word was admitted')
        if inventory:
            self.owner._preflight_concept_row(0)

    def lookup_word(self, parts, wholes, *, form=None, word_reading=False, reading=None):
        """Observe a native form and return its existing name, if any.

        Legacy readers can still pass their occurrence metadata. Neither
        an occurrence nor a sequence of them can declare a word.
        """
        word, _ = self.observe_form(parts, wholes, form=form)
        return word

    def observe_form(self, parts, wholes, *, form=None):
        """Return the existing word and the sensory row of this observation."""
        cs = self.owner
        # A lookup must never declare the missing spelling. The stem
        # counts its occurrence once, regardless of the number of looks.
        ps = getattr(getattr(cs, '_model', None), 'perceptualSpace', None)
        identity = getattr(getattr(ps, 'percept_store', None), 'identity', None)
        if identity is not None and isinstance(form, (str, bytes)):
            from WordIdentity import bytes_of
            raw = bytes_of(form) if isinstance(form, str) else form
            if raw not in identity.word_rows:
                return cs.definitions.word(unit=tuple(parts), form=form_key(form)), None
        word, parts, wholes, _, _ = self._resolve_form(parts, wholes, form)
        basic = getattr(cs, 'basic_percepts', None)
        if basic is None or not parts or getattr(cs, '_online_learning_frozen', False):
            return word, None
        return word, basic.reserve(parts, wholes)

    def _resolve_form(self, parts, wholes, form):
        """Resolve native identity and definitions without allocating a symbol."""
        cs = self.owner
        index = cs.definitions
        parts = tuple(map(int, parts))
        wholes = (int(wholes),) if isinstance(wholes, int) else tuple(map(int, wholes or ()))
        if getattr(cs, '_online_learning_frozen', False):
            known = index.word(unit=parts, form=form)
            if known is None:
                known = next((cid for cid, value in self.objectless().items()
                    if parts in value['parts'] or (form is not None and form_key(form) in value['forms'])), None)
            return known, parts, wholes, form_key(form), None
        model = getattr(cs, '_model', None)
        ps = getattr(model, 'perceptualSpace', None)
        native = getattr(ps, 'percept_store', None)
        identity = getattr(native, 'identity', None)
        identity_key = None
        if identity is not None and form is None and parts:
            native_rows = set(identity.atoms.values()) | set(identity.word_rows.values())
            if all(part in native_rows for part in parts):
                # The stored form whose code the parts make; a code that is
                # no stored form has no spelling and is fused as parts.
                form = identity.spelling(parts)
        if identity is not None and isinstance(form, (str, bytes)):
            from WordIdentity import bytes_of
            raw = bytes_of(form) if isinstance(form, str) else form
            parts = identity.admit(raw)
            self._sync_identity(identity)
            identity_key = identity.definition_key(raw)
        elif native is not None:
            parts = tuple(ps.fuse_parts(parts))
        form = form_key(form)
        word = index.word(unit=parts, form=form, identity=identity_key)
        objectless = self.objectless()
        for cid, value in objectless.items():
            if parts in value['parts'] or (form is not None and form in value['forms']):
                word = cid
                break
        return word, parts, wholes, form, identity_key

    def declare_word(self, parts, wholes, *, form=None, word_reading=False):
        """Declare an explicitly supplied lexical symbol or alternative decomposition."""
        from Spaces import _concept_alloc_of
        cs = self.owner
        word, parts, wholes, form, identity_key = self._resolve_form(parts, wholes, form)
        if getattr(cs, '_online_learning_frozen', False):
            return word
        alloc, index = _concept_alloc_of(cs), cs.definitions
        ps = getattr(getattr(cs, '_model', None), 'perceptualSpace', None)
        native = getattr(ps, 'percept_store', None)
        if word is not None:
            if form is not None:
                cs.bind_word_concept(form, word)
            definition = index.description(word) or self.objectless()[word]
            previous = definition['parts']
            if any(tuple(ps.fuse_parts(p) if native is not None else p) == parts for p in previous):
                return word
            # Different parts, unlike moving property evidence, are an
            # alternative witnessed definition of this word's object.
            obj = index.deref(word)
            try:
                cs._preflight_concept_row(0)
            except RuntimeError:
                if not word_reading:
                    raise
                # An optional new decomposition cannot evict a known
                # word or partially amend its admitted definition.
                drops = cs.__dict__.setdefault('_concept_admission_drops', {})
                reason = 'word alternative'
                drops[reason] = drops.get(reason, 0) + 1
                return word
            cs._populate_concept_weights(obj if obj is not None else word,
                witness=(parts, wholes), word_reading=True)
            for part in parts:
                cs.add_part(word, part)
            for whole in wholes:
                cs.add_whole(word, whole)
            value = dict(definition, parts=tuple(previous) + (parts,),
                         wholes=tuple(dict.fromkeys((*definition['wholes'], *wholes))))
            alloc.word_descriptions[word] = value
            self._described()
            return word
        # In the discovering field a word takes no row beyond its own: it
        # never allocates a competing concept row for the same unit.
        discovering = word_reading and cs._promotion_enabled and cs._sparse_active()
        if discovering and getattr(ps, '_forward_input', None):
            # An empty field has no object knowledge from which to discover
            # a case. Temporary reading forcing then admits the definition
            # normally. Existing word objects do not turn that admission into
            # native discovery: identify them through the definition table.
            # A field with witnessed objects still owns its case rows, so a
            # word cannot occupy a competing row before its unit recurs.
            lexical = set(index.word_ids) | set(index.object_ids) | set(self.objectless())
            discovering = any(cs.concept_id_at_row(row) not in lexical
                              for row in cs._witnessed_rows())
        if discovering:
            try:
                self._preflight(inventory=False)
                cs._preflight_concept_row(0, context='word admission')
            except RuntimeError:
                return None
        else:
            try:
                self._preflight()
            except RuntimeError:
                if word_reading:
                    return None
                raise
        # The form owns a row and no object: nothing reads it, and it reads
        # nothing, until something is said of its object (:meth:`define`).
        word = alloc.new_concept()
        alloc.symbol_types.setdefault(word, set()).add('word')
        for part in parts:
            cs.add_part(word, part)
        for whole in wholes:
            cs.add_whole(word, whole)
        alloc.singletons.add(word)
        cs._populate_concept_weights(word, witness=(parts, wholes), word_reading=True)
        cs._csw_concept_row(0, word)
        alloc.word_descriptions[word] = dict(forms=() if form is None else (form,), parts=(parts,), wholes=wholes)
        cs.similarity_codebook.trust.remember(word, cs.similarity_codebook.lookup_rows(cs._concept_row_of(word)))
        self._described()
        if form is not None:
            cs.bind_word_concept(form, word)
        # The word is found again by its identity (``Definitions.word`` reads
        # the identity alone where one is given), discovered or not.
        if identity_key is not None:
            alloc.word_descriptions[word]['identity_key'] = identity_key
            self._described()
        return word

    def _sync_identity(self, identity):
        """A collision extends the existing word's parts without changing its row."""
        from Spaces import _concept_alloc_of
        if getattr(self, '_identity_revision', -1) == identity.revision:
            return
        from WordIdentity import bytes_of
        cs, index = self.owner, self.owner.definitions
        alloc = _concept_alloc_of(cs)
        for word, old in tuple(self.objectless().items()):
            if not old['forms']:
                continue
            raw = old['forms'][0]
            raw = bytes_of(raw) if isinstance(raw, str) else raw
            if raw not in identity.words:
                continue
            parts = identity.parts(raw)
            alloc.word_descriptions[word] = dict(old, parts=(parts,), identity_key=identity.definition_key(raw))
            self._described()
            for part in parts:
                cs.add_part(word, part)
            cs._populate_concept_weights(word, witness=(parts, old['wholes']), word_reading=True, coactive=True)
        for word in tuple(index.word_ids):
            old = index.description(word)
            if not old or not old['forms']:
                continue
            raw = old['forms'][0]
            raw = bytes_of(raw) if isinstance(raw, str) else raw
            if raw not in identity.words:
                continue
            parts = identity.parts(raw)
            value = dict(old, parts=(parts,), identity_key=identity.definition_key(raw))
            for part in parts:
                cs.add_part(word, part)
            for obj in index.objects(word):
                cs._populate_concept_weights(obj, witness=(parts, old['wholes']), word_reading=True, coactive=True)
            alloc.word_descriptions[word] = value
            self._described()
        index.rebuild()
        self._identity_revision = identity.revision

    @torch.no_grad()
    def define(self, word, obj, *, description=None):
        """The sole writer of "word names object": the two read each other,
        each stating an entry on the other's column
        (:meth:`Layers.ConceptStore.state`, which raises the reader above
        what it reads, so that the reading goes through its ladder). The
        entries are given no value: each begins as any new entry does and is
        learned. Returns whether the two now read each other: not where an
        order has no row left for the raising or a full list at the top
        order refused a statement (each counted as a dropped definition),
        or the model is frozen."""
        from Spaces import _concept_alloc_of, ConceptRowCapacityError
        cs, word, obj = self.owner, int(word), int(obj)
        if NULL_CONCEPT in (word, obj):
            raise ValueError('the null-concept cannot define or be defined by a word')
        alloc, index = _concept_alloc_of(cs), cs.definitions
        if 'word' in alloc.symbol_types.get(obj, ()) or obj in alloc.word_descriptions:
            raise ValueError('a definition cannot name a word as its object')
        if word == obj or any(cid not in alloc.concepts or cid in alloc.retired for cid in (word, obj)):
            raise ValueError('definition requires distinct, live native identities')
        if None in (cs._concept_row_of(word), cs._concept_row_of(obj)):
            raise ValueError('definition requires two seated concepts')
        if getattr(cs, '_online_learning_frozen', False):
            return obj in index.objects(word)
        description = description or alloc.word_descriptions.get(word) or index.description(word)
        if description is None:
            description = dict(forms=(), parts=(tuple(cs.concept_parts(word)),),
                               wholes=tuple(cs.concept_wholes(word)))
        alloc.word_descriptions[word] = description
        alloc.symbol_types.setdefault(word, set()).add('word')
        alloc.symbol_types.setdefault(obj, set()).add('object')
        self._described()
        try:
            tied = cs.read_each_other(word, obj)
        except ConceptRowCapacityError:
            tied = False
        if not tied:
            drops = cs.__dict__.setdefault('_concept_admission_drops', {})
            drops['definition'] = drops.get('definition', 0) + 1
        return tied

    def compose(self, value, **interpretation):
        """The field chooser supplies its resolved row. A direct read uses the word API."""
        if torch.is_tensor(value) and not interpretation:
            return value
        return self.forward(value, **interpretation)

    def activate(self, atoms, presence, *, evidence):
        """Identify the form and carry both conceptual magnitudes intact."""
        bank = getattr(self.owner, 'similarity_codebook', None)
        derived = getattr(bank, 'mereology', None)
        width = atoms.shape[-1] if derived is None else derived.percept_event_width
        return activate_code(atoms, presence, width, evidence=evidence)

    def bind(self, value, *, identity, scope, candidate_ids, candidate_values,
             candidate_relations, available, associations, mode, active, witness=False):
        """Bind backward, or offer mint and forward to the ordinary chooser.

        Zero is the temporary open-reference marker (never a durable ID).
        Minus one requests admission at the kept closing. No word class,
        allocation, local softmax or random draw participates in this read.
        """
        from ClauseScope import ClauseScope
        matches = candidate_ids == identity[..., None]
        if associations is not None and associations.numel():
            source = identity[..., None] == associations[:, 0]
            target = candidate_ids[..., None] == associations[:, 1]
            matches = matches | (source[..., None, :] & target).any(-1)
        # A composed phrase, selected individual, or already-open operand
        # retains the binding its own operation made.
        explicit = mode in ('bind', 'pronoun')
        eligible = active & (identity > 0) & (scope.bitwise_and(
            ClauseScope.LOCAL | ClauseScope.DETERMINED) == 0)
        if explicit or mode == 'mint':
            eligible = active
        available = available & eligible[..., None]
        found = (available & matches).any(-1)
        # Identity is evidence for the shared scorer, never a decision to
        # bind. Slots and masks agree in eager and compiled execution.
        options = [(candidate_values[:, :, i], candidate_ids[:, :, i],
                    candidate_relations[:, :, i], available[:, :, i] & (mode != 'mint'), found)
                   for i in range(candidate_ids.shape[-1])]
        options.append((value, torch.full_like(identity, -1),
                        torch.zeros_like(active), eligible & (not explicit), found))
        options.append((value, torch.zeros_like(identity), torch.zeros_like(active),
                        eligible & (mode != 'mint') &
                        (~available.any(-1) if explicit else torch.ones_like(active)), found))
        options.append((value, identity, scope.bitwise_and(1) != 0, active & ~eligible, found))
        if witness:
            # Record the actual source branch, even when its address equals
            # the input's. Comparing addresses cannot recover this choice.
            options = [(*option, torch.full_like(active, i < candidate_ids.shape[-1]))
                       for i, option in enumerate(options)]
        return options

    def forward(self, word, *, order=None, occurrence=None, selected=None, batch=0,
                object_atoms=None, presence=None, evidence=None, binding=None):
        """A word's object: the one concept that the word reads and that
        reads the word, each through its column (the expected one where
        there are several, :meth:`preferred_objects`); ``None`` where the
        graph has none. The tensor face activates the atoms of the site's
        concept that its caller resolved (a word with no object stands for
        itself: its own atoms)."""
        if binding is not None:
            return self.bind(word, **binding)
        if torch.is_tensor(word):
            if object_atoms is None or presence is None or evidence is None:
                raise ValueError('interpret tensor face requires the resolved object bank')
            width = object_atoms.shape[-1]
            return torch.cat((self.activate(object_atoms, presence,
                                           evidence=evidence), word[..., width:]), -1)
        from Spaces import _concept_alloc_of
        cs, word = self.owner, self._word(word)
        if selected is not None:
            obj = cs.definitions.deref(word, selected=selected)
        else:
            if not self.denotations(word):
                return None
            obj = self.interpret(self.symbolize(word), batch=batch, order=order)
            if obj is None:
                return None
        if getattr(cs, '_online_learning_frozen', False):
            return obj
        if occurrence is not None:
            alloc = _concept_alloc_of(cs)
            seen = alloc.testimony_seen.setdefault(obj, set())
            token = tuple(occurrence)
            current = alloc.testimony_current.setdefault(obj, set())
            if token not in current:
                current.add(token)
                if len(seen) < 2:
                    seen.add(token)
        return obj

    def referent(self, word, *, batch=0):
        """A word's object without learning or opening a token; ``None``
        where the graph gives it none."""
        objects = self.preferred(self._word(word), batch=batch)
        return objects[0] if objects else None

    def sentence_referents(self, words):
        """Each word's object on each page by its own expected objects; an
        id that is no word with an object is kept as it is."""
        defined = self.owner.definitions
        keys, objects, seats, alternatives = defined.object_table(words.device)
        if alternatives:
            _, all_objects = defined.word_objects(words.device)
            ids = all_objects.index_select(0, seats)
            width = ids.shape[1]
            orders = words.new_tensor([[self.owner._concept_source_order(i) for i in group]
                                       + [-1] * (width - len(group)) for group in alternatives])
            rows = self.owner._concept_allocator.layer(0).concept_rows(ids)
            expected = getattr(self.owner, '_expected_knowing', None)
            if torch.is_tensor(expected) and expected.shape[1]:
                scores = expected[:len(words), :, 0].detach().to(words.device)
                scores = torch.nn.functional.pad(scores, (0, 0, 0, len(words) - len(scores)))
            else:
                scores = torch.zeros((len(words), 0), device=words.device)
            chosen = preferred_ids(ids, orders, rows, scores)
            table = objects.expand(len(words), -1).index_copy(1, seats, chosen)
            at = torch.searchsorted(keys, words.contiguous()).clamp_max(len(keys) - 1)
            return torch.where(keys[at] == words, table.gather(1, at), words)
        if len(keys):
            at = torch.searchsorted(keys, words.contiguous()).clamp_max(len(keys) - 1)
            return torch.where(keys[at] == words, objects[at], words)
        return words

    def sentence_objects(self, words):
        """Each word's object, its row and its order; ``-1`` in all three
        where the word has none (a word is never its own object)."""
        from WordIdentity import basic_word_rows
        cs = self.owner
        alloc = cs._concept_allocator
        if self.mandatory:
            referents = self.sentence_referents(words)
            objects = torch.where(referents != words, referents, -1)
        else:
            objects = words
        matrix = alloc.layer(0)
        seats = matrix.concept_rows(objects)
        if not self.mandatory:
            from Meaning import require_sentence_tensor
            require_sentence_tensor(((words < 0) | (seats >= 0)).all(), 'an identified word has no conceptual row')
        # Seated concepts take the order of their physical block. A seated
        # relation instead takes the order of its denotation, and an old
        # occurrence name can refer back into the store.
        source_order = alloc.order_from_row
        if (getattr(source_order, '__self__', None) is cs and
                getattr(source_order, '__func__', None) is not None and
                source_order.__func__ is getattr(type(cs), '_seated_concept_order', None)):
            from RoundTensors import row_table
            caps = row_table(self, 'order_caps', cs._order_caps(), seats.device, seats.dtype)
            orders = torch.where(seats >= 0, torch.bucketize(seats, caps.cumsum(0)[:-1], right=True), -1)
            # Intersect the live handle mask with this sentence before crossing
            # to the recursive Python denotation resolver. No device unique or
            # variable-length boolean gather, and no download of the inventory.
            keys = sorted(key[1] for key in matrix._tensor_rows
                          if isinstance(key, tuple) and key[0] == 'concept')
            if not keys:
                return objects, seats, orders
            names = row_table(self, 'relation_keys', keys, objects.device)
            missing = row_table(self, 'unseated_names', [n not in alloc.concepts for n in keys],
                                objects.device, torch.bool)
            handles = alloc.parts.handle_mask()
            if handles.numel():
                inside = (names > 0) & (names < handles.numel())
                missing = missing | (inside & handles[names.clamp(0, handles.numel() - 1)])
            requested = basic_word_rows(objects, names, torch.where(missing, names, -1))
        else:
            requested = torch.where(seats >= 0, objects, -1)
            orders = torch.full_like(objects, -1)
        host = sorted(set(requested.flatten().tolist()) - {-1})
        if not host:
            return objects, seats, orders
        resolved = torch.tensor([host, [cs._concept_source_order(name) for name in host]],
                                dtype=torch.long, device='cpu')
        names, overrides = resolved.to(objects.device, non_blocking=True).unbind()
        at = torch.searchsorted(names, objects.contiguous())
        known = (at < len(names)) & (torch.nn.functional.pad(names, (0, 1), value=-1)[at] == objects)
        orders = torch.where(known, torch.nn.functional.pad(overrides, (0, 1), value=-1)[at], orders)
        return objects, seats, orders

    def reading(self, word, *, batch=0):
        """A read site's object, its row and its order: the word's object
        (:meth:`referent`), ``(None, None, None)`` where the graph gives it
        none. Without the mandatory read the word is its own site.

        The grammar's forward operation remains a choice in thought. This
        eager word boundary supplies no grammatical order or operation.
        """
        word = int(word)
        if self.owner._concept_row_of(word) is None:
            raise RuntimeError('an identified word has no conceptual row')
        if not self.mandatory:
            return word, self.owner._concept_row_of(word), self.owner._concept_source_order(word)
        obj = self.referent(word, batch=batch)
        if obj is None:
            return None, None, None
        return obj, self.owner._concept_row_of(obj), self.owner._concept_source_order(obj)

    def literal(self, word):
        """A word read with no object stands for itself: its own id, row and
        order, as :meth:`reading` gives a site."""
        word = int(word)
        return word, self.owner._concept_row_of(word), self.owner._concept_source_order(word)

    def reverse(self, obj, *, word_atoms=None, presence=None, evidence=None, reference_rows=None):
        if reference_rows is not None:
            # Resolve a seated object against its actual definitions. A free
            # reference with several names carries no witness choosing one.
            owner = self.owner
            words, objects = owner.definitions.word_objects(obj.device)
            if not len(words):
                return obj
            object_rows = owner._concept_allocator.layer(0).concept_rows(objects[:-1])
            hits = ((reference_rows[:, None, None] == object_rows) &
                    (reference_rows[:, None, None] >= 0) & (objects[:-1] >= 0)).any(-1)
            selected = torch.where(hits.sum(-1) == 1, words[hits.long().argmax(-1)], -1)
            return self.lexical_atoms(reference_rows, obj, word_ids=selected)
        if torch.is_tensor(obj):
            if word_atoms is None or presence is None or evidence is None:
                raise ValueError('interpret reverse requires the owned word bank')
            width = word_atoms.shape[-1]
            return torch.cat((self.activate(word_atoms, presence, evidence=evidence), obj[..., width:]), -1)
        word = self.interpret(self.symbolize(obj))
        if word is None or word == int(obj) and not self.no_object(obj):
            raise ValueError('object requires a lexical selection')
        return word

    generate = reverse

    def boundary(self):
        # Definitions share the common store's retention, without a second
        # word-specific forgetting policy or protected dictionary copy.
        from Spaces import _concept_alloc_of
        _concept_alloc_of(self.owner).testimony_current.clear()
