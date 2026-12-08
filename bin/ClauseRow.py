"""Host-side clause admission and references to LTM occurrences."""
from dataclasses import dataclass, field, replace
from contextlib import contextmanager
from typing import Any

import torch
from architecture import WHERE_WIRES

from Meaning import ConceptualMeaning, require_sentence_tensor


class ClauseCapacityError(OverflowError):
    """A complete kept clause will not fit in the remaining LTM0 rows."""


def source_evidence(pair, weight):
    """Weight the reader's two evidence lanes once at the memory boundary."""
    if weight < 0:
        pair = pair[1], pair[0]
    magnitude = abs(weight)
    if magnitude == 1:
        return pair
    return tuple(pole * magnitude for pole in pair)


def predicate_identity(name):
    """A stable slot address for a grammar operation, never an inventory row.

    Only occurrences in the store give this address content. Its grammar name
    ties those occurrences together without looking at their vector values.
    The tag is disjoint from concept IDs and occurrence-addressed LTM rows.
    """
    import hashlib
    name = 'part' if name in ('whole', 'equal', 'define', 'generic') else str(name)
    return (1 << 61) | (int.from_bytes(hashlib.sha256(name.encode()).digest()[:8], 'big') & ((1 << 61) - 1))


def predicate_relation(reference):
    for name in ('part', 'implies'):
        if reference == predicate_identity(name):
            return name
    return None


def predicate_point(name, like):
    """The same identity code for a predicate in a closing or a question."""
    from References import symbol_code
    return symbol_code(predicate_identity(name), like.shape[-1],
                       n_where=0, n_when=0).to(like)


@dataclass(frozen=True, eq=False)
class ClausePredicate:
    """An open reading's predicate value and identity, awaiting its row slot."""
    point: Any = field(repr=False)
    name: str

    def __post_init__(self):
        if (not torch.is_tensor(self.point) or self.point.ndim != 1):
            raise ValueError('a clause predicate requires one finite grammar value')
        from Meaning import require_sentence_tensor
        require_sentence_tensor(torch.isfinite(self.point).all(),
                                'a clause predicate requires one finite grammar value', ValueError)
        if not isinstance(self.name, str) or not self.name:
            raise ValueError('a clause predicate requires its grammar operation name')

    @property
    def identity(self):
        return predicate_identity(self.name)


@dataclass(frozen=True, eq=False)
class Composition:
    """One temporary committed operation; its pair is consumed at the close."""
    point: Any = field(repr=False)
    children: tuple = ()
    reference: int = -1
    operation: str | None = None
    head_role: int = 0
    order: int = 0
    leaves: tuple = ()
    binding: Any = field(default=None, repr=False)
    word_id: int = -1
    formal_name: str | None = None
    interpretation: str | None = None
    extension: tuple = ()

    @property
    def applied(self):
        """A completed application retains its operand as the participant."""
        return (self.operation == 'compound' and len(self.children) == 2
                and self.children[0].operation == 'pending')


@dataclass(frozen=True, eq=False)
class Clause:
    """A completed field and its temporary pre-fusion prediction target.

    The actual field is ``slots``: one fused point or three relative slots.
    ``meaning`` also carries the pre-fusion target while an idea is being
    written; that target is never stored with the idea. Local child addresses
    name already completed fields, not operations. Equality can supply two
    companion fields before the common writer admits them.
    """
    meaning: ConceptualMeaning
    point: Any = field(default=None, repr=False)
    relation: str | None = None
    refs: tuple = (-1, -1, -1)
    children: tuple = ()
    companions: tuple = ()
    subject_word_id: int = -1
    where: Any = field(default=None, repr=False)
    when: Any = field(default=None, repr=False)
    factored_refs: tuple | None = None
    order: int = 0
    evidence: tuple = (0., 0.)
    # Temporary constituent request. The writer stores only the resolved
    # occurrence reference, never this reading/word-position provenance.
    reference_request: Any = field(default=None, repr=False)
    composition: Composition | None = field(default=None, repr=False)
    minted: bool = False
    identity: Any = field(default=None, repr=False)

    def __post_init__(self):
        import math
        if type(self.order) is not int or self.order < 0:
            raise ValueError('a clause order must be a nonnegative integer')
        if len(self.evidence) != 2 or any(not math.isfinite(float(x)) or not 0 <= float(x) <= 1
                                        for x in self.evidence):
            raise ValueError('clause evidence requires two finite poles in [0, 1]')
        if self.relation not in (None, 'part', 'whole', 'equal', 'define', 'is-a', 'has-a', 'implies'):
            raise ValueError('unknown clause relation')
        if len(self.refs) != 3:
            raise ValueError('a clause has three reference slots')
        if self.relation is None:
            if (not torch.is_tensor(self.point) or self.point.ndim != 1
                    or self.point.shape != self.meaning.roles[0].shape):
                raise ValueError('an absolute clause requires its grammar-fused point')
            require_sentence_tensor(torch.isfinite(self.point).all(), 'an absolute clause requires its grammar-fused point')
        elif self.point is not None:
            raise ValueError('a relative clause has no fused point')
        for name, wires in (('where', WHERE_WIRES), ('when', 4)):
            value = getattr(self, name)
            if value is not None:
                if not torch.is_tensor(value) or value.shape != (wires,):
                    raise ValueError('an ended field has one finite band of its wires')
                require_sentence_tensor(torch.isfinite(value).all(), 'an ended field has one finite band of its wires')
        if self.factored_refs is not None and len(self.factored_refs) != 3:
            raise ValueError('a factored clause has three reference slots')
        for reference in (*self.refs, *(self.factored_refs or ())):
            if isinstance(reference, ClausePredicate):
                continue
            if isinstance(reference, tuple):
                if (len(reference) != 2 or reference[0] != 'clause'
                        or type(reference[1]) is not int
                        or not 0 <= reference[1] < len(self.children)):
                    raise ValueError('unavailable child clause')
            elif type(reference) is not int or reference == 0:
                raise ValueError('clause references are positive shared ids or -1')
        if any(not isinstance(child, Clause) for child in (*self.children, *self.companions)):
            raise TypeError('clause children must be grammatical clauses')
        kind = 'idea' if self.relation is None else 'relation'
        if self.meaning.sentence_kind != kind:
            object.__setattr__(self, 'meaning', replace(self.meaning, sentence_kind=kind))
    @property
    def slots(self):
        return self.point[None] if self.point is not None else self.meaning.roles


def attach_clause_index(model, store, space):
    """Bind the LTM occurrence owner and the existing concept codebook."""
    from Queries import _basis, _existing_row
    import weakref
    space_ref = weakref.ref(space)
    from Spaces import _concept_alloc_of
    allocator = _concept_alloc_of(space)
    object.__setattr__(store, 'parts', allocator.parts)
    allocator.parts._occurrence_store = weakref.ref(store)
    allocator.parts._concept_owner = space_ref
    object.__setattr__(store, '_concept_owner', space_ref)
    language = getattr(model, 'languageSpace', None)
    occupations = getattr(language, 'parts_of_speech', None)
    object.__setattr__(store, '_occupation_owner',
                       None if occupations is None else weakref.ref(occupations))
    if occupations is not None:
        # Staged word IDs and kept clauses use this registry's allocator;
        # a terminal stage's local IDs need not name the same concepts.
        occupations.bind(space)
        occupations.seats.configure(language._compose_binary_rules, language._tree_layer(2).ops)
        occupations.seats.configure(language._compose_unary_rules, language._tree_layer(1).unary_ops)
    object.__setattr__(store, '_part_read_rules', tuple(
        getattr(language, '_compose_binary_rules', ())))
    # The declared inverse catalogue is fixed when the owner is attached.
    # Evaluation keeps no reconstructed tree or additional durable payload.
    object.__setattr__(store, '_evaluation_kernels', tuple(
        getattr(language, '_generate_binary_ops', ())))

    store_ref = weakref.ref(store)
    object.__setattr__(space, '_clause_store_ref', store_ref)
    present = getattr(model, 'present', None)
    if callable(present) and hasattr(model, 'when_time'):
        object.__setattr__(store, '_model_present', present)
        object.__setattr__(store, '_model_present_code', model.present_code)

    def concept_point(cid):
        owner = space_ref()
        try:
            return owner.similarity_codebook.lookup_rows(_existing_row(owner, ('sym', cid)))
        except ValueError:
            return None

    store.configure_clause_index(concept_point=concept_point,
        predicate_kind=predicate_relation, preflight=lambda count: space_ref()._preflight_concept_allocation(count, context='clause taxonomy'))
    def reference_resolved(row, role, reference):
        owner = space_ref()
        current = getattr(owner, '_model', None)
        components = getattr(owner, 'components', None)
        if (current is not None and components is not None
                and getattr(current, '_sentence_training', False)):
            components.reference_close.resolved(row, role, reference, current.errors)
    object.__setattr__(store, '_reference_resolved', reference_resolved)
    from ConceptIndex import rebuild_ltm_taxonomy
    object.__setattr__(store, '_rebuild_taxonomy',
        lambda: rebuild_ltm_taxonomy(space_ref(), store))


class ClauseRows:
    """One writer for completed clauses; vector and row readers share its rows."""

    def configure_clause_index(self, *, allocate=None, concept_point, predicate_kind=None, on_part=None, preflight=None):
        object.__setattr__(self, '_allocate_clause_row', allocate)
        object.__setattr__(self, '_concept_point', concept_point)
        object.__setattr__(self, '_predicate_kind', predicate_kind)
        object.__setattr__(self, '_index_part_row', on_part)
        object.__setattr__(self, '_preflight_clause_rows', preflight)

    @torch.no_grad()
    def part_row(self, symbol, *, reading=None):
        """Build a temporary working view from the two tagged references."""
        from Memory import OCCURRENCE, SYMBOL, RELATION
        from ChainRead import envelope, point, head_idea
        from Spaces import _concept_alloc_of
        from ThoughtReferences import with_slots
        symbol = int(symbol)
        part = self.parts.row(symbol)
        owner = self._concept_owner()
        alloc = _concept_alloc_of(owner)
        left, right = self.parts.references(symbol)
        pos_t, neg_t = self.parts.evidence(symbol)
        scalar_vals = [
            float(pos_t.item()) if torch.is_tensor(pos_t) and pos_t.device.type == 'cpu' else None,
            float(neg_t.item()) if torch.is_tensor(neg_t) and neg_t.device.type == 'cpu' else None,
        ]
        dev_checks = []
        dev_targets = []
        if scalar_vals[0] is None:
            dev_checks.append(pos_t.detach().to(self.slots.device, dtype=torch.float32) if torch.is_tensor(pos_t) else self.slots.new_tensor(pos_t, dtype=torch.float32))
            dev_targets.append(('scalar', 0))
        if scalar_vals[1] is None:
            dev_checks.append(neg_t.detach().to(self.slots.device, dtype=torch.float32) if torch.is_tensor(neg_t) else self.slots.new_tensor(neg_t, dtype=torch.float32))
            dev_targets.append(('scalar', 1))
        slots_tensor = self.slots
        band_state = self.__dict__.get('_part_row_band_cache')
        band_ver = (id(slots_tensor), getattr(slots_tensor, '_version', None))
        if band_state is None or band_state[0] != band_ver:
            band_cache = {}
            band_state = (band_ver, band_cache)
            self.__dict__['_part_row_band_cache'] = band_state
        else:
            band_cache = band_state[1]
        ref_flags = {}
        new_occ_rows = {}
        for reference in (left, right):
            kind, value = reference
            if kind == OCCURRENCE and reference not in ref_flags:
                row = self.index_of_row(value)
                if row is not None:
                    row_i = int(row)
                    cached = band_cache.get(row_i)
                    i_time = len(scalar_vals)
                    if cached is not None and (self.when_start is None or cached[1] is not None):
                        scalar_vals.append(1.0 if cached[0] else 0.0)
                        if self.when_start is not None:
                            i_where = len(scalar_vals)
                            scalar_vals.append(1.0 if cached[1] else 0.0)
                        else:
                            i_where = None
                    else:
                        scalar_vals.append(0.0)
                        dev_checks.append(self.entry_time(row_i).ne(0).any().to(slots_tensor.device))
                        dev_targets.append(('scalar', i_time))
                        new_occ_rows[row_i] = [i_time, None]
                        if self.when_start is not None:
                            i_where = len(scalar_vals)
                            scalar_vals.append(0.0)
                            dev_checks.append(slots_tensor[row_i, self.when_start - WHERE_WIRES:self.when_start].ne(0).any().to(slots_tensor.device))
                            dev_targets.append(('scalar', i_where))
                            new_occ_rows[row_i][1] = i_where
                        else:
                            i_where = None
                    ref_flags[reference] = (i_time, i_where)
            elif kind == RELATION and reference not in ref_flags:
                head = head_idea(self, value)
                if head is not None and self.when_start is not None:
                    i_where = len(scalar_vals)
                    scalar_vals.append(0.0)
                    dev_checks.append(head[self.when_start - WHERE_WIRES:self.when_start].ne(0).any().to(slots_tensor.device))
                    dev_targets.append(('scalar', i_where))
                    ref_flags[reference] = (i_where,)
                else:
                    ref_flags[reference] = (None,)
        # Single device->host transfer for any uncached evidence pair and time/where flags.
        if dev_checks:
            fetched = torch.stack([c.to(torch.float32) if c.dtype != torch.float32 else c for c in dev_checks]).tolist()
            for (_, idx), val in zip(dev_targets, fetched):
                scalar_vals[idx] = float(val)
            for row_i, (i_t, i_w) in new_occ_rows.items():
                band_cache[row_i] = (bool(scalar_vals[i_t]), None if i_w is None else bool(scalar_vals[i_w]))
        pair = (scalar_vals[0], scalar_vals[1])

        def types(reference):
            kind, value = reference
            result = set(alloc.symbol_types.get(value, ())) if kind == SYMBOL else set()
            if (value if kind == SYMBOL else reference) in alloc.singletons:
                result.add('singleton')
            if kind == SYMBOL and alloc.order_of(value) > 1:
                result.add('kind')
            if kind == OCCURRENCE:
                indices = ref_flags.get(reference)
                if indices is not None:
                    i_time, i_where = indices
                    if scalar_vals[i_time]:
                        result.add('situation')
                    if i_where is not None and scalar_vals[i_where]:
                        result.add('spatial')
                else:
                    row = self.index_of_row(value)
                    if row is not None:
                        has_time_t = self.entry_time(row).ne(0).any()
                        if self.when_start is not None:
                            has_where_t = self.slots[row, self.when_start-WHERE_WIRES:self.when_start].ne(0).any()
                            has_time, has_where = torch.stack((has_time_t, has_where_t)).tolist()
                            if has_time:
                                result.add('situation')
                            if has_where:
                                result.add('spatial')
                        elif bool(has_time_t):
                            result.add('situation')
            if kind == RELATION:
                result.add('situation')
                indices = ref_flags.get(reference)
                if indices is not None:
                    if indices[0] is not None and scalar_vals[indices[0]]:
                        result.add('spatial')
                else:
                    head = head_idea(self, value)
                    if head is not None and self.when_start is not None and bool(head[self.when_start-WHERE_WIRES:self.when_start].ne(0).any()):
                        result.add('spatial')
            return result
        readings = self.parts.readings(symbol, types)
        relation = ('implies' if 'conditional' in readings else
                    'equal' if 'equality' in readings else 'part' if readings else None)
        if reading is not None:
            if reading == 'implies' and 'conditional' not in readings:
                raise ValueError('a conditional requires two situation arguments')
            if reading == 'equal' and 'equality' not in readings:
                raise ValueError('equality requires singleton membership')
            relation = reading
        roles = self.slots.new_zeros(3, self.nDim)
        mask = [False, False, False]
        refs = [None, None, None]
        def place(slot, reference):
            value = point(self, reference)
            if value is not None:
                roles[slot] = self._fit(value)
            refs[slot] = envelope(self, reference)
            mask[slot] = True
        place(0, left)
        if relation is not None:
            place(2, right)
            roles[1] = predicate_point(relation, roles[1]); mask[1] = True
            refs[1] = ('sym', predicate_identity(relation))
        elif right[0] == RELATION:
            predicate, obj = self.parts.references(right[1])
            place(1, predicate); place(2, obj)
        else:
            place(1, right)
        marks = {'_equality': True} if relation == 'equal' else {}
        opened, forwards, sites, unresolved = [], [], [], []
        for role, reference in enumerate(refs):
            if reference is None:
                continue
            if reference[0] == 'sym':
                if owner.interpret.no_object(reference[1]):
                    opened.append(('referent', role))
                    forwards.append((role, reference[1]))
                elif self.parts.contains(reference[1]):
                    child = self.part_row(reference[1])['meaning']
                    if any(k != 'evidence' for k, _ in dict(child.bindings).get('_open_references', ())):
                        unresolved.append((role, reference))
                continue
            index = self.location(reference)
            if not isinstance(index, int):
                continue
            child = self.raw_meaning_of(index)
            if child is None:
                continue
            data = dict(child.bindings)
            if data.get('_unresolved_operands'):
                unresolved.append((role, reference))
            if any(tag != 'evidence' for tag, _ in data.get('_open_references', ())):
                opened.append(('referent', role))
            forwards.extend((role, name) for _, name in data.get('_forward_references', ()))
            sites.extend((role, dict(site, role=role)) for _, site in data.get('_reference_sites', ()))
        if forwards:
            marks['_forward_references'] = tuple(forwards)
        if sites:
            marks['_reference_sites'] = tuple(sites)
        if unresolved:
            marks['_unresolved_operands'] = tuple(unresolved)
        # A chain view exposes only its actual operands. An absent third
        # grammatical role is not a missing referent manufactured by storage.
        marks['_chain_view'] = True
        meaning = with_slots(ConceptualMeaning(roles, tuple(mask), role_refs=tuple(refs),
            sentence_kind='relation', bindings=marks), opened, pair=pair)
        return dict(part, meaning=meaning, head_point=head_idea(self, symbol), occurrence=('sym', symbol), row_id=symbol,
            refs=part['refs'].clone(), readings=readings, evidence=pair,
            trust=pair[0]-pair[1], time=__import__('RowTime').read_time(self, ('sym', symbol)),
            order=0)

    def location(self,reference):
        if reference is None:
            return None
        if isinstance(reference,tuple):
            if len(reference)==2 and reference[0]=='sym':
                return reference if self.parts.contains(reference[1]) else None
            if len(reference)==3 and reference[:2]==('ltm',self.address_domain):
                return self.index_of_row(reference[2])
            return None
        from Occurrence import operand_time
        time=operand_time(reference)
        return self.index_of_row(time) if time is not None else ('sym',int(reference)) if self.parts.contains(reference) else None

    def clause_relation(self, field):
        """Infer the row kind from occupancy and its REL's native identity."""
        if field.slots.shape[0] == 1:
            return None
        if field.slots.shape[0] != 3:
            raise ValueError('a completed row occupies one or three slots')
        resolve = getattr(self, '_predicate_kind', None)
        reference = field.refs[1]
        if isinstance(reference, ClausePredicate):
            return predicate_relation(reference.identity)
        result = resolve(reference) if resolve is not None and type(reference) is int else None
        if result not in (None, 'part', 'implies'):
            raise ValueError('the REL identity has an unknown grammatical kind')
        return result

    @contextmanager
    def clause_assertions(self, *, trust):
        """External TruthSet authority, scoped to completed outer clauses only."""
        previous = self.__dict__.get('_clause_assertion')
        context = dict(trust=float(trust),rows=[])
        object.__setattr__(self, '_clause_assertion', context)
        try:
            yield context['rows']
        finally:
            object.__setattr__(self, '_clause_assertion', previous)




    def slot_of_reference(self,reference):
        from Occurrence import slot_key
        owner=self.owner()
        if owner is None:
            return None
        for occurrence,(_,pending) in owner.mtm.pending.items():
            marks=dict(pending.bindings)
            row=self.location(occurrence)
            if row is None:
                continue
            for kind,role in marks.get('_open_references',()):
                if kind=='referent' and slot_key(occurrence[-1],role)==int(reference):
                    return row,role
        return None

    def semantic_reference(self,reference):
        if isinstance(reference,tuple):
            return reference
        from Occurrence import operand_time
        time=operand_time(reference)
        if time is not None:
            return ('ltm',self.address_domain,time)
        slot=self.slot_of_reference(reference)
        return ('slot',self.occurrence_of(slot[0]),slot[1]) if slot is not None else ('sym',int(reference))

    def point_of_row(self,reference):
        """Read the typed operand; a positive concept ID is never a row time."""
        if isinstance(reference,tuple):
            if reference[:1]==('ltm',):
                row=self.location(reference)
                return None if row is None else self.slots[row]
            if reference[:1]==('sym',):
                reference=reference[1]
            else:
                return None
        from Occurrence import operand_time
        time=operand_time(reference)
        if time is not None:
            row=self.index_of_row(time)
            return None if row is None else self.slots[row]
        slot=self.slot_of_reference(reference)
        if slot is not None:
            return self.slots[slot[0]]
        resolve=getattr(self,'_concept_point',None)
        point=None if resolve is None else resolve(int(reference))
        return None if point is None else self._fit(point)

    def _clause_reference(self, reference, children):
        if isinstance(reference, ClausePredicate):
            return reference.identity
        return self.row_name(children[reference[1]]) if isinstance(reference, tuple) else reference

    @torch.no_grad()
    def write_clause(self,clause,*,trust=None,stream=-1,evidence=None,
                     written_rows=None,episode=None,surprise=-1.,stm_idea=None,stm_head=None):
        """Keep the selected idea or declared semantic pair, never its syntax."""
        import math
        from PartClosing import PartClosing
        from Memory import OCCURRENCE,SYMBOL,RELATION
        from ThoughtReferences import bindings
        if not isinstance(clause,Clause):
            raise TypeError('write_clause requires a completed field')
        if hasattr(self, '_defer_ltm0_op') and self._defer_ltm0_op(
            'write_clause', clause, trust=trust, stream=stream, evidence=evidence,
            written_rows=written_rows, episode=episode, surprise=surprise,
            stm_idea=stm_idea, stm_head=stm_head,
        ):
            return None
        authority=self.__dict__.get('_clause_assertion')
        if authority is not None:
            if bindings(clause.meaning).get('_open_references'):
                raise ValueError('a supplied truth cannot assert an open reference')
            trust=authority['trust']
        if trust is not None and (not math.isfinite(float(trust)) or abs(float(trust))>1):
            raise ValueError('clause trust must be finite and in [-1, 1]')
        owner_ref = self.__dict__.get('_concept_owner')
        owner = None if owner_ref is None else owner_ref()
        if owner is None:
            raise ValueError('clause admission requires its native concept owner')
        closing = PartClosing(owner, self)
        if stm_head is None and stm_idea is not None:
            stm_head = stm_idea[0], (OCCURRENCE, stm_idea[1])
        closing.episode = episode
        source_weight = 1. if trust is None else float(trust)
        nodes = closing.prepare_clause(clause)
        closing.preflight()
        needed, staged_needed, reserved = 0, 0, {}
        def admitted_pair(value, sentence):
            pair = value.evidence if evidence is None or not sentence else evidence
            return source_evidence(tuple(pair), source_weight)
        def root_pair(pair, sentence, kind):
            from Memory import LTM0
            if sentence and kind == OCCURRENCE and isinstance(self, LTM0):
                from FieldLogic import measured_difference
                if len(pair) != 2 or any(not math.isfinite(v) or not 0 <= v <= 1 for v in pair):
                    raise ValueError('semantic evidence requires two finite poles in [0, 1]')
                signed = measured_difference(*pair)
                return max(signed, 0.), max(-signed, 0.)
            return pair
        def idea_count(pair):
            return max(1, sum(pole > 0 for pole in pair))
        def reserve(record, sentence=False, force=False, pair=(0., 0.)):
            nonlocal needed
            term = record['value']
            forced_occurrence = (force or (sentence and record.get('selected_reference') is not None)) and (
                term.binding is not None or record.get('mention'))
            previous = reserved.get(id(term))
            if (previous is not None and not sentence
                    and not (forced_occurrence and previous != OCCURRENCE)):
                return previous
            ref, children = record['reference'], record['children']
            if (not sentence and not force and ref is not None
                    and (not children or not term.applied and term.operation not in (*closing._assertions, 'change', 'verb'))):
                result = ref[0]
            elif closing.entry_kind(record, sentence=sentence, force=force) == OCCURRENCE:
                from IdentityRows import carrier
                carrier(owner, term.point)
                needed += idea_count(root_pair(pair, sentence, OCCURRENCE))
                result = OCCURRENCE
            else:
                for child in children:
                    reserve(child)
                result = RELATION
            reserved[id(term)] = result
            return result
        events = {}
        for value in nodes:
            sentence = value is clause
            if closing.keeps(value, clause):
                record = closing._planned[id(closing._terms[id(value)])]
                force = not sentence
                pair = admitted_pair(value, sentence)
                entry_kind = reserve(record, sentence, force, pair)
                if sentence:
                    root_kind = entry_kind
                # An unresolved sentence keeps its chain, while its reference
                # request still names the phrase's own located occurrence.
                if record.get('mention') and entry_kind != OCCURRENCE:
                    needed += 1
                point = closing.event_point(value, entry_kind)
                events[id(value)] = entry_kind, point
                if point is not None:
                    staged_needed += idea_count(pair)
        # A thought's private construction stays in that thought until it is
        # retained. Only the owning sentence store can release results to MTM.
        stage_events = staged_needed and self is owner._closed_clause_store()
        if not stage_events:
            needed += staged_needed
        if len(self) + needed > self.capacity:
            raise ClauseCapacityError(f'LTM0 construction capacity exhausted before close: '
                                      f'{len(self)} occupied + {needed} needed > {self.capacity}')
        staged = owner.mtm.staging_store(self) if stage_events else self
        if stage_events and len(staged) + staged_needed > staged.capacity:
            raise ClauseCapacityError('MTM idea capacity exhausted before close')
        before_rows = len(self)
        rows, occurrences, mentions, event_occurrences = {}, {}, {}, {}
        def location(entry):
            tag, value = entry
            return self.index_of_row(value) if tag == OCCURRENCE else ('sym', value)
        # Keep the outer semantic entry and each located mention distinct.
        # A root already compressed to an occurrence supplies its own address;
        # an open chain or symbol also needs a phrase occurrence for its request.
        for position, value in enumerate(nodes):
            sentence = value is clause
            if not closing.keeps(value, clause):
                continue
            pair = admitted_pair(value, sentence)
            record = closing._planned[id(closing._terms[id(value)])]
            force = not sentence
            entry = closing.close(value,pair=root_pair(pair, sentence, events[id(value)][0]),
                sentence=sentence,stream=stream,force=force,
                surprise=surprise if sentence else -1.,
                retained=stm_head if sentence else None)
            row = location(entry)
            rows[id(value)] = row
            occurrences[id(value)] = self.occurrence_of(row)
            planned_kind, point = events[id(value)]
            if entry[0] != planned_kind:
                point = closing.event_point(value, entry[0])
            if point is not None:
                compacted = ConceptualMeaning.from_description(point,
                    bindings={'_relations': (entry[1],)} if entry[0] == RELATION else {},
                    extension=getattr(value.identity.get('result_composition'), 'extension', ()))
                from EpisodicMemory import for_meaning
                event_episode = for_meaning(self, compacted) if compacted.extension else None
                event_row = staged.append_meaning(compacted,evidence=pair,entry=event_episode)
                event_occurrences[id(value)] = staged.occurrence_of(event_row)
                closing.occurrence_groups[staged.occurrence_of(event_row)] = tuple(
                    staged.occurrence_of(index) for index in range(event_row, len(staged)))
            if record.get('mention'):
                mention = entry
                if entry[0] != OCCURRENCE:
                    mention = closing._write_occurrence(record,pair=(0.,0.),sentence=False,
                        metadata=value.meaning,stream=stream,surprise=-1.)
                mentions[id(value)] = self.occurrence_of(location(mention))
                closing._mentions[id(record['value'])] = mention
        # Entries consumed inside a chain also remain addressable by the live
        # journal. This map ends with the close; it is not durable derivation.
        for value in nodes:
            entry = closing._entries.get(id(closing._terms[id(value)]))
            if entry is not None and id(value) not in rows:
                rows[id(value)] = location(entry)
                occurrences[id(value)] = self.occurrence_of(rows[id(value)])
        result = rows[id(clause)]
        from EpisodicMemory import write, count
        write(self, result, episode)
        if episode is not None and root_kind == RELATION:
            count(self, 'relation_only_closings')
        if written_rows is not None:
            written_rows.update(rows)
            written_rows['occurrence_groups'] = closing.occurrence_groups
            written_rows.update({('occurrence', key): value for key, value in occurrences.items()})
            written_rows.update({('mention', key): value for key, value in mentions.items()})
            written_rows.update({('event_occurrence', key): value for key, value in event_occurrences.items()})
            written_rows['relations'] = tuple(closing.edges)
            written_rows['root_occurrence'] = occurrences[id(clause)]
            written_rows['root_mention'] = mentions.get(id(clause))
            written_rows['root_event_occurrence'] = event_occurrences.get(id(clause))
            if written_rows.get('observe_sides'):
                term = closing._terms[id(clause)]
                while len(term.children) == 1:
                    term = term.children[0]
                sides = []
                for child in term.children[:2]:
                    planned = closing._planned[id(child)]
                    sides.append(closing._entries.get(id(child)) or planned['identity'] or planned['reference'])
                written_rows['sides'] = tuple(sides)
            # The live closing keeps its working roles, without saving them
            # beside either stratum. This is also the binder's immediate read.
            for value in nodes:
                v_flags = value.meaning.role_mask_flags()
                refs = []
                for role, ref in enumerate(value.refs):
                    if isinstance(ref, ClausePredicate):
                        ref = ('sym', ref.identity)
                    elif isinstance(ref, tuple) and ref[:1] == ('clause',):
                        ref = occurrences.get(id(value.children[ref[1]]))
                    elif type(ref) is int and ref not in (-1, 0):
                        ref = self.semantic_reference(ref)
                    else:
                        ref = value.meaning.role_refs[role]
                    if ref is not None and not v_flags[role]:
                        ref = None
                    refs.append(ref)
                written_rows['meaning', id(value)] = replace(value.meaning, role_refs=tuple(refs))

            for value in nodes:
                term = closing._terms[id(value)]
                ref = closing._planned[id(term)]['reference']
                written_rows['symbol', id(value)] = ref[1] if ref and ref[0] == SYMBOL and ref[1] in closing.alloc.individuals else None
            from ReferenceParticipants import clause_participants
            _, _, participants = clause_participants(clause, self._part_read_rules)
            written_rows['symbols', id(clause)] = tuple(dict.fromkeys(
                ref[1] for record in closing._planned.values()
                if id(record['value']) in participants and (ref := record['reference'])
                and ref[0] == SYMBOL and ref[1] in closing.alloc.individuals))
            written_rows['activations', id(clause)] = tuple(
                (occurrences[id(value)], written_rows.get(('symbol', id(value))),
                 (value.reference_request or {}).get('role', 0))
                for value in nodes if value.order == 1 and id(value) in occurrences)
        if authority is not None:
            authority['rows'].append(result)
        return result


    def _forward_addresses(self,identities):
        owner=self.owner()
        return set() if owner is None else {reference
            for reference,(_,pending) in owner.mtm.pending.items()
            if reference[:2] == ('ltm',self.address_domain)
            and any(identity in identities for _,identity in dict(pending.bindings).get('_forward_references',()))}

    def read_reference_bindings(self, index, meaning, *, exclude=()):
        """Read an already bound token; equality rows never select a binding.

        The journal's pending names and structural constituent references stay
        immutable. A kept binding or thought owns refinement of their MTM
        token; reading the forward name's own object does not bind it.
        Explicitly excluded occurrences supply no witness for this read.
        """
        from Memory import NULL_CONCEPT
        from ThoughtReferences import bindings, fill, open_slots, with_slots
        owner_ref = self.__dict__.get('_concept_owner')
        owner = None if owner_ref is None else owner_ref()
        if owner is None:
            return meaning
        resolver, mtm = owner.components.reference_close, owner.mtm
        occurrence = self.occurrence_of(index)
        excluded = {item if isinstance(item, tuple) else self.occurrence_of(item)
                    for item in exclude}
        raw_refs = meaning.role_refs
        if isinstance(index, tuple):
            references = list(meaning.role_refs)
            for role, reference in enumerate(references):
                child = self.location(reference) if reference is not None else None
                if not isinstance(child, int):
                    continue
                if reference not in mtm.names:
                    continue  # an idea's identity binding is not its value's address
                identity = self.referent_of(child)
                if identity is None:
                    continue
                token = mtm.token_of(identity)
                if token is not None and not mtm.entries[token].pending:
                    entry = mtm.entries[token]
                    if entry.occurrences and all(use in excluded for use in entry.occurrences):
                        continue
                    references[role] = ('sym', entry.kind) if entry.kind not in (None, NULL_CONCEPT) else token
                elif identity[0] == 'sym':
                    if reference in excluded:
                        continue
                    references[role] = identity
            meaning = replace(meaning, role_refs=tuple(references))
        for role, _name in bindings(meaning).get('_forward_references', ()):
            reference = raw_refs[role]
            if reference is not None and reference[0] == 'sym' and owner.interpret.no_object(reference[1]):
                continue
            site = reference if reference is not None and reference[0] == 'ltm' else occurrence
            token = mtm.token_of(site)
            if token is None:
                kind = resolver._derivation_symbol(reference)
                if kind is None:
                    continue
                point = self._concept_point(kind)
                target, uses = reference, (site,)
            else:
                entry = mtm.entries[token]
                kind = None if entry.kind == NULL_CONCEPT else entry.kind
                point = None if entry.pending or entry.kind == NULL_CONCEPT else resolver.token_value(token)
                # A token's own one-slot read exposes its derivation,
                # terminating the address walk. A parent keeps its token.
                target = ('sym', kind) if site == occurrence and kind is not None else token
                uses = mtm.entries[token].occurrences
            # A forward word names the missing referent. Its lexical form
            # cannot fill that role merely because it now has a DEF row.
            if resolver.is_forward_placeholder(token if token is not None else reference, _name):
                point = None
            retained = tuple(use for use in uses if use not in excluded)
            if uses and not retained:
                point = None
            if point is not None and token is not None and entry.native is None:
                member_rows = [row for use in retained if isinstance(row := self.location(use), int)]
                if kind is None and member_rows and len(member_rows) == len(retained) and not entry.events and all(
                        any(name == _name for _, name in dict(self.raw_meaning_of(row).bindings)
                            .get('_forward_references', ())) for row in member_rows):
                    # Repeated requests can promote a naming symbol without
                    # supplying a value for any of those requests.
                    point = None
                elif (kind is not None and entry.symbol is None and ('sym', kind) not in retained
                      and not any(self.referent_of(row) == ('sym', kind) for row in member_rows)):
                    # An anonymous token can acquire a kind from a mention.
                    # Only an independently denoted kind supplies a named slot.
                    point = None
            uses = retained
            # The retained parent already points at its anonymous child. That
            # structural pointer is not the pending role's bound content.
            references = list(meaning.role_refs)
            references[role] = None
            meaning = with_slots(replace(meaning, role_refs=tuple(references)),
                                 (*open_slots(meaning), ('referent', role)))
            if point is None:
                continue
            witnesses = [self.location(address) for address in uses]
            witnesses = [row for row in witnesses if isinstance(row, int)]
            meaning = fill(meaning, dict(reference=target, binding_value=point,
                support_true=max((max(0.,float(self.trust[row])) for row in witnesses), default=0.),
                support_false=max((max(0.,-float(self.trust[row])) for row in witnesses), default=0.)), slots=(('referent', role),),
                witnesses=uses, operation='bind')
        return meaning

    def relation_operands(self, symbol):
        """Read the actual operands in their tagged address domains."""
        from Memory import RELATION
        from ChainRead import point
        symbol = symbol[1] if isinstance(symbol, tuple) else int(symbol)
        return tuple(self.part_row(ref[1]) if ref[0] == RELATION else point(self, ref)
                     for ref in self.parts.references(symbol))

    def consequents_by_row(self, reference, *, reading=None):
        from Memory import SYMBOL
        return [(symbol, right[1] if right[0] == SYMBOL else right,
                 tuple(float(pole) for pole in self.parts.evidence(symbol)))
                for symbol in self.relations(reading).tolist()
                for left, right in (self.parts.references(symbol),)
                if left == self.parts.reference(reference)]

    def evaluate_rows(self, left, right, *, reading=None):
        result = self.slots.new_zeros(2)
        for symbol in self.relations(reading).tolist():
            if self.parts.references(symbol) == (self.parts.reference(left), self.parts.reference(right)):
                result = torch.maximum(result, result.new_tensor(self.parts.evidence(symbol)))
        return result

    def _vector_relations(self, reading=None, *, orders):
        from ChainRead import point
        result = []
        owner = self._concept_owner()
        for symbol in self.relations(reading).tolist():
            references = self.parts.references(symbol)
            if any(requested is not None and owner._concept_source_order(reference) != requested
                   for reference, requested in zip(references, orders)):
                continue
            a, b = (point(self, ref) for ref in references)
            if a is not None and b is not None:
                result.append((symbol, a, b))
        return result

    @torch.no_grad()
    def consequents(self, state, threshold=.7, *, order, reading=None):
        from IdentityRows import meet_ratios
        result = []
        for symbol, left, right in self._vector_relations(reading, orders=(order,None)):
            score = float(meet_ratios(state.to(left), left)[1])
            if score > threshold:
                result.append((symbol, score*float(self.parts.evidence(symbol)[0]), right.clone()))
        return sorted(result, key=lambda record: -record[1])

    @torch.no_grad()
    def evaluate(self, left, right, *, orders, reading=None):
        from IdentityRows import meet_ratios
        result = self.slots.new_zeros(2)
        for symbol, a, b in self._vector_relations(reading, orders=orders):
            match = meet_ratios(left.to(a), a)[1] * meet_ratios(right.to(b), b)[1]
            result = torch.maximum(result, match * result.new_tensor(self.parts.evidence(symbol)))
        return result
