"""Plan semantic compression from the kept journal; never retain its derivation."""
import torch
from architecture import WHERE_WIRES
from dataclasses import replace
from ClauseRow import Composition, source_evidence
from Meaning import ConceptualMeaning
from Memory import OCCURRENCE, SYMBOL, RELATION, NULL_CONCEPT
from Spaces import _concept_alloc_of


class PartClosing:
    _assertions = frozenset(('part', 'assertPart', 'whole', 'implies', 'equal', 'define', 'is-a', 'has-a'))

    def __init__(self, owner, store, *, working=None):
        self.owner, self.store = owner, store
        self.alloc = _concept_alloc_of(owner)
        self.working = working
        self.parts = self.alloc.parts if working is None else working.parts
        self._terms, self._planned, self._entries = {}, {}, {}
        self._mentions = {}
        self.occurrence_groups = {}
        self.symbols, self.edges = {}, []
        self.occurrences = set()
        self.relation_dependencies = set()
        self.time = None
        self.content_key = None
        self.staged_points = {}

    def _working_reference(self, reference):
        """Import a referenced chain, without asserting it or allocating concepts."""
        if self.working is None or reference[0] != RELATION:
            return reference
        row = reference[1]
        if not self.parts.contains(row):
            source = self.alloc.parts
            left, right = (self._working_reference(ref) for ref in source.references(row))
            self.parts.add(left, right, symbol=row,
                truth_plus=float(source.truth_plus[row]), truth_minus=float(source.truth_minus[row]))
        return reference

    def _pair(self, left, right, pair, surprise):
        if self.working is not None:
            existing = self.alloc.parts.find(left, right)
            if existing is not None:
                self._working_reference((RELATION, existing))
        return self.parts.add(left, right, truth_plus=pair[0], truth_minus=pair[1], surprise=surprise)

    def _point(self, symbol):
        if symbol in (None, -1, 0):
            return None
        row = self.owner._concept_row_of(int(symbol))
        return None if row is None else self.owner.similarity_codebook.lookup_rows(row).detach()

    def _reference(self, value):
        reference = value.reference
        if reference in (-1, 0, None):
            reference = value.word_id
        if reference in (-1, 0, None):
            return None
        location = self.store.location(reference)
        if isinstance(location, int):
            return OCCURRENCE, self.store.row_name(location)
        if isinstance(location, tuple):
            return RELATION, location[1]
        if isinstance(reference,tuple) and reference[:1] == ('sym',):
            reference=reference[1]
        if isinstance(reference,int) and reference > 0 and (self.owner._concept_row_of(reference) is not None or reference in self.alloc.symbol_types):
            return SYMBOL, reference
        return None

    def _plan_term(self, value, as_argument=False):
        """A pure journal walk: no argument mint, definition or composing edge."""
        if id(value) in self._planned:
            return self._planned[id(value)]
        children = tuple(self._plan_term(child, True) for child in value.children)
        reference = self._reference(value)
        if children and not value.applied and value.operation not in (*self._assertions, 'change', 'verb'):
            if value.head_role:
                children = (children[value.head_role-1],)
            if len(children) == 1 and reference is None:
                reference = children[0]['reference']
        if value.binding is not None:
            children = (self._plan_term(value.binding, True),)
            reference = children[0]['reference']
        selected_bind = value.operation == 'bind' and reference is not None
        if children and not selected_bind:
            resolved = all(child['resolved'] for child in children)
        else:
            resolved = reference is not None and reference[0] == SYMBOL
            if reference is not None and reference[0] == OCCURRENCE:
                token = self.owner.mtm.token_of(('ltm', self.store.address_domain, reference[1]))
                resolved = token is not None and not self.owner.mtm.entries[token].pending
                if token is None:
                    row = self.store.index_of_row(reference[1])
                    marks = dict(self.store.raw_meaning_of(row).bindings)
                    resolved = not bool(marks.get('_open_references') or marks.get('_forward_references'))
            if resolved and reference[0] == SYMBOL:
                # A bare, uninterpreted word is a name, not its own object.
                resolved = not self.owner.interpret.no_object(reference[1]) and not (
                    'word' in self.alloc.symbol_types.get(reference[1], ()) and self.owner._concept_row_of(reference[1]) is None)
        identity = reference
        if value.operation in self._assertions and len(children) == 2:
            # A semantic pair has references and evidence, not an idea value.
            # Its containing pair therefore remains a chain as well.
            resolved = False
        if children and not selected_bind:
            child = children[-1 if value.applied or value.operation == 'verb' else 0]
            identity = child.get('identity') or child['reference']
        record = dict(value=value, reference=reference, identity=identity,
                      children=children, resolved=resolved)
        if value.operation == 'sign' or value.interpretation == 'no_op':
            record.update(reference=None, identity=None, resolved=True, order=0)
        self._planned[id(value)] = record
        return record

    def clause_term(self, clause):
        if clause.composition is not None:
            return clause.composition
        if clause.relation is None:
            reference = clause.refs[0]
            return Composition(clause.point, order=clause.order,
                reference=reference if type(reference) is int else -1)
        terms = []
        for role in (0, 2):
            ref = clause.refs[role]
            if isinstance(ref, tuple) and ref[:1] == ('clause',):
                child = clause.children[ref[1]]
                terms.append(self._terms.get(id(child)) or self.clause_term(child))
            else:
                point = self.store.point_of_row(ref)
                terms.append(Composition(clause.meaning.roles[role] if point is None else point,
                                         reference=ref, order=clause.order))
        return Composition(terms[1].point, tuple(terms), operation=clause.relation, order=clause.order)

    def prepare(self, clause):
        term = self._terms.get(id(clause))
        if term is None:
            self._terms[id(clause)] = term = self.clause_term(clause)
        record = self._plan_term(term)
        # A direct absolute field is already a completed idea, unless its
        # semantic binding explicitly declares a pending name or open slot.
        record['order'] = clause.order
        record['metadata'] = clause.meaning
        record['mention'] = clause.reference_request is not None
        request = clause.reference_request or {}
        if (request.get('mode') != 'mint' and request
                and type(clause.refs[0]) is int and clause.refs[0] not in (-1, 0)):
            # ReferenceClose has selected this member for the whole phrase.
            # Its earlier grammar head must not replace that kept selection.
            record['selected_reference'] = self._reference(
                Composition(term.point, reference=clause.refs[0]))
        elif request and term.operation == 'bind' and term.reference not in (-1, 0, None):
            # A pending selection retains its native address in the grammar
            # term while the clause's semantic role remains open.
            record['selected_reference'] = self._reference(term)
        if request.get('sign_leaf') or request.get('no_op_leaf'):
            record['percept_value'] = request.get('percept')
            record.update(reference=None, identity=None, order=0)
        marks = dict(clause.meaning.bindings)
        if clause.composition is None and clause.relation is None:
            record['resolved'] = not bool(marks.get('_forward_references') or marks.get('_open_references'))
        if clause.minted or (clause.reference_request or {}).get('mode') == 'mint':
            record['resolved'] = True
        if marks.get('_forward_references') or any(k != 'evidence' for k, _ in marks.get('_open_references', ())):
            record['resolved'] = False
        return record

    def prepare_clause(self, clause):
        """The native close's postorder, shared by working and kept entries."""
        nodes, seen, visiting = [], set(), set()
        def visit(value):
            if id(value) in visiting:
                raise ValueError('a temporary derivation cannot contain an object cycle')
            if id(value) in seen:
                return
            visiting.add(id(value))
            for child in (*value.children, *value.companions):
                visit(child)
            visiting.remove(id(value))
            seen.add(id(value))
            nodes.append(value)
            self.prepare(value)
        visit(clause)
        return nodes

    @staticmethod
    def keeps(clause, root):
        return (clause is root or clause in root.companions
                or clause.reference_request is not None or clause.identity is not None)

    def stage(self, clause, *, trust=1.):
        """Use the ordinary semantic close in private STM, without its effects.

        Only the native writer's ideas, mentions, events and relation pairs
        are materialized. Intermediate numerical operations are not entries.
        """
        if self.working is None:
            raise ValueError('semantic staging requires a private working store')
        source_weight = max(-1., min(1., float(trust)))
        nodes = self.prepare_clause(clause)
        roots = {}
        for value in nodes:
            if not self.keeps(value, clause):
                continue
            sentence = value is clause
            pair = source_evidence(value.evidence, source_weight)
            entry = self.close(value, pair=pair, sentence=sentence, force=not sentence)
            roots[id(value)] = entry
            record = self.prepare(value)
            point = self.event_point(value, entry[0])
            if point is not None:
                event = ConceptualMeaning.from_description(point,
                    bindings={'_relations': (entry[1],)} if entry[0] == RELATION else {},
                    extension=getattr(value.identity.get('result_composition'), 'extension', ()))
                self.working.append_meaning(event, evidence=pair)
            if record.get('mention'):
                mention = entry
                if entry[0] != OCCURRENCE:
                    mention = self._write_occurrence(record, pair=(0., 0.), sentence=False,
                        metadata=value.meaning, stream=-1, surprise=-1.)
                self._mentions[id(record['value'])] = mention
        return roots[id(clause)], roots

    def preflight(self):
        # At worst every binary semantic term is a relation and every leaf or
        # compressed child an occurrence. Reserve the whole transaction first.
        relations = sum((2 if r['value'].operation == 'define' else 1)
                        if len(r['children']) == 2 and r['value'].operation in self._assertions else 0
                        for r in self._planned.values())
        if int(self.alloc.next_id) + relations > self.parts.capacity:
            raise OverflowError('LTM1 construction capacity exhausted before close')
        self.owner._preflight_concept_allocation(0, context='semantic closing')


    def closing_point(self, record):
        """One entry value: the compressed idea or the chain's head idea."""
        if record['resolved'] and record['value'].operation not in self._assertions:
            return record['value'].point
        for child in record['children']:
            point = self.closing_point(child)
            if point is not None:
                return point
        reference = record['reference']
        if reference is not None:
            from ChainRead import point, head_idea
            return head_idea(self.store, reference[1]) if reference[0] == RELATION else point(self.store, reference)
        return record['value'].point if not record['children'] else None

    def _equality_member(self, reference):
        from ChainRead import envelope, point
        pool = self.owner.mtm
        token = pool.token_of(reference[1] if reference[0] == SYMBOL else envelope(self.store, reference))
        value = pool.value_of(token) if token is not None else point(self.store, reference)
        return token, value

    def _distinct_member(self, member, token, value, witness):
        other, other_token, previous = witness
        if member == other:
            return False
        if token is not None and other_token is not None:
            return token != other_token and not torch.equal(value.detach().to(previous), previous)
        start = self.store.when_start
        if token is None and other_token is None and member[0] == other[0] == OCCURRENCE and start is not None:
            return not torch.equal(value[start-WHERE_WIRES:start+4].detach().to(previous), previous[start-WHERE_WIRES:start+4])
        return False

    def observe_members(self, left, right, evidence_refs, words=(None, None)):
        """Both endpoints see the same admitted row, including a promoted token's origin."""
        from util import TheXMLConfig
        threshold = float(TheXMLConfig.space('ConceptualSpace', 'raiseEvidence', 0.))
        if not 0 <= threshold <= 1:
            raise ValueError('raiseEvidence must lie in [0, 1]')
        row = self.parts.find(*evidence_refs)
        if row is None:
            raise ValueError('equality observation requires its durable evidence')
        if left == right or not float(self.parts.truth_plus[row]) > threshold:
            return
        if left[0] == right[0] == SYMBOL:
            # The statement that the two are the same: one symbol holding
            # both, found by its fit or made.
            self.owner.same_thing(left[1], right[1])
        for member, side, word in ((left, right, words[1]), (right, left, words[0])):
            self._admit_member(member, side, word, evidence_refs, threshold)

    def _admit_member(self, member, side, word, evidence_refs, threshold):
        from ConceptIndex import index_part_row, unbound_label
        if (SYMBOL, NULL_CONCEPT) in (member, side):
            return
        order = self.owner._concept_source_order(member)
        if order < 0:
            return
        shared_order = self.owner._concept_source_order(side)
        if (side[0] == SYMBOL and ('part-base', side[1]) in self.alloc.relate_idx
                and order + 1 == shared_order):
            index_part_row(self.owner, member, side)
            return
        key = side[1] if side[0] == SYMBOL else side
        shared = side
        if side[0] == OCCURRENCE:
            shared_token, _ = self._equality_member(side)
            if shared_token is not None:
                key = shared_token
                shared = (OCCURRENCE, int(shared_token[-1]))
        parent = self.alloc.relate_idx.get(('part-kind', shared, order + 1))
        if parent is not None:
            index_part_row(self.owner, member, (SYMBOL, parent))
            return
        if order != shared_order:
            if not unbound_label(self.owner, side):
                return
            key = (side, order)
        token, value = self._equality_member(member)
        if value is None or (token is None and member[0] != OCCURRENCE):
            return
        # The first seat keeps its original checkpoint key. All additional
        # seats draw on the same fixed witness slab and can be renewed in place.
        empty = None
        members = []
        for i in range(self.alloc.raise_count - 1):
            seat = key if i == 0 else ('witness', key, i)
            witness = self.alloc.singleton_members.get(seat)
            if witness is not None:
                old_refs = self.alloc.singleton_rows.get(seat, (witness[0], side))
                old_row = self.parts.find(*old_refs)
                if (old_row is not None and float(self.parts.truth_plus[old_row]) > threshold
                        and self.owner._concept_source_order(witness[0]) == order):
                    if old_refs == evidence_refs or not self._distinct_member(member, token, value, witness):
                        return
                    members.append(witness[0])
                    continue
            if empty is None:
                empty = seat
        if empty is not None:
            self.alloc.remember_singleton(empty, member, token, value, replace=True)
            self.alloc.singleton_rows[empty] = evidence_refs
            return
        if all(ref[0] == SYMBOL for ref in (*members, member)):
            # Check for an existing fit first: a concept one order above the
            # members whose entries read their symbols and nothing else.
            fit = self.owner.concept_fit([ref[1] for ref in (*members, member)], order + 1)
            if fit is not None and ('part-kind', shared, order + 1) not in self.alloc.relate_idx:
                self.alloc.relate_idx['part-kind', shared, order + 1] = fit
                self.alloc.relate_idx['part-base', fit] = shared
        parent = index_part_row(self.owner, members[0], shared)
        for admitted in (*members[1:], member):
            if index_part_row(self.owner, admitted, shared) != parent:
                raise RuntimeError('equality witnesses disagree on their shared parent')
        names = (word,) if 'word' in self.alloc.symbol_types.get(word, ()) else ()
        if not names and side[0] == SYMBOL:
            names = ((side[1],) if 'word' in self.alloc.symbol_types.get(side[1], ())
                     else self.owner.definitions.words(side[1]))
        for name in names:
            self.owner.interpret.define(name, parent)

    def _observe_equality(self, left, right, record, pair):
        words = tuple(child['value'].word_id for child in record['children'])
        self.observe_members(left, right, (left, right), words)

    def occurrence_reference(self, record):
        """The identity a located mention carries, readable before admission."""
        if record.get('selected_reference') is not None:
            return record['selected_reference']
        term, children = record['value'], record['children']
        reference = record['identity']
        if term.binding is not None:
            # A later semantic projection may rewrite _entries as a relation.
            # The selected introduction still names its own located mention.
            reference = self._mentions.get(id(term.binding),
                self._entries.get(id(term.binding), reference))
        if (term.applied or term.operation in ('change', 'verb')) and children:
            child = children[0 if term.operation == 'change' else -1]
            reference = child['reference']
            if reference is None or reference[0] != OCCURRENCE:
                reference = self._entries.get(id(child['value'])) or reference
        return reference

    def occurrence_bindings(self, record, metadata):
        """The identity metadata shared by the arrival read and its writer."""
        term = record['value']
        marks = {} if metadata is None else dict(metadata.bindings)
        reference = self.occurrence_reference(record)
        if reference is not None and not (reference[0] == SYMBOL and self.owner.interpret.no_object(reference[1])):
            from ChainRead import envelope
            identity = envelope(self.store, reference)
            if term.binding is not None or record.get('selected_reference') is not None:
                # The kept binding selects this reference. Metadata from the
                # pre-bind meaning must not point the written alias at a
                # different concept (and therefore a different order).
                marks['_identity'] = identity
            else:
                marks.setdefault('_identity', identity)
        return marks

    def occurrence_order(self, clause, *, context=None):
        """Read the native order this prepared occurrence will retain."""
        context = clause if context is None else context
        nodes, visited = [], set()
        def prepare(node):
            if id(node) in visited:
                return
            visited.add(id(node))
            for child in (*node.children, *node.companions):
                prepare(child)
            nodes.append(node)
            self.prepare(node)
        prepare(context)
        prepare = None  # the recursive reader would hold the clause in a cycle
        located = set()
        for node in nodes:
            record = self._planned[id(self._terms[id(node)])]
            term = record['value']
            assertion = term.operation in self._assertions and len(record['children']) == 2
            if ((node is context or node in context.companions or node.reference_request is not None
                    or node.identity is not None)
                    and (record.get('mention') or term.binding is not None
                         or (record['resolved'] and not assertion) or not record['children'])):
                located.add(id(term))
        def order(record, metadata, active):
            term = record['value']
            if id(term) in active:
                raise ValueError('an occurrence order contains a dependency cycle')
            active = {*active, id(term)}
            target = None
            if record.get('selected_reference') is not None:
                pass
            elif term.binding is not None:
                target = self._planned[id(term.binding)]
            elif (not dict(metadata.bindings).get('_identity')
                    and (term.applied or term.operation in ('change', 'verb')) and record['children']):
                child = record['children'][0 if term.operation == 'change' else -1]
                if child['reference'] is None or child['reference'][0] != OCCURRENCE:
                    target = child
            if target is not None and id(target['value']) in located:
                # close writes this child before the parent and then reads
                # its occurrence, whose metadata can differ from the original
                # concept reference (notably a lexical witness's denotation).
                return order(target, target['metadata'], active)
            marks = self.occurrence_bindings(record, metadata)
            identity = marks.get('_identity')
            if identity:
                if identity[0] == 'ltm':
                    index = self.store.location(identity)
                    return 0 if index is None else self.store.order_of_row(index)
                return self.owner._concept_source_order(identity[-1]) if identity[0] == 'sym' else 0
            names = tuple(marks.get('_forward_references', ()))
            if len(names) == 1 and names[0][0] == 0:
                return self.owner._concept_source_order(names[0][1])
            return 0
        try:
            return order(self.prepare(clause), clause.meaning, set())
        finally:
            order = None  # the recursive reader would hold the clause in a cycle

    def _write_occurrence(self,record,*,pair,sentence,metadata,stream,surprise,stm_idea=None):
        term=record['value']
        def pending(value):
            source = value.get('metadata')
            data = {} if source is None else dict(source.bindings)
            if any(data.get(name) for name in
                   ('_open_references', '_forward_references', '_unresolved_operands')):
                return source
            children = tuple(child for item in value['children']
                             if (child := pending(item)) is not None)
            if not children:
                return None
            source = source or ConceptualMeaning.from_description(self.store._fit(value['value'].point))
            offset = len(source.constituents)
            # Compression retires the durable operator chain, not the
            # unfilled operands within it. Their descriptions belong to MTM.
            data['_unresolved_operands'] = tuple(
                (0, ('constituent', offset+i)) for i in range(len(children)))
            return replace(source, bindings=data, constituents=(*source.constituents, *children))
        working = pending(record)
        if working is not None:
            metadata = working
        marks=self.occurrence_bindings(record,metadata)
        reference=self.occurrence_reference(record)
        if reference is not None and reference[0]==RELATION:
            self.relation_dependencies.add(reference[1])
            marks.pop('_identity',None)
        destination = self.store if self.working is None else self.working
        first = len(destination)
        entry = getattr(self, 'episode', None) if sentence else None
        if (stm_idea is not None and working is None
                and 'percept_value' not in record and term.operation != 'sign'
                and not marks.get('_open_references')
                and not (marks.keys() - {'_identity', '_evidence_pair', '_open_references'})
                and (entry is not None or not term.extension)):
            # A closed idea has no outstanding MTM teaching operands. The
            # selected STM row already contains the result of the numerical fold.
            row = self.owner.mtm.consolidate_idea(destination, *stm_idea, pair,
                                                  marks.get('_identity'), entry, surprise)
        else:
            content=term.point
            if 'percept_value' in record or term.operation=='sign':
                content=record.get('percept_value')
                if content is None: content=torch.zeros_like(term.point)
            point = self.store._fit(content)
            positive = metadata is None or metadata.polarity
            extension = getattr(term, 'extension', ()) or ()
            if (self.working is not None and entry is None and extension
                    and self.store.episodic_capacity and self.store.owner() is not None):
                from EpisodicMemory import tree_entry
                entry = tree_entry(self.store, extension)
            names = {} if self.working is None else {'name': self.working.name_for(term,
                sentence=sentence, count=max(1, sum(pole > 0 for pole in pair)))}
            native_binding = not marks or (marks.keys() == {'_identity'} and marks['_identity'] is not None)
            if self.working is not None and positive and native_binding:
                row = destination.append_closed_idea(point, identity=marks.get('_identity'),
                    evidence=pair, entry=entry, surprise=surprise, **names)
            else:
                value = ConceptualMeaning.from_description(point, bindings=marks, polarity=positive,
                                                          extension=extension)
                row = destination.append_meaning(value, evidence=pair, surprise=surprise,
                                                 entry=entry, **names)
            if metadata is not None and self.working is None:
                for index in range(first, len(destination)):
                    self.owner.mtm.hold_pending(self.store.occurrence_of(index),
                        replace(metadata,bindings=marks))
        result=OCCURRENCE,destination.row_name(row)
        if self.working is not None:
            self.staged_points[id(term)] = destination.slots[row]
        self.occurrence_groups[destination.occurrence_of(row)] = tuple(
            destination.occurrence_of(index) for index in range(first, len(destination)))
        self.occurrences.add(result[1])
        return result

    def entry_kind(self, record, *, sentence=False, force=False):
        """The writer's storage choice, also read before a link departure."""
        term, children = record['value'], record['children']
        if (not sentence and not force and record['reference'] is not None
                and (not children or not term.applied and term.operation not in (*self._assertions, 'change', 'verb'))):
            return record['reference'][0]
        forced = (force or (sentence and record.get('selected_reference') is not None)) and (
            term.binding is not None or record.get('mention'))
        return RELATION if term.operation in self._assertions and len(children) == 2 and not forced else OCCURRENCE

    def event_point(self, clause, kind):
        """Separate event content, when the ordinary clause row cannot hold it."""
        if clause.identity is None or clause.identity.get('event') is None:
            return None
        from IdentityRows import carrier
        point = clause.identity['result']
        record = self.prepare(clause)
        if kind == OCCURRENCE and torch.equal(carrier(self.owner, point),
                                              carrier(self.owner, record['value'].point)):
            return None
        return point

    def event_order(self, clause, *, context):
        record = self.prepare(clause)
        kind = self.entry_kind(record, sentence=clause is context, force=clause is not context)
        # A separate event is written from its point, without a referent.
        if self.event_point(clause, kind) is not None:
            return 0
        return self.occurrence_order(clause, context=context)

    def _write(self,record,*,pair=(0.,0.),sentence=False,metadata=None,
               stream=-1,surprise=-1.,force=False,retained=None):
        term = record['value']
        forced_occurrence = (force or (sentence and record.get('selected_reference') is not None)) and (
            term.binding is not None or record.get('mention'))
        # A sentence entry owns its kind, address and time even when its
        # projected head was already written as an embedded working mention.
        # An earlier projection can also have written this term as a chain.
        # That chain cannot stand in for a determined mention's occurrence.
        if (id(term) in self._entries and not sentence
                and not (forced_occurrence and self._entries[id(term)][0] != OCCURRENCE)):
            return self._entries[id(term)]
        children = record['children']
        if metadata is None:
            metadata = record.get('metadata')
        assertion = term.operation in self._assertions and len(children) == 2
        if (not sentence and not force and record['reference'] is not None
                and (not children or not term.applied and term.operation not in (*self._assertions, 'change', 'verb'))):
            result = self._working_reference(record['reference'])
        elif self.entry_kind(record, sentence=sentence, force=force) == OCCURRENCE:
            stm_idea = None
            if retained is not None:
                source, (kind, name) = retained
                if kind == OCCURRENCE and source.index_of_row(name) is not None:
                    stm_idea = source, name
            result = self._write_occurrence(record,pair=pair,sentence=sentence,
                metadata=metadata,stream=stream,surprise=surprise,stm_idea=stm_idea)
        else:
            retained_children = (None, None)
            if retained is not None:
                source, (kind, name) = retained
                if kind == RELATION:
                    endpoints = source.parts.references(name)
                    if term.operation == 'whole':
                        endpoints = endpoints[::-1]
                    retained_children = tuple((source, ref) for ref in endpoints)
            left, right = (self._write(child, stream=stream, retained=head)
                           for child, head in zip(children, retained_children, strict=True))
            if term.operation == 'whole':
                left, right = right, left
            row = self._pair(left, right, pair, surprise)
            self.edges.append(row)
            if term.operation == 'define':
                # A kept definition consists of ordinary Part rows. Its
                # opposite direction is not a new durable relation kind.
                reverse = self._pair(right, left, pair, surprise)
                self.edges.append(reverse)
            if (self.working is None and assertion and left[0] == SYMBOL
                    and right[0] == SYMBOL and pair[0] > 0
                    and hasattr(self.owner, 'queue_relation')):
                # Consolidation takes the input first and its reader second.
                source, reader = (right, left) if term.operation == 'has-a' else (left, right)
                self.owner.queue_relation(
                    int(source[1]), int(reader[1]),
                    row_handle=int(row), kind='is-a' if term.operation == 'is-a' else 'has-a', trust=float(pair[0]),
                )
                if term.operation == 'define':
                    self.owner.queue_relation(
                        int(right[1]), int(left[1]),
                        row_handle=int(reverse), kind='has-a', trust=float(pair[0]),
                    )
            promoted = False
            if self.working is None and assertion and term.operation in ('equal', 'define', 'part', 'assertPart') and pair[0] > 0:
                from FamiliarTier import define_pending
                if 'percept_value' in children[0]:
                    # Commit owns the new occurrence and opens its independent
                    # token before finish_definitions resolves this evidence.
                    # This is the close's selected percept request. A unary
                    # operation over a sign may instead denote another idea;
                    # its descendant's null token is not that idea's token.
                    other_word = children[1]['value'].word_id
                    self.owner.__dict__.setdefault('_kept_definition_witnesses', []).append(
                        (left, right, None, other_word, True))
                    promoted = True
                elif (term.operation in ('equal', 'define') or left[0] != SYMBOL or right[0] != SYMBOL
                      or not (self.owner.interpret.no_object(left[1])
                              and self.owner.interpret.no_object(right[1]))):
                    # Two bare word symbols can stand in a Part relation.
                    # Neither supplies a witnessed object for a definition.
                    word = children[0]['value'].word_id
                    word = None if word in (None, -1, 0) else word
                    promoted = define_pending(self.owner, left, right, word=word)
                    if not promoted:
                        self.owner.__dict__.setdefault('_kept_definition_witnesses', []).append((left, right, word, None, False))
            if self.working is None and assertion and term.operation in ('equal', 'define'):
                self.alloc.singletons.add(right[1] if right[0] == SYMBOL else right)
                if not promoted:
                    self._observe_equality(left, right, record, pair)
            result = RELATION, row
        self._entries[id(term)] = result
        self.symbols[id(term)] = result[1] if result[0] == SYMBOL else None
        return result

    def close(self,clause,*,pair=(0.,0.),sentence=False,
              stream=-1,surprise=-1.,force=False,retained=None):
        record = self._planned[id(self._terms[id(clause)])]
        result = self._write(record,pair=pair,sentence=sentence,
            metadata=clause.meaning,stream=stream,surprise=surprise,
            force=force, retained=retained)
        return result
