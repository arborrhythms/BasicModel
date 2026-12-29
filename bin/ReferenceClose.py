"""Individual membership at a kept close, with access-bounded revision.

Operations decide mint versus bind. This owner decides only *which* accessible
individual explains a binding. Its inputs are native concept rows and accessible LTM occurrences.
The owner's MTM retains token membership between kept closes.
Trial plans are read-only. Occurrence points are immutable under revision.
"""
from dataclasses import replace
import hashlib

import torch
from architecture import WHERE_WIRES
from Memory import NULL_CONCEPT
from torch import nn
from ConceptualMatch import match


def close_gap(distance):
    """Reciprocal close distance beside the long-horizon time code."""
    from RowTime import encoder
    distance = max(0, distance)
    gap = encoder().encode(distance)
    # The coarse cosine rounds to one throughout a short MTM window.
    # Use its slot for a bounded decay. Both fine phase wires remain intact.
    return torch.cat((gap[:1], gap.new_full((1,), 1. / (1 + distance)), gap[2:]))


def excluded_evidence(pairs, left, right):
    """Opposing exclusive coordinates after removing both readings' common support."""
    width = pairs.shape[-1]
    def support(value):
        seen = value[..., :width] >= .3
        return torch.nn.functional.pad(seen, (0, width - seen.shape[-1]))
    a, b = support(left), support(right)
    return (pairs & (a & ~b)[..., :, None] & (b & ~a)[..., None, :]).any(dim=(-2, -1))

# The features the policy weighs for each candidate: two coverages, the
# prediction, the prime and the form; the candidate's and the request's
# roles; the overlap of places, how far back the last mention lies (a code
# of four), the difference from the last member and presence in STM.
FEATURES = 14


def constituents(clause):
    seen, result = set(), []
    def visit(node):
        if id(node) in seen:
            return
        seen.add(id(node))
        if node.reference_request is not None and (node.order == 1 or 'compose_bind' in node.reference_request or node.reference_request.get('interpret_leaf') or (node.reference_request.get('sign_leaf') or node.reference_request.get('no_op_leaf'))):
            result.append(node)
        for child in (*node.children, *node.companions):
            visit(child)
    if clause is not None:
        visit(clause)
    return result


class ReferenceClose(nn.Module):
    def __init__(self, components):
        super().__init__()
        object.__setattr__(self, 'components', components)
        # G0: added defining parts enlarge the native code support. Request
        # coverage therefore ties underspecified re-mentions at initialization;
        # candidate coverage remains a separately trainable content feature.
        self.policy = nn.Parameter(torch.tensor([0., 1., 1., 1.] + [0.] * (FEATURES - 4)))
        from util import TheXMLConfig
        from IdentityCredit import BindTargetCritic
        self.bind_target = BindTargetCritic() if TheXMLConfig.get('architecture.bindTargetCritic', default=False) else None
        self.last_audit = ()

    @property
    def store(self):
        return self.components.owner._closed_clause_store()

    def address(self, reference):
        if isinstance(reference, tuple):
            if reference[:1] == ('candidate',):
                pool = self.components.owner.mtm
                entry = pool.entries.get(pool.token_of(reference))
                return None if entry is None else entry.symbol
            if len(reference) == 2 and reference[0] == 'sym':
                return int(reference[1])
            if len(reference) != 3 or reference[:2] != ('ltm', self.store.address_domain):
                return None
            from Occurrence import operand_name
            return operand_name(reference[2])
        return reference

    def origin_reference(self, tag, address):
        """Decode a kept journal origin without aliasing pool and LTM keys."""
        if tag == 1:
            return int(address)
        if tag == 2:
            return ('ltm', self.store.address_domain, int(address))
        if tag == 5:
            return ('candidate', int(address))
        return None

    def coordinates(self, point):
        from IdentityRows import coordinates
        return coordinates(self.components.owner, point)

    def predicate_coordinates(self, point):
        from IdentityRows import coordinates
        return coordinates(self.components.owner, point)

    @staticmethod
    def _predicate_key(point):
        return hashlib.sha256(point.detach().float().cpu().contiguous().numpy().tobytes()).digest()

    def _participant_events(self):
        """Retained participant observations, in the order used for binding."""
        owner = self.components.owner
        return [(event.verb, (event.occurrence, event.role, token))
                for token, entry in owner.mtm.entries.items() for event in entry.events]

    def _participants(self):
        """Snapshot all predicate keys for inspection and restore checks."""
        from IdentityRows import point
        owner = self.components.owner
        rows = {}
        for verb, witness in self._participant_events():
            value = point(owner, self._event_symbol(verb))
            if value is not None:
                rows.setdefault(self._predicate_key(self.predicate_coordinates(value)), []).append(witness)
        return {key: tuple(dict.fromkeys(value)) for key, value in rows.items()}

    def _matching_participants(self, predicate):
        owner = self.components.owner
        events = self._participant_events()
        verbs = tuple(dict.fromkeys(verb for verb, _ in events))
        identified = [(verb, owner._concept_row_of(self._event_symbol(verb))) for verb in verbs]
        rows = [(verb, row) for verb, row in identified if row is not None]
        if not rows:
            return ()
        verbs, seats = zip(*rows)
        bank = owner.similarity_codebook
        points = self.predicate_coordinates(bank.lookup_rows(list(seats)))
        # The persisted digest compares the exact float32 bytes, including
        # signed zero. Compare the words themselves while scoring a sentence.
        points = points.detach().float().contiguous().view(torch.int32).reshape(len(rows), -1)
        query = predicate.detach().to(device=points.device, dtype=torch.float32).contiguous().view(torch.int32).reshape(-1)
        if points.shape[1] != query.numel():
            return ()
        matched = (points == query).all(-1).tolist()
        accepted = {verb for verb, match in zip(verbs, matched) if match}
        return tuple(dict.fromkeys(witness for verb, witness in events if verb in accepted))

    def _event_symbol(self, reference):
        """A captured lexical verb reads its declared object, never a word alias."""
        objects = self.components.owner.definitions.objects(reference)
        return objects[0] if len(objects) == 1 else reference

    def _derivation_symbol(self, reference):
        """Read a token's retained kind/fold without making it an individual."""
        if reference is None:
            return None
        if isinstance(reference, tuple) and reference[:1] == ('candidate',):
            return self.address(reference)
        if isinstance(reference, int) and reference > 0:
            return None if self.components.owner.interpret.no_object(reference) else reference
        if isinstance(reference, tuple) and reference[:1] == ('sym',):
            return None if self.components.owner.interpret.no_object(reference[1]) else reference[1]
        location = self.store.location(reference) if self.store is not None else None
        if isinstance(location, int):
            mtm = self.components.owner.mtm
            token = mtm.token_of(self.store.occurrence_of(location))
            if token is not None and mtm.entries[token].symbol is not None and not mtm.entries[token].pending:
                return mtm.entries[token].symbol
            value = self.store.raw_meaning_of(location).role_refs[0]
            if value is not None and value[0] == 'sym':
                return None if self.components.owner.interpret.no_object(value[1]) else self.components.owner.__dict__.get('_recurring_readings', {}).get(value[1], value[1])
            if token is None:
                identity = self.store.referent_of(location)
                token = mtm.token_of(identity)
            if token is not None:
                kind = mtm.entries[token].kind
                return None if kind == NULL_CONCEPT else kind
        return None

    def token_value(self, reference):
        """Read the identity's current value, never a union of past states."""
        return self.components.owner.mtm.value_of(reference)

    def is_forward_placeholder(self, reference, name):
        """A forward name and its own objects do not supply its missing referent.

        A selected arrival can resolve the kind without replacing the token's
        original naming symbol. That resolved kind takes precedence here.
        Anonymous recursive identities have no forward name and remain legal.
        """
        if name is None:
            return False
        owner = self.components.owner
        pool = owner.mtm
        entry = pool.entries.get(pool.token_of(reference))
        if entry is None:
            referents = (self._derivation_symbol(reference),)
        elif entry.kind not in (None, NULL_CONCEPT):
            referents = (entry.kind,)
        else:
            referents = tuple(value for value in (entry.native, entry.symbol)
                              if value is not None)
        own = {name, *owner.definitions.objects(name)}
        return bool(referents) and all(value in own for value in referents)

    def history_value(self, reference):
        """Diagnostic union of historical mentions; no live reader uses this."""
        mtm = self.components.owner.mtm
        token = mtm.token_of(reference)
        if token is None:
            return None
        entry = mtm.entries[token]
        value = self.store.point_of_row(token)
        if value is None:
            return None
        value = value.detach().clone()
        location = self.store.location(token)
        if entry.kind not in (None, NULL_CONCEPT) and self.store.raw_meaning_of(location).role_refs[0] is None:
            kind = self.store._concept_point(entry.kind)
            if kind is not None:
                size = min(value.numel(), kind.numel())
                # Each read written back is a copy: a view saved for backward
                # and then overwritten would tie the graph to itself.
                value[:size] = torch.maximum(value[:size].clone(), kind[:size].to(value))
        for occurrence in entry.occurrences[1:]:
            point = self.store.point_of_row(occurrence)
            if point is not None:
                size = min(value.numel(), point.numel())
                value[:size] = torch.maximum(value[:size].clone(), point[:size].to(value))
        return value

    def prediction(self, identity, predicate, role):
        pool = self.components.owner.mtm
        target = pool.token_of(identity)
        if target is None:
            return predicate.sum()*0
        participants = [token for _, r, token in self._matching_participants(predicate) if r == role]
        if not participants:
            return predicate.sum()*0
        count = participants.count(target)
        # Keep direct witnesses authoritative. For an unseen individual
        # reuse the role of others of its declared kind, never a null kind.
        if not count:
            kind = getattr(pool.entries.get(target), 'kind', None)
            if kind not in (None, NULL_CONCEPT):
                count = sum(getattr(pool.entries.get(token), 'kind', None) == kind
                            for token in participants)
        return predicate.new_full((), count / len(participants))

    def expected_roles(self, predicate):
        rows = self._matching_participants(self.predicate_coordinates(predicate))
        return tuple(role for role in (0, 2) if sum(r == role
            for _, r, _ in rows) >= self.components.verbs.recurrence)

    def expected_content(self, predicate, role):
        """An elided role reads what its retained participant witnesses describe."""
        value = self.predicate_coordinates(predicate)
        records = self._matching_participants(value)
        if role not in (0, 2) or sum(r == role for _, r, _ in records) < self.components.verbs.recurrence:
            return torch.zeros_like(value)
        pool = self.components.owner.mtm
        tokens = tuple(dict.fromkeys(token for _, observed_role, token in records if observed_role == role))
        descriptions = []
        for token in tokens:
            entry = pool.entries.get(token)
            if entry is not None and entry.occurrences:
                reference = entry.occurrences[-1]
                descriptions.append(self.coordinates(pool.read_member(reference, pool.reading_of(reference))))
        return torch.stack(descriptions).amax(0) if descriptions else torch.zeros_like(value)

    def prime(self, signature, stream, order):
        if stream is None:
            return signature.sum()*0
        model = getattr(self.components.owner, '_model', None)
        get_reducer = getattr(model, '_stm_reducer', None)
        reducer = None if get_reducer is None else get_reducer()
        value = getattr(reducer, '_expectation_prime', None)
        if value is None or stream is None:
            return signature.sum()*0
        value = value.stream(int(stream)).mean(order)[0].detach().to(signature)
        width = min(value.numel(), signature.numel())
        return (signature[:width]*value[:width]).sum()/signature[:width].sum().clamp_min(1e-12)

    def seat_references(self, chunks):
        """Each stream's references, identity, order and resolved token code by node."""
        from Memory import ParseFrontier
        refs, identities = chunks[ParseFrontier.REFS], chunks[ParseFrontier.IDENTITY]
        ledger = self.components.owner.mtm.reference_ledger
        resolved = ledger.reference_codes(refs, identities, self.store.address_domain)
        return torch.cat((refs.flatten(-2), identities[..., None],
                          ParseFrontier.orders(chunks)[..., None], resolved[..., None]), -1)

    def access_pages(self, chunks):
        """Fixed-width seat and ledger addresses for all preview lanes.

        Do not decode inactive or empty streams. A stale seat must not seed
        either the native identity fallback or the two typed references.
        """
        from Memory import ParseFrontier
        from ReferenceLedger import _NONE
        ledger = self.components.owner.mtm.reference_ledger
        seats = self.seat_references(chunks)
        live = chunks[ParseFrontier.READ] > 0
        empty = seats.new_tensor([-1, -1, -1, -1, -1, -1, _NONE])
        seats = torch.where(live[..., None], seats, empty)
        keys = ledger.ordered_codes('entry', ledger.entry_live)
        return seats, keys

    def _typed_pages(self, pages, streams):
        """Resolve addresses only for the variable-length clause reader."""
        from ReferenceLedger import _NONE
        seats, keys = pages
        ledger = self.components.owner.mtm.reference_ledger
        selected = seats.index_select(0, seats.new_tensor(streams))
        from MemoryLink import unpooled
        free = unpooled(ledger, self.store.address_domain, selected[..., 0], selected[..., 1])
        packed = torch.cat((selected, free[..., None]), -1)
        values = torch.cat((keys, packed.flatten())).tolist()
        retained = ledger._decode('entry', (v for v in values[:len(keys)] if v != _NONE))
        width = packed.size(-1)
        stride = seats.size(1) * width
        result = {}
        for b, row in enumerate(streams):
            start = len(keys) + b * stride
            offsets = range(start, start + stride, width)
            result[row] = ([values[i:i + width - 1] for i in offsets], retained,
                           [values[i + width - 1] for i in offsets])
        return result

    def accessible(self, chunks, *, stream=None, include_pool=True, seats=None, page=None):
        """Read identities from shared chunks, optionally adding the live MTM
        pool. ``seats``: their :meth:`seat_references`, where already read."""
        from Memory import ParseFrontier
        if len(chunks) != len(ParseFrontier.FIELDS) or not all(torch.is_tensor(value) for value in chunks):
            raise ValueError('reference access requires the shared chunk tuple')
        store, pool = self.store, self.components.owner.mtm
        from Spaces import _concept_alloc_of
        alloc = _concept_alloc_of(self.components.owner)
        records, tokens = {}, []
        # MTM indexes the two tagged references and the fallback identity.
        # Read their bounded STM seats together, keeping the value tensors live.
        orders = set()
        if page is None:
            seats = self.seat_references(chunks) if seats is None else seats
            pages = seats.tolist()
        else:
            pages = [page[0]]
        keys = iter(pool.reference_ledger._decode('entry', (row[-1] for page in pages for row in page)))
        for b, stream_page in enumerate(pages):
            for position, (left_kind, left, right_kind, right, identity, order, _) in enumerate(stream_page):
                if order > 0:
                    orders.add(order)
                token = next(keys)
                if token is not None:
                    tokens.append(token)
                elif identity >= 0 and identity in alloc.individuals and identity not in alloc.retired:
                    records[identity] = ('sym',identity), dict(role=0,
                        position=(position,0),identity=identity,value=chunks[0][b,position])
                for tag, reference in ((left_kind, left), (right_kind, right)):
                    if tag == ParseFrontier.OCCURRENCE:
                        row = store.index_of_row(reference)
                        if row is not None:
                            tokens.extend(pool.tokens_at(store.occurrence_of(row)))
        if include_pool:
            tokens.extend(pool.live_keys() if page is None else page[1])
        # A retained, unpooled idea can start a collection on its next link.
        from MemoryLink import chunk_candidates
        for order in orders:
            for address, record in chunk_candidates(self.components.owner, 'reference', order, stream, page=page).items():
                records.setdefault(address[-1], (store.location(address), dict(record, identity=address)))
        unique_tokens = tuple(dict.fromkeys(tokens))
        window_tokens = []
        for key in unique_tokens:
            entry = pool.entries[key]
            if (entry.order is None and entry.refinement.get('member_kind', 'reference') == 'reference'
                    and pool.in_window(entry, stream)):
                window_tokens.append(key)
        for position, key in enumerate(window_tokens):
            entry = pool.entries[key]
            records.pop(entry.native,None)
            # Chunks determine accessibility; the held token supplies its
            # bounded mention history. Reading that history never admits an
            # unpooled LTM occurrence or replaces the current working value.
            uses = [(occurrence,store.location(occurrence)) for occurrence in entry.occurrences]
            uses = [(occurrence,row) for occurrence,row in uses if isinstance(row,int)]
            # A mention's history needs the order of its rows and no time:
            # the store names its rows in the order it wrote them.
            # The typed token already owns every mention in this close.
            # A collection may share a member owned by a different token.
            # Resolve only these payloads instead of exporting the name slab.
            references = tuple((address, name.reading) for address in entry.occurrences
                               if (name := pool.names.get(address)) is not None and name.token == key)
            value = pool.value_of(entry, references=references)
            for use,(occurrence,location) in enumerate(uses):
                following = uses[use+1][0][-1] if use+1 < len(uses) else float('inf')
                events = [event for event in entry.events
                          if event.occurrence[:-1] == occurrence[:-1]
                          and occurrence[-1] <= event.occurrence[-1] < following]
                event = events[-1] if events else None
                records[occurrence[-1]] = location, dict(role=0 if event is None else event.role,
                    position=(position,use), identity=entry.native or key,token=key,
                    value=value, mention_value=store.point_of_row(occurrence),
                    predicate=None if event is None else event.verb)
        return records

    def context_records(self, frames):
        """Read the predictor/thought's own address context, independently of STM."""
        from Spaces import _concept_alloc_of
        store, records = self.store, {}
        if store is None:
            return records
        alloc, mtm = _concept_alloc_of(self.components.owner), self.components.owner.mtm
        for position, frame in enumerate(frames):
            for identity in frame.symbol_ids:
                if identity in alloc.individuals and identity not in alloc.retired:
                    records[identity] = ('sym', identity), dict(role=0,
                        position=(position, 0), identity=identity)
            activations = list(frame.activations)
            location = store.location(frame.occurrence) if frame.occurrence is not None else None
            if isinstance(location, int):
                ref = store.occurrence_of(location)
                if (not any(item[0] == ref for item in activations)
                        and (store.order_of_row(location) == 1 or mtm.token_of(ref) is not None)):
                    activations.append((ref, None, 0))
            for token, entry in (() if frame.activations else mtm.entries.items()):
                for event in entry.events:
                    if event.occurrence[-1] == frame.row_id:
                        activations.append((token, entry.native or entry.symbol, event.role))
            for occurrence, identity, role in activations:
                index = store.location(occurrence)
                token = mtm.token_of(occurrence)
                if index is None:
                    if identity is None or identity not in alloc.individuals:
                        continue
                    index = ('sym', identity)
                predicate = None
                if token is not None:
                    events = [event for event in mtm.entries[token].events
                              if event.role == role and event.occurrence[-1] == frame.row_id]
                    predicate = events[-1].verb if events else None
                records.pop(identity, None)
                records[occurrence[-1]] = index, dict(role=role,
                    position=(position, len(records)), identity=(mtm.entries[token].native if token is not None else None) or token or identity or occurrence,
                    predicate=predicate)
        return dict(tuple(records.items())[-self.components.source_capacity:])

    def occurrences(self, row):
        frame = __import__('ReferenceContext').SituationFrame.from_store(self.store, row)
        return tuple(('sym', context['identity']) if isinstance(context['identity'], int)
                     else context['identity'] or self.store.occurrence_of(location)
                     for location, context in self.context_records((frame,)).values())

    def prior(self, features, eligible, fresh):
        """Reference policy on device-resident hypotheses including a new identity."""
        with torch.autocast(features.device.type, enabled=False):
            scores = self.logits(features.float())
            legal = eligible | fresh
            scores = torch.where(fresh, 0., scores)
            scores = scores.masked_fill(~legal, torch.finfo(scores.dtype).min)
            return scores.softmax(-1) * legal

    def logits(self, features, cue=None):
        """Score the retained alternatives of the choice."""
        if self.bind_target is not None:
            return self.bind_target(features.detach())
        return features.detach() @ self.policy.clone()

    def cue(self, value):
        # A form identifies the symbol whose learned conceptual region is
        # read. Its perceptual coordinates never enter a content comparison.
        from IdentityRows import carrier
        return carrier(self.components.owner, value)

    def exclusion_pairs(self, *, order=None):
        """Exclusions witnessed by eight retained occurrences on each side.

        Every retained idea counts in its own order, irrespective of reference
        resolution or how it was produced. Reads do not create observations.
        """
        derived = getattr(self.components.owner.similarity_codebook, 'mereology', None)
        start = 0 if derived is None else derived.percept_event_width
        return self.store.coordinate_exclusions(start, order=order)

    def exclusion_mask(self, *, order=None):
        """Symmetric order-by-coordinate mask for device bind menus."""
        derived = getattr(self.components.owner.similarity_codebook, 'mereology', None)
        start = 0 if derived is None else derived.percept_event_width
        return self.store.coordinate_exclusion_mask(start, order=order)

    def exclusion_query(self, *, order):
        """Read observed exclusion once, for grouping or a bind's candidates."""
        pairs = self.exclusion_mask(order=order)
        if pairs is None:
            return lambda a, b: False
        if order is None:
            pairs = pairs.any(0)
        return lambda a, b: excluded_evidence(pairs, a, b)

    def individuals(self, records):
        """Compute the current identities from their codes and accessible uses.

        The result owns working vectors only. Neither a bank row, an occurrence
        nor the activation/address index is changed by this interpretation.
        """
        from IdentityRows import point
        from MemoryLink import Occurrence, member_order
        from functools import cache
        owner, pool = self.components.owner, self.components.owner.mtm
        @cache
        def current_value(token):
            # Several retained uses can name one unchanged live collection.
            # This working read lasts only for this interpretation.
            return pool.value_of(pool.entries[token])
        def contracts(identity, members):
            result = set()
            for member in members:
                entry = pool.entries.get(member['token'])
                metadata = {} if entry is None else entry.refinement
                order = metadata.get('member_order')
                if order is None:
                    order = member_order(owner, Occurrence(identity,
                        concept=identity if isinstance(identity, int) else None))
                result.add((metadata.get('member_kind', 'reference'), order))
            return result
        @cache
        def baseline(identity):
            if isinstance(identity, int):
                return point(self.components.owner, identity)
            if identity in self.components.owner.mtm.entries:
                index = self.store.location(identity)
                return self.store.point_of_row(identity) if isinstance(index, int) else current_value(identity)
            return None
        groups = {}
        for address, (location, original) in records.items():
            context = dict(original)
            identity = context.get('identity')
            if identity is None:
                identity = self.store.occurrence_of(location)
            native = baseline(identity)
            observed = context.get('mention_value',context.get('value'))
            if observed is None:
                observed = self.store.point_of_row(self.store.occurrence_of(location)) if isinstance(location, int) else native
            if observed is None:
                continue
            context['content'] = self.coordinates(observed)
            context['match_value'] = observed.detach().to(owner.similarity_codebook.W)
            context['location'] = location
            context['address'] = address
            context['native'] = native
            # A native symbol may be present in two independent streams. Its
            # working state is reached through this frame's occurrence only.
            context['token'] = context.get('token') or (self.components.owner.mtm.token_of(self.store.occurrence_of(location))
                                if isinstance(location, int) else None)
            groups.setdefault(identity, []).append(context)
        def predicate(member):
            reference = member.get('predicate')
            value = None if reference is None else self.store._concept_point(reference)
            return None if value is None else self._predicate_key(self.predicate_coordinates(value))
        # Exclusion is a query over retained uses. No learned cooccurrence
        # table or word class supplies it, and no result is written to LTM.
        @cache
        def contradiction(order):
            return self.exclusion_query(order=order)
        def member_space(identity, member):
            return next(iter(contracts(identity,(member,))))[1]
        for identity, members in tuple(groups.items()):
            anchors = []
            for member in reversed(members):
                if not anchors or any(member_space(identity,member) != member_space(identity,anchor)
                                      or contradiction(member_space(identity,member))(member['content'], anchor['content'])
                                      for anchor in anchors):
                    anchors.append(member)
            if len(anchors) < 2:
                continue
            # A split names another already present occurrence. It does not
            # mint a symbol or edit an older binding to create that identity.
            identities = [identity, *(self.store.occurrence_of(anchor['location'])
                                       for anchor in anchors[1:])]
            partitions = {key: [] for key in identities}
            for member in members:
                scores = [(match(member['match_value'], anchor['match_value'],
                                  codebook=owner.similarity_codebook)[1] +
                          int(predicate(member) == predicate(anchor)))
                          if member_space(identity,member) == member_space(identity,anchor)
                          else member['content'].new_full((), -torch.inf) for anchor in anchors]
                selected = identities[int(torch.stack(scores).argmax())]
                partitions[selected].append(member)
            groups.pop(identity)
            groups.update({key: members for key, members in partitions.items() if members})
        # Reinterpretation is local to these accessible uses. Shared later
        # distinguishing content can reconcile two initial names. Mere common
        # kind content at mint time supplies no such evidence.
        keys = list(groups)
        def _base_ge(key):
            native = baseline(key)
            return None if native is None else self.coordinates(native) >= .3

        for offset, left in enumerate(keys):
            if left not in groups:
                continue
            for right in keys[offset+1:]:
                if right not in groups:
                    continue
                a, b = groups[left], groups[right]
                # Shared descriptive content cannot reconcile collections of
                # different kinds or orders. A trial must read the same
                # collection contract that its selected identity will commit.
                if len(contracts(left, a) | contracts(right, b)) != 1:
                    continue
                base_a, base_b = _base_ge(left), _base_ge(right)
                if base_a is None or base_b is None:
                    continue
                width = min(len(base_a), len(base_b))
                init_ge = base_a[:width] | base_b[:width]
                def _filter_new_support(members):
                    return [
                        member for member in members
                        if bool(((member['content'][:width] >= .3) & ~init_ge[:len(member['content'])]).any())
                    ]
                newer_a, newer_b = _filter_new_support(a), _filter_new_support(b)
                common = any(any(bool(coverage == 1) for coverage in
                    match(x['match_value'], y['match_value'], codebook=owner.similarity_codebook))
                    and predicate(x) == predicate(y) for x in newer_a for y in newer_b)
                if common and not any(contradiction(member_space(left,x))(x['content'], y['content']) for x in a for y in b):
                    groups[left].extend(groups.pop(right))
        result = {}
        for identity, members in groups.items():
            native = baseline(identity)
            current = [current_value(x['token']) for x in members if x['token'] is not None]
            if current:
                # Revision may group several tokens on read. Join their current
                # states; a historical occurrence must not resurrect old state.
                value = torch.stack(current).amax(0)
                latest = max(members, key=lambda x: x['position'])
                result[identity] = dict(content=self.coordinates(value), value=value,
                    role=latest['role'], position=latest['position'],
                    token=latest['token'],
                    occurrences=tuple(x['address'] for x in members))
                continue
            width = native.numel() if native is not None else max(x['content'].numel() for x in members)
            value = native.detach().clone() if native is not None else members[-1]['content'].new_zeros(width)
            for member in members:
                observed = member['content'].to(value)
                size = min(width, observed.numel())
                # The read is a copy: a view saved for backward and then
                # overwritten would tie the graph to itself, never freed.
                value[:size] = torch.maximum(value[:size].clone(), observed[:size])
            latest = max(members, key=lambda x: x['position'])
            result[identity] = dict(content=self.coordinates(value), value=value,
                role=latest['role'], position=latest['position'],
                occurrences=tuple(x['address'] for x in members))
        # The promoted concept is one higher-order member, distinct from
        # its retained lower-order path. Refinement can choose either at
        # the appropriate order without merging those two collections.
        pool = self.components.owner.mtm
        for candidate in tuple(result.values()):
            entry = pool.entries.get(candidate.get('token'))
            if entry is not None and entry.symbol is not None:
                value = point(self.components.owner, entry.symbol)
                result.setdefault(entry.symbol, dict(value=value, content=self.coordinates(value),
                    role=candidate['role'], position=candidate['position'], occurrences=()))
        return result

    def introduction_order(self, site, *, keep_reference, clause, items):
        """Read the occurrence the close writes, including a lexical witness."""
        node = site['node']
        request = node.reference_request or {}
        if request.get('sign_leaf') or request.get('no_op_leaf'):
            # PartClosing writes this surface-only leaf as a concrete
            # occurrence; its spelling's denotation is not being read.
            return 0
        from PartClosing import PartClosing
        closing = PartClosing(self.components.owner, self.store)
        introduction = dict(site, selected=('new', len(items)), mode=request['mode'],
            role=request.get('role', 0), leaves=request['leaves'], own_object=keep_reference,
            anonymous=keep_reference and request.get('forward_identity') is not None)
        # Earlier child choices must be present in this read-only preparation,
        # just as they are when the kept close writes the parent's occurrence.
        prepared, (target,) = self._prepare(clause, dict(items=[*items, introduction]),
            (site.get('source_node', node),), preview=True)
        return closing.occurrence_order(target, context=prepared)

    def score(self, content, predicate, cue, role, individuals, *, stream=None, asserted=(), where=None, when=None, percept=False, member_order=None, percept_collections=(), anaphoric=False):
        """Meet content and form, native expectation, then recency and roles."""
        if member_order is None and individuals:
            owner = self.components.owner
            groups = {}
            for identity, candidate in individuals.items():
                entry = owner.mtm.entries.get(candidate.get('token') or owner.mtm.token_of(identity))
                order = (entry.refinement.get('member_order') if entry is not None else None)
                if order is None:
                    order = candidate.get('member_order')
                if order is None:
                    order = owner._concept_source_order(identity)
                groups.setdefault(order, {})[identity] = candidate
            scored = [self.score_order(content,predicate,cue,role,group,stream=stream,
                asserted=asserted,where=where,when=when,percept=percept,
                member_order=order,percept_collections=percept_collections,anaphoric=anaphoric)
                for order,group in groups.items()]
            return (tuple(choice for choices,_,_ in scored for choice in choices),
                    torch.cat([features for _,features,_ in scored]),
                    torch.cat([logits for _,_,logits in scored]))
        if member_order is not None:
            from MemoryLink import candidate_eligible
            individuals = {identity: candidate for identity,candidate in individuals.items()
                if candidate_eligible(self.components.owner, identity, candidate,
                    kind='percept' if percept_collections or member_order == -1 else 'reference',
                    order=-1 if percept_collections else member_order, stream=stream, allow_promotion=False)}
        return self.score_order(content,predicate,cue,role,individuals,stream=stream,
            asserted=asserted,where=where,when=when,percept=percept,
            member_order=member_order,percept_collections=percept_collections,anaphoric=anaphoric)

    def score_order(self, content, predicate, cue, role, individuals, *, member_order,
                    stream=None, asserted=(), where=None, when=None, percept=False, percept_collections=(), matched=None, anaphoric=False):
        """Score an already eligible pool in its one declared geometry."""
        from IdentityRows import form_region
        raw_content = content
        coordinate_read = (lambda point: point.detach()) if percept else self.coordinates
        content = coordinate_read(content)
        codebook = None if percept else self.components.owner.similarity_codebook
        region = form_region(self.components.owner,cue)
        contradicts = self.exclusion_query(order=member_order)
        constraints = (content, *(self.coordinates(value) for value in asserted))
        choices, features = [], []
        for index, (identity, candidate) in enumerate(individuals.items()):
            if percept_collections and not (isinstance(identity, tuple) and identity[:1] == ('bp',)):
                continue
            value = coordinate_read(candidate['content']).to(content)
            if any(contradicts(own, value) for own in constraints):
                continue
            if percept_collections:
                # A collection describes its basic percepts by membership,
                # not by overlap between its bounds and a reading's code.
                from PerceptCollections import read_collection
                membership = torch.stack([read_collection(self.components.owner,
                    value.reshape(1,1,-1), edges)[0,0,0] for edges in percept_collections]).amax()
                candidate_coverage = request_coverage = membership
            elif matched is not None:
                candidate_coverage, request_coverage = matched[index].unbind()
            else:
                candidate_coverage,request_coverage = match(raw_content.detach().to(content),
                    candidate['content'].detach().to(content), codebook=codebook)
            # A bare reference has no descriptive restriction. Its content
            # overlap is a feature, not a claim of geometric containment.
            # Whole up to one rounding step: a composed member can hold a full
            # coordinate as 1 - 2**-24.
            whole = 1. - torch.finfo(candidate_coverage.dtype).eps
            if not anaphoric and matched is None and not bool(
                    (candidate_coverage >= whole) | (request_coverage >= whole)):
                continue
            form = (content.sum()*0 if region is None else match(region.to(value),
                candidate['content'].detach().to(value), codebook=codebook)[0])
            order = member_order
            if order is None:
                owner = self.components.owner
                entry = owner.mtm.entries.get(candidate.get('token') or owner.mtm.token_of(identity))
                order = (entry.refinement.get('member_order', -1) if entry is not None
                         else owner._concept_source_order(identity))
            features.append(torch.stack((candidate_coverage,request_coverage,
                self.prediction(candidate.get('token') or candidate.get('kind', identity),predicate,role),self.prime(value,stream,order),form,
                content.new_full((), candidate['role']/2),content.new_full((), role/2),
                *self.continuity(candidate, content, stream=stream, where=where, coordinate_read=coordinate_read))))
            choices.append(identity)
        phi = torch.stack(features).to(self.policy) if features else self.policy.new_empty((0,FEATURES))
        return tuple(choices),phi,self.logits(phi)

    def continuity(self, candidate, value, *, stream, where, coordinate_read):
        pool = self.components.owner.mtm
        token = candidate.get('token')
        entry = pool.entries.get(token)
        zeros = value.new_zeros(())
        if entry is None:
            return (zeros, *value.new_zeros(4), zeros,
                    value.new_full((), float(candidate.get('in_stm', False))))
        mentions = entry.refinement.get('mentions', {})
        latest = max((count for member_stream, count in mentions.values() if member_stream == stream),
                     default=pool.closes.get(stream, 0)+1)
        # How far back the last mention lies, in kept closes, as a code.
        gap = close_gap(pool.closes.get(stream, 0)+1-latest).to(value)
        overlap = zeros if where is None else torch.minimum(where.to(value), entry.where.to(value)).sum()
        tail = entry.occurrences[-1] if entry.occurrences else token
        concept = next((concept for address, concept in reversed(entry.refinement.get('members', ())) if address == tail), pool.reading_of(tail))
        last = coordinate_read(pool.read_member(tail, concept)).to(value)
        difference = (value-last).square().mean()
        stm = getattr(self.components.owner, 'stm', None)
        present = (zeros if stm is None or entry.transient is None
                   else (stm.state[7] == entry.transient).any().to(value))
        return (overlap, *gap, difference, present)

    @staticmethod
    def choice_cost(features, logits, selected):
        credit = 6*features[:,1]+features[:,2]+features[:,3]
        target = credit.detach().softmax(0)
        return ((1-features[selected,1]).clamp_min(0)-features[selected,2]
                -(target*logits.log_softmax(0)).sum())

    def select(self, choices, logits, *, forward_identity=None, individuals=None):
        """The ordinary resolver choice; fixtures may force this operation seam."""
        if not choices:
            return None
        values = logits.detach()
        # Keep the dummy on an all-nonpositive menu, including zero ties.
        # The host recipient uses the chosen index to address an MTM record.
        best = int(torch.where((values > 0).any(), values.argmax(), -1))
        return best if best >= 0 else None

    def choose(self, plan, choices, features, logits, *, forward_identity=None, individuals=None):
        """The zero-logit dummy wins ties.

        Candidate indices at the fixture seam retain their existing meaning.
        The recorded menu includes the dummy at index zero, including when
        there are no accessible candidates. Preview owns this live graph.
        """
        menu = torch.cat((logits.new_zeros(1), logits))
        greedy = self.select(choices, logits, forward_identity=forward_identity,
                             individuals=individuals)
        greedy = 0 if greedy is None else greedy + 1
        selected = greedy
        probabilities = menu.softmax(0)
        decision = dict(candidates=(None, *choices), features=features,
            logits=menu, probabilities=probabilities, greedy=greedy,
            selected=selected,
            forward_identity=forward_identity)
        from LocalLearning import local
        session = local(self)
        if session is not None and self.bind_target is None and selected > 0:
            f = features[selected-1]
            cost = (1-f[1]).clamp_min(0) - f[2]
            session.q(self.policy, (-cost - menu[selected]) * f / (1.e-6 + f.square().sum()))
        plan['decisions'].append(decision)
        return (None if selected == 0 else selected-1), decision

    @staticmethod
    def has_word(node):
        """A noun occurrence has a lexical carrier; an elided role has none."""
        request = node.reference_request or {}
        if request.get('determined') or request.get('forward_identity') is not None or node.subject_word_id >= 0:
            return True
        # Lowering itself introduces the noun token. An elided role can
        # retain a cue's composition without having a word of its own.
        return node.composition is not None and node.composition.formal_name == 'lower'

    def bind_site(self, meaning, role, frames, *, stream=None, decisions=None):
        """The thought and closing faces read the same native candidates."""
        from ThoughtReferences import bindings, fill, open_slots
        if ('referent', role) not in open_slots(meaning):
            raise ValueError('bind requires one open referent site')
        owner = self.components.owner
        site = owner.mtm.reference_ledger.request_site(
            dict(bindings(meaning).get('_reference_sites', ())).get(role, ()), meaning.roles)
        forward = dict(bindings(meaning).get('_forward_references', ())).get(role)
        collections = ()
        if forward is not None:
            order = site.get('member_order')
            references = (owner.interpret.preferred(forward, batch=stream,
                order=order if order is not None and order >= 0 else None)
                if forward in owner.definitions.word_ids else (forward,))
            rows = [owner._concept_row_of(reference) for reference in references
                if 'percept_collection' in owner._concept_allocator.symbol_types.get(reference, ())]
            rows = [row for row in rows if row is not None and
                (site.get('member_order') is None or owner._row_order(row) == site['member_order'])]
            if rows:
                from PerceptCollections import definitions
                features = definitions(owner)
                collections = tuple(features[row] for row in rows if row in features)
        coordinate_read = (lambda point: point.detach()) if collections or site.get('member_order') == -1 else self.coordinates
        content = coordinate_read(meaning.roles[role] if site.get('content') is None else
                                   site['content'])
        predicate = site.get('predicate')
        predicate = self.predicate_coordinates(meaning.roles[1] if predicate is None else
                                    predicate)
        if not site.get('leaves') and not bool(content.any()):
            content = self.expected_content(predicate, site.get('role', role))
        cue = self.cue(None if site.get('cue') is None else site['cue'])
        records = self.context_records(frames)
        perceived = self.perceived_records(stream)
        records.update({identity: record for identity,record in perceived.items()})
        query_occurrence = bindings(meaning).get('_query_occurrence')
        binding_occurrence = site.get('occurrence', query_occurrence)
        # A shared identity can participate in a self-referential relation.
        # Bind reads its finite content; bounded readers own graph traversal.
        individuals = self.individuals(records)
        for identity,(_,record) in perceived.items():
            individuals[identity] = dict(value=record['mention_value'],content=record['mention_value'],
                role=role,position=record['position'],occurrences=(),perception=True,
                token=record.get('token'))
        choices, features, logits = self.score(content, predicate, cue,
            site.get('role', role), individuals, stream=stream,percept=bool(collections) or site.get('member_order') == -1,
            member_order=site.get('member_order'),percept_collections=collections)
        base = dict(binding_role=role, reverse_leaves=tuple(site.get('leaves', ())),
                    binding_candidates=choices, witnesses=(),
                    binding_occurrence=binding_occurrence)
        plan = dict(meaning=meaning, role=role, records=records, individuals=individuals,
            candidates=choices, features=features, cue=cue, base=base,
            stream=stream,
            forward_identity=dict(bindings(meaning).get('_forward_references', ())).get(role))
        result = self.finish_thought_bind(plan, logits=logits)
        if decisions is not None:
            decisions.append(plan)
        return result

    def perceived_records(self, stream):
        """Offer the present event and individuals witnessed in the open field."""
        if stream is None:
            return {}
        owner = self.components.owner
        model = getattr(owner,'_model',None)
        fields = getattr(model,'_sentence_open_fields',{})
        if not fields:
            return {}
        field = fields[max(fields)]
        ids = field.concept_ids if field.concept_ids.ndim==1 else field.concept_ids[:,stream]
        values = field.evidence[:,stream,:,0].detach().amax(-1)
        alloc = owner._concept_allocator
        from PerceptCollections import things
        present = () if model is None else things(model, stream)
        result = {}
        for cid,strength in zip(ids.tolist(),values):
            if cid not in alloc.individuals or cid in alloc.retired or float(strength)<1.:
                continue
            # Membership admits the class. Its own content is what the
            # binding returns; the separate occurrence carries the reading.
            point = owner.similarity_codebook.W[owner._concept_row_of(cid)].detach()
            result[cid] = ('sym',cid),dict(identity=cid,role=0,position=(len(fields),len(result)),
                mention_value=point,perception=True)
        # Each thing of the opening is offered, at whatever place it lies.
        for scalar in present:
            occurrence = scalar['occurrence']
            result[occurrence] = occurrence,dict(identity=occurrence,role=0,
                position=(len(fields),len(result)),mention_value=scalar['point'],
                token=scalar['candidate'],perception=True)
        return result

    def finish_thought_bind(self, plan, *, logits=None):
        """Select from a held, already paid menu; only episode advantage trains it."""
        from ThoughtReferences import fill, open_slots, with_slots
        meaning, role = plan['meaning'], plan['role']
        choices, features, cue = plan['candidates'], plan['features'], plan['cue']
        individuals, records, base = plan['individuals'], plan['records'], plan['base']
        if logits is None:
            logits = self.logits(features, cue)
        index, decision = self.choose(dict(decisions=[]),
            choices, features, logits, forward_identity=plan['forward_identity'], individuals=individuals)
        plan['decision'] = decision
        if index is None:
            return dict(base, meaning=meaning, value=meaning, support_true=0., support_false=0.,
                        reference_cost=1., incomplete=('no_accessible_individual',))
        identity = choices[index]
        probability = float(decision['probabilities'][index+1].detach())
        pool = self.components.owner.mtm
        entry = pool.entries.get(pool.token_of(identity))
        if ((entry is not None and (entry.pending or entry.kind == NULL_CONCEPT))
                or self.is_forward_placeholder(identity, plan['forward_identity'])):
            # Selecting an unresolved identity is still a legal choice. Its
            # name does not supply the missing referent merely by being read.
            return dict(base, meaning=meaning, value=meaning, support_true=0., support_false=0.,
                        reference_cost=float(self.choice_cost(features, logits, index).detach()),
                        incomplete=('pending_antecedent',))
        point = individuals[identity]['value'].detach().to(meaning.roles)
        witnesses = tuple(('sym', context['identity']) if isinstance(context.get('identity'), int)
                          else location if isinstance(location, tuple) and location[:1] == ('bp',)
                          else self.store.occurrence_of(location)
                          for location, context in records.values()
                          if (context.get('identity') == identity or
                              (isinstance(identity, tuple) and location ==
                               self.store.location(identity)))
                          and (not isinstance(location, int) or
                               identity not in self.components.owner.mtm.entries or
                               self.store.occurrence_of(location) in
                               self.components.owner.mtm.names))
        evidence = dict(base, reference=identity if isinstance(identity,tuple) else ('sym', identity), binding_value=point,
            witnesses=witnesses,
            support_true=probability, support_false=1-probability,
            reference_cost=float(self.choice_cost(features, logits, index).detach()),
            incomplete=())
        if isinstance(identity, tuple) and identity[:1] == ('bp',):
            # The perceived member stays in MTM. Recognition concludes with
            # its class, before any answer or retained-thought writer reads it.
            owner = self.components.owner
            from FieldProjection import wholes
            field = wholes(owner, point[None, None])
            classes = owner.interpret.recognized_objects(field, batch=0, position=0)
            # A collection may include an interpolated member as well as its
            # stated percepts. Name a directly witnessed class when possible.
            if len(classes) > 1:
                from PerceptCollections import definitions
                witnessed = {owner.concept_id_at_row(row) for row, edges in definitions(owner).items()
                             if any(percept == identity[1] and weight > 0 for percept, weight in edges)}
                classes = tuple(cid for cid in classes if cid in witnessed) or classes
            chosen = owner.interpret.preferred_objects(classes, batch=plan.get('stream'))
            if not chosen:
                return dict(base, meaning=meaning, value=meaning, support_true=0., support_false=0.,
                            reference_cost=1., incomplete=('no_perceived_class',))
            concept = chosen[0]
            evidence['reference'] = ('sym', concept)
            evidence['binding_value'] = owner.similarity_codebook.lookup_rows(
                owner._concept_row_of(concept)).detach().to(point)
        if self.bind_target is not None and entry is not None:
            from Language import round_cost
            from LocalLearning import local
            links = pool.bind_links
            token = entry.transient if entry.transient is not None else entry.symbol
            if token is not None:
                lane = torch.arange(links.batch_size, device=features.device) == (plan.get('stream') or 0)
                hubs = links.sigma_ledger & (links.sigma_occ[..., 0] == token) & lane[:, None]
                err = (1. - features[index, 1]).clamp(0., 1.)
                cost = round_cost()
                links.route(hubs.float() * probability, err, cost=cost, rebate=2*cost+.001, step=local(self))
        result = fill(meaning, evidence, witnesses=witnesses,
                      operation='bind', slots=(('referent', role),))
        result = with_slots(result, open_slots(result), pair=(probability, 1-probability))
        if individuals[identity].get('perception'):
            from dataclasses import replace
            from ThoughtReferences import bindings
            result = replace(result,bindings=dict(bindings(result),_evidence_kind='perception'))
        return dict(evidence, value=result, meaning=result)

    def answer_meaning(self, plan, meaning):
        """The supplied-referent judge observes this trial's selected binding.

        This view writes nothing. Arrival menus deliberately stay outside
        answer supervision. An unlinked object supplies no answer identity.
        """
        from ThoughtReferences import bindings, fill, open_slots
        roles = {role for kind, role in (*open_slots(meaning),
            *bindings(meaning).get('_bound_roles', ())) if kind == 'referent'}
        result = meaning
        for item in plan['items']:
            identity = item['selected']
            answered = roles.intersection(item['root_roles'])
            if not answered or identity is None or item['mode'] == 'mint':
                continue
            if isinstance(identity, tuple) and identity[:1] == ('new',):
                continue
            if isinstance(identity, tuple) and self._derivation_symbol(identity) is None:
                continue
            # A compose bind carries the actual selected working value. Its
            # token need not belong to the later individual-choice menu:
            # familiar candidates are deliberately excluded from that menu.
            candidate = item.get('record')
            if candidate is None:
                candidate = plan['individuals'][identity]
            reference = ('sym', identity) if isinstance(identity, int) else identity
            if isinstance(identity, tuple) and identity[:1] == ('candidate',):
                reference = ('sym', self._derivation_symbol(identity))
            result = fill(result, dict(reference=reference,
                binding_value=candidate['value'], support_true=1., support_false=0.),
                operation='bind', slots=tuple(('referent', role) for role in sorted(answered)))
        return result

    def resolved(self, row, role, reference, errors):
        """Release the old diagnostic menu after the actual referent arrives."""
        mentions = self.__dict__.get('_mentions', {})
        occurrence = self.store.occurrence_of(row)
        remaining = tuple(record for record in mentions.get(occurrence, ()) if record[0] != role)
        if remaining:
            mentions[occurrence] = remaining
        else:
            mentions.pop(occurrence, None)

    def sites(self, clause, *, pending_names=()):
        """Keep explicit open formations as one site, owned by their word.

        The journal need not invent a second NP request. Its retained forward
        name supplies the anonymous constituent only at the closing boundary.
        """
        from ClauseRow import Clause
        from Meaning import ConceptualMeaning
        from ThoughtReferences import bindings, open_slots
        from ReferenceParticipants import clause_participants
        _, participants, terms = clause_participants(clause,
            self.store.__dict__.get('_part_read_rules', ()))
        def source_leaf(node, name, held):
            leaves = set(held.get('leaves', ()))
            pending = [node.composition]
            while pending:
                term = pending.pop()
                if term is None:
                    continue
                if (not term.children and id(term) in terms and term.order == 1
                        and term.word_id == name
                        and (not leaves or leaves.intersection(term.leaves))):
                    return term
                pending.extend(reversed(term.children))
            return None
        result, seen, nodes = [], set(), []
        def visit(node):
            if node is None or id(node) in seen:
                return
            seen.add(id(node))
            nodes.append(node)
            if node.reference_request is not None and (node.order == 1 or 'compose_bind' in node.reference_request or node.reference_request.get('interpret_leaf') or (node.reference_request.get('sign_leaf') or node.reference_request.get('no_op_leaf'))):
                if (node.reference_request.get('addressed_introduction')
                        or node.reference_request.get('sign_leaf') or node.reference_request.get('no_op_leaf')
                        or not self.has_word(node) or id(node) in participants):
                    result.append(dict(node=node, parent=None, site_role=None))
            else:
                data = bindings(node.meaning)
                requests = dict(data.get('_reference_sites', ()))
                for role, name in data.get('_forward_references', ()):
                    if ('referent', role) not in open_slots(node.meaning):
                        continue
                    ref = node.refs[role]
                    if isinstance(ref, tuple) and ref[:1] == ('clause',):
                        child = node.children[ref[1]]
                        if (child.reference_request or {}).get('forward_identity') == name:
                            continue
                    held = self.components.owner.mtm.reference_ledger.request_site(requests.get(role, ()), node.meaning.roles)
                    term = source_leaf(node, name, held)
                    if role not in (0, 2) or term is None:
                        continue
                    def value(key, fallback):
                        return fallback if held.get(key) is None else held[key]
                    request = dict(mode='bind', forward_identity=name, role=role,
                        leaves=term.leaves, content=term.point,
                        cue=value('cue', term.point),
                        predicate=value('predicate', node.meaning.roles[1]))
                    site = Clause(ConceptualMeaning.from_description(term.point), point=term.point,
                        order=term.order, evidence=node.evidence, subject_word_id=name,
                        reference_request=request, composition=term)
                    result.append(dict(node=site, parent=node, site_role=role))
            for child in (*node.children, *node.companions):
                visit(child)
        visit(clause)
        visit = None  # the recursive reader would hold the clause in a cycle
        if (clause is not None and clause.order == 1 and clause.reference_request is None
                and clause.relation is None and clause.point is not None
                and id(clause) in participants and clause.composition is not None
                and clause.composition.children):
            term = clause.composition
            head = term
            while head.children and head.head_role:
                head = head.children[head.head_role-1]
            request = dict(mode='bind', determined=True, role=0, leaves=term.leaves,
                content=clause.point, cue=head.point, predicate=torch.zeros_like(clause.point))
            result.append(dict(node=replace(clause, reference_request=request),
                source_node=clause, parent=None, site_role=None))
        # A lexical concept cache does not replace a familiar word's token
        # choice. Re-mentions of accessible pending names still call bind at
        # the closing boundary, before their derivation is admitted.
        covered = {site['node'].reference_request.get('forward_identity') for site in result}
        names, visited_terms = set(pending_names) - covered, set()
        def lexical(term):
            if term is None or id(term) in visited_terms:
                return
            visited_terms.add(id(term))
            if (not term.children and id(term) in terms and term.order == 1
                    and term.word_id in names):
                request = dict(mode='bind', forward_identity=term.word_id,
                    role=0, leaves=term.leaves, cue=term.point, content=term.point,
                    predicate=torch.zeros_like(term.point))
                node = Clause(ConceptualMeaning.from_description(term.point), point=term.point,
                    order=term.order,
                    evidence=clause.evidence, subject_word_id=term.word_id,
                    composition=term, reference_request=request)
                result.append(dict(node=node, parent=None, site_role=None, lexical=True))
            for child in term.children:
                lexical(child)
        for node in nodes:
            lexical(node.composition)
        # The recursive reader holds itself through its cell; clear it so
        # that the clause it closes over is not kept in a cycle.
        lexical = None
        # Request roles belong to their immediate clause. Only direct root
        # attachments can supply the root answer; nested role numbers cannot.
        parents = {}
        for parent in nodes:
            for role, reference in enumerate(parent.refs):
                if isinstance(reference, tuple) and reference[:1] == ('clause',):
                    parents.setdefault(id(parent.children[reference[1]]), []).append((parent, role))
        for site in result:
            node = site.get('source_node', site['node'])
            positions = ([(site['parent'], site['site_role'])] if site['parent'] is not None
                         else list(parents.get(id(node), ())))
            roots = [0] if node is clause else []
            if site.get('lexical'):
                for original in nodes:
                    if original.composition is node.composition:
                        positions.extend(parents.get(id(original), ()))
                        if original is clause:
                            roots.append(0)
            roots.extend(role for parent, role in positions if parent is clause)
            site['root_roles'] = tuple(sorted(set(roots)))
            site['asserted'] = tuple(parent.meaning.roles[2-role] for parent, role in positions
                if role in (0, 2) and site['node'].reference_request.get('forward_identity') is not None
                and (parent.relation == 'equal' or bindings(parent.meaning).get('_equality')))
        # Scoring and admission must enumerate the same sites. Introductions
        # precede their uses even when a later wrapper is the reading's root.
        result.sort(key=lambda site: (site['node'].identity or {}).get('action')
                    if (site['node'].identity or {}).get('action') is not None else -1)
        # Synthetic lexical sites can be discovered after their wrapper.
        # Prepare operands before that wrapper's introduction, preserving the
        # action order between independent sites and between shared-term uses.
        dependencies = {}
        for site in result:
            term = site['node'].composition
            pending = [] if term is None else [*term.children, term.binding]
            seen_terms = set()
            while pending:
                child = pending.pop()
                if child is None or id(child) in seen_terms:
                    continue
                seen_terms.add(id(child))
                pending.extend((*child.children, child.binding))
            dependencies[id(site)] = {id(other) for other in result if other is not site
                and other['node'].composition is not term
                and id(other['node'].composition) in seen_terms}
        ordered, pending = [], list(result)
        while pending:
            remaining = {id(site) for site in pending}
            index = next((i for i, site in enumerate(pending)
                          if not dependencies[id(site)] & remaining), None)
            if index is None:
                raise ValueError('reference sites contain a dependency cycle')
            ordered.append(pending.pop(index))
        return ordered

    def pending_names(self, clause, individuals, stream):
        """Names whose chosen token is in this close's accessible frames."""
        from ThoughtReferences import bindings
        names, _ = self._arrival_constituents(clause)
        result, store, mtm = set(), self.store, self.components.owner.mtm
        for address in store._forward_addresses(names) if store is not None and names else ():
            index = store.location(address)
            if not isinstance(index, int):
                continue
            value = store.raw_meaning_of(index)
            for role, name in bindings(value).get('_forward_references', ()):
                reference = value.role_refs[role]
                occurrence = (reference if reference is not None and reference[0] == 'ltm'
                              else store.occurrence_of(index))
                if name in names and mtm.token_of(occurrence) in individuals:
                    result.add(name)
        return tuple(sorted(result))

    @staticmethod
    def _dummy_reference(handles, identity, eligible):
        """A dummy may retain a previous mention only if it is still accessible."""
        selected = handles.get(identity['handle'])
        return selected if selected in eligible else None

    @staticmethod
    def _discourse_menu(pool, menu, stream, position):
        """Only earlier mentions in this lane's current document can compete.

        The ledger horizon can span several short documents. Its clock
        advances once per kept sentence, while source positions are one-based.
        """
        if position is None or stream is None:
            return menu
        end = pool.closes.get(stream, 0)
        start = end - position + 1
        def current(candidate):
            entry = pool.entries.get(candidate.get('token'))
            return entry is not None and any(
                lane == stream and start < tick <= end
                for lane, tick in entry.refinement.get('mentions', {}).values())
        return {key: value for key, value in menu.items() if current(value)}

    from MemoryActivity import read_stream as _read_stream
    @_read_stream('stream')
    def preview(self, clause, chunks, *, document=None, position=None, stream=None, reading=None,
                episode=None, retained=None, page=None):
        """One decision per constituent, reading the retained chunk field."""
        records = ({} if clause is None else
                   self.accessible(chunks, stream=stream, include_pool=True, page=page))
        individuals = self.individuals(records)
        pending_names = self.pending_names(clause, individuals, stream)
        items, cost = [], self.policy.new_zeros(())
        plan = dict(items=items, records=records, pending_names=pending_names,
                    decisions=[], stream=stream)
        handles, introductions, local_bindings = {}, {}, {}
        for site in self.sites(clause, pending_names=pending_names):
            node = site['node']
            request = node.reference_request
            from MemoryLink import Occurrence, member_order
            concept = request.get('forward_identity')
            if concept is None and node.subject_word_id >= 0 and len(request['leaves']) == 1:
                concept = node.subject_word_id
            # An unnamed bind reads its resulting idea: the selected native
            # referent supplies its order. A named member already has a read
            # concept, whose order must agree before the choice is offered.
            order = (None if concept is None else
                member_order(self.components.owner, Occurrence((), concept=concept), stream=stream))
            mode, role = request['mode'], request.get('role', 0)
            content = self.coordinates(node.point)
            predicate = self.predicate_coordinates(request.get('predicate'))
            cue = self.cue(request.get('cue'))
            if not self.has_word(node):
                # Elision is a property of the current content, not a
                # reason to bring the candidate point back to the host.
                content = torch.where(content.any(), content, self.expected_content(predicate, role))
            menu = individuals
            if introductions and node.composition is not None:
                # A trial-local introduction is constructed from its operands.
                # It cannot serve as the referent of one of its own dependencies.
                menu = {key: record for key, record in individuals.items()
                        if key not in introductions or not self._term_depends_on(
                            introductions[key], node.composition, local_bindings)}
            # A graph bind reserves a new mention, not a referent. Resolve
            # competition between surviving individuals once, at the point
            # where their durable addresses are available.
            resolve = (self.bind_target is not None and mode == 'bind'
                       and request.get('compose_bind') == -1 and concept is None
                       and not request.get('determined'))
            if resolve:
                menu = self._discourse_menu(self.components.owner.mtm, menu, stream, position)
                resolve = len(menu) > 1
            if (mode != 'mint' and 'compose_bind' in request and not resolve) or request.get('sign_leaf') or request.get('no_op_leaf'):
                # A compose bind carries its own chooser decision. The
                # close consumes that handle without scoring a second menu.
                choices, phi = (), self.policy.new_empty((0, FEATURES))
                logits = self.policy.new_empty(0)
            else:
                choices, phi, logits = self.score(content, predicate, cue, role, menu,
                    stream=stream, asserted=site['asserted'], member_order=order, anaphoric=resolve)
            selected, probabilities = None, None
            if mode == 'mint':
                # A trial-local handle is not a durable identity. It allows
                # later constituents of this same close to bind the new one.
                selected = ('new', len(items))
                signature = content.clone()
                latest = max((other['position'] for other in individuals.values()), default=(-1, -1))
                individuals[selected] = dict(content=signature, role=role,
                    position=(latest[0]+1, len(items)),
                    member_order=self.introduction_order(site, keep_reference=False,
                        clause=clause, items=items))
                # A redundant mint has a cost; contradictory content does
                # not. This credits the operation chooser without assigning
                # a determiner word to either operation.
                if choices:
                    cost = cost + phi[:, 1].amax().clamp(0, 1)
            elif 'compose_bind' in request and not resolve:
                handle = request['compose_bind']
                if handle <= 0 and node.identity is not None:
                    # Dummy preserves an already determined own object; the
                    # introducing occurrence remains its owner.
                    selected = self._dummy_reference(handles, node.identity, menu)
                if handle > 0:
                    if node.identity is None:
                        raise RuntimeError('a recorded bind lost its identity transaction')
                    tag, address = node.identity['origins'][handle - 1, :2].tolist()
                    selected = self.origin_reference(tag, address) if tag in (1, 2, 5) else handles.get(handle)
                    if selected is None:
                        raise RuntimeError('a compose bind names an unwritten introduction')
                # The global operation chooser already owns this decision and
                # its R + A credit. Never choose again at the closing boundary.
                choices, phi = (), None
            else:
                index, decision = self.choose(plan, choices, phi, logits,
                    forward_identity=request.get('forward_identity'), individuals=menu)
                probabilities = decision['probabilities']
                selected = None if index is None else choices[index]
                # Retained for diagnosis only; these local costs do not
                # enter R, A, the keep or a training objective.
                cost = cost + (1 if index is None else self.choice_cost(phi, logits, index))
            own_object = mode != 'mint' and selected is None and (self.has_word(node)
                or ('compose_bind' in request and request['compose_bind'] <= 0))
            anonymous = own_object and request.get('forward_identity') is not None
            if own_object:
                selected = ('new', len(items))
                latest = max((other['position'] for other in individuals.values()), default=(-1, -1))
                individuals[selected] = dict(content=content, value=content,
                    role=role, position=(latest[0]+1, len(items)),
                    member_order=self.introduction_order(site, keep_reference=True,
                        clause=clause, items=items))
            if node.identity is not None and node.identity['handle'] > 0:
                handles.setdefault(node.identity['handle'], selected)
            if selected in introductions and selected not in menu:
                raise ValueError(f'bind to {selected} depends on its own site {request["leaves"]}')
            if node.composition is not None:
                local_bindings[id(node.composition)] = introductions.get(selected, ())
            if mode == 'mint' or own_object:
                # prepare publishes an immutable copy of the introducing term.
                # Its children remain dependencies. Its root is a new object,
                # even when two native roles carry the same original term.
                introductions[selected] = () if node.composition is None else node.composition.children
            selected_order = order
            if selected is not None:
                candidate = individuals.get(selected, {})
                pool = self.components.owner.mtm
                token = candidate.get('token')
                if token is None and selected not in introductions:
                    token = pool.token_of(selected)
                entry = pool.entries.get(token)
                if isinstance(selected, int) and candidate.get('token') is None:
                    selected_order = member_order(self.components.owner,
                        Occurrence((), concept=selected), stream=stream)
                else:
                    selected_order = (entry.refinement.get('member_order') if entry is not None
                                      else candidate.get('member_order'))
                # A recorded compose bind already selected its referent. A
                # later lexical definition must not replace that member's
                # order with the order of the word naming the use.
                local = isinstance(selected, tuple) and selected[:1] == ('new',)
                if selected_order is None and not local:
                    selected_order = member_order(self.components.owner,
                        Occurrence(selected, concept=selected if isinstance(selected, int) else None), stream=stream)
                if selected_order is None:
                    raise RuntimeError('a selected introduction has no member order')
            items.append(dict(**site, mode=mode, content=content, predicate=predicate,
                role=role, selected=selected, candidates=tuple(choices),
                features=phi if choices else None, cue=cue,
                probabilities=probabilities, leaves=request['leaves'], anonymous=anonymous,
                own_object=own_object, member_order=selected_order,
                compose_dummy=not resolve and 'compose_bind' in request and request['compose_bind'] <= 0))
            if not resolve and 'record' in request and selected is not None and not own_object:
                items[-1]['record'] = dict(value=request['record'])
        plan['cost'] = cost
        plan['individuals'] = individuals
        self._arrival_plan(clause, plan, individuals, stream=stream)
        from MemoryLink import preview as preview_links
        preview_links(self, plan, clause, reading, stream=stream, when=position,
                      episode=episode, retained=retained, page=page)
        return plan

    @staticmethod
    def _term_depends_on(operands, site, local_bindings):
        pending, seen = list(operands), set()
        while pending:
            term = pending.pop()
            if term is site:
                return True
            if term is not None and id(term) not in seen:
                seen.add(id(term))
                pending.extend(term.children)
                if id(term) in local_bindings:
                    pending.extend(local_bindings[id(term)])
                elif term.binding is not None:
                    pending.append(term.binding)
        return False

    def _arrival_constituents(self, clause):
        """Only participant constituents and their lexical copies are objects."""
        from ClauseRow import Clause, Composition
        from Meaning import ConceptualMeaning
        from ThoughtReferences import bindings
        from ReferenceParticipants import arrival_members
        candidates, leaves, terms = arrival_members(clause,
            self.store.__dict__.get('_part_read_rules', ()))
        names = {site['node'].reference_request['forward_identity']
                 for site in self.sites(clause)
                 if site['node'].reference_request.get('forward_identity') is not None}
        for term in terms.values():
            if term.word_id >= 0:
                names.add(term.word_id)
            if id(term) in leaves:
                candidates.append(Clause(ConceptualMeaning.from_description(term.point),
                    point=term.point, composition=term, order=term.order,
                    subject_word_id=term.word_id))
            if not term.children and term.word_id >= 0 and term.reference != term.word_id:
                # A chosen operand can differ from its identified lexical
                # constituent. Both belong to this arrival's candidate set.
                lexical = self.store._concept_point(term.word_id)
                if lexical is not None:
                    candidates.append(Clause(ConceptualMeaning.from_description(lexical),
                        point=lexical, composition=Composition(lexical, reference=term.word_id,
                            word_id=term.word_id, leaves=term.leaves),
                        subject_word_id=term.word_id))
        return names, candidates

    def _arrival_plan(self, clause, plan, individuals, *, stream):
        """Plan each pending site's bind with the same resolver and cost.

        Arrival handles are temporary constituent addresses. Only prepare and
        the kept admission materialize selected constituents; this read neither
        opens a pool entry nor changes an older row.
        """
        from ThoughtReferences import bindings
        names, candidates = self._arrival_constituents(clause)
        sites = {}
        mtm, store = self.components.owner.mtm, self.store
        asserted = {}
        for item in plan['items']:
            name = item['node'].reference_request.get('forward_identity')
            if name is not None:
                asserted.setdefault(name, []).extend(item['asserted'])
        # A posting locates a site; it does not bring its token into focus.
        # Use the occurrence records before the read-time split/merge pass,
        # which may represent an accessible token under another group key.
        postings = sorted(store._forward_addresses(names)) if store is not None and names else ()
        accessible_tokens = ({record.get('token') or mtm.token_of(store.occurrence_of(location))
                              for location, record in plan['records'].values()
                              if isinstance(location, int)} if postings else set())
        for address in postings:
            location = store.location(address)
            if not isinstance(location, int):
                continue
            value = store.raw_meaning_of(location)
            data = bindings(value)
            requests = dict(data.get('_reference_sites', ()))
            for role, name in data.get('_forward_references', ()):
                if name not in names:
                    continue
                reference = value.role_refs[role]
                occurrence = reference if reference is not None and reference[0] == 'ltm' else store.occurrence_of(location)
                token = mtm.token_of(occurrence)
                if token != occurrence or token not in accessible_tokens or occurrence in sites:
                    continue
                request = mtm.reference_ledger.request_site(requests.get(role, ()), value.roles)
                sites[occurrence] = (token, occurrence, dict(forward_identity=name, role=request.get('role', role),
                    content=value.roles[role] if request.get('content') is None else request['content'],
                    predicate=value.roles[1] if request.get('predicate') is None else request['predicate'],
                    cue=None if request.get('cue') is None else request['cue']))
        for number, item in enumerate(plan['items']):
            request = item['node'].reference_request
            if request.get('forward_identity') is None:
                continue
            selected = item['selected']
            if item.get('anonymous') and isinstance(selected, tuple) and selected[:1] == ('new',):
                sites[('site', number)] = selected, ('site', number), request
        plan['arrivals'], plan['arrival_count'] = [], len(candidates)
        if not sites:
            return
        # A constituent already selected by an ordinary site is represented
        # by that member in the menu. Its lexical occurrence must not also
        # appear as an independent arrival with a different native order.
        planned_members = {id(item['node'].composition) for item in plan['items']
                           if item['node'].composition is not None and item['selected'] in individuals}
        claimed_arrivals = {number for number, node in enumerate(candidates)
                            if id(node.composition) in planned_members}
        # Ordinary sites can share these terms and change their identities.
        # Score the same prepared view that the kept occurrence will write,
        # without changing the pinned STM metadata during this trial read.
        _, candidates = self._prepare(clause, plan, candidates, preview=True)
        from PartClosing import PartClosing
        menu = dict(individuals)
        latest = max((other['position'] for other in menu.values()), default=(-1, -1))
        for number, node in enumerate(candidates):
            if number in claimed_arrivals:
                continue
            kind = None if node.composition is None else self._derivation_symbol(node.composition.reference)
            menu[('arrival', number)] = dict(content=self.coordinates(node.point), value=node.point,
                role=0, position=(latest[0]+1, number), kind=kind,
                word_id=node.subject_word_id, member_order=PartClosing(
                    self.components.owner, store).occurrence_order(node))
        for site, (token, occurrence, request) in sites.items():
            content = request.get('content')
            if content is None:
                content = self.policy.new_zeros(self.store.slots.shape[-1])
            predicate = self.predicate_coordinates(request.get('predicate'))
            cue = self.cue(request.get('cue'))
            from MemoryLink import Occurrence, member_order
            entry = mtm.entries.get(mtm.token_of(token))
            order = (entry.refinement.get('member_order') if entry is not None else
                individuals[token].get('member_order'))
            if order is None:
                order = member_order(self.components.owner,
                    Occurrence((), concept=request['forward_identity']), stream=stream)
            choices, phi, logits = self.score(content, predicate, cue, request.get('role', 0),
                menu, stream=stream, asserted=asserted.get(request['forward_identity'], ()),
                member_order=order)
            index, decision = self.choose(plan, choices, phi, logits,
                forward_identity=request['forward_identity'], individuals=menu)
            selected = None if index is None else choices[index]
            candidate_occurrence = None
            if isinstance(selected, int):
                for address in reversed(menu[selected].get('occurrences', ())):
                    location = store.location(address)
                    if isinstance(location, int):
                        candidate_occurrence = store.occurrence_of(location)
                        break
            plan['cost'] = plan['cost'] + (1 if index is None else self.choice_cost(phi, logits, index))
            plan['arrivals'].append(dict(site=site, site_occurrence=occurrence,
                token=token, selected=selected, candidates=choices,
                content=content, record=None if selected is None else menu[selected], mode='bind',
                features=phi, cue=cue, role=request.get('role', 0),
                forward_identity=request['forward_identity'],
                candidate_occurrence=candidate_occurrence,
                probabilities=decision['probabilities']))

    @torch.no_grad()
    def prepare(self, clause, plan, *, preview=False):
        """Read scored decisions, or attach them to the kept derivation."""
        from ClauseRow import Clause, Composition
        from Meaning import ConceptualMeaning
        from ThoughtReferences import bindings, with_slots
        # Validate the scored arrivals before attaching decisions. Composition
        # views write their metadata into the shared STM occurrence, so doing
        # this after rewrite would enumerate the newly bound view instead.
        _, arrival_nodes = self._arrival_constituents(clause)
        if len(arrival_nodes) != plan.get('arrival_count', len(arrival_nodes)):
            raise RuntimeError('admission changed arrival constituents')
        return self._prepare(clause, plan, arrival_nodes, preview=preview)[0]

    @torch.no_grad()
    def _prepare(self, clause, plan, arrival_nodes, *, preview=False):
        """One rewrite for trial reads and the kept pinned composition."""
        from dataclasses import fields
        from ClauseRow import Composition
        from ThoughtReferences import bindings, with_slots
        from SentenceStrata import replace_composition

        def replace_term(term, **changes):
            if preview:
                # A temporary value view must not mutate CompositionView's
                # shared STM occurrence before all choices have been made.
                return Composition(**dict({field.name: getattr(term, field.name)
                    for field in fields(Composition)}, **changes))
            return replace_composition(term, **changes)

        if not plan['items'] and not plan.get('arrivals'):
            if not preview:
                plan['prepared_root'] = clause
            return clause, arrival_nodes
        replacements, terms = {}, {}
        minted, anonymous = {}, set()
        attached = {}
        ledger = self.components.owner.mtm.reference_ledger
        for item in plan['items']:
            node, selected = item['node'], item['selected']
            reference = None if isinstance(selected, tuple) and selected[:1] == ('new',) else selected
            if not preview:
                item['reference'] = reference
            request = node.reference_request
            token = None if reference is None else self.components.owner.mtm.token_of(reference)
            unresolved = (selected in anonymous or (token is not None
                          and self.components.owner.mtm.entries[token].pending))
            if unresolved and request.get('forward_identity') is None and node.subject_word_id >= 0:
                request = dict(request, forward_identity=node.subject_word_id)
            alias = minted.get(selected) if isinstance(selected, tuple) else None
            kind = self._derivation_symbol(reference)
            resolved_bind = (request.get('compose_bind', 0) > 0 and not unresolved
                             and (kind is not None or alias is not None or token is not None))
            site = dict(role=item['role'], leaves=item['leaves'], member_order=item.get('member_order'),
                request=ledger.trial_request(request) if preview else ledger.keep_request(request))
            meaning = replace(node.meaning, bindings=dict(bindings(node.meaning), _reference_sites=((0, site),)))
            named = request.get('forward_identity') is not None and not resolved_bind
            if resolved_bind:
                # The chooser has already supplied this resolved identity.
                # Its lexical name is not an open reference. Today's Part
                # writer still consumes the retained kind/alias of that bind.
                data = bindings(meaning)
                data['_forward_references'] = tuple(item for item in
                    data.get('_forward_references', ()) if item[0] != 0)
                meaning = with_slots(replace(meaning, bindings=data),
                    (slot for slot in data.get('_open_references', ()) if slot[1] != 0))
            if selected is None or named or unresolved or (request.get('sign_leaf') or request.get('no_op_leaf')):
                meaning = with_slots(meaning, (('referent', 0),), pair=node.evidence)
                if request.get('forward_identity') is not None:
                    meaning = replace(meaning, bindings=dict(bindings(meaning),
                        _forward_references=((0, request['forward_identity']),)))
            stable = isinstance(reference, int) or (isinstance(reference, tuple)
                and reference[:1] in (('ltm',), ('sym',)))
            if stable and not named:
                # The writer gets the selected native reference from the
                # composition. Remove earlier identity metadata without making
                # the chosen LTM address part of this occurrence's content key.
                data = dict(bindings(meaning))
                data.pop('_identity', None)
                meaning = replace(meaning, bindings=data)
            term = node.composition or Composition(node.point, order=node.order)
            # Two sites can name the same shared occurrence. Its earlier
            # admission already owns the binding; referring to that view
            # again must not turn the occurrence into its own operand.
            if alias is term:
                alias = term.binding
            # Keep the selected occurrence identity even when it has a kind;
            # the kind's symbol is not the identity that composition used.
            native = self.address(reference)
            source = (term.reference if item.get('own_object') and not item.get('anonymous')
                      else -1)
            updated = replace_term(term, reference=source if native is None else native,
                              order=node.order, binding=alias)
            if item['mode'] == 'mint' or item.get('own_object'):
                minted[selected] = updated
            if item.get('anonymous'):
                anonymous.add(selected)
            if node.composition is not None:
                terms[id(node.composition)] = updated
            replacements[id(item.get('source_node', node))] = replace(node, meaning=meaning, composition=updated,
                refs=(-1 if native is None or unresolved or
                      (named and not isinstance(reference, int)) else native, -1, -1))
            if item.get('parent') is not None:
                attached.setdefault(id(item['parent']), []).append((item['site_role'], node))
        composed = {}
        def rewrite_term(term):
            if term is None:
                return None
            if id(term) not in composed:
                value = terms.get(id(term), term)
                # Bindings can already name the updated term. Both its old
                # and updated address must resolve to the same closing view.
                if id(value) not in composed:
                    composed[id(value)] = replace_term(value,
                        children=tuple(rewrite_term(child) for child in value.children),
                        binding=rewrite_term(value.binding))
                composed[id(term)] = composed[id(value)]
            return composed[id(term)]
        rebuilt = {}
        def rewrite(node):
            if id(node) not in rebuilt:
                value = replacements.get(id(node), node)
                children, refs = list(value.children), list(value.refs)
                for role, site in attached.get(id(node), ()):
                    refs[role] = ('clause', len(children))
                    children.append(site)
                children = tuple(rewrite(c) for c in children)
                # An explicit compose bind owns a child occurrence. If that
                # child is a direct role, its pending name belongs to the
                # enclosing relation's same role as well. Preserve the
                # predicate/complement when thought asks for that referent.
                meaning = value.meaning
                data = bindings(meaning)
                forwards = dict(data.get('_forward_references', ()))
                sites = dict(data.get('_reference_sites', ()))
                opened = list(data.get('_open_references', ()))
                for role, ref in enumerate(refs):
                    if (value.relation is None or role not in (0, 2)
                            or not (isinstance(ref, tuple) and ref[:1] == ('clause',))):
                        continue
                    child = children[ref[1]].meaning
                    marks = bindings(child)
                    name = dict(marks.get('_forward_references', ())).get(0)
                    if (name is None or not meaning.role_mask_flags()[role]
                            or child.role_mask_flags() != (True, False, False)):
                        continue
                    forwards[role] = name
                    opened.append(('referent', role))
                    site = dict(marks.get('_reference_sites', ())).get(0)
                    if site is not None:
                        sites[role] = dict(site, role=role)
                if forwards:
                    data.update(_forward_references=tuple(forwards.items()),
                                _reference_sites=tuple(sites.items()))
                    meaning = with_slots(replace(meaning, bindings=data), opened)
                rebuilt[id(node)] = replace(value,
                    meaning=meaning,
                    composition=rewrite_term(node.composition) if node.composition is not None else value.composition,
                    refs=tuple(refs), children=children,
                    companions=tuple(rewrite(c) for c in value.companions))
            return rebuilt[id(node)]
        try:
            result = rewrite(clause)
            prepared_candidates = tuple(rewrite(node) for node in arrival_nodes)
            extra = [rewrite(item['node']) for item in plan['items'] if item.get('lexical')]
        finally:
            # Each rewrite calls itself through its closure's cell, a cycle
            # that would hold the rebuilt clauses, and the sentence trees
            # their identities name, until the collector ran. Clear the cells.
            rewrite = rewrite_term = None
        arrivals = {}
        for item in plan.get('arrivals', ()):
            selected = item['selected']
            if isinstance(selected, tuple) and selected[:1] == ('arrival',) and selected not in arrivals:
                arrivals[selected] = prepared_candidates[selected[1]]
                extra.append(arrivals[selected])
        previous_root = result
        if extra:
            result = replace(result, companions=(*result.companions, *extra))
        if not preview:
            plan['arrival_written'] = {key: result if node is previous_root else node
                                       for key, node in arrivals.items()}
            for item in plan['items']:
                node = rebuilt[id(item.get('source_node', item['node']))]
                item['written_node'] = result if node is previous_root else node
            plan['prepared_root'] = result
        return result, prepared_candidates

    @torch.no_grad()
    def _bind_with_capture(self, antecedent, occurrence, *, stream, document, position, **kwargs):
        """Retain an invalid identity's evidence at its rejecting bind boundary."""
        pool = self.components.owner.mtm
        try:
            from MemoryLink import Occurrence
            owner = self.components.owner
            reading = kwargs.pop('reading', None)
            if reading is None:
                reading = pool.reading_of(occurrence)
            value = kwargs.pop('value', None)
            if value is None:
                value = pool.read_member(occurrence, reading)
            site = Occurrence(occurrence, concept=reading,
                referent=kwargs.pop('kind'), selected=antecedent, order=kwargs.pop('order', None))
            return owner.link(site, {}, value=value, where=kwargs.pop('where', None),
                when=kwargs.pop('when'), stream=stream)
        except ValueError as error:
            if str(error) != 'an identity requires one finite working value':
                raise
            from Memory import MediumTermMemory
            trace = error.__traceback__
            while trace is not None and trace.tb_frame.f_code is not MediumTermMemory._value.__code__:
                trace = trace.tb_next
            if trace is None:
                raise
            rejected = trace.tb_frame.f_locals['value']
            from pathlib import Path
            from uuid import uuid4
            from CorpusCheckpoint import detached
            model = getattr(self.components.owner, '_model', None)
            directory = Path(getattr(model, '_receipt_directory', 'output'))
            directory.mkdir(parents=True, exist_ok=True)
            token = pool.token_of(antecedent)
            entry = pool.entries.get(token)
            capture = dict(version=1, error=str(error),
                working_value=detached(rejected), antecedent=antecedent,
                occurrence=occurrence, token=token,
                members=() if entry is None else entry.occurrences,
                pool=pool.state(), stream=stream, document=document, position=position,
                arguments=detached(kwargs))
            path = directory / f'mtm-value-rejection-{uuid4().hex}.pt'
            torch.save(capture, path)
            self.last_identity_rejection = str(path)
            raise

    @torch.no_grad()
    def commit(self, plan, row, written, *, document, position, training,
               verb_action=None, errors=None, modifier_action=None, reading=None):
        """Record training inputs and the kept working decision, never rewrite LTM."""
        kept_reading = reading
        from collections import OrderedDict
        from IdentityRows import point
        from Spaces import _concept_alloc_of
        alloc = _concept_alloc_of(self.components.owner)
        mtm = self.components.owner.mtm
        previous = dict(mtm.entries) if verb_action is not None else {}
        observed = set()
        from RowTime import present_tick
        when = present_tick(self.store)
        mentions = self.__dict__.setdefault('_mentions', OrderedDict())
        allocated, audit, uses, sites, native_tokens = {}, [], [], {}, {}
        closed_mentions, refinements = set(), []
        mention_occurrences = plan['mention_occurrences'] = {}
        stream = plan.get('stream')
        def open_reference(occurrence, *, kind, when, value, reading=None, native=None,
                           pending=False, where=None, retain=(), order=None):
            from MemoryLink import Occurrence
            return self.components.owner.link(Occurrence(occurrence, concept=reading,
                referent=kind, native=native, pending=pending, selected=None, retain=retain, order=order),
                {}, value=value, where=where, when=when, stream=stream)
        def bind(antecedent, occurrence, **kwargs):
            return self._bind_with_capture(antecedent, occurrence, stream=stream,
                document=document, position=position, **kwargs)
        def plan_use(reference, occurrence, kind, value, reading, where, item):
            order = item['member_order']
            if order is None:
                from MemoryLink import Occurrence, member_order
                entry = mtm.entries.get(mtm.token_of(reference))
                order = None if entry is None else entry.refinement.get('member_order')
                if order is None:
                    order = member_order(self.components.owner,
                        Occurrence(reference, concept=reference if isinstance(reference, int) else None),
                        stream=plan.get('stream'))
                item['member_order'] = order
            uses.append((reference, occurrence, kind, value, reading, where, order))
        from ChainRead import envelope
        from Memory import OCCURRENCE
        retained = tuple(envelope(self.store, side)
            for left, right, _, _, null in getattr(self.components.owner, '_kept_definition_witnesses', ())
            if null for side in (left, right) if side[0] == OCCURRENCE)
        selected = tuple(item['reference'] for item in plan['items']
                         if item['mode'] == 'bind' and item['reference'] is not None)
        if selected:
            ledger = mtm.reference_ledger
            for key in ledger.tokens_for(selected):
                if key is not None:
                    ledger._keep_access_key(key, stream)
        for number, item in enumerate(plan['items']):
            node = item['written_node']
            location = written.get(id(node), row if node is plan['prepared_root'] else None)
            if location is None:
                raise RuntimeError('kept reference constituent has no closing address')
            occurrence = written.get(('mention', id(node)))
            if occurrence is None and node is plan['prepared_root']:
                occurrence = written.get('root_mention')
            if occurrence is None:
                occurrence = self.store.occurrence_of(location)
            if occurrence[:1] == ('sym',):
                raise ValueError(f'description {item["leaves"]!r} has no own occurrence: {occurrence!r}')
            mention_occurrences[id(node)] = occurrence
            sites[('site', number)] = occurrence
            reference = item['reference']
            if item['mode'] == 'mint' or item.get('own_object'):
                symbol = written.get(('symbol', id(node)))
                reference = symbol if symbol in alloc.individuals else occurrence
                allocated[('new', number)] = reference
            elif isinstance(item['selected'], tuple) and item['selected'][:1] == ('new',):
                reference = allocated.get(item['selected'])
            item['reference'] = reference
            reading = (node.reference_request or {}).get('forward_identity')
            if reading is None and node.subject_word_id >= 0 and len(item['leaves']) == 1:
                reading = node.subject_word_id
            where = node.where
            if kept_reading is not None and kept_reading.symbol_where is not None and item['leaves']:
                where = kept_reading.symbol_where[item['leaves'][-1]]
            # Binding a second timeline records the alias and its bracket,
            # while that timeline's event publishes its own value below.
            joined_value = None if node.identity is not None and node.identity.get('alternative') else node.point
            if (node.reference_request or {}).get('sign_leaf') or (node.reference_request or {}).get('no_op_leaf'):
                # The chooser selected a leaf, not an antecedent. The envelope
                # gives this mention its own time and place until ordinary MTM expiry.
                content = (node.reference_request or {}).get('percept')
                value = torch.zeros_like(node.point) if content is None else content
                open_reference(occurrence, kind=NULL_CONCEPT, when=when, value=value, where=where,
                               retain=retained, order=0)
                closed_mentions.add(occurrence)
            elif isinstance(reference, tuple) and reference[:1] == ('candidate',):
                # A selected familiar concept is a use, not an identity
                # mention or another field observation. Its centroid/count
                # are owned by the open pass and its mint by the update.
                closed_mentions.add(reference)
            elif isinstance(reference, tuple) and reference[:1] == ('ltm',):
                opening = item['mode'] == 'mint' or item.get('own_object')
                kind = None if opening and item.get('anonymous') else self._derivation_symbol(occurrence)
                if (kind is None and item['mode'] != 'mint' and not item.get('anonymous')
                        and reference != occurrence):
                    kind = self._derivation_symbol(reference)
                if opening:
                    open_reference(occurrence, kind=None if item.get('anonymous') else kind,
                             when=when, value=node.point, reading=reading,
                             pending=bool(item.get('anonymous')), where=where, retain=retained,
                             order=item['member_order'])
                    closed_mentions.add(occurrence)
                else:
                    plan_use(reference, occurrence, kind, joined_value, reading, where, item)
            elif isinstance(reference, int) and reference in alloc.individuals:
                from ConceptTrust import observe
                observe(self.components.owner, reference)
                kind = self._derivation_symbol(occurrence)
                token = plan['individuals'].get(reference, {}).get('token')
                if token is None:
                    token = open_reference(occurrence, kind=reference, when=when, reading=reading,
                             native=reference, value=torch.maximum(point(self.components.owner, reference), node.point),
                             where=where, retain=retained, order=item['member_order'])
                    closed_mentions.add(occurrence)
                else:
                    plan_use(token, occurrence, kind, joined_value, reading, where, item)
                native_tokens[reference] = token
            if occurrence in closed_mentions:
                mtm.keep_access(occurrence, stream)
            if item['features'] is not None:
                held = dict(candidates=tuple(allocated.get(identity, identity) for identity in item['candidates']),
                    features=item['features'].detach().cpu().tolist(), cue=item['cue'].detach().cpu().tolist())
                mentions[occurrence] = ((item['role'], held),)
                mentions.move_to_end(occurrence)
            audit.append(dict(leaves=item['leaves'], occurrence=occurrence[-1], reference=reference,
                operation=item['mode'], candidates=tuple(
                    allocated.get(identity, identity) for identity in item['candidates']),
                missing_reason=None if reference is not None else 'no_accessible_individual'))
        for item in plan.get('arrivals', ()):
            token = sites.get(item['site_occurrence'], item['site_occurrence'])
            item['site_occurrence'] = token
            # A joined site's earlier identity is settled for this round.
            # Planning and committing both guard it: another kept refinement
            # in this close may have joined it since the plan was made.
            current = mtm.token_of(token)
            if current != token:
                item['reference'] = current
                continue
            selected = item.get('candidate_occurrence') or allocated.get(item['selected'], item['selected'])
            native = allocated.get(item['selected'], item['selected'])
            native_token = (native_tokens.get(native) or plan['individuals'].get(native, {}).get('token')
                            if isinstance(native, int) else None)
            if native_token is not None and native_token != current:
                # Native individuals now have working entries too. A pending
                # singleton joins that accessible value rather than creating
                # a second, independently mutable value for the same choice.
                if mtm.entries[token].occurrences == (token,):
                    mtm.merge(token, native_token, when=when)
                    if isinstance(selected, int):
                        selected = native_token
                    elif mtm.token_of(selected) is None:
                        bind(native_token, selected, kind=self._derivation_symbol(selected),
                            value=self.store.point_of_row(selected), when=when)
                else:
                    selected = None
            node = plan.get('arrival_written', {}).get(selected)
            if node is not None:
                location = written.get(id(node), row if node is plan['prepared_root'] else None)
                selected = None if location is None else self.store.occurrence_of(location)
            if isinstance(selected, int) and selected in alloc.individuals and mtm.token_of(token) is not None:
                # A native identity needs no synthetic occurrence holding its
                # working vector. Refine through the existing introduction.
                bind(token, token, kind=selected,
                         when=when, value=point(self.components.owner, selected))
                selected = token
            if (isinstance(selected, tuple) and selected[:1] == ('ltm',)
                    and selected != token and mtm.token_of(token) is not None):
                from RowTime import present_tick
                when = present_tick(self.store)
                target, source = mtm.reference_ledger.tokens_for((selected, token))
                if target not in (None, source):
                    if token in mtm.entries and mtm.entries[token].occurrences == (token,):
                        mtm.merge(token, selected, when=when)
                    else:
                        selected = None
                elif target == source:
                    # Re-observing an existing member is no new use.
                    pass
                else:
                    bind(token, selected, kind=self._derivation_symbol(selected), when=when,
                             value=self.store.point_of_row(selected))
            item['reference'] = selected if selected is not None else token
            if selected is not None:
                refinements.append(selected)
            audit.append(dict(operation='bind', refinement=True, occurrence=token[-1],
                reference=item['reference'], selected=item['selected'], candidates=item['candidates'],
                missing_reason=('no_selected_candidate' if selected is None else
                                None if mtm.token_of(token) is not None else 'no_accessible_individual')))
        # Refinement may join a pending token to another antecedent. Attach
        # this close's uses to the owner of their chosen occurrence afterwards.
        for reference, occurrence, kind, value, reading, where, order in uses:
            token = bind(reference, occurrence, kind=kind, value=value, reading=reading, when=when, where=where, order=order)
            if verb_action is not None and value is not None and bool(self.coordinates(value).ne(0).any()):
                observed.add(token)
            closed_mentions.add(occurrence)
        for item in plan['items']:
            node = item['written_node']
            occurrence = mention_occurrences[id(node)]
            if (node.identity is not None and node.identity.get('alternative')
                    and mtm.token_of(occurrence) is not None):
                # The kept reading already declares this branch. Questions
                # have no event witness, but their alias is still modal.
                mtm.alternative_mention(occurrence)
        events = self.link_events(plan, written, when=when, closed_mentions=closed_mentions,
                                    observed=observed, verb_action=verb_action)
        from VerbLearning import observe
        self.last_verb_observation = observe(verb_action, mtm, previous, observed, training=training, errors=errors, row=stream)
        from ModalLearning import observe as observe_modal
        self.last_modal_observation = observe_modal(modifier_action, mtm, events,
            training=training, errors=errors, row=stream)
        # Several kept closes can share one model-present tick. Actual
        # mention/refinement/event references, not equal timestamps, refresh
        # the pool's independent kept-close access counter.
        state_link = plan.get('state_link')
        if state_link is not None:
            occurrence, value, where = state_link
            self.components.owner.link(occurrence, {}, value=value, where=where, when=when, stream=stream)
        from FamiliarTier import finish_definitions
        finish_definitions(self.components.owner)
        mtm.close(self.store, stream=plan.get('stream'),
            references=(*closed_mentions, *refinements, *events,
                *getattr(self.components.owner, '_field_activated_references', {}).get(plan.get('stream'), ())))
        while len(mentions) > self.components.source_capacity:
            mentions.popitem(last=False)
        self.last_audit = tuple(audit)

    def committed_chunks(self, state, plan, written, *, stream):
        """Remap fork-local reservations and publish the kept pool values once.

        Parallel streams may reserve the same free transient seat in separate
        trials. The close assigns actual pool seats; no trial mutates the pool.
        The journal's compact handle map identifies those admissions exactly.
        """
        from Memory import ParseFrontier as chunks
        from ReferenceLedger import (E_ADDRESS, E_CANDIDATE, E_CHUNK, E_SYMBOL,
                                     E_TIMELINES, E_TRANSIENT, _NONE)
        ledger = self.components.owner.mtm.reference_ledger
        refs = state[chunks.REFS][stream]
        ids = state[chunks.IDENTITY][stream]
        timelines = state[chunks.TIMELINE][stream]
        first, second = refs.unbind(-2)
        explicit = ((first[:, 0] == chunks.OCCURRENCE) | (second[:, 0] == chunks.OCCURRENCE)
                    | (second[:, 0] == chunks.IDENTITY_REF))
        seats = ledger.reference_seats(refs, ids, self.store.address_domain)
        # Journal handles are structural. Their reserved identities and
        # the assigned token seats stay on device, even when lanes collide.
        for item in plan['items']:
            node = item['written_node']
            record = node.identity
            if record is None or record.get('ids') is None or not record['handle']:
                continue
            occurrence = plan.get('mention_occurrences', {}).get(id(node))
            if occurrence is None:
                occurrence = written.get(('occurrence', id(node)), written.get('root_occurrence')
                                         if node is plan['prepared_root'] else None)
                if occurrence is None:
                    continue
            code = ledger._codes.lookup(occurrence)
            if code is None:
                continue
            reserved = record['ids'][record['handle'] - 1]
            assigned = ledger.resolve_seats(ids.new_tensor([code]), ids.new_full((1,), -1),
                                            explicit.new_zeros(1), explicit.new_ones(1))
            seats = torch.where(~explicit & (ids == reserved) & (assigned >= 0), assigned, seats)

        rows = ledger.entry_rows[seats.clamp_min(0)]
        active = ids >= 0
        held = active & (seats >= 0) & rows[:, E_CHUNK].bool()
        expired = held & (timelines >= rows[:, E_TIMELINES])
        symbol = rows[:, E_SYMBOL]
        promoted = symbol != _NONE
        identity = torch.where(promoted, symbol, rows[:, E_TRANSIENT])
        update = held & (first[:, 0] == chunks.IDENTITY_REF) & (first[:, 1] == ids)
        tag = torch.where(promoted, chunks.SYMBOL, chunks.IDENTITY_REF)
        first = torch.where(update[:, None], torch.stack((tag, identity), -1), first)
        kind = torch.where(rows[:, E_CANDIDATE].bool(), chunks.IDENTITY_REF, chunks.OCCURRENCE)
        address = torch.stack((kind, rows[:, E_ADDRESS]), -1)
        second = torch.where(active[:, None], torch.where((held & ~expired)[:, None], address, 0), second)
        result = list(state)
        for band, value in ((chunks.IDENTITY, torch.where(active, torch.where(held & ~expired, identity, -1), ids)),
                            (chunks.TIMELINE, torch.where(expired, 0, timelines)),
                            (chunks.REFS, torch.stack((first, second), -2))):
            result[band] = state[band].clone()
            result[band][stream].copy_(value)
        return tuple(result)

    def link_events(self, plan, written, *, when, closed_mentions=(), observed=None, verb_action=None):
        """Read the kept role correspondence, never infer roles from a value."""
        from ClauseRow import ClausePredicate
        if plan.get('prepared_root') is None or tuple(plan['prepared_root'].evidence) == (0., 0.):
            return set()
        mtm = self.components.owner.mtm
        identities, introduced, referenced = {}, set(), set()
        new_events = {}
        event_links = {}
        def occurrence_of(node):
            return written.get(('occurrence', id(node)), written.get('root_occurrence')
                               if node is plan['prepared_root'] else None)
        for item in plan['items']:
            node = item['written_node']
            # The reading close can attach a durable referent to its located
            # word occurrence. Event roles must use that actual mention,
            # while event addresses themselves remain the written rows.
            occurrence = plan.get('mention_occurrences', {}).get(id(node), occurrence_of(node))
            if node.identity is not None and occurrence in closed_mentions:
                introduced.add(node.identity['handle'])
            token = mtm.token_of(occurrence)
            if token is None:
                continue
            if node.identity is not None and node.identity['handle']:
                identities[node.identity['handle']] = token
            if node.identity is not None:
                # Captured programs publish their completed events below.
                # The direct-clause adapter must not add a containing event.
                continue
            parent = item.get('parent') or plan['prepared_root']
            if parent is node:
                # A standalone mention is not an event of a predicate merely
                # because its own reading also supplies the reference cue.
                continue
            event = occurrence_of(parent) or occurrence
            verb = None
            if parent.factored_refs is not None:
                verb = parent.factored_refs[1]
                if isinstance(verb, ClausePredicate):
                    verb = verb.identity
            if type(verb) is not int or verb in (-1, 0):
                # Direct clause fixtures carry the same correspondence in
                # their temporary composition instead of a captured journal.
                pending = [parent.composition] if parent.composition is not None else []
                while pending:
                    term = pending.pop()
                    if (not term.children and type(term.reference) is int
                            and term.reference not in (-1, 0)
                            and torch.equal(self.predicate_coordinates(term.point), item['predicate'])):
                        verb = term.reference
                        break
                    pending.extend(reversed(term.children))
            if type(verb) is int and verb not in (-1, 0):
                mtm.event(token, event, verb=self._event_symbol(verb), role=item['role'], when=when)
                referenced.add(token)
                new_events[event] = Ellipsis
        pending, nodes, seen = [plan['prepared_root']], [], set()
        while pending:
            node = pending.pop()
            if id(node) in seen:
                continue
            seen.add(id(node))
            if node.identity is not None and node.identity.get('event') is not None:
                nodes.append(node)
            pending.extend((*node.children, *node.companions))
        for node in sorted(nodes, key=lambda node: node.identity.get('event_order', node.identity['action'])):
            record = node.identity
            _, subject, obj, verb, _, changed = record['event']
            if not subject:
                continue
            event = written.get(('event_occurrence', id(node)))
            if event is None and node is plan['prepared_root']:
                event = written.get('root_event_occurrence')
            if event is None:
                event = occurrence_of(node)
            if event is None:
                raise RuntimeError('a kept identity event has no occurrence')
            if node.factored_refs is not None:
                predicate = node.factored_refs[1]
                if isinstance(predicate, ClausePredicate):
                    verb = predicate.identity
            else:
                # Use the actual carried reading when the capture's predicate
                # names a lexical word without its own conceptual seat.
                terms = [node.composition] if node.composition is not None else []
                while terms:
                    term = terms.pop()
                    if not term.children and term.word_id == verb and term.reference > 0:
                        verb = term.reference
                        break
                    terms.extend(reversed(term.children))
            if int(verb) <= 0:
                # A structural action can change a participant without a
                # lexical predicate. Its a-priori operation concept is the
                # event's identity; an absent word is not a verb id.
                verb = self.components.owner._concept_allocator.operator_concepts[record['operation']]
            verb = self._event_symbol(int(verb))
            for handle, role in ((subject, 0), (obj, 2)):
                if not handle:
                    continue
                token = identities.get(handle)
                if token is None:
                    tag, address = record['origins'][handle-1, :2].tolist()
                    reference = self.origin_reference(tag, address)
                    token = mtm.token_of(reference)
                if token is None:
                    # Capacity can retire an earlier mention during this
                    # same close. Its event history ends with its token.
                    # A determination that never closed is still an error.
                    if int(record['origins'][handle-1, 0]) == 3 and handle not in introduced:
                        raise RuntimeError('a kept identity event lost its determined introduction')
                    continue
                if mtm.entries[token].order is not None:
                    referenced.add(token)
                    continue
                alternative = record.get('alternative', False)
                timeline = (mtm.alternative(token, when=when,
                            before=record.get('before') if role == 0 else None)
                            if alternative else 0)
                is_action = role == 0 and (record.get('applied') or record.get('operation') == 'change')
                basis = record.get('basis')
                if is_action and basis is None and verb_action is not None:
                    basis = verb_action.groups.assignments.get(int(verb), -1)
                result = record.get('result')
                witnesses = written.get('occurrence_groups', {}).get(event, (event,))
                for witness in witnesses:
                    mtm.event(token, witness, verb=int(verb), role=role, when=when, timeline=timeline,
                        before=record.get('before') if role == 0 and changed else None,
                        verb_meaning=record.get('verb_meaning') if is_action else None,
                        basis=basis if is_action else None,
                        case_value=record.get('case_value') if role == 0 else None,
                        modifiers=record.get('modifiers', ()) if role == 0 and alternative else ())
                referenced.add(token)
                if not alternative and role == 0:
                    for witness in witnesses:
                        key = ('event', record['action'])
                        new_events[witness] = plan.get('link_choices', {}).get(key, Ellipsis)
                        event_links[witness] = key
                if role == 0 and changed:
                    values = record.get('timeline_values') if alternative else record['values']
                    if values is None:
                        raise RuntimeError('a kept alternative lost its numerical state')
                    if not alternative and observed is not None and record.get('operation') in ('part', 'whole', 'equal'):
                        observed.add(token)
        # Event paths use the same link rule as mentions and kept states.
        from MemoryLink import Occurrence
        owner = self.components.owner
        events = []
        for token in tuple(referenced):
            entry = mtm.entries[token]
            for branch in entry.timelines:
                for event in branch.events:
                    if event.occurrence not in new_events or event.role != 0:
                        continue
                    events.append(event)
        # Preview judged each addition after the earlier selected additions.
        # Iteration over participant tokens must not reorder those judgments.
        link_order = {key: index for index, key in enumerate(plan.get('link_choices', {}))}
        events.sort(key=lambda event: link_order.get(event_links.get(event.occurrence), len(link_order)))
        for event in events:
            owner.link(Occurrence(event.occurrence, kind='event', selected=new_events[event.occurrence]), {},
                value=mtm.event_value(event), where=None, when=when, stream=plan.get('stream'))
        return referenced

    def get_extra_state(self):
        from IndependentComponents import _pack_state
        return _pack_state(dict(version=3))

    def set_extra_state(self, state):
        from IndependentComponents import _unpack_state
        if _unpack_state(state).get('version') != 3:
            raise ValueError('reference checkpoint requires the native-row migration')

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        if not any(key.startswith(prefix) for key in state_dict):
            for key, value in self.state_dict().items():
                state_dict[prefix + key] = value
        key = prefix+'policy'
        if key in state_dict and state_dict[key].shape != self.policy.shape:
            raise ValueError('reference policy checkpoint of before the one clock is refused')
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)
