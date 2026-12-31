"""One index pairs a perceptual form with a conceptual meaning.

The cached representation is [form | meaning]. Perception reconstruction alone
writes native prototypes and evidence; the sentence read detaches them. Meaning at each order
is placed at kept closes from the observed field and its definitions;
the for lane reads its close-owned trust radius. Letters need no conceptual row.
"""
import torch
from torch import nn
from torch.nn import functional as F


def member_centroids(codes, placed, members, ordered):
    """Read raw member means until every member has a placement witness.

    Once placed, each distinct concept contributes its [0, 1]^d structural code
    in identity order, including when a group lists the same member twice.
    """
    vectors = codes[members]
    established = codes[ordered].clamp(0., 1.).sum(-2) / ordered.shape[-1]
    return torch.where(placed[members].all(-1, keepdim=True), established, vectors.mean(-2))


def placement_step(q, context, weights, *, rate=.1):
    """One meet-ratio subgradient step in the [0, 1]^d mereological lattice."""
    gradient = torch.zeros_like(q)
    if len(context):
        positive = (q < context).to(q)
        negative = ((q > 0) & (context > 0)).to(q)
        direction = torch.where(weights[:, None] >= 0, positive, negative)
        gradient += (direction * (weights / context.sum(-1).clamp_min(1e-12))[:, None]).sum(0)
    moved = (q + rate * gradient).clamp(0., 1.)
    return torch.where(gradient.any(), moved, q)


def _placement_direction(x):
    """Normalize the same way in the opening pass and resident replay.

    ATen and MLX choose different reduction trees for a 448-coordinate
    placement. Pair the two halves explicitly, carrying an odd tail.
    Only the coordinate dimension participates, never the row batch.
    """
    total = x * x
    while total.size(-1) > 1:
        half = total.size(-1) // 2
        pairs = total[..., :half] + total[..., half:2 * half]
        total = (torch.cat((pairs, total[..., -1:]), -1)
                 if total.size(-1) % 2 else pairs)
    return x / total.sqrt().clamp_min(1e-12)


class MereologicalCodes(nn.Module):
    def __init__(self, owner, initial, *, percept_width,
                 percept_event_width, identity_width=None, property_width=0):
        super().__init__()
        object.__setattr__(self, 'owner', owner)
        self.percept_width = int(percept_width)
        self.property_width = int(property_width)
        self.identity_width = (self.percept_width - self.property_width
                               if identity_width is None else int(identity_width))
        self.percept_event_width = int(percept_event_width)
        self.code_width = int(initial.shape[-1])
        if (self.identity_width < 0 or self.property_width < 0
                or self.identity_width + self.property_width != self.percept_width):
            raise ValueError('percept_width must equal identity_width + property_width')
        if not 0 < self.percept_width <= self.percept_event_width <= self.code_width:
            raise ValueError('paired representation must contain the native form block')
        if self.property_width:
            self.register_buffer('_form_layout', torch.tensor(
                [self.identity_width, self.property_width, self.percept_event_width],
                dtype=torch.long, device=initial.device))
        from util import TheXMLConfig
        available = self.code_width - self.percept_event_width
        self.reserved_pairs = available // 2
        requested = int(TheXMLConfig.space('ConceptualSpace', 'meaningWidth', available))
        self.context_width = min(requested, available)
        if requested < 0 or self.context_width % 2:
            raise ValueError('the meaning complement holds complete pole pairs')
        self.meaning_pairs = self.context_width // 2
        self.meaning_ones = min(self.meaning_pairs, 6 if self.meaning_pairs > 64 else 3)
        # One direction, count, dirty flag and immutable minted-content key per
        # constructed codebook seat; meanings reserve half their bipolar width.
        count = len(initial)
        self.register_buffer('placement_version', torch.tensor(2, dtype=torch.long, device=initial.device))
        self.register_buffer('placement', initial.new_zeros(count, self.meaning_pairs))
        self.register_buffer('placement_witnesses', torch.zeros(count, dtype=torch.long, device=initial.device))
        self.register_buffer('placement_dirty', torch.zeros(count, dtype=torch.bool, device=initial.device), persistent=False)
        self.register_buffer('placement_keys', torch.zeros(count, 32, dtype=torch.uint8, device=initial.device))
        self.register_buffer('placement_keyed', torch.zeros(count, dtype=torch.bool, device=initial.device))
        # A cached form and two validity bits per seat replace unchanged-row scans.
        # A form is a row's what with its where and when appended (on the
        # band between the what and the meaning).
        self.register_buffer('_forms', initial.new_zeros(count, self.percept_event_width), persistent=False)
        self.register_buffer('_form_valid', torch.zeros(count, dtype=torch.bool, device=initial.device), persistent=False)
        self.register_buffer('_allocated', torch.zeros(count, dtype=torch.bool, device=initial.device), persistent=False)
        self.placement_rate = float(TheXMLConfig.space('ConceptualSpace', 'placementRate', .1))
        import math
        if not math.isfinite(self.placement_rate) or self.placement_rate < 0:
            raise ValueError('placement rate must be finite and nonnegative')
        from FeatureTable import FeatureTable
        self._feature_table = FeatureTable()
        self._form_revision = self._inventory_revision = self._fast_derive_key = self._w_cache_state = None
        self._last_derive_cached = False
        self._auto_resync = False
        self._in_begin_forward = False
        self.last_rederived_rows = self.form_rows_derived = 0

    @torch.no_grad()
    def remember_content(self, row, value):
        """Pin a minted concept's content key before its meaning cache is cleared."""
        import hashlib
        value = value.detach().clone().to(device='cpu', dtype=torch.float32)
        value[self.percept_width:self.percept_event_width] = 0
        key = hashlib.sha256(b'placed-concept-v1\0' + value.contiguous().numpy().astype('<f4').tobytes()).digest()
        self.placement_keys[row].copy_(self.placement_keys.new_tensor(list(key)))
        self.placement_keyed[row] = True
        return key

    def content_key(self, row):
        raw = self.owner.word_surface_for_row(row)
        if isinstance(raw, bytes):
            return raw
        if not bool(self.placement_keyed[row]):
            self.remember_content(row, self.owner.similarity_codebook.W[row])
        return bytes(self.placement_keys[row].cpu().tolist())

    def reading_key(self, reading):
        from Occurrence import sentence_key
        rows = reading.word_rows.detach().reshape(-1)
        identities = getattr(reading, 'concept_ids', None)
        if identities is not None:
            seats = self.owner._concept_allocator.layer(0).concept_rows(identities.reshape(-1).to(rows))
            rows = torch.where(rows >= 0, rows, seats)
        return sentence_key([self.content_key(row) for row in rows.tolist() if row >= 0])

    def placement_step(self, q, context, weights):
        return placement_step(q, context, weights, rate=self.placement_rate)

    def same_order(self, row):
        """A physical block fixes the order of every constructed seat."""
        start, end = self._order_bounds(row)
        rows = torch.arange(len(self.placement), device=self.placement.device)
        return (rows >= start) & (rows < end)

    def _order_bounds(self, row):
        order = self.owner._row_order(int(row))
        caps = self.owner._order_caps()
        start = sum(caps[:order])
        return start, start + caps[order]

    def _placed_mask_cpu(self):
        buf = self.placement_witnesses
        cached = self.__dict__.get('_placed_cpu_cache')
        if cached is not None and cached[0] is buf and cached[1] == buf._version:
            return cached[2]
        mask = (buf.detach() > 0).to('cpu')
        self.__dict__['_placed_cpu_cache'] = (buf, buf._version, mask)
        return mask

    @torch.no_grad()
    def place_rows(self, rows, context, key):
        if not self.meaning_pairs:
            return
        rows = list(dict.fromkeys(map(int, rows)))
        if any(not 0 <= row < len(self.placement) for row in rows):
            raise RuntimeError('placement row exceeds the constructed inventory')
        if context.shape != self.placement_witnesses.shape:
            raise ValueError('placement context differs from the constructed surface')
        # Full-field heads have already learned from individual openings.
        # Pooling them again across the sentence erases temporal selectivity.
        store = self.owner._concept_allocator.layer(0)
        full = set()
        for layer in (getattr(self.owner, 'order_zero', None), *store.orders):
            if hasattr(layer, 'full_start'):
                full.update(range(layer.candidate_start, layer.candidate_start + layer.n_candidates))
        rows = [r for r in rows if r not in full]
        if not rows:
            return
        codes = self.placement.detach().clone()
        placed_cpu = self._placed_mask_cpu().clone()
        placed_cpu[list(full)] = False
        context_cpu = context.detach() if context.device.type == 'cpu' else context.detach().to('cpu')
        device = codes.device
        for row in rows:
            if self.owner.is_frozen(self.owner.concept_id_at_row(row)):
                continue
            q = codes[row]
            start, end = self._order_bounds(row)
            selected_cpu = (context_cpu[start:end] > 0) & placed_cpu[start:end]
            sel_idx = (selected_cpu.nonzero().flatten() + start)
            sel_idx = sel_idx[sel_idx != row].to(device)
            # Named principals contrast against the complete same-order
            # background. Its total influence equals the context mass.
            # Neither absent seats nor full-field heads are written here.
            weights = context[sel_idx]
            if len(sel_idx):
                inactive = (context_cpu[start:end] == 0) & placed_cpu[start:end]
                peers = inactive.nonzero().flatten() + start
                peers = peers[peers != row].to(device)
                if len(peers):
                    weights = torch.cat((weights, -weights.sum().expand(len(peers)) / len(peers)))
                    sel_idx = torch.cat((sel_idx, peers))
            self.placement[row].copy_(self.placement_step(q, codes[sel_idx], weights))
            self.placement_witnesses[row] += 1
            self.placement_dirty[row] = True

    @torch.no_grad()
    def place_groups(self, groups, key):
        """Membership selects groups; every geometric operand is same-order."""
        if not self.meaning_pairs:
            return
        codes = self.placement.detach().clone()
        placed = self.placement_witnesses > 0
        targets = {}
        groups_by_shape = {}
        for movers, members, _ in groups:
            if not members:
                continue
            orders = {self.owner._row_order(int(row)) for row in (*movers, *members)}
            if len(orders) != 1:
                raise ValueError('placement groups cannot cross orders')
            # Raw means count every occurrence. The hierarchy's established
            # centroid counts each named member once in canonical order.
            identities = {self.owner.concept_id_at_row(row) for row in members}
            ordered = (() if None in identities else
                       tuple(self.owner._concept_row_of(cid) for cid in sorted(identities)))
            if not ordered or None in ordered:
                from Meaning import require_sentence_tensor
                require_sentence_tensor(~placed[list(members)].all(), 'a hierarchy member needs a seated concept')
                ordered = (members[0],)
            elif len({self.owner._concept_allocator.order_of(cid) for cid in identities}) != 1:
                from Meaning import require_sentence_tensor
                require_sentence_tensor(~placed[list(members)].all(), 'a centroid belongs to exactly one order')
            shape = len(members), len(ordered)
            group = groups_by_shape.setdefault(shape, [])
            index = len(group)
            group.append((members, ordered))
            for row in movers:
                targets.setdefault(row, []).append((shape, index))
        centers = {}
        for shape, group in groups_by_shape.items():
            indices = self.placement_witnesses.new_tensor(
                [(*members, *ordered) for members, ordered in group], dtype=torch.long)
            members, ordered = indices.split(shape, dim=-1)
            centers[shape] = member_centroids(codes, placed, members, ordered)
        for row, contexts in targets.items():
            if self.owner.is_frozen(self.owner.concept_id_at_row(row)):
                continue
            directions = torch.stack([centers[shape][i] for shape, i in contexts])
            self.placement[row] = self.placement_step(codes[row], directions,
                codes.new_ones(len(contexts)) / len(contexts))
            self.placement_witnesses[row] += 1
            self.placement_dirty[row] = True

    @torch.no_grad()
    def observe_close(self, reading, batch=0, *, with_key=False):
        """Standalone named-context exercise outside the sentence loop."""
        if reading is None:
            return (None, None) if with_key else None
        context = self.owner.placement_context(batch)
        sentence = context.clone()
        language = getattr(getattr(getattr(self.owner, '_model', None), 'attention', None), 'control', None)
        if language is not None:
            for cid in language.parts_of_speech.concepts.values():
                row = self.owner._concept_row_of(cid)
                if row is not None:
                    sentence[row] = 0
        for cid, kinds in self.owner._concept_allocator.symbol_types.items():
            if 'object' in kinds:
                row = self.owner._concept_row_of(cid)
                if row is not None:
                    sentence[row] = 0
        rows = (sentence > 0).nonzero().flatten()
        key = self.reading_key(reading)
        self.place_rows(rows.tolist(), sentence, key)
        from ConceptPlacement import class_groups
        self.place_groups(class_groups(self.owner, context), key)
        return (context, key) if with_key else context

    def placement_extras(self):
        return dict(version=2, placement=self.placement.detach().cpu().clone(),
                    witnesses=self.placement_witnesses.detach().cpu().clone(),
                    keys=self.placement_keys.detach().cpu().clone(),
                    keyed=self.placement_keyed.detach().cpu().clone())

    @torch.no_grad()
    def load_placement_extras(self, saved):
        if not isinstance(saved, dict) or saved.get('version') not in (1, 2):
            raise ValueError('placement checkpoint version 1 or 2 is required')
        pairs = (('placement', self.placement), ('witnesses', self.placement_witnesses),
                 ('keys', self.placement_keys), ('keyed', self.placement_keyed))
        self._retired_flags(saved, ('derived', 'valid'))
        for key, target in pairs:
            value = saved.get(key)
            if not torch.is_tensor(value) or value.shape != target.shape or value.dtype != target.dtype:
                raise ValueError('placement checkpoint differs from constructed column: '+key)
        self._validate_placement(saved['placement'], saved['witnesses'])
        for key, target in pairs:
            target.copy_(saved[key])
        self.placement_dirty.fill_(True)
        self._form_valid.zero_()
        self._forms.zero_()
        self._fast_derive_key = self._w_cache_state = None

    @staticmethod
    def _validate_placement(codes, witnesses):
        tolerance = max(1e-5, 8 * torch.finfo(codes.dtype).eps)
        if (not bool(torch.isfinite(codes).all())
                or bool((witnesses < 0).any())
                or (codes.numel() and (bool((codes < -tolerance).any())
                                       or bool((codes > 1. + tolerance).any())))):
            raise ValueError('invalid placement coordinates or witness counts')

    def _load_from_state_dict(self, state, prefix, *args, **kwargs):
        if self.property_width:
            layout = state.get(prefix+'_form_layout')
            if layout is None or not torch.equal(layout.to(self._form_layout), self._form_layout):
                saved = 'none' if layout is None else 'x'.join(map(str, layout.tolist()))
                raise ValueError('checkpoint form subspaces differ from the constructed layout: '
                                 f'the checkpoint has parts, wholes and event {saved}, this model '
                                 f"{'x'.join(map(str, self._form_layout.tolist()))}; a code is "
                                 'two halves of 64 on two lanes and is not converted')
        if int(state.get(prefix+'placement_version', -1)) not in (1, 2):
            raise ValueError('placement checkpoint version 1 or 2 is required')
        for name in ('placement', 'placement_witnesses', 'placement_keys', 'placement_keyed'):
            value = state.get(prefix+name)
            expected = getattr(self, name)
            if value is None or value.shape != expected.shape or value.dtype != expected.dtype:
                raise ValueError('placement checkpoint differs from constructed column: '+name)
        self._validate_placement(state[prefix+'placement'], state[prefix+'placement_witnesses'])
        names = tuple(prefix+name for name in ('placement_derived', 'placement_valid'))
        self._retired_flags(state, names)
        for name in names:
            state.pop(name, None)
        state[prefix+'placement_version'] = self.placement_version.clone().fill_(2)
        super()._load_from_state_dict(state, prefix, *args, **kwargs)
        self.placement_dirty.fill_(True)
        self._form_valid.zero_()
        self._forms.zero_()
        self._form_revision = self._fast_derive_key = self._w_cache_state = None

    def _retired_flags(self, saved, names):
        """Old class flags have no reader; retain their learned directions."""
        import warnings
        present = [name for name in names if name in saved]
        for name in present:
            value = saved[name]
            if not torch.is_tensor(value) or value.shape != self.placement_witnesses.shape or value.dtype != torch.bool:
                raise ValueError('placement checkpoint differs from constructed column: '+name)
        if present:
            warnings.warn('discarding retired class placement flags; all orders now use field context', UserWarning)

    def _form_sources(self):
        from Spaces import _concept_alloc_of
        layer = _concept_alloc_of(self.owner).layer()
        model = getattr(self.owner, '_model', None)
        native = []
        for name in ('perceptualSpace', 'wholeSpace'):
            space = getattr(model, name, None)
            cb = getattr(getattr(space, 'subspace', None), 'what', None)
            W = getattr(cb, 'W', None)
            native.append(None if W is None else (id(W), W._version))
        identity = getattr(getattr(getattr(model, 'perceptualSpace', None), 'percept_store', None), 'identity', None)
        # What the concepts read: the order-zero Sigma's entries, learned in place.
        sigma = getattr(self.owner, 'order_zero', None)
        # A moved edge invalidates the form even if the number of edges
        # is unchanged. Use topology versions without decoding the table.
        reads = None if sigma is None else (
            id(sigma.value), sigma.value._version, sigma._topology,
            tuple((id(x), x._version) for x in (getattr(sigma, 'rf_indices', None),
                   getattr(sigma, 'rf_weights', None), getattr(sigma, 'rf_live', None)) if x is not None))
        basic = self.owner.basic_percepts
        # A row's where and when entries are learned in place.
        entries = tuple((id(e), e._version) for e in (basic.where_entries, basic.when_entries,
                                                       getattr(basic, 'state_entries', None),
                                                       basic.entries.field_entries) if e is not None) \
            if hasattr(basic, 'entries') else ()
        return (reads,
                tuple(native), basic.revision, None if identity is None else identity.revision, entries)

    def _invalidate_forms(self):
        if torch.compiler.is_compiling():
            return
        revision = self._form_sources()
        if revision != self._form_revision:
            self._form_valid.zero_()
            self._forms.zero_()
            self._form_revision = revision
            self._fast_derive_key = self._w_cache_state = None

    def _compute_form_key(self):
        from Spaces import _concept_alloc_of
        alloc = _concept_alloc_of(self.owner)
        layer = alloc.layer()
        inv_rev = (id(layer._tensor_row_keys), len(layer._tensor_row_keys), getattr(layer, '_record_revision', 0))
        retained_ids = frozenset((
            {cid for cid, kinds in alloc.symbol_types.items() if 'concept' in kinds}
            | set(alloc.individuals) | set(alloc.form_regions.values())
        ) - alloc.retired)
        has_collections = any(
            'percept_collection' in kinds and cid not in alloc.retired
            for cid, kinds in alloc.symbol_types.items()
        )
        basic = self.owner.basic_percepts
        return (
            self._form_sources(),
            inv_rev,
            retained_ids,
            tuple(basic.words.items()),
            id(self._form_valid), self._form_valid._version,
            has_collections,
        )

    def _compute_meaning_key(self):
        trust_lengths = self.owner.similarity_codebook.trust.lengths
        return (
            id(self.placement), self.placement._version,
            id(trust_lengths), trust_lengths._version,
        )

    @staticmethod
    def _gather_cached(cached, indices):
        if isinstance(indices, slice):
            return cached[indices]
        if isinstance(indices, int):
            if not 0 <= indices < len(cached):
                raise IndexError('concept row is outside the constructed inventory')
            return cached[indices]
        from RoundTensors import as_index
        idx = as_index(indices, cached.device)
        if idx.numel():
            from Meaning import require_sentence_tensor
            require_sentence_tensor(((idx >= 0) & (idx < len(cached))).all(),
                                    'concept row is outside the constructed inventory', IndexError)
        return cached[idx]

    def begin_forward(self):
        """Refresh changed forms and placement only; paired trials share the cache."""
        self._in_begin_forward = True
        try:
            self._invalidate_forms()
            from Spaces import _concept_alloc_of
            alloc = _concept_alloc_of(self.owner)
            layer = alloc.layer()
            revision = (id(layer._tensor_row_keys), len(layer._tensor_row_keys), getattr(layer, '_record_revision', 0))
            if revision != self._inventory_revision:
                self._allocated.zero_()
                # A ladder's rung and a tied concept hold no form
                # of their own.
                rows = [row for row in layer._tensor_row_keys if not layer.continuation(row)]
                if rows:
                    self._allocated[rows] = True
                self._inventory_revision = revision
            dirty = self._allocated & (self.placement_dirty | ~self._form_valid)
            self.last_rederived_rows = dirty.sum()
            # Publish only dirty rows. The form table has a static extent,
            # including when the set of dirty rows is empty.
            with torch.no_grad():
                bank = self.owner.similarity_codebook.W
                indices = torch.arange(len(bank), device=bank.device)
                refreshed = self.derive(indices)
                bank.copy_(torch.where(dirty[:, None], refreshed, bank))
            self.placement_dirty.zero_()
            retained, _ = self._feature_table.inventory(alloc, self.owner.basic_percepts, self._form_valid)
            self._fast_derive_key = (self._form_revision, self._inventory_revision, self._feature_table.inventory_revision)
            if not torch.compiler.is_compiling():
                self._auto_resync = True
                W = self.owner.similarity_codebook.W
                form_key = self._compute_form_key()
                meaning_key = self._compute_meaning_key()
                w_ver = (id(W), W._version)
                if form_key[-1]:
                    self._w_cache_state = None
                elif self._w_cache_state != (form_key, meaning_key, w_ver):
                    with torch.no_grad():
                        row_ids = torch.arange(len(W), device=W.device)
                        basic_mask = row_ids < self.owner._order_caps()[0]
                        keep_form = basic_mask & retained
                        alloc_form = basic_mask & self._allocated & ~retained
                        form_block = torch.where(
                            keep_form[:, None], W[:, :self.percept_event_width],
                            torch.where(alloc_form[:, None], self._forms, 0.)
                        )
                        W[:, :self.percept_event_width] = form_block
                        if self.meaning_pairs:
                            start, k = self.percept_event_width, self.meaning_pairs
                            W[:, start:start + k] = self.positive_codes(row_ids)
                    self._w_cache_state = (form_key, meaning_key, (id(W), W._version))
        finally:
            self._in_begin_forward = False

    def context_audit(self):
        return [dict(row=row, placement_witnesses=int(self.placement_witnesses[row]),
                     context_width=self.context_width, direction_norm=float(self.placement[row].norm()),
                     bootstrap_learning=False)
                for row in self.placement_witnesses.nonzero().flatten().tolist()]

    @torch.no_grad()
    def collapse_audit(self, rows, batch=0):
        from IdentityRows import meet_ratios
        excess = self.owner.placement_context(batch)
        placed = self.placement_witnesses > 0
        records = []
        for row in map(int, rows):
            if not bool(placed[row]):
                continue
            selected = (excess > 0) & placed & self.same_order(row)
            selected[row] = False
            positives = meet_ratios(self.placement[row], self.placement[selected])[0]
            weights = excess[selected]
            inactive = (excess == 0) & placed & self.same_order(row)
            inactive[row] = False
            background = meet_ratios(self.placement[row], self.placement[inactive])[0]
            records.append(dict(row=row, context=float((positives*weights).sum()/weights.sum().clamp_min(1e-12)),
                                background=float(background.mean()) if len(background) else 0.,
                                inactive=inactive.nonzero().flatten().tolist()))
        return dict(context=sum(r['context'] for r in records)/max(1,len(records)),
                    background=sum(r['background'] for r in records)/max(1,len(records)), rows=records)

    @torch.no_grad()
    def support_audit(self, rows):
        rows = list(map(int, rows))
        codes = self.derive(rows)[..., :self.percept_width].abs()
        records = []
        for row, code in zip(rows, codes):
            nonzero = code != 0
            text = self.owner.word_surface_for_row(row)
            records.append(dict(row=row, word=None if text is None else text.decode('utf8'),
                dimension=self.percept_width, percept_event_width=self.percept_event_width,
                nonzero_coordinates=int(nonzero.sum()),
                nonzero_fraction=int(nonzero.sum())/self.percept_width,
                minimum_absolute_value=float(code.min()),
                minimum_nonzero_absolute_value=(float(code[nonzero].min()) if nonzero.any() else None)))
        return records

    def _native(self, tower):
        model = self.owner._model
        space = model.perceptualSpace if tower == 0 else model.wholeSpace
        return space.subspace.what

    @torch.no_grad()
    def _definitions(self, rows):
        """Net evidence over basic percepts, the only order-zero literal
        kind: each row's signed weight on each percept, nothing below zero."""
        definitions = {int(row): {} for row in rows}
        for row, percept, weight in self.owner.order_zero_reads():
            if row in definitions:
                definitions[row][percept] = definitions[row].get(percept, 0.) + weight
        return {row: [(percept, max(0., weight)) for percept, weight in sorted(edges.items())]
                for row, edges in definitions.items()}

    @torch.no_grad()
    def containment_audit(self, *, before=None, after=None):
        """Observe both subspaces and their native containment, without writes."""
        from FormContainment import audit
        return audit(self.owner.basic_percepts, before=before, after=after)

    @torch.no_grad()
    def structural_codes(self, rows):
        """Return the unnormalized [0, 1]^d structural code for mereological reads and FieldPi."""
        return self.placement[rows].clamp(0., 1.)

    @torch.no_grad()
    def positive_directions(self, rows):
        """Unit direction for the trust-scaled similarity cache W (radius = trust.lengths)."""
        return _placement_direction(self.placement[rows].clamp(0., 1.))

    def positive_codes(self, rows):
        """The for-lane cache is derived from placement and its trusted radius."""
        return self.positive_directions(rows) * self.owner.similarity_codebook.trust.lengths[rows, 0, None]

    @torch.no_grad()
    def derive(self, indices, b=0):
        owner = self.owner
        cached = owner.similarity_codebook.W
        if torch.compiler.is_compiling():
            if isinstance(indices, slice):
                idx = torch.arange(len(cached), device=cached.device)[indices]
                shape = idx.shape
            elif isinstance(indices, int):
                if not 0 <= indices < len(cached):
                    raise IndexError('concept row is outside the constructed inventory')
                idx = torch.tensor(indices, dtype=torch.long, device=cached.device)
                shape = ()
            else:
                from RoundTensors import as_index
                idx = as_index(indices, cached.device)
                shape = idx.shape
            out = cached[idx]
            if self.meaning_pairs:
                start, k = self.percept_event_width, self.meaning_pairs
                out = torch.cat((out[..., :start], self.positive_codes(idx), out[..., start + k:]), dim=-1)
            return out.reshape(*shape, self.code_width)
        self._last_derive_cached = False
        if not self._in_begin_forward:
            form_key = self._compute_form_key()
            if not form_key[-1]:
                meaning_key = self._compute_meaning_key()
                w_ver = (id(cached), cached._version)
                state = self._w_cache_state
                if state is not None and state == (form_key, meaning_key, w_ver):
                    self._last_derive_cached = True
                    return self._gather_cached(cached, indices)
                if state is not None and state[0] == form_key and state[2] == w_ver:
                    if self.meaning_pairs:
                        start, k = self.percept_event_width, self.meaning_pairs
                        row_ids = torch.arange(len(cached), device=cached.device)
                        cached[:, start:start + k] = self.positive_codes(row_ids)
                    self._w_cache_state = (form_key, meaning_key, (id(cached), cached._version))
                    self._last_derive_cached = True
                    return self._gather_cached(cached, indices)
                if self._auto_resync and (state is None or state[0][:4] != form_key[:4] or state[2] != w_ver):
                    self.begin_forward()
                    if self._w_cache_state is not None:
                        self._last_derive_cached = True
                        return self._gather_cached(cached, indices)
        # Allocation and reference readers often already hold a Python row
        # address. Validate it before staging it on the accelerator.
        is_slice = isinstance(indices, slice)
        if is_slice:
            flat = torch.arange(len(cached), device=cached.device)[indices]
            shape = flat.shape
        else:
            scalar_row = isinstance(indices, int)
            if scalar_row and not 0 <= indices < len(cached):
                raise IndexError('concept row is outside the constructed inventory')
            indices = torch.as_tensor(indices, dtype=torch.long, device=cached.device)
            shape = indices.shape
            flat = indices.reshape(-1)
            if not scalar_row and flat.numel():
                from Meaning import require_sentence_tensor
                require_sentence_tensor(((flat >= 0) & (flat < len(cached))).all(),
                                        'concept row is outside the constructed inventory', IndexError)
        self._invalidate_forms()
        from Spaces import _concept_alloc_of
        alloc = _concept_alloc_of(owner)
        basic = flat < owner._order_caps()[0]
        retained, fallback = self._feature_table.inventory(alloc, owner.basic_percepts, self._form_valid)
        kept = retained[flat]
        fast = (
            not is_slice
            and self._fast_derive_key is not None
            and self._fast_derive_key == (self._form_revision, self._inventory_revision, self._feature_table.inventory_revision)
        )
        if not fast:
            missing = basic & ~kept & ~self._form_valid[flat]
            needed = torch.zeros_like(self._form_valid).scatter_reduce_(
                0, flat, missing, reduce='amax', include_self=True)
            rows = torch.arange(len(needed), device=flat.device)
            fresh = self._feature_table.forms(owner, rows, fallback,
                band=self.percept_event_width - self.percept_width)
            self._forms.copy_(torch.where(needed[:, None], fresh, self._forms))
            self.form_rows_derived = self.form_rows_derived + needed.sum()
            self._form_valid.logical_or_(needed)
        forms = torch.where(basic[:, None], self._forms[flat], 0.)
        out = cached.new_zeros(len(flat), self.code_width)
        out[:, :self.percept_event_width] = torch.where((basic & kept)[:, None],
            cached[flat, :self.percept_event_width], forms)
        from PerceptCollections import definitions, code
        collections = definitions(owner)
        if collections:
            for row in collections:
                where = (flat == row) & basic
                block = out[:, :self.percept_width]
                block.copy_(torch.where(where[:, None], code(owner, row)[:self.percept_width], block))
        if len(flat) and self.meaning_pairs:
            start, k = self.percept_event_width, self.meaning_pairs
            out[:, start:start+k] = self.positive_codes(flat)
            out[:, start+k:start+2*k] = cached[flat][:, start+k:start+2*k]
        # Placement supplies only for evidence; written
        # against evidence keeps its own magnitude and direction.
        return out.reshape(*shape, self.code_width)
