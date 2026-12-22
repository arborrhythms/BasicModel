"""Observed concept radii and relation admission (item 2.3)."""
import math
from contextlib import contextmanager
import torch
from torch import nn


def definition_threshold():
    from util import TheXMLConfig
    value = float(TheXMLConfig.space('ConceptualSpace', 'definitionTrust', .5))
    if not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError('definitionTrust must lie in [0, 1]')
    return value


class ConceptTrust(nn.Module):
    def __init__(self, owner, bank):
        super().__init__()
        object.__setattr__(self, 'owner', owner)
        from util import TheXMLConfig
        self.trust_views = float(TheXMLConfig.space('ConceptualSpace', 'trustViews', 3.))
        if not math.isfinite(self.trust_views) or self.trust_views <= 0:
            raise ValueError('trustViews must be finite and positive')
        definition_threshold()
        derived = getattr(bank, 'mereology', None)
        self.tracked = derived is not None and derived.meaning_pairs > 0
        # Untracked charts retain their existing whole-value norm.
        self.start = 0 if derived is None else derived.percept_event_width
        self.width = bank.W.shape[-1] if derived is None else derived.meaning_pairs
        self.lanes = 1 if derived is None else 2
        self.register_buffer('lengths', bank.W.new_zeros(len(bank.W), self.lanes))
        self.register_buffer('views', torch.zeros(len(bank.W), dtype=torch.long, device=bank.W.device))
        self.register_buffer('agreement', bank.W.new_zeros(len(bank.W)))
        self.register_buffer('content', torch.zeros_like(bank.W))
        self.register_buffer('known', torch.zeros(len(bank.W), dtype=torch.bool, device=bank.W.device))
        self.register_buffer('allocated', torch.zeros(len(bank.W), dtype=torch.bool, device=bank.W.device))
        self.register_buffer('read_objects', torch.zeros(len(bank.W), dtype=torch.bool, device=bank.W.device))
        self.register_buffer('_gain_bits', None, persistent=False)
        self._gain_horizon = None
        self._prepare_gain_table()
        self._deferred_word_views = None
        if isinstance(bank.W, nn.Parameter):
            import weakref
            bank.W._concept_trust_projection = weakref.ref(self)

    def tracks(self, identity):
        if self.tracked:
            return True
        row = self.owner._concept_row_of(int(identity))
        return row is not None and bool(self.allocated[row])

    @property
    def revision(self):
        # positive_length reads these columns on both chart kinds. W may
        # merely be a derived-code cache; refreshing it is not new trust.
        return (id(self), self.lengths._version, self.allocated._version)

    @torch.no_grad()
    def capture(self, row):
        if not self.tracked:
            return
        value = self.owner.similarity_codebook.W[row]
        self.allocated[row] = True
        for lane in range(self.lanes):
            start = self.start + lane*self.width
            self.lengths[row, lane] = value[start:start+self.width].norm()

    @torch.no_grad()
    def remember(self, identity, content, *, region=None):
        from IdentityRows import carrier
        row = self.owner._concept_row_of(identity)
        if row is None:
            raise ValueError('trust requires an allocated concept row')
        if not bool(self.known[row]):
            self.content[row].copy_(carrier(self.owner, content,
                region=self.tracked if region is None else region))
            self.known[row] = True
        self.refresh(identity)

    @torch.no_grad()
    def read_object(self, identity):
        """An implicit read-word definition grants its object unit trust."""
        row = self.owner._concept_row_of(identity)
        if row is None:
            raise ValueError('a read-word object requires its allocated concept row')
        self.read_objects[row] = True
        self.lengths[row, 0] = 1.
        # A percept collection's form holds its actual value bounds. It has
        # no placed radius to normalize, and the usual untracked read is one.
        if 'percept_collection' not in self.owner._concept_allocator.symbol_types.get(identity, ()):
            self.allocated[row] = True
            self.project([row])


    @torch.no_grad()
    def _prepare_gain_table(self):
        from TrustRadius import gain_bits
        table = gain_bits(self.trust_views)
        self._gain_bits = None if table is None else self.views.new_tensor(table)
        self._gain_horizon = self.trust_views

    @torch.no_grad()
    def refresh(self, identity):
        from Memory import NULL_CONCEPT
        if identity == NULL_CONCEPT or self.owner.is_frozen(identity):
            return
        row = self.owner._concept_row_of(identity)
        if row is None:
            return
        if self.agreement.dtype == torch.float32 and self.agreement.device.type in ('cpu', 'mps'):
            from TrustRadius import metal_radius
            if self._gain_horizon != self.trust_views:
                self._prepare_gain_table()
            if self._gain_bits is not None:
                views, agreement = self.views[row:row + 1], self.agreement[row:row + 1]
                if agreement.device.type == 'mps':
                    radius = metal_radius(views, agreement, self._gain_bits)
                else:
                    gain = self._gain_bits.view(torch.float64)[views.clamp(0, len(self._gain_bits) - 1)]
                    radius = (agreement.double() / views.clamp_min(1) * gain).float()
                    radius = torch.where(views == 0, 0., radius)
                active = self.known[row:row + 1] & (views >= 0)
                if not self.tracked:
                    active = active & self.allocated[row:row + 1]
                length = self.lengths[row:row + 1, 0]
                length.copy_(torch.where(active, torch.where(self.read_objects[row:row + 1], 1., radius), length))
                self.project([row], active=active)
                return
        if not self.tracks(identity):
            return
        views = int(torch.where(self.known[row], self.views[row], -1))
        if views < 0:
            return
        # Host binary64 is deliberate. Metal float32 changes rounded radii
        # and later optimizer updates (item 1.8 §66.5).
        length = (float(self.agreement[row]) / views * -math.expm1(-views / self.trust_views)
                  if views else 0.)
        self.lengths[row, 0] = torch.where(self.read_objects[row],
            self.lengths.new_tensor(1.), self.lengths.new_tensor(length))
        self.project([row])

    @torch.no_grad()
    def project(self, rows=None, *, active=None):
        bank = self.owner.similarity_codebook
        whole = rows is None
        if whole:
            rows = slice(0, len(self.allocated))
            active = self.allocated if active is None else self.allocated & active
        else:
            rows = torch.as_tensor(rows, device=bank.W.device, dtype=torch.long)
            if getattr(bank, 'mereology', None) is not None:
                from Meaning import require_sentence_tensor
                valid = rows >= 0
                require_sentence_tensor(valid.all(), 'concept row is outside the constructed inventory', IndexError)
                rows = rows.clamp_min(0)
                active = valid if active is None else active & valid
        if not whole and not len(rows):
            return
        # Full-bank projection has contiguous destinations. Read those
        # slices directly and leave untouched code coordinates in place.
        values = bank.W[rows]
        derived = getattr(bank, 'mereology', None)
        start, width = (self.start, self.width) if self.tracked else (0, bank.W.shape[-1])
        if self.tracked and not isinstance(bank.W, nn.Parameter):
            # W is a cache on the derived chart. Re-normalizing its scaled
            # value adds rounding that a checkpoint rebuild does not repeat.
            direction = derived.positive_directions(rows)
        else:
            direction = values[:, start:start+width]
            if self.tracked:
                direction = torch.where(self.known[rows, None], direction.clamp_min(0), direction)
            if self.tracked:
                direction = torch.where(direction.norm(dim=-1, keepdim=True) > 0,
                                        direction, derived.placement[rows])
            direction = torch.nn.functional.normalize(direction, dim=-1)
        projected = direction * self.lengths[rows, 0, None]
        if whole:
            band = values[:, start:start+width]
            band.copy_(torch.where(active[:, None], projected.to(band), band))
            if derived is not None:
                first = self.owner._order_caps()[0]
                percept = values[first:, :derived.percept_event_width]
                percept.masked_fill_(active[first:, None], 0.)
            return
        # Advanced indexing already returned private storage.
        values[:, start:start+width] = projected
        if derived is not None:
            higher = rows >= self.owner._order_caps()[0]
            percept = values[:, :derived.percept_event_width]
            values[:, :derived.percept_event_width] = torch.where(higher[:, None], 0., percept)
        bank.W[rows] = values if active is None else torch.where(active[:, None], values, bank.W[rows])

    def _load_from_state_dict(self, state, prefix, *args, **kwargs):
        if prefix+'read_objects' not in state:
            import warnings
            warnings.warn('concept trust checkpoint predates unit read-word object trust; no read-object grants restored', UserWarning)
            state[prefix+'read_objects'] = torch.zeros_like(self.read_objects)
        for name in ('lengths', 'views', 'agreement', 'content', 'known', 'allocated', 'read_objects'):
            value = state.get(prefix+name)
            target = getattr(self, name)
            if value is None or value.shape != target.shape or value.dtype != target.dtype:
                raise ValueError('concept trust checkpoint differs from constructed column: '+name)
        lengths = state[prefix+'lengths']
        if not bool(torch.isfinite(lengths).all()) or bool((lengths < 0).any()):
            raise ValueError('invalid concept lane lengths')
        if bool((state[prefix+'views'] < 0).any()) or not bool(torch.isfinite(state[prefix+'agreement']).all()) or bool((state[prefix+'agreement'] < 0).any()):
            raise ValueError('invalid concept view counters')
        super()._load_from_state_dict(state, prefix, *args, **kwargs)


def positive_length(owner, identity=None, *, value=None):
    """Only an allocated concept on a tracked chart contributes a radius."""
    if identity is None and value is None:
        raise ValueError('operand trust requires its concept or written value')
    radii = owner.similarity_codebook.trust
    if identity is None or not radii.tracks(identity):
        return 1.
    row = owner._concept_row_of(identity)
    if row is None or not bool(radii.allocated[row]):
        return 1.
    return float(radii.lengths[row, 0])


@contextmanager
def defer_word_views(owner):
    """Finish a kept close's scored links before learning its word radii."""
    trust = owner.similarity_codebook.trust
    if trust._deferred_word_views is not None:
        yield
        return
    pending = trust._deferred_word_views = []
    completed = False
    try:
        yield
        completed = True
    finally:
        trust._deferred_word_views = None
        if completed:
            for identity, content in pending:
                observe(owner, identity, content)


@torch.no_grad()
def observe(owner, identity, content=None, *, region=None):
    """Add one kept view without allocating a memory row."""
    from Memory import NULL_CONCEPT
    from IdentityRows import carrier, meet_ratios
    trust = owner.similarity_codebook.trust
    if (trust._deferred_word_views is not None
            and 'word' in owner._concept_allocator.symbol_types.get(identity, ())):
        trust._deferred_word_views.append((identity, None if content is None else content.detach().clone()))
        return
    if not trust.tracks(identity) or identity == NULL_CONCEPT or owner.is_frozen(identity):
        return
    if content is None:
        row = owner._concept_row_of(identity)
        trust.known[row] = True
        trust.views[row] += 1
        trust.agreement[row] += 1
        trust.refresh(identity)
        return
    region = trust.tracked if region is None else region
    row = owner._concept_row_of(identity)
    bank = owner.similarity_codebook
    # On the derived chart project() writes a cache of placement times radius.
    # This observation replaces the radius below before anything can read it,
    # unless the caller handed us a view of that very cache. Parameter-backed
    # charts use the old projection as their next direction and need both.
    if trust.tracked and not isinstance(bank.W, nn.Parameter) and not torch._C._is_alias_of(content, bank.W):
        value = carrier(owner, content, region=region)
        candidate = torch.where(trust.known[row], trust.content[row], value)
        trust.known[row] = True
    else:
        trust.remember(identity, content, region=region)
        value = carrier(owner, content, region=region)
        candidate = trust.content[row]
    occupied = candidate.ne(0).any()
    trust.content[row].copy_(torch.where(occupied, candidate, value))
    if not region:
        # Positive and negative coordinates of a signed chart contribute separately.
        value = torch.cat((value.clamp_min(0), (-value).clamp_min(0)))
        candidate = torch.cat((candidate.clamp_min(0), (-candidate).clamp_min(0)))
    coverage = torch.where(occupied, meet_ratios(value, candidate)[1], 1.)
    trust.views[row] += 1
    trust.agreement[row] += coverage
    trust.refresh(identity)


def measurements(owner):
    """Read curriculum readiness; this function never opens a gate or advances a lesson."""
    words = tuple(sorted(owner._word_definition_ids()))
    named = tuple(owner.definitions.word_ids)
    threshold = definition_threshold()
    store = owner._closed_clause_store()
    reference = None if store is None else getattr(store, '_occupation_owner', None)
    occupations = None if reference is None else reference()
    radii = owner.similarity_codebook.trust
    # Read the measured radius, not the neutral operand factor of D4/D8.
    rows = (owner._concept_row_of(word) for word in words)
    stable = sum(row is not None and bool(radii.allocated[row])
                 and float(radii.lengths[row, 0]) >= threshold for row in rows) if radii.tracked else 0
    denoted = sum(bool(owner.definitions.objects(word)) for word in named)
    return dict(admitted_words=len(words), stable_words=stable,
        stable_word_fraction=stable/len(words) if words else 0.,
        named_words=len(named), denoting_words=denoted,
        denoting_word_fraction=denoted/len(named) if named else 0.,
        operations={} if occupations is None else
            {name: occupations.operation(name) for name in occupations.operations})
