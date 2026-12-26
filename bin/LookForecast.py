"""At each look, what is expected from the readings outside its extent: the
vertical spread on the structure (:mod:`ConceptSpread`). A look's extent is
the readings it holds, ``[B, readings]``; what it brings against what was
expected is one gain field (:func:`Expectation.gain_field`), whose excess
and omission are the surprise ``look`` reads."""
from contextlib import contextmanager

import torch
from torch.nn import functional as F

import ConceptSpread
from FieldProjection import inventory
from SentenceField import inventory as field_rows


def locate_evidence(values, rows, width):
    """Copy each stream's readings to its addressed inventory, skipping empty seats."""
    batch, readings, slots, lanes = values.shape
    # Each assignment reads the last source slot at that address. Slot zero
    # of the padded values supplies silence for an absent inventory row.
    source = torch.arange(1, slots + 1, device=rows.device).expand_as(rows)
    at = rows.new_zeros(batch, width + 1).scatter_reduce(
        1, torch.where(rows >= 0, rows, width), source, 'amax')
    gather = at[:, None, :width, None].expand(batch, readings, width, lanes)
    return F.pad(values, (0, 0, 1, 0)).gather(2, gather)


def _look_observe_core(field_evidence, rows_tensor, index_map, extent, forecast, looked,
                       address, latest, old):
    """Grade one look's forecast against its observed readings without host state mutation."""
    inv_width = address.shape[0]
    width = forecast.shape[1]
    basic_count = old.shape[2]
    if rows_tensor.ndim == 1:
        rows_tensor = rows_tensor[:, None].expand(-1, len(field_evidence))
    evidence = locate_evidence(field_evidence, index_map[rows_tensor.T], inv_width)
    w = evidence.shape[1]
    ext_w = F.pad(extent, (0, max(0, w - extent.shape[1])))[:, :w]
    pooled = LookForecast._pool(evidence, ext_w[:, None])[:, 0]
    actual = pooled.new_zeros(pooled.shape[0], width, 2)
    actual[:, address] = pooled
    pair = LookForecast.surprise(actual, forecast, extent, looked)
    live = extent.any(-1) if looked is None else looked
    new_latest = torch.where(live[:, None], pair, latest)
    observed = torch.where(ext_w[:, :, None, None], evidence[:, :, :basic_count], 0.)
    if old.shape[1] < w:
        old = F.pad(old, (0, 0, 0, 0, 0, w - old.shape[1]), value=-torch.inf)
    if w < old.shape[1]:
        observed = F.pad(observed, (0, 0, 0, 0, 0, old.shape[1] - w), value=-torch.inf)
    return pair, new_latest, torch.maximum(old, observed).contiguous()


def _occurrence_observe_core(observed, bank_span, bank_activity, surface_width, anticipated, span):
    """Score one anticipated fixation window without appending Python error terms."""
    from Layers import Error
    from BasicPercepts import extent_members
    inside, around = extent_members(bank_span, span[:, None])
    seen = (inside | around)[:, 0] & (bank_activity > 0)
    live = seen.any(1)
    # The fixation limits *both* sides. Its action probability is absent
    # from this cost. Overlapping events at a byte share the same place.
    starts = torch.where(seen, bank_span[..., 0], 0)
    addresses = starts[..., None].expand_as(anticipated)
    def located(values):
        # Empty outer cells give identical matches at all coarser
        # pyramid levels. The opening supplies one size for every look.
        grid = values.new_zeros(len(values), surface_width, values.shape[-1])
        return grid.scatter_reduce(1, addresses, values * seen[..., None], 'amax')
    put, wanted = located(anticipated), located(observed)
    shared, mass = Error.pyramid_match(put, wanted)
    error = (put.sum((1, 2)) + mass - 2 * shared).clamp_min(0.)
    return error, mass, live


class LookForecast:
    """A path's observations, each at the reading it was read at, and the
    most recent surprise."""
    @torch.no_grad()
    def __init__(self, owner, opened, spans):
        self.owner = owner
        self.order_zero_width = owner._order_caps()[0]
        self.rows = inventory(owner)
        self.basic_count = sum(row < self.order_zero_width for row in self.rows)
        self.spans = spans
        caps = owner._order_caps()
        layout = torch.tensor([*self.rows, *caps], device='cpu', dtype=torch.long).to(
            spans.device, non_blocking=True)
        allocated = layout[:len(self.rows)]
        self.allocated = allocated
        self.higher_rows = allocated[self.basic_count:]
        self.forecast_rows = torch.cat((torch.arange(self.order_zero_width, device=spans.device),
                                        self.higher_rows))
        self.index = spans.new_full((owner.nVectors + 1,), -1)
        self.index[allocated] = torch.arange(len(allocated), device=spans.device)
        ce = getattr(owner, 'concept_expectation', None)
        if ce is not None and getattr(owner, 'similarity_codebook', None) is not None:
            ends = layout[len(self.rows):].cumsum(0)
            self.allocated_orders = torch.bucketize(allocated, ends, right=True).clamp_max(len(caps) - 1)
            pred_dtype = ce.expectation_predictor.dtype
            if len(allocated):
                self.allocated_keys = owner.similarity_codebook.lookup_rows(allocated).detach().to(
                    device=spans.device, dtype=pred_dtype)
            else:
                self.allocated_keys = spans.new_empty(0, ce.width, dtype=pred_dtype)
        else:
            self.allocated_orders = None
            self.allocated_keys = None
        # All order-zero addresses are forecast, including currently silent rows.
        self.address = torch.cat((allocated[:self.basic_count], torch.arange(
            self.order_zero_width, self.order_zero_width + len(allocated) - self.basic_count, device=spans.device)))
        self.width = self.order_zero_width + len(allocated) - self.basic_count
        evidence = self._located(opened)
        readings = evidence.shape[1]
        self.observations = evidence[:, :, :self.basic_count].contiguous()
        everything = torch.zeros(len(evidence), readings, dtype=torch.bool, device=spans.device)
        width = min(readings, spans.shape[1])
        everything[:, :width] = (spans[..., 1] > spans[..., 0])[:, :width]
        self.latest = self.surprise(self.read(evidence, everything), self.forecast(everything), everything)

    def _located(self, field):
        """Put each native reading at its allocated row, preserving both lanes."""
        rows = field_rows(self.owner, field)
        values = field.evidence.detach().permute(1, 2, 0, 3)
        if rows.ndim == 1:
            rows = rows[:, None].expand(-1, len(values))
        return locate_evidence(values, self.index[rows.T], len(self.rows))

    @staticmethod
    def _pool(values, mask):
        # The observed knowing is the greatest reading on each lane.
        return torch.where(mask[..., None, None], values[:, None], 0.).amax(2)

    @classmethod
    def _in_extent(cls, readings, extent):
        """Pool each row's two lanes only at the readings covered by this look."""
        width = readings.shape[1]
        extent = F.pad(extent, (0, max(0, width - extent.shape[1])))[:, :width]
        return cls._pool(readings, extent[:, None])[:, 0]

    def _outside(self, extent, looked=None, *, compact=True, observations=None):
        """Read the observations outside the extent of each active look."""
        observations = self.observations if observations is None else observations
        width = observations.shape[1]
        extent = F.pad(extent, (0, max(0, width - extent.shape[1])))[:, :width]
        live = extent.any(-1) if looked is None else looked.to(extent.device)
        outside = ~extent
        knowing = self._pool(observations, outside[:, None])[:, 0]
        if compact:
            knowing = knowing[live]
        inputs = knowing.new_zeros(len(knowing), self.order_zero_width, 2)
        inputs[:, self.address[:self.basic_count]] = knowing
        return live, inputs

    def _compact(self, value):
        """The inventory's values ``[n, V, 2]`` at this forecast's positions."""
        return torch.cat((value[:, :self.order_zero_width], value[:, self.higher_rows]), 1)

    @classmethod
    def _context(cls, observations, visible):
        """Pool the relative evidence within each visible reading.

        Sigma slopes differ across concepts. A strong shared delimiter can
        otherwise swamp the less active prefix that distinguishes two
        contexts. Scale the two lanes together and preserve empty readings.
        """
        if observations.shape[-2] == 0:
            return cls._pool(observations, visible[:, None])[:, 0]
        # A row can occur in several readings. A max across readings
        # discards its prefix evidence whenever a shared delimiter is
        # stronger on the same row. Each nonempty reading contributes
        # once to the context, preserving its relative evidence.
        values = torch.where(visible[..., None, None], observations, 0.).clamp_min(0.)
        mass = values.amax((-1, -2), keepdim=True)
        relative = values / torch.where(mass > 0, mass, 1.)
        pooled = relative.sum(1)
        peak = pooled.amax((-1, -2), keepdim=True)
        return pooled / torch.where(peak > 0, peak, 1.)

    def _outside_allocated(self, extent, looked=None, *, observations=None):
        """Pool outside-extent observations onto all allocated inventory rows."""
        observations = self.observations if observations is None else observations
        width = observations.shape[1]
        extent = F.pad(extent, (0, max(0, width - extent.shape[1])))[:, :width]
        live = extent.any(-1) if looked is None else looked.to(extent.device)
        outside_basic = self._context(observations, ~extent)
        outside_alloc = F.pad(outside_basic, (0, 0, 0, len(self.rows) - self.basic_count))
        return live, outside_alloc

    @staticmethod
    def _align_mask(mask, width, device):
        aligned = F.pad(mask.to(device=device, dtype=torch.bool),
                        (0, max(0, width - mask.shape[1])))
        return aligned[:, :width]

    def _with_withheld_targets(self, target_alloc, extent):
        """Restore omitted-word targets into ``target_alloc`` when omission is hiding."""
        model = getattr(self.owner, '_model', None)
        targets = None if model is None else getattr(model, '_omission_targets', None)
        if targets is None or 'bytes' not in targets or not len(self.rows):
            return target_alloc
        hidden = (None if 'draw' not in targets
                  else self._align_mask(targets['draw'].forms.any(-1), extent.shape[1], extent.device))
        effective = extent if hidden is None else torch.where(extent.any(-1, keepdim=True), extent, hidden)
        words = withheld_names(self.owner, targets, effective)
        if words is not None:
            # Each occurrence addresses its forecast column via the native
            # concept inventory. Repeated mentions set the same bit once.
            rows = self.owner._concept_allocator.layer(0).concept_rows(words)
            slots = self.index[rows.clamp(0, len(self.index) - 1)]
            valid = (words >= 0) & (rows >= 0) & (rows < len(self.index)) & (slots >= 0)
            width = target_alloc.size(1)
            hits = valid.new_zeros((len(words), width + 1))
            hits.scatter_(1, torch.where(valid, slots, width).long(), True)
            positive = torch.where(hits[:, :width], 1., target_alloc[..., 0])
            return torch.stack((positive, target_alloc[..., 1]), -1)

        updated = None

        def set_withheld(batch_idx, concept_id):
            nonlocal updated
            row = self.owner.symbol_seat(int(concept_id))
            if row is not None and 0 <= int(row) < len(self.index):
                slot = int(self.index[int(row)])
                if slot >= 0:
                    if updated is None:
                        updated = target_alloc.clone()
                    updated[batch_idx, slot, 0] = 1.

        for b, held in enumerate(withheld_words(model, effective)):
            for cid in held:
                set_withheld(b, cid)
        return target_alloc if updated is None else updated

    def opening_omission_cost(self, live):
        """Train concept expectation against omitted sentence occurrences even when no narrow look runs."""
        ce = getattr(self.owner, 'concept_expectation', None)
        model = getattr(self.owner, '_model', None)
        targets = None if model is None else getattr(model, '_omission_targets', None)
        if ce is None or self.allocated_keys is None or targets is None or 'bytes' not in targets or not len(self.rows):
            return None
        draw = targets.get('draw')
        width = self.observations.shape[1]
        if draw is None or width == 0:
            return None
        # A fully hidden suffix has no observed span. Keep the draw's
        # original locations for targets, and crop only the visible context.
        omitted = draw.forms.any(-1).to(self.observations.device)
        hidden_w = self._align_mask(omitted, width, self.observations.device)
        live_w = self._align_mask(live, width, self.observations.device)
        has_omitted = omitted.any(-1)
        visible = live_w & ~hidden_w
        outside_basic = self._context(self.observations, visible)
        outside_alloc = F.pad(outside_basic, (0, 0, 0, len(self.rows) - self.basic_count))
        target_alloc = self._with_withheld_targets(outside_alloc.new_zeros(outside_alloc.shape), omitted)
        has_outside = outside_alloc.abs().sum((-1, -2)) > 0
        has_target = target_alloc.abs().sum((-1, -2)) > 0
        active = has_omitted & has_outside & has_target
        loss = torch.where(
            active,
            ce.loss_concepts(self.allocated_keys, outside_alloc, target_alloc,
                             key_orders=self.allocated_orders, omitted=True, seats=getattr(self, "allocated", self.address), active=active),
            0.,
        )
        return loss, active

    @torch.no_grad()
    def forecast(self, extent, looked=None, *, observations=None):
        """Predict each stream's concepts from the readings outside its look."""
        ce = getattr(self.owner, 'concept_expectation', None)
        if ce is not None and self.allocated_keys is not None:
            live, outside_alloc = self._outside_allocated(extent, looked, observations=observations)
            pred_alloc = ce.forecast_concepts(self.allocated_keys, outside_alloc,
                                               key_orders=self.allocated_orders, seats=getattr(self, "allocated", self.address))
            prediction = pred_alloc.new_zeros(len(pred_alloc), self.width, 2)
            if len(self.address):
                prediction[:, self.address] = pred_alloc
            return torch.where(live[:, None, None], prediction, 0.)
        live, inputs = self._outside(extent, looked, compact=False, observations=observations)
        prediction = self._compact(ConceptSpread.expected(self.owner, inputs, publish=False))
        return torch.where(live[:, None, None], prediction, 0.)

    def inventory_rows(self):
        """The inventory row of each forecast position."""
        return self.forecast_rows

    def stage_costs(self, field, perception, extent, looked=None, *, observations=None, stages=None):
        """Score both teaching stages against the same observations outside this look."""
        ce = getattr(self.owner, 'concept_expectation', None)
        if ce is not None and self.allocated_keys is not None:
            live, outside_alloc = self._outside_allocated(extent, looked, observations=observations)
            empty = outside_alloc.new_zeros(live.shape[0])
            evidence = self._located(field)
            target_alloc = self._in_extent(evidence, extent).detach()
            target_alloc = self._with_withheld_targets(target_alloc, extent)
            has_outside = outside_alloc.abs().sum((-1, -2)) > 0
            has_target = target_alloc.abs().sum((-1, -2)) > 0
            train_mask = live & (~has_outside | has_target)
            raw_concepts = ce.loss_concepts(
                self.allocated_keys, outside_alloc, target_alloc, key_orders=self.allocated_orders)
            concepts = torch.where(train_mask, raw_concepts, 0.)
            score = concepts.detach().mean()
            if stages is None:
                self.owner._expectation_stages = {
                    **(getattr(self.owner, '_expectation_stages', None) or {}),
                    'concepts': score,
                }
            else:
                stages['concepts'] = score
            return concepts, empty
        observations = self.observations if observations is None else observations
        live, inputs = self._outside(extent, looked, compact=False, observations=observations)
        empty = observations.new_zeros(live.shape[0])
        evidence = self._located(field)
        actual = self.read(evidence, extent)
        arrived = actual.new_zeros(len(actual), int(self.owner.nVectors), 2)
        arrived[:, self.inventory_rows()] = actual
        concepts = torch.where(live, ConceptSpread.look_cost(self.owner, inputs, arrived, stages=stages), 0.)

        # The final occurrence supplies a repeated percept address, as in the
        # sequential assignment. Stage the two index arrays in one transfer.
        held = {} if perception is None else {
            key[1]: i for i, key in enumerate(perception.keys) if key[0] == 'bp'}
        if not held:
            return concepts, empty
        readings = perception.values.detach().permute(1, 2, 0, 3)
        values = self._in_extent(readings, extent).transpose(0, 1)
        rows, sources = torch.tensor(list(held.items()), device=values.device, dtype=torch.long).T
        observed = values.new_zeros(len(inputs), max(held) + 1, 2)
        observed[:, rows] = values.index_select(0, sources).transpose(0, 1)
        return concepts, torch.where(live, ConceptSpread.percept_cost(self.owner, inputs, observed, stages=stages), 0.)

    def read(self, evidence, extent):
        """Both lanes over the readings of each stream's ``extent``, at the
        same addresses as a forecast, ``[B, width, 2]``."""
        values = self._in_extent(evidence, extent)
        result = values.new_zeros(values.shape[0], self.width, 2)
        result[:, self.address] = values
        return result

    @staticmethod
    def surprise(actual, forecast, extent, looked=None):
        """The look's excess and omission, ``[B, 2]``: one gain field with
        the look's activity as its attention and its forecast as its
        expected."""
        from Expectation import gain_field
        attention = (extent.any(-1) if looked is None else looked).to(actual)[:, None]
        field = gain_field(actual.clamp(0., 1.), forecast.clamp(0., 1.), attention=attention)
        return torch.stack((field.excess.sum((-1, -2)), field.omission.sum((-1, -2))), -1)

    @torch.no_grad()
    def after_look(self, field, rows, extent, forecast, looked, observations, *, _core_fn=None):
        fn = _core_fn if _core_fn is not None else _look_observe_core
        ev = field.evidence.detach().permute(1, 2, 0, 3)
        looked = extent.any(-1) if looked is None else looked
        observations = observations.contiguous()
        if _core_fn is not None:
            for t in (observations, ev, extent):
                if torch.is_tensor(t) and t.ndim >= 2 and t.shape[1] >= 2:
                    torch._dynamo.maybe_mark_dynamic(t, 1)
            if observations.ndim >= 3 and observations.shape[2] >= 2:
                torch._dynamo.maybe_mark_dynamic(observations, 2)
            if ev.ndim >= 3 and ev.shape[2] >= 2:
                torch._dynamo.maybe_mark_dynamic(ev, 2)
            if rows.ndim >= 1 and rows.shape[0] >= 2:
                torch._dynamo.maybe_mark_dynamic(rows, 0)
            if self.address.ndim >= 1 and self.address.shape[0] >= 2:
                torch._dynamo.maybe_mark_dynamic(self.address, 0)
            if forecast.ndim >= 2 and forecast.shape[1] >= 2:
                torch._dynamo.maybe_mark_dynamic(forecast, 1)
        return fn(
            ev, rows, self.index, extent, forecast, looked,
            self.address, self.latest, observations)

    def observe(self, field, extent, forecast, looked=None, *, _core_fn=None):
        pair, self.latest, self.observations = self.after_look(
            field, field_rows(self.owner, field), extent, forecast, looked, self.observations,
            _core_fn=_core_fn)
        return pair


class OccurrenceCredit:
    """Predict basic percept activity from the query, then grade the observed region."""

    def __init__(self, owner, bank, *, choose_extent=True):
        from Salience import rows_read
        self.owner, self.bank = owner, bank
        self.choose_extent = choose_extent
        self.terms = []
        self._local_what_cache = None
        # Keep the open sensory reading independent of the request that will
        # select a region. Channels are the basic percepts' reads, for alone.
        with torch.no_grad():
            self.observed = rows_read(owner.basic_percepts, bank).permute(1, 2, 0)

    def fork(self):
        # The sensory target belongs to the shared opening. Each path grades
        # its own future requests against the fixations it actually made.
        from copy import copy
        other = copy(self)
        other.terms = []
        other._local_what_cache = None
        return other

    def forecast(self, request, field=None, previous=None, *, attended=None, activity=None,
                 intension=None, projected=None, local_credit=False):
        """Reverse the focused concept field onto the attended percept rows,
        then locate the prediction with the cognition-inverted event band."""
        from LookNetwork import spatial_match
        from Salience import imagine, event_band_asked, visualize, rows_asked
        rows = self.owner.nVectors
        # Predict the percept content before accepting the fixation. The
        # current activated field is already charted by the forward read.
        if projected is not None:
            # The committed expectation precedes the observation. Never
            # re-invert the field, or derive a target from this look.
            what = projected[0][..., 0].T
        elif field is None:
            what = request.new_zeros(request.shape[1], len(self.bank.rows))
        elif local_credit:
            # Viterbi/local mode: evaluate the perceptual ceiling without
            # differentiating through all 5 orders of the concept graph; the
            # local 1-hop concept loss trains LookNetwork.ask directly.
            field_d = field.detach()
            prev_d = None if previous is None else previous.detach()
            compiling = torch.compiler.is_compiling()
            cache_key = None if compiling else (
                field_d.data_ptr(), field_d._version, tuple(field_d.shape),
                None if prev_d is None else (prev_d.data_ptr(), prev_d._version, tuple(prev_d.shape)),
                id(self.bank.rows),
            )
            cached = None if compiling else getattr(self, '_local_what_cache', None)
            if cached is not None and cached[0] == cache_key:
                what = cached[1]
            else:
                with torch.no_grad():
                    full, = imagine(self.owner, (field_d,), previous=(prev_d,))
                    actual = visualize(self.owner, full, self.bank.rows, signed=True)
                    what = actual.clamp(0., 1.).amax(-1).T
                if not compiling:
                    self._local_what_cache = (cache_key, what)
        else:
            # Undo the chart and its unit delay at the actual field. A
            # request is a gain: reducing charted activity before subtracting
            # the entire preceding tick can suppress every percept.
            # ``OccurrenceCredit`` optimizes only ``attention`` (``request``),
            # so ``actual`` and ``support`` need no autograd graph.
            field_d = field.detach()
            prev_d = None if previous is None else previous.detach()
            with torch.no_grad():
                full, = imagine(self.owner, (field_d,), previous=(prev_d,))
                actual = visualize(self.owner, full, self.bank.rows, signed=True)
            focused = field_d * request[:rows, :, None, :1]
            ckpt_flag = getattr(self.owner, '_checkpoint_occurrence_credit', None)
            use_ckpt = (focused.shape[1] > 4) if ckpt_flag is None else bool(ckpt_flag)
            # Snapshot the compact routes before checkpointing the expanded
            # transpose. Later looks can change the live Sigma's sparse layout.
            checkpointed = (use_ckpt and torch.is_grad_enabled() and focused.requires_grad
                            and not torch.compiler.is_compiling())
            # Both uncharted queries share delayed columns and perceptual placement.
            # Pack independent queries along the stream axis (dim=1), keeping the
            # reading axis (dim=2) intact for placement and within-query coincidence.
            base, query = imagine(self.owner, (field_d, focused), charted=False, replay=True)
            with torch.no_grad():
                support = rows_asked(self.owner.order_zero, self.bank.rows, base.detach())
            selected = rows_asked(self.owner.order_zero, self.bank.rows, query,
                                  checkpointed=checkpointed)
            positive = support > 0
            gain = torch.where(positive, selected / torch.where(positive, support, 1.), 0.)
            what = (actual.clamp(0., 1.) * gain.clamp(0., 1.)).amax(-1).T
        if attended is not None:
            ids = self.bank.row_ids
            kept = (ids[None, :, None] == attended[:, None, :]).any(-1)
            what = what * kept
        if request.shape[0] > rows:
            direction = request[rows:, :, 0].T
        elif intension is not None:
            band = event_band_asked(self.owner, request[:rows], intension=intension)
            direction = (band[..., 0] - band[..., 1]) if band is not None else request.new_empty((request.shape[1], 0))
        else:
            direction = request.new_empty((request.shape[1], 0))
        where = spatial_match(self.bank, direction, choose_extent=self.choose_extent, activity=activity)
        return what.clamp(0., 1.)[:, None] * where.sigmoid()[..., None]

    def measure(self, anticipated, span, *, _core_fn=None):
        if not self.bank.surface_width or not anticipated.shape[-1]:
            return None
        fn = _occurrence_observe_core if _core_fn is None else _core_fn
        if _core_fn is not None:
            for t in (self.observed, anticipated, self.bank.span, self.bank.activity):
                if torch.is_tensor(t) and t.ndim >= 2 and t.shape[1] >= 2:
                    torch._dynamo.maybe_mark_dynamic(t, 1)
            for t in (self.observed, anticipated):
                if t.ndim >= 3 and t.shape[2] >= 2:
                    torch._dynamo.maybe_mark_dynamic(t, 2)
        width = 1 << max(0, (int(self.bank.surface_width) - 1).bit_length())
        return fn(self.observed, self.bank.span, self.bank.activity, width, anticipated, span)

    def register(self, registry):
        for error, mass, live in self.terms:
            registry.error('attention.next_observation', error, mass, mask=live,
                           category='expectation', objective='attention')


_current_forecast_trial = None


class ForecastTrial:
    """The sentence path's forecast buffer and look costs, held apart from
    the owner's until the path is kept."""

    def __init__(self, owner):
        self.owner = owner
        self.expected = None
        self.costs = None

    @classmethod
    def is_active(cls, owner) -> bool:
        trial = _current_forecast_trial
        return trial is not None and trial.owner is owner

    @contextmanager
    def active(self, model=None, batch=None):
        global _current_forecast_trial
        previous = _current_forecast_trial
        _current_forecast_trial = self
        if model is None:
            try:
                yield self
            finally:
                _current_forecast_trial = previous
            return
        field = self.owner._expected_knowing[:batch]
        opening = field.detach().clone()
        stm = model.conceptualSpace.stm.model_state
        prior = stm.look_costs
        try:
            if self.expected is not None:
                field.copy_(self.expected)
            stm.look_costs = self.costs
            yield self
            self.expected = field.detach().clone()
            self.costs = stm.look_costs
        finally:
            field.copy_(opening)
            stm.look_costs = prior
            _current_forecast_trial = previous

    def keep(self, model, batch):
        """Retain the path's expected-knowing slice and its differentiable look costs."""
        self.owner._expected_knowing[:batch].copy_(self.expected)
        model.conceptualSpace.stm.model_state.look_costs = self.costs


def withheld_names(owner, targets, extent):
    """Defined word names for omitted occurrences inside this look, with -1 elsewhere."""
    if targets is None or extent is None or 'word_bytes' not in targets:
        return None
    forms = targets.get('withheld_form_rows')
    identity = getattr(owner, 'form_identity', None)
    if forms is None or identity is None:
        return None
    hidden = targets['draw'].forms.any(-1)
    width = min(extent.shape[1], hidden.shape[1], forms.shape[1])
    forms = forms[:, :width]
    return torch.where(extent[:, :width] & hidden[:, :width] & (forms >= 0),
                       identity.form_names[forms.clamp_min(0)], -1)


@torch.no_grad()
def withheld_words(model, extent, *, omission=None):
    """Concept IDs of omitted words inside a look's extent as ``[{cid: 1.}]`` per stream."""
    targets = getattr(model, '_omission_targets', None) if omission is None else omission
    if extent is None or targets is None or 'word_bytes' not in targets:
        return [{} for _ in range(len(extent) if extent is not None else 0)]
    owner = model._concept_owner()
    words = withheld_names(owner, targets, extent)
    if words is not None:
        pages = torch.arange(len(extent), device=words.device)[:, None].expand_as(words)
        named = torch.stack((pages, words), -1)[words >= 0]
        held = [{} for _ in range(len(extent))]
        for page, word in named.tolist():
            held[page][word] = 1.
        return held
    hidden = targets['draw'].forms.any(-1)
    words = targets['word_bytes']
    held = [{} for _ in range(len(extent))]
    width = min(extent.shape[1], hidden.shape[1])
    for b, w in (extent[:, :width] & hidden[:, :width].to(extent.device)).nonzero().tolist():
        if b < len(words) and w < len(words[b]):
            raw = words[b][w]
            form = raw.decode('latin1') if isinstance(raw, bytes) else str(raw)
            cid = owner.interpret.word_for_form(form.strip())
            if cid is not None:
                held[b][int(cid)] = 1.
    return held
