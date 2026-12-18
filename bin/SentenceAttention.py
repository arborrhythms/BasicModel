"""Sentence-local record of the words grammar has interpreted."""
from functools import cached_property, partial
from typing import NamedTuple

import torch
from AttentionObjective import tolerate_heterogeneity


class Arrivals(NamedTuple):
    """Sentence-local evidence for words interpreted by the grammar."""
    where: torch.Tensor
    support: torch.Tensor
    identities: torch.Tensor
    admission: torch.Tensor
    valid: torch.Tensor
    iterations: torch.Tensor
    arrival_turn: torch.Tensor
    turn: torch.Tensor

    def record(self, at, extent, support, identity, rows):
        return Arrivals(torch.where(at[..., None], extent[:, None].to(self.where), self.where),
                        torch.where(at[..., None, None], support[:, None], self.support),
                        torch.where(at, identity[:, None], self.identities),
                        torch.where(at, 1., self.admission), self.valid | at,
                        self.iterations + rows.long(), torch.where(at, self.turn, self.arrival_turn),
                        self.turn + 1)


class SentenceField:
    def __init__(self, model, active, sentence_ids, sid):
        self.model = model
        self.scope = active & (sentence_ids == sid)
        # Keep the admitted word axis through the walk. A masked column
        # has no arrival turn, no support and no admission.
        self.positions = torch.arange(active.shape[1], device=active.device)
        live = self.scope.index_select(1, self.positions)
        B, W = live.shape
        from PrependedSymbols import word_view
        bands = word_view(model.inputSpace, 'symbol_when').index_select(1, self.positions)
        self._time_intervals = partial(word_intervals, model.when_encoding, bands.detach(), live)
        like = model.inputSpace._ar_embedded_N
        self.where = like.new_zeros(B, W, 2)
        self.support = like.new_zeros(B, W, 1, 2)
        self.identities = torch.full((B,W),-1,device=active.device,dtype=torch.long)
        self.admission = like.new_zeros(B,W)
        self.valid = torch.zeros_like(live)
        self.iterations = torch.zeros(B,device=active.device,dtype=torch.long)
        self.support_window = like.new_zeros(B, model.conceptualSpace.stm.capacity, W)
        self.arrival_turn = torch.full_like(self.identities, -1)
        self.turn = self.iterations.new_zeros(())
        self._support_width = None
        self.parts = self.wholes = None

    @cached_property
    def when(self):
        return self._time_intervals()

    def packed_state(self, native):
        """The sentence's existing arrival columns and STM supports as loop operands."""
        columns = Arrivals(*(getattr(self, name) for name in Arrivals._fields))
        if not native:
            return columns, self.support_window, ()
        width = native[4].shape[1] * native[4].shape[2] + 1
        if self._support_width is None and columns.support.shape[2] != width:
            columns = columns._replace(support=columns.support.new_zeros(
                *columns.support.shape[:2], width, 2))
        parts = tuple(torch.zeros_like(carrier[:, -1]) if old is None else old
                      for old, carrier in zip((self.parts, self.wholes), native[:2], strict=True))
        return columns, self.support_window, parts

    def use_packed_state(self, state):
        columns, self.support_window, parts = state
        (self.where, self.support, self.identities, self.admission, self.valid,
         self.iterations, self.arrival_turn, self.turn) = columns
        self._support_width = self.support.shape[2]
        self.parts, self.wholes = parts if parts else (None, None)

    def at_round(self, state):
        """Use the sentence's fixed locations with this round's arrival and stack tensors."""
        field = object.__new__(SentenceField)
        field.model, field.scope, field.positions = self.model, self.scope, self.positions
        field.use_packed_state(state)
        return field

    def enqueue(self, peak, where, rows, language):
        """Record the actual concept and evidence at the selected source."""
        start = self.model.where_registry.decode(where).long()
        extent = torch.where(where.ne(0).any(-1, keepdim=True),
                             torch.stack((start, start + 1), -1), -1)
        if peak.span is not None:
            extent = torch.stack((start, start + peak.span[:, 1] - peak.span[:, 0]), -1)
        # A location can be visited by several constituent enqueues.
        # Count one admission per location, retaining the latest witness.
        at = (self.positions[None] == peak.place[:, None]) & rows[:, None]
        support = torch.nn.functional.pad(peak.evidence[:, None].to(self.support),
                                          (0, 0, self.support.shape[2] - 1, 0))
        state = Arrivals(*(getattr(self, name) for name in Arrivals._fields))
        (self.where, self.support, self.identities, self.admission, self.valid,
         self.iterations, self.arrival_turn, self.turn) = state.record(
             at, extent, support, peak.identity, (at & ~self.valid).any(-1))
        self.remember(peak.place, rows, language, arrives=True)

    def arrive(self, index, payload, native, rows, *, reading=None):
        """Retain only the interpreted occurrence's own evidence and address."""
        at, extent, support, identity = self.arrival_evidence(index, payload, native, rows, reading=reading)
        if native:
            for name, carrier in zip(('parts', 'wholes'), native[:2]):
                value = torch.where(rows[:, None, None], carrier[:, -1], 0.)
                prior = getattr(self, name)
                setattr(self, name, value if prior is None else prior + value)
        if self._support_width is None:
            self._support_width = support.shape[1]
            if self.support.shape[2] != self._support_width:
                self.support = support.new_zeros(len(rows), len(self.positions), self._support_width, 2)
        elif self._support_width != support.shape[1]:
            raise ValueError('an arrival changed the native support width')
        state = Arrivals(*(getattr(self, name) for name in Arrivals._fields))
        (self.where, self.support, self.identities, self.admission, self.valid,
         self.iterations, self.arrival_turn, self.turn) = state.record(at, extent, support, identity, rows)

    def arrival_evidence(self, index, payload, native, rows, *, reading=None):
        """Read each stream's selected word at its absolute page address."""
        B = self.scope.shape[0]
        # The index addresses the whole packed page. Only the destination
        # evidence table is compacted to this sentence's positions.
        source = torch.as_tensor(index, device=rows.device).expand(B)
        ar = torch.arange(B, device=rows.device)
        safe = source.clamp(0, self.scope.shape[1] - 1)
        identity = torch.where(payload[2] >= 0,payload[2],payload[4])
        registry = self.model.where_registry
        # A symbol has no address. An identified occurrence is placed where
        # it stands in the text, the address its word step was given.
        from PrependedSymbols import word_view
        all_band = word_view(self.model.inputSpace, 'symbol_where')
        band = all_band[ar, safe]
        start = registry.decode(band).to(torch.long)
        known = torch.where((identity >= 0)[:, None] & band.ne(0).any(-1, keepdim=True),
                            torch.stack((start, start + 1), -1), -1)
        poles = (self.model._attention_words if reading is None else reading).poles
        pair = poles[ar, safe]
        if native:
            _, _, codes, roles, evidence, mask = native
            address = codes + torch.where(roles == 0,registry._ranges['parts'][0],
                int(self.model.wholeSpace.subspace.what.where_offset))
            address = address[:,None].expand_as(evidence)
            mask = mask & (codes[:,None]>=0) & rows[:,None,None]
            lanes = torch.stack((evidence.clamp_min(0),(-evidence).clamp_min(0)),-1)
            lanes = torch.where(mask[...,None],lanes,0.)
            low = torch.where(mask,address,registry.capacity).flatten(1).amin(-1)
            high = torch.where(mask,address+1,0).flatten(1).amax(-1)
            extent = torch.where((identity>=0)[:,None],known,torch.stack((low,high),-1))
            support = torch.cat((lanes.flatten(1,2),pair[:,None]),1)
        else:
            extent,support = known,pair[:,None]
        support = tolerate_heterogeneity(support,self.model.het_tolerance)
        at = (self.positions[None] == source[:, None]) & rows[:, None]
        return at, extent, support, identity

    def remember(self, index, rows, language, *, arrives=False, column=None):
        """Provenance of the existing STM slots, without a second content store.

        Grammar's recorded operations move these source supports with their
        slots. A composed whole retains the witnesses of both operands.
        Native STM remains the sole owner of the composed numerical value.
        """
        self.support_window = self.move_support(self.support_window, index, rows, language,
                                                arrives=arrives, column=column)

    def move_support(self, window, index, rows, language, *, arrives=False, column=None):
        """Carry the source words with their STM slots through the recorded grammar actions.

        ``arrives``: the word ``index`` arrives, so its support is pushed on
        the window. ``column`` ``[B]`` is the loop's round whose recorded
        action is followed (a rule the loop took, whose words are on the
        window already); not given, no action is followed."""
        B, K, _ = window.shape
        from RoundTensors import as_index, row_table
        if arrives:
            word = as_index(index, rows.device).expand(B).clamp(0, self.scope.shape[1] - 1)
            head = (self.positions[None] == word[:, None]).to(window)
            window = torch.where(rows[:, None, None], torch.cat((head[:, None], window[:, :-1]), 1), window)
        if K < 2 or column is None:
            return window
        # Each call consumes exactly one journal column, even for a
        # fixed schedule. No loop predicate or device scalar is needed.
        columns = as_index(column, rows.device).reshape(-1).expand(B).clamp_min(0)[:, None]
        from Language import TheGrammar, GRAMMAR_LAYER_CLASSES
        pairs = row_table(getattr(self, 'model', self), 'pair_rules', [
            bool(getattr(GRAMMAR_LAYER_CLASSES.get(rule.method_name), 'preserves_pair', False))
            for rule in TheGrammar.rules], rows.device, torch.bool)
        rule_ids = language[1].gather(1, columns)
        binary = rows[:, None] & language[3].gather(1, columns) & (language[2].gather(1, columns) == 2)
        pair = pairs[rule_ids.clamp(0, len(pairs) - 1)] if pairs.numel() else torch.zeros_like(binary)
        folds, swaps = binary & ~pair, binary & pair
        merged = torch.maximum(window[:, :1], window[:, 1:2])
        folded = torch.cat((merged, window[:, 2:], torch.zeros_like(merged)), 1)
        swapped = torch.cat((window[:, 1:2], window[:, :1], window[:, 2:]), 1)
        return torch.where(folds[..., None], folded, torch.where(swaps[..., None], swapped, window))

    def placements(self):
        """Read the stamps and lanes carried by the occupied STM slots.

        The source mask indexes the immutable candidate support bank. Binary
        composition joins witnesses; a later read never re-places them.
        """
        return slot_placements(self.where, self.when, self.support_window, self.support)

    def slot_lanes(self):
        return slot_lanes(self.support_window, self.support)

    def source_positions(self, row, *, valid=None):
        """Source columns of the accepted arrivals in this stream's read order."""
        columns = self.source_columns()[row]
        accepted = columns >= 0
        if valid is not None:
            if not valid.numel():
                return columns[:0]
            accepted = accepted & valid[columns.clamp_min(0)]
        return columns[accepted]

    def source_columns(self):
        """The interpreted source columns of each stream in arrival order, then padding."""
        if not len(self.positions):
            return self.positions.new_full((len(self.scope), 1), -1)
        turns = self.arrival_turn
        order = torch.where(turns >= 0, turns, torch.iinfo(turns.dtype).max).argsort(1)
        return torch.where(turns.gather(1, order) >= 0, self.positions[order], -1)

    def source_orders(self):
        """The interpreted source columns of every stream, by one read."""
        return tuple([at for at in row if at >= 0] for row in self.source_columns().tolist())

    def full_admission(self):
        return self.support.new_zeros(self.scope.shape).scatter(1,
            self.positions[None].expand(len(self.support), -1), self.admission)

    def grammar_leaves(self, prior):
        """Reconstruct exactly the leaves this trial placed into compose.

        Attention can admit a leaf absent before the trial's hand-off. The
        old mask belongs only to the other sentences, not this trial's tree.
        """
        return torch.where(self.scope, self.full_admission().detach().bool(), prior)

    def ordered_reconstruction(self, recovered):
        """Compact the already inverted supports in their actual read order."""
        cols = self.source_columns()
        out_width = recovered.shape[1]
        use = min(cols.shape[1], out_width)
        if not use:
            return torch.zeros_like(recovered), self.iterations
        cols_use = cols[:, :use]
        valid = cols_use >= 0
        tail = (1,) * (recovered.ndim - 2)
        idx = cols_use.clamp_min(0).reshape(*cols_use.shape, *tail).expand(*cols_use.shape, *recovered.shape[2:])
        gathered = recovered.gather(1, idx) * valid.reshape(*cols_use.shape, *tail).to(recovered.dtype)
        if use == out_width:
            compact = gathered
        else:
            compact = torch.zeros_like(recovered)
            compact[:, :use] = gathered
        return compact, self.iterations

    def report_snapshot(self):
        """Hold the field's detached witnesses for inspection after close."""
        evidence = dict(iterations=self.iterations.detach(), admission=self.admission.detach(),
            eligible=self.valid.detach(), where=self.where.detach(), support=self.support.detach(),
            positions=self.positions.detach(), identities=self.identities.detach(),
            arrival_turn=self.arrival_turn.detach(),
            slot_support=self.support_window.detach())
        return partial(trial_report, evidence, self._time_intervals)

    def report(self):
        return self.report_snapshot()()


def word_intervals(encoder, bands, live):
    from RowTime import subintervals
    onset = encoder.decode_index(bands)
    return subintervals(onset, live.long().cumsum(-1) - 1, live.sum(-1).clamp_min(1)[:, None])


def slot_lanes(window, support):
    return torch.einsum('bkw,bwf->bkf', window, support.sum(-2))


def slot_placements(where, when, window, support):
    live = window.bool()
    occupied = live.any(-1)
    result = {}
    for name, bands in (('where', where), ('when', when)):
        if not live.shape[-1]:
            result[name] = bands.new_zeros(*occupied.shape, 2)
            continue
        mask = live.to(bands.device)
        low = torch.where(mask, bands[:, None, :, 0], torch.inf).amin(-1)
        high = torch.where(mask, bands[:, None, :, 1], -torch.inf).amax(-1)
        result[name] = torch.where(occupied[..., None].to(bands.device), torch.stack((low, high), -1), 0.)
    result['lanes'] = slot_lanes(window, support)
    return result


def trial_report(evidence, time_intervals):
    when = time_intervals()
    stamps = slot_placements(evidence['where'], when, evidence['slot_support'], evidence['support'])
    report = dict(evidence)
    turns = report.pop('arrival_turn')
    reads = []
    for turn in torch.unique(turns[turns >= 0], sorted=True):
        at = turns == turn
        for col in at.any(0).nonzero().flatten():
            reads.append(dict(index=evidence['positions'][col], rows=at[:, col]))
    return dict(report, when=when, slot_stamps=stamps, reads=reads)


def masked_payload(payload, rows, *, closing=False):
    values = list(payload)
    values[7] = values[7] & rows[:, None]
    values[8] = values[8] & rows[:, None] & (not closing)
    if closing:
        for index in (0, 3, 6, 9, 10, 11):
            values[index] = torch.zeros_like(values[index])
        for index in (2, 4):
            values[index] = torch.full_like(values[index], -1)
    return tuple(values)
