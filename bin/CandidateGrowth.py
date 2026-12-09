"""Implicit growth of the Pi above order zero and of the store's Sigma, by
candidate pools kept with MTM (:class:`Memory.MTMPairRows`,
:class:`Memory.MTM1`).

Each look supplies observations. After the sentence selects a reading for each
stream, MTM applies those observations in look and stream order:

* the Pi above order zero: concepts of one order present together at the
  look offer a candidate row over the pair (a symbol of the pair); a
  candidate held above the penalty becomes a row of the pair
  (:func:`pair_rows`);
* the Sigma: a kind expected at the look by the spread and not read there,
  with a thing present at the look, offers a candidate entry of the kind on
  that thing; held above the penalty it is written as the kind's entry. A
  thing read at another look is never offered.

A look's offers are read on the device over what is present at it: the
bound concepts and the things all of whose members they are, each at a
fixed width. What holds between looks (a pair already a row, an entry
already in the store, an order, a symbol holding both) is read for those
from the promoted rows, the store's indices and the symbols' members.
"""
from contextlib import contextmanager
from typing import NamedTuple

import torch
from torch.nn import functional as F


#: Presence at or above which a concept or a thing is present at a look.
PRESENT = .5


_current_trial = None


class CandidateLook(NamedTuple):
    active: torch.Tensor
    events: dict


class DeferredLook(NamedTuple):
    """Detached per-look inputs retained until intersentence GrowthTrial.commit."""
    active: torch.Tensor
    model: object
    field: object
    extent: torch.Tensor
    forecast: object
    omission: dict


class GrowthTrial:
    """Observations and forecast costs of one candidate reading, retained until sentence close."""

    def __init__(self, owner):
        self.owner = owner
        self.looks = []
        self.expected = None
        self.costs = None

    def from_reading(self):
        """An output-only departure inherits the completed reading by value."""
        other = GrowthTrial(self.owner)
        other.expected = self.expected
        other.looks = self.looks.copy()
        other.costs = self.costs
        return other

    @contextmanager
    def active(self, model=None, batch=None):
        global _current_trial
        previous = _current_trial
        _current_trial = self
        if model is None:
            try:
                yield self
            finally:
                _current_trial = previous
            return
        field = self.owner._expected_knowing[:batch]
        opening = field.detach().clone()
        self.opening_forecast = opening if self.expected is None else self.expected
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
            self.opening_forecast = None
            stm.look_costs = prior
            _current_trial = previous

    @staticmethod
    def keep_forecasts(model, trials, selected, indices=None):
        # An output-only departure uses the greedy reading's same trial.
        streams = torch.arange(len(selected), device=selected.device)
        owner = trials[0].owner
        owner._expected_knowing[:len(selected)].copy_(
            torch.stack([trial.expected for trial in trials], 1)[streams, selected])
        if torch.compiler.is_compiling():
            retained = None
        else:
            indices = selected.tolist() if indices is None else indices
            retained = {trials[index] for index in indices}
        kept = None
        for trial in dict.fromkeys(trials):
            if trial.costs is None or (retained is not None and trial not in retained):
                continue
            winners = torch.zeros_like(selected, dtype=torch.bool)
            for index, candidate in enumerate(trials):
                if candidate is trial:
                    winners |= selected == index
            total, active = trial.costs
            total, active = torch.where(winners, total, 0.), active & winners
            kept = (total, active) if kept is None else (kept[0] + total, kept[1] | active)
        model.conceptualSpace.stm.model_state.look_costs = kept

    @staticmethod
    @torch.no_grad()
    def commit(trials, selected):
        """Replay observations in look/stream order, including mixed winners."""
        indices = selected.tolist() if torch.is_tensor(selected) else selected
        winners = [trials[index] for index in indices]
        turns = max((len(trial.looks) for trial in winners), default=0)
        if not turns:
            return
        owner = winners[0].owner
        pool = getattr(owner.mtm, '_candidate_pairs', None)
        together = pool is not None and all(trial.owner is owner for trial in winners)
        max_staged_calls = pool.begin_pending(len(winners)) if together else 0
        # Closed streams supply no MTM step, even when a sibling still
        # makes looks. Transfer all winning activity flags at close.
        inactive = next(trial.looks[0].active for trial in winners if trial.looks).new_zeros(())
        active = torch.stack([torch.stack([trial.looks[turn].active[b] if turn < len(trial.looks)
                                          else inactive for b, trial in enumerate(winners)])
                              for turn in range(turns)]).tolist()
        try:
            for turn in range(turns):
                materialized = {}
                for batch, trial in enumerate(winners):
                    if not active[turn][batch] or turn >= len(trial.looks):
                        continue
                    look = trial.looks[turn]
                    if isinstance(look, DeferredLook) and id(look) not in materialized:
                        same_active = look.active.new_zeros(look.active.shape)
                        for b_idx, t_item in enumerate(winners):
                            if active[turn][b_idx] and turn < len(t_item.looks) and t_item.looks[turn] is look:
                                same_active[b_idx] = True
                        materialized[id(look)] = _materialize_look(
                            look.model, look.field, look.extent, same_active,
                            forecast=look.forecast, omission=look.omission)
                events = []
                for batch, trial in enumerate(winners):
                    if not active[turn][batch] or turn >= len(trial.looks):
                        continue
                    look = trial.looks[turn]
                    ev_map = materialized[id(look)] if isinstance(look, DeferredLook) else look.events
                    if batch in ev_map:
                        events.append((batch, ev_map[batch]))
                if together:
                    # Wide captured readings are padded until sentence close.
                    # Discard empty seats before constructing the pair grid.
                    events = [(batch, (compact_reading(present, pool.binding_width),
                                       compact_reading(sentence, pool.binding_width), forecast))
                              for batch, (present, sentence, forecast) in events]
                offers = retained_pair_offers(owner, pool, events) if together else {}
                things = retained_things(owner, events) if together else {}
                if offers or things:
                    alloc = owner._concept_allocator
                    table, store = alloc.symbol_table(), alloc.layer(0)
                    stamp = table.revision, len(store._tensor_row_keys)
                for batch, (present, sentence, expected) in events:
                    trial = winners[batch]
                    if not together:
                        pi_step(trial.owner, sentence)
                    else:
                        pending = []
                        # A preceding Sigma promotion can create a new symbol.
                        # Re-read the layout if its membership has changed.
                        if (offers or things) and stamp != (table.revision, len(store._tensor_row_keys)):
                            offers.clear()
                            things.clear()
                        pi_step(owner, sentence, collect=pending, prior=pool.pending_prior(), offers=offers.get(batch))
                        if pending:
                            pool.stage_pending(pending[0])
                    if batch in things:
                        sigma_step(trial.owner, present, expected, things_read=things[batch])
                    else:
                        sigma_step(trial.owner, present, expected)
                if together and pool._pending_staged + len(winners) > max_staged_calls:
                    pool.flush_pending()
        finally:
            if together:
                # Only the spread reads these pairs. During replay its
                # forecasts are already fixed. Later offers in the replay
                # still see each earlier promotion via pair_rows or pending_prior.
                pool.flush_pending()


def speculative(owner):
    trial = _current_trial
    return trial is not None and trial.owner is owner


def pair_pool(owner):
    """The Pi candidates shared by the next sentence's streams."""
    return getattr(getattr(owner, 'mtm', None), '_candidate_pairs', None)


def visible_pairs(owner):
    """The promoted pairs ``[P, 2]`` on the device, or ``None``."""
    pool = pair_pool(owner)
    return None if pool is None else pool.promoted_pairs()


def matrices(owner):
    """The candidate matrices of ``owner``'s MTM, made on first use, each
    sized by ``architecture.candidateCapacity``."""
    pool = owner.mtm
    pool.reserve_relation_pools(owner.similarity_codebook.W.device)
    return dict(pi=pool._candidate_pairs, sigma=pool._candidate_relations)


def concept_names(lanes):
    """Decode MTM lane references. For uses the concept ID, against uses -2-ID, and -1 is empty."""
    return torch.where(lanes < -1, -2 - lanes, lanes)


class NominationField(NamedTuple):
    concept_ids: torch.Tensor
    levels: torch.Tensor

    @classmethod
    def read(cls, field, independent=False):
        if isinstance(field, cls):
            return field
        lanes = field.evidence.detach().amax(2)
        ids = field.concept_ids
        if independent:
            # Keep both lanes at their original position in the observation order.
            names = torch.stack((ids, -2 - ids), 1).flatten(0, 1)
            return cls(names, lanes.transpose(1, 2).flatten(0, 1))
        return cls(ids, (lanes[..., 0] - lanes[..., 1]).clamp_min(0))


def presences(field):
    """Stage one sparse batch of positive readings for the host candidate tables."""
    ids, values = NominationField.read(field)
    if ids.ndim == 1:
        ids = ids[:, None].expand_as(values)
    row, batch = ((ids != -1) & (values > 0)).nonzero(as_tuple=True)
    places = torch.stack((batch, ids[row, batch]), -1).tolist()
    result = [{} for _ in range(values.shape[1])]
    for (b, cid), value in zip(places, values[row, batch].tolist(), strict=True):
        result[b][cid] = value
    return result


def field_levels(concepts, evidence, ids, active):
    """Gather each named concept's last positive observation and its first location."""
    lanes = evidence.detach().amax(2)
    return named_levels(concepts, (lanes[..., 0] - lanes[..., 1]).clamp_min(0).T, ids, active)


def named_levels(concepts, levels, ids, active):
    """Gather positive levels by lane name, retaining the first and last witness."""
    B, R = levels.shape
    if concepts.ndim == 1:
        concepts = concepts[:, None].expand(-1, B)
    if not len(ids):
        return levels[:, :0], ids.expand(B, 0)
    keys = concepts.T.contiguous()
    index = torch.searchsorted(ids, keys)
    valid = (index < len(ids)) & (ids[index.clamp_max(len(ids) - 1)] == keys)
    valid &= (keys != -1) & (levels > 0) & active[:, None]
    index = torch.where(valid, index, len(ids))
    place = torch.arange(R, device=ids.device).expand(B, R)
    earliest = ids.new_full((B, len(ids) + 1), R).scatter_reduce(1, index, place, 'amin')[:, :-1]
    latest = ids.new_full((B, len(ids) + 1), -1).scatter_reduce(1, index, place, 'amax')[:, :-1]
    padded = torch.nn.functional.pad(levels, (0, 1))
    values = padded.gather(1, torch.where(latest >= 0, latest, R))
    return values, earliest


def binding_names(ids, width):
    """The bound concepts ``ids`` (``-1`` for none), each once in ascending
    order, padded to ``width`` with the largest id."""
    top = torch.iinfo(ids.dtype).max
    flat = torch.where(ids != -1, ids, top).reshape(-1).sort().values
    first = torch.ones_like(flat, dtype=torch.bool)
    first[1:] = flat[1:] != flat[:-1]
    first &= flat != top
    rank = first.long().cumsum(0) - 1
    place = torch.where(first & (rank < width), rank, width)
    return flat.new_full((width + 1,), top).scatter_(0, place, flat)[:width]


def field_readings(owner, field, active, binding):
    """Use the fixed candidate inventory for a small field.

    The field's binding supplies its possible names, each once: the width
    of every reading of the look. Evidence and page activity select the
    observations. The MTM tally capacity bounds the speculative pair grid.
    """
    if binding is None:
        return None
    if len(binding) > owner.mtm._candidate_pairs.binding_width:
        return None
    if torch.is_tensor(binding) and len(binding):
        names = binding
    else:
        names = binding_names(field.concept_ids, max(1, len(binding)))
    if active is None:
        active = torch.ones(field.levels.shape[1], dtype=torch.bool, device=names.device)
    values, ranks = named_levels(field.concept_ids, field.levels.T, names, active)
    return [(names, row, rank, len(binding)) for row, rank in zip(values.unbind(), ranks.unbind(), strict=True)]


def compact_reading(reading, width):
    if not isinstance(reading, tuple) or len(reading[0]) <= width:
        return reading
    names, values, ranks, _ = reading
    present = (values > 0).nonzero().flatten()
    return names[present], values[present], ranks[present], len(present)


def dict_readings(held, present, *, places=False):
    """A reading ``{cid: value}`` as a bound one: names ascending, each
    one's value and, with ``places``, the place of its first reading (its
    order in ``present``)."""
    names = sorted(present)
    read = held.refs.new_tensor(names), held.activity.new_tensor([present[cid] for cid in names])
    if not places:
        return read
    first = {cid: place for place, cid in enumerate(present)}
    return *read, held.refs.new_tensor([first[cid] for cid in names])


def presence(owner, field, batch):
    """The positive readings of one stream, for callers outside the look loop."""
    return presences(NominationField.read(field, not owner._concept_allocator.layer(0).negation.scale))[batch]


def unpromoted_offers(offers, prior, *, names=None):
    """Remove earlier promotions from the same retained sentence's offers."""
    previous = prior.reshape(-1, 2)
    if not len(offers) or not len(previous):
        return offers
    if names is not None:
        width = len(names)
        prev_seat = seat_of(names, previous)
        off_seat = seat_of(names, offers)
        blocked = offers.new_zeros((width + 1, width + 1), dtype=torch.bool)
        blocked[prev_seat[:, 0], prev_seat[:, 1]] = True
        blocked[width, :] = False
        blocked[:, width] = False
        used = blocked[off_seat[:, 0], off_seat[:, 1]]
        return torch.where(used[:, None], -1, offers)
    block = max(1, (1 << 18) // len(previous))
    blocks = []
    for pairs in offers.split(block):
        used = (pairs[:, None] == previous).all(-1).any(-1)
        blocks.append(torch.where(used[:, None], -1, pairs))
    return torch.cat(blocks)


def seat_of(names, keys):
    """Each of ``keys``' place in ``names`` (ascending), ``len(names)`` where
    it is not there."""
    place = torch.searchsorted(names, keys.contiguous())
    return torch.where((keys != -1) & (F.pad(names, (0, 1), value=-1)[place] == keys), place, len(names))


def pair_layout(owner, held, names):
    """The unpromoted pairs of like order for one binding of native names."""
    symbols = owner.mtm._candidate_relations
    symbols.read_symbols(owner)
    # Pairs in ascending order of their two names, each read where both
    # concepts are present, of one order, held together by no symbol and
    # not yet a row.
    alloc = owner._concept_allocator
    store = alloc.layer(0)
    width = len(names)
    seats = torch.triu_indices(width, width, 1, device=names.device).T
    ids = concept_names(names)
    ends = store.concept_rows(ids)
    order = torch.where((ends >= 0) & (ids > 0), symbols.orders[ends.clamp_min(0)], -1)
    blocked = torch.zeros(width + 1, width + 1, dtype=torch.bool, device=names.device)
    member = seat_of(names, symbols.members(owner))
    blocked[member[:, :, None].expand(-1, -1, member.shape[1]),
            member[:, None, :].expand(-1, member.shape[1], -1)] = True
    promoted = seat_of(names, held.promoted_pairs())
    blocked[promoted[:, 0], promoted[:, 1]] = True
    left, right = seats.unbind(-1)
    admitted = (order[left] == order[right]) & (order[left] >= 0) & ~blocked[left, right]
    return seats, torch.where(admitted[:, None], names[seats], -1)


def present_pairs(seats, pairs, levels):
    """Offer a pair to each retained stream in which both names are present."""
    both = (levels[..., seats] >= PRESENT).all(-1)
    return torch.where(both[..., None], pairs, -1)


def retained_pair_offers(owner, held, events):
    """Streams sharing one binding use its topology once for the whole look."""
    bindings = {}
    for batch, (_, sentence, _) in events:
        if isinstance(sentence, tuple):
            names, levels, _, count = sentence
            if count >= 2:
                bindings.setdefault(id(names), (names, []))[1].append((batch, levels))
    prepared = {}
    for names, streams in bindings.values():
        if len(streams) < 2:
            continue
        seats, pairs = pair_layout(owner, held, names)
        levels = torch.stack([value for _, value in streams])
        offers = present_pairs(seats, pairs, levels)
        prepared.update((batch, page) for (batch, _), page in zip(streams, offers.unbind(), strict=True))
    return prepared


def pi_step(owner, present, *, collect=None, prior=None, offers=None):
    """One step of the Pi's candidates from the concepts present at a look;
    the symbols made."""
    held = matrices(owner)['pi']
    if isinstance(present, tuple):
        names, levels, _, count = present
    else:
        count = sum(value >= PRESENT for value in present.values())
    occupied = held._known_count()
    if count < 2 and occupied == 0:
        return []
    if not isinstance(present, tuple):
        names, levels = dict_readings(held, present)
    if offers is None:
        seats, pairs = pair_layout(owner, held, names)
        offers = present_pairs(seats, pairs, levels)
    pairs = offers
    levels = levels.to(held.activity)
    if prior is not None:
        pairs = unpromoted_offers(pairs, prior, names=names)
    promoted = held.observe_pairs(pairs, names, levels)
    if (held._max_possible_held is not None and held._max_possible_held < held.hold) or (
        occupied == 0 and held.hold > 1
    ):
        return []
    if collect is not None:
        collect.append(promoted)
        return []
    written = held.publish(promoted)
    held.append_pairs(promoted, len(written))
    return written


def pair_rows(owner):
    """The rows of the Pi above order zero that the candidates promoted,
    each a pair of concepts of one order, as a list; the spread reads them
    as symbols (:func:`ConceptSpread.structure`). They are not the fit of a
    concept alone, so no kind reads them for a member."""
    pool = pair_pool(owner)
    return [] if pool is None else [tuple(pair) for pair in pool.promoted_pairs().tolist()]


def present_things(names, values, ranks, members, capacity):
    """Read the things at each look. First member orders offers, last member supplies presence."""
    padded, placed = F.pad(values, (0, 1)), F.pad(ranks, (0, 1))
    valid = members != -1
    seats = seat_of(names, members)
    named = valid.any(-1) & ((seats < len(names)) | ~valid).all(-1)
    seen = named & ((padded[..., seats] >= PRESENT) | ~valid).all(-1)
    positions = placed[..., seats]
    first = positions.masked_fill(~valid, torch.iinfo(ranks.dtype).max).amin(-1)
    last = positions.masked_fill(~valid, -1).argmax(-1, keepdim=True)
    width = min(capacity, len(members))
    if len(members) > width:
        torch._assert_async((seen.sum(-1) <= width).all(), 'more things present at a look than architecture.candidateThings')
    order = first.masked_fill(~seen, torch.iinfo(first.dtype).max).argsort(dim=-1, stable=True)[..., :width]
    things = torch.where(seen.gather(-1, order), order, -1)
    last_seats = seats.expand_as(positions).gather(-1, last).squeeze(-1)
    return things, padded.gather(-1, last_seats.gather(-1, order))


def retained_things(owner, events):
    """Share the symbol membership read among retained streams with the same binding."""
    bindings = {}
    for batch, (present, _, _) in events:
        if isinstance(present, tuple):
            names, values, ranks, count = present
            if count:
                bindings.setdefault(id(names), (names, []))[1].append((batch, values, ranks))
    prepared = {}
    for names, streams in bindings.values():
        if len(streams) < 2:
            continue
        symbols = owner.mtm._candidate_relations
        symbols.read_symbols(owner)
        members = symbols.members(owner)
        values = torch.stack([value for _, value, _ in streams])
        ranks = torch.stack([rank for _, _, rank in streams])
        things, presence = present_things(names, values, ranks, members, symbols.thing_width)
        for (batch, _, _), held, levels in zip(streams, things.unbind(), presence.unbind(), strict=True):
            prepared[batch] = held, levels
    return prepared


def sigma_step(owner, present, expected, batch=None, *, things_read=None):
    """One step of the Sigma's candidates at a look: a kind expected there
    and not read, with a thing present there. The entries written."""
    alloc = owner._concept_allocator
    if isinstance(present, tuple):
        names, values, ranks, count = present
        if not count:
            return []
    elif not any(value >= PRESENT for value in present.values()):
        return []
    held = matrices(owner)['sigma']
    symbols = owner.mtm._candidate_relations
    symbols.read_symbols(owner)
    if not torch.compiler.is_compiling() and symbols._active_kind_count == 0 and held._known_count() == 0:
        return []
    if not isinstance(present, tuple):
        names, values, ranks = dict_readings(held, present, places=True)
    store = alloc.layer(0)
    if batch is not None and expected is not None:
        expected = expected[batch, :, 0]
    # The forecast is numerical. Only inventory rows above order zero can
    # teach a kind; kinds are read in ascending row order.
    if isinstance(expected, tuple) and len(expected) == 2 and torch.is_tensor(expected[1]):
        rows, levels = expected
    elif torch.is_tensor(expected):
        rows, levels = None, expected[:len(symbols.kinds)]
    else:
        entries = list(expected or ())
        rows = held.refs.new_tensor([row for row, _ in entries])
        levels = held.activity.new_tensor([value for _, value in entries])
    levels = levels.to(held.activity)
    if rows is None:
        # A row of order zero holds no kind; evaluate only rows carrying a higher-order kind.
        if torch.compiler.is_compiling():
            start = min(owner._order_caps()[0], len(levels))
            rows, levels = torch.arange(start, len(levels), device=levels.device), levels[start:]
        else:
            active_rows = symbols._active_kind_rows
            rows = active_rows[active_rows < len(levels)]
            levels = levels.index_select(0, rows) if len(rows) else levels[:0]
    kinds = symbols.kinds[rows]
    observed = F.pad(values, (0, 1))[seat_of(names, kinds)].to(held.activity)
    member = symbols.members(owner)
    if things_read is None:
        things_read = present_things(names, values, ranks, member, symbols.thing_width)
    things, presence = things_read
    presence = presence.to(held.activity)
    width = things.shape[-1]
    # A kind may be offered a thing of lower order on which it has no entry.
    sources, columns = store._indices(names.device)
    place = torch.full((len(member) + 1,), width, dtype=torch.long, device=names.device)
    place.scatter_(0, torch.where(things >= 0, things, len(member)), torch.arange(width, device=names.device))
    place[-1] = width
    seat = torch.full((len(symbols.kinds) + 1,), len(rows), dtype=torch.long, device=names.device)
    seat.scatter_(0, rows, torch.arange(len(rows), device=names.device))
    entry = torch.zeros(len(rows) + 1, width + 1, dtype=torch.bool, device=names.device)
    entry[seat[sources.clamp_max(len(symbols.kinds))], place[columns.clamp_max(len(member))]] = True
    below = store.concept_rows(F.pad(member[:, 0], (0, 1), value=-1)[torch.where(things >= 0, things, len(member))])
    below = torch.where(below >= 0, symbols.orders[below.clamp_min(0)], torch.iinfo(torch.long).max)
    legal = (kinds >= 0)[:, None] & (below < symbols.orders[rows][:, None]) & ~entry[:-1, :-1]
    wanted = (levels > observed) & (levels > 0)
    take = legal & wanted[:, None] & (things >= 0)
    ordered = things.expand(len(kinds), -1)
    pairs = torch.stack((kinds[:, None].expand_as(ordered), ordered), -1)
    pairs = torch.where(take[..., None], pairs, -1).reshape(-1, 2)
    occupied = held._known_count()
    promoted = held.observe(pairs, kinds, torch.where(wanted, levels, 0.), things, presence,
        observed=torch.where(wanted, observed, 0.), read_pairs=True)
    max_held = getattr(held, '_max_possible_held', None)
    if (occupied == 0 and held.hold > 1) or (max_held is not None and max_held < held.hold):
        return []
    table = owner._concept_allocator.symbol_table()
    promoted = held.publish(promoted)
    written = []
    for kind, symbol in promoted:
        if owner.kind_entry(kind, table.brought[symbol]) is not None:
            written.append((kind, symbol))
    return written


def withheld_names(owner, targets, extent):
    """MTM names for omitted occurrences inside this look, with -1 for the rest."""
    if targets is None or extent is None or 'word_bytes' not in targets:
        return None
    forms = targets.get('withheld_form_rows')
    pool = getattr(getattr(owner, 'mtm', None), 'word_pool', None)
    if forms is None or pool is None:
        return None
    hidden = targets['draw'].forms.any(-1)
    width = min(extent.shape[1], hidden.shape[1], forms.shape[1])
    forms = forms[:, :width]
    return torch.where(extent[:, :width] & hidden[:, :width] & (forms >= 0),
                       pool.words[forms.clamp_min(0)], -1)


def omitted_field_readings(field, withheld, active, limit):
    """Read visible evidence for Sigma and restore withheld names at one for Pi."""
    concepts, observed = NominationField.read(field)
    batch = observed.shape[1]
    if active is None:
        active = torch.ones(batch, dtype=torch.bool, device=observed.device)
    if concepts.ndim == 1:
        concepts = concepts[:, None].expand_as(observed)
    levels = observed.T
    positive = (levels.T > 0) & active[None, :] & (concepts != -1)
    missing = (withheld >= 0) & active[:, None]
    names = torch.cat((concepts[positive], withheld[missing])).unique(sorted=True)
    if len(names) > limit:
        return None
    if not len(names):
        return [(page, (names, levels[page, :0], names, 0), (names, levels[page, :0], names, 0))
                for page, live in enumerate(active.tolist()) if live]
    values, ranks, sentence = omitted_levels(concepts, levels, names, active, withheld)
    counts = torch.stack((active.long(), (values >= PRESENT).sum(1),
                          (sentence >= PRESENT).sum(1)), 1).tolist()
    return [(page, (names, values[page], ranks[page], visible_count),
             (names, sentence[page], ranks[page], whole_count))
            for page, (live, visible_count, whole_count) in enumerate(counts) if live]


def omitted_levels(concepts, levels, names, active, withheld):
    """Restore withheld names at one on the page that contained them."""
    values, ranks = named_levels(concepts, levels, names, active)
    missing = (withheld >= 0) & active[:, None]
    seats = seat_of(names, withheld)
    restored = values.new_zeros((len(values), len(names) + 1))
    restored.scatter_reduce_(1, seats, missing.to(values), 'amax')
    sentence = torch.where(restored[:, :-1] > 0, 1., values)
    return values, ranks, sentence


@torch.no_grad()
def withheld_words(model, extent, *, omission=None):
    """The concepts of the words the omission withheld inside a look's
    extent (``extent`` ``[B, W]``, the word places the look holds), each at
    one: ``[{cid: 1.}]`` for each stream. What the sentence held, though
    the stem the look read had them taken out."""
    targets = getattr(model, '_omission_targets', None) if omission is None else omission
    if extent is None or targets is None or 'word_bytes' not in targets:
        return [{} for _ in range(len(extent) if extent is not None else 0)]
    owner = model._concept_owner()
    words = withheld_names(owner, targets, extent)
    if words is not None:
        # Growth journals still carry sparse host dictionaries. Only named
        # hidden occurrences enter them, in their original encounter order.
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


def at_opening(model, field, extent, active, prior=None):
    """All departures inherit this observation before their first fixation."""
    trial = _current_trial
    if trial is None:
        at_look(model, field, extent, active)
        return None
    if prior is None:
        at_look(model, field, extent, active)
        return tuple(trial.looks)
    trial.looks.extend(prior)
    return prior


def _compiled_readings(owner, field, active, binding, withheld, limit):
    """Fixed-width device readings without host conversions or data-dependent branches."""
    concepts, observed = field
    B = observed.shape[1]
    active_mask = torch.ones(B, dtype=torch.bool, device=observed.device) if active is None else active.bool()
    if concepts.ndim == 1:
        concepts = concepts[:, None].expand_as(observed)
    levels = observed.T
    def readings(names, ids, levels, live, hidden):
        if hidden is None:
            values, ranks = named_levels(ids, levels, names, live)
            sentence = values
        else:
            values, ranks, sentence = omitted_levels(ids, levels, names, live, hidden)
        return [((names, value, rank, len(names)), (names, whole, rank, len(names)))
                for value, rank, whole in zip(values.unbind(), ranks.unbind(), sentence.unbind(), strict=True)]

    if withheld is None and torch.is_tensor(binding) and 0 < len(binding) <= limit:
        events = readings(binding, concepts, levels, active_mask, None)
    else:
        positive = (observed > 0) & active_mask[None, :] & (concepts != -1)
        pages = torch.where(positive, concepts, -1).T
        if withheld is not None:
            withheld = torch.where(active_mask[:, None] & (withheld >= 0), withheld, -1)
            pages = torch.cat((pages, withheld), 1)
        # Each stream can witness every seat in its field. The tally capacity
        # limits retained candidates, not the lane names allowed to nominate.
        events = []
        for page, keys in enumerate(pages.unbind()):
            names = binding_names(keys, max(1, len(keys)))
            here = slice(page, page + 1)
            events.extend(readings(names, concepts[:, here], levels[here], active_mask[here],
                                   None if withheld is None else withheld[here]))
    return [(page, present, sentence) for page, (present, sentence) in enumerate(events)]


def _materialize_look(model, field, extent=None, active=None, *, forecast=None, omission=None):
    """Materialize sparse reading tables and forecasts for one active look."""
    owner = model._concept_owner()
    if omission is None:
        omission = getattr(model, '_omission_targets', None)
    if isinstance(forecast, tuple) and len(forecast) == 2 and torch.is_tensor(forecast[0]):
        kind_rows, values = forecast
    elif forecast is None:
        kind_rows, values = None, None
    else:
        kind_rows, values = None, forecast
    events = {}
    held = None
    observed = None
    activity = active
    pool = getattr(owner.mtm, '_candidate_pairs', None)
    # The field already names the concepts MTM can consider at this look.
    binding = None
    if pool is not None:
        ids = field.concept_ids
        if not torch.compiler.is_compiling():
            binding = ids[ids != -1].unique()
        elif ids.numel() <= pool.binding_width:
            binding = binding_names(ids, max(1, ids.numel()))
    withheld = withheld_names(owner, omission, extent)
    has_withheld = withheld is not None and (torch.compiler.is_compiling() or bool((withheld >= 0).any()))
    if torch.compiler.is_compiling():
        limit = pool.binding_width if pool is not None else 64
        observed = _compiled_readings(owner, field, activity, binding, withheld, limit)
    else:
        if has_withheld:
            if pool is not None:
                observed = omitted_field_readings(field, withheld, activity, pool.binding_width)
            if observed is None:
                held = withheld_words(model, extent, omission=omission)
        elif extent is not None and omission is not None and 'word_bytes' in omission:
            held = withheld_words(model, extent, omission=omission)
        if observed is None:
            readings = (field_readings(owner, field, activity, binding)
                        if pool is not None and not any(held or ()) else None)
            if (readings is None and pool is not None and not has_withheld
                    and not any(held or ()) and field.concept_ids.shape[0] <= pool.binding_width):
                observed = _compiled_readings(owner, field, activity, binding, None, pool.binding_width)
            else:
                live = None
                if readings is None:
                    readings = presences(field)
                    live = activity.tolist() if activity is not None else None
                observed = [(b, present, {**present, **held[b]} if held and held[b] else present)
                            for b, present in enumerate(readings) if live is None or live[b]]
    for batch, present, sentence in observed:
        item_forecast = None if values is None else values[batch].detach().clone()
        if kind_rows is not None:
            item_forecast = (kind_rows, item_forecast)
        events[batch] = (present, sentence, item_forecast)
    return events


def at_look(model, field, extent=None, active=None, *, forecast=None):
    """Record the observed field and the words withheld inside its extent.
    When running inside a GrowthTrial, defers reading materialization to intersentence commit."""
    if not (getattr(model, 'training', False) and getattr(model, '_sentence_training', True)) or field is None:
        return
    owner = model._concept_owner()
    if getattr(owner, 'mtm', None) is None:
        return
    field = NominationField.read(field, not owner._concept_allocator.layer(0).negation.scale)
    omission = getattr(model, '_omission_targets', None)
    trial = _current_trial
    if forecast is None:
        # The first look shares the opening already retained by its trial.
        expected = getattr(trial, 'opening_forecast', None)
        if expected is None:
            expected = getattr(owner, '_expected_knowing', None)
        kind_rows = None
        values = None if expected is None else expected[..., 0].detach()
    else:
        kind_rows, values = forecast
    if trial is not None and not torch.compiler.is_compiling():
        live = active if active is not None else field.levels.new_ones(field.levels.shape[1], dtype=torch.bool)
        snap_values = None if values is None else values.detach().clone()
        snap_forecast = None if snap_values is None else (snap_values if kind_rows is None else (kind_rows, snap_values))
        snap_omission = dict(omission) if omission is not None else None
        snap_extent = None if extent is None else extent.detach().clone()
        trial.looks.append(DeferredLook(live.detach().clone(), model, field, snap_extent, snap_forecast, snap_omission))
        return {}
    snap_forecast = values if kind_rows is None else (kind_rows, values)
    events = _materialize_look(model, field, extent, active, forecast=snap_forecast, omission=omission)
    if trial is not None:
        live = active if active is not None else field.levels.new_ones(field.levels.shape[1], dtype=torch.bool)
        trial.looks.append(CandidateLook(live.detach().clone(), events))
    return events
