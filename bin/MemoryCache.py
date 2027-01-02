"""MTM's resident rows of long-term memory.

The memory triad stages a read-only LTM bank at opening. Writes use a small store
of the same class and the same row names, which MTM owns: a close writes its
ideas there, and a query is answered at once by whatever is resident. What the
resident rows could not settle is recorded as a request. At the brick's break

* the rows the brick wrote go down to LTM, if the brick passed. A brick that
  raised leaves no idea in LTM;
* the recorded requests are put to the whole of LTM, and what they match is
  resident from the next brick on.

A row keeps its name in both stores, so an address never changes. The relation
table is the concept allocator's own table, small and already on the device:
both stores read and write that one table.
"""
import weakref
from contextlib import contextmanager

import torch

#: Rows each request may bring up from LTM.
GATHERED = 32
#: Requests kept for one break, the newest first.
REQUESTS = 64
# Derived from a store's own columns: never carried to the other store.
_DERIVED = {'auxiliary', '_resident_counter', '_partial', '_request_boundaries',
            '_name_cache', '_names_issued_cache', '_referent_cache', '_count_cache',
            '_slot_band_flags', '_next_row_name',
            '_episode_present_cache', '_empty_episode_version', '_part_row_band_cache',
            '_query_content', '_observation_revision', '_coordinate_counts', '_coordinate_joint',
            '_tree_holders', '_requests', '_source_event_map', '_source_event_of_row'}
# Set by the constructor, and yet state that follows the rows.
_STATE = ('activity_config', 'ltm_window', '_has_trees', 'unresolved_trees')


def search_host(store, cues, boundaries, edges=None):
    """Rank on the host with the same order and constituent rules as a tick."""
    from Memory import memory_candidates
    n = len(store)
    if not n or not len(cues):
        return (), ()
    valid = torch.ones(n, dtype=torch.bool, device='cpu')
    bank = (store._slot_sq_norm[:n], store.slots[:n], None, store.refresh_parents(edges),
            None, boundaries, None, valid)
    scores = memory_candidates(cues, bank, (store.weight[:n], ~valid))[0]
    rank = scores.argsort(descending=True, stable=True)[:, :GATHERED]
    rank = rank.masked_fill(~scores.gather(1, rank).isfinite(), -1)
    return tuple(rank[:, 0].tolist()), tuple(i for i in rank[:, 1:].T.flatten().tolist() if i >= 0)


def _version(store):
    """What the columns of ``store`` hold, or ``None`` where no version is kept."""
    columns = [getattr(store, name) for name in store.columns] + [store.weight]
    if hasattr(store, 'residence'):
        columns.extend((store.residence, store.break_number))
    if hasattr(store, 'ltm_settled'):
        columns.extend(store.ltm_choose_witness.buffers())
    if any(column.is_inference() for column in columns):
        return None
    return (len(store), *((id(column), column._version) for column in columns))


def empty_requests(points):
    return (points.new_zeros((REQUESTS, points.shape[-1])),
            points.new_zeros(REQUESTS, dtype=torch.bool),
            points.new_zeros((), dtype=torch.long))


def submit(state, cues, selected):
    """Stable oldest-to-newest order. Last selected lane wins equal-cue ties."""
    values, valid, dropped = state
    all_values = torch.cat((values, cues.detach().to(values)))
    live = torch.cat((valid, selected))
    pos = torch.arange(len(live), device=values.device)
    same = (all_values[:, None] == all_values[None, REQUESTS:]).all(-1)
    later = pos[:, None] < pos[None, REQUESTS:]
    keep = live & ~(same & later & selected).any(-1)
    # Unique ranks even for padding, with padding on the left.
    indices = torch.where(keep, pos, pos - len(live)).argsort()[-REQUESTS:]
    return all_values[indices], keep[indices], dropped + (keep.long().sum() - REQUESTS).clamp_min(0)


def stage_recall(ltm, working, owner, codes, batch):
    """Only the resident snapshot is addressable until the break."""
    from Memory import order_boundaries
    names = tuple(working._occupied_names()[2])
    n = len(names)
    width = working.slots.size(0)
    device = working.slots.device
    valid = torch.arange(width, device=device) < n

    def seat(i):
        ref = working.referent_of(i)
        row = owner.symbol_seat(ref[1]) if ref and ref[0] == 'sym' else None
        return -1 if row is None else row

    rows = working.referent.new_tensor([seat(i) for i in range(n)] + [-1] * (width - n))
    parents = torch.nn.functional.pad(working.refresh_parents(), (0, width - n), value=-1)
    points, norms = working.slots[:width], working._slot_sq_norm[:width]
    trust, weights = working.trust[:width], working.weight[:width]
    boundaries = order_boundaries(codes, owner._order_caps()) if codes is not None else trust[:0]
    if getattr(working, '_partial', False):
        working._request_boundaries = boundaries
    truth = torch.stack((trust.clamp_min(0), (-trust).clamp_min(0)), -1)
    capacity = rows.new_tensor(max(1, n))
    bank = (norms, points, rows, parents, truth, boundaries, capacity, valid)
    if len(ltm) == n:
        resident_init = torch.zeros((batch, width), device=device, dtype=torch.bool)
    else:
        resident_init = valid.expand(batch, -1).clone()
    memory = (weights.masked_fill(~valid, 0.).expand(batch, -1).clone(),
              resident_init)
    return names, bank, memory


def settle_recall(ltm, cache, names, initial, final, *, spent=None):
    """Publish only the rows present at opening, even if the brick wrote more."""
    n = len(names)
    if not n:
        return
    weights, residents = final
    # Identical lane values must survive the reduction bit-for-bit.
    values = weights.detach()[:, :n]
    settled = torch.where((values == values[:1]).all(0), values[0], values.mean(0))
    pulled = ((residents.any(0) & ~initial) if spent is None else spent.any(0))[:n]
    if cache is not None and cache.open:
        cache.priming.append((names, settled, pulled))
    else:
        ltm.weight[:n].copy_(settled)
        pulled_rows = pulled.nonzero(as_tuple=False).flatten().tolist()
        if pulled_rows and hasattr(ltm, 'ltm_settled'):
            from IdentityCredit import settle_birth
            settle_birth(ltm, pulled_rows, used=True)
        if pulled_rows:
            ltm.episodic_ucs[pulled_rows, 2] = 0.


class IdeaCache:
    def __init__(self, model, rows):
        self._model = weakref.ref(model)
        self.rows = int(rows)
        self.store, self.open = None, False
        self._stamp, self._held = None, ()
        self.last = {}
        self.priming = []
        self._buffer = self.requests = None

    # -- what is bound to a store -----------------------------------------

    def _build(self, durable):
        from Memory import LongTermMemory
        with torch.inference_mode(False):
            store = LongTermMemory(
                durable.nDim, min(self.rows, durable.capacity), durable.content_width,
                percept_width=durable.percept_width, relation_capacity=2,
                read_capacity=durable.ltm_window, episodic_concepts=durable.episodic_capacity)
            store.to(device=durable.parts.refs.device)
            store.register_buffer('pinned', torch.zeros_like(store.weight, dtype=torch.bool), persistent=False)
            store._resident_counter = True
            if hasattr(durable, 'ltm_settled'):
                from IdentityCredit import configure
                configure(store, durable._birth_critic, durable._birth_session)
            for name in store.columns:
                if name == 'ltm_settled':
                    continue
                column = getattr(durable, name)
                setattr(store, name, column.new_empty((store.capacity, *column.shape[1:]), device=store.slots.device))
        store.reset()
        store._requests = []
        self._constructed = frozenset(store.__dict__) - set(_STATE)
        self.store, self._stamp = store, None
        self._buffer = None

    def _carry(self, source, target):
        """Give ``target`` what was attached to ``source`` after it was built.
        A method replaced on one store writes that store: it is refused, so a
        brick cannot write past its resident rows."""
        for name, value in source.__dict__.items():
            if name not in self._constructed and name not in _DERIVED:
                if callable(getattr(type(source), name, None)):
                    raise TypeError(f'{name} is replaced on one store; replace it on its class')
                target.__dict__[name] = value
        issued = source._names_issued_value()
        target.names_issued.fill_(issued)
        target._record_names_issued(issued)

    def _bind(self, store):
        """Make ``store`` the one every owner of the model reads."""
        model = self._model()
        symbol, owner, here = model.symbolSpace, model._concept_owner(), weakref.ref(store)
        # nn.Module would register the store under the property's name.
        object.__setattr__(symbol.subspace, '_ltm_store_ref', here)
        expectation = getattr(symbol, 'expectation', None)
        if expectation is not None:
            expectation._ltm_store = store
        truth = getattr(symbol.subspace, 'truth_layer', None)
        if truth is not None:
            truth.attach_ltm(store)
        object.__setattr__(store, 'parts', model.ltm.parts)
        store.parts._occurrence_store = store.parts._ltm_write_owner = here
        owner.__dict__['_clause_store_ref'] = here
        mtm = owner.mtm
        if mtm.__dict__.get('_tree_store') is not None:
            mtm._tree_store = here
            store.__dict__.setdefault('_tree_holders', weakref.WeakSet()).add(mtm)

    # -- one brick ----------------------------------------------------------

    @contextmanager
    def brick(self):
        """Answer one brick from the resident rows, and settle with LTM after it."""
        model = self._model()
        if self.open or not self.rows or torch.compiler.is_compiling():
            yield
            return
        durable = model.ltm
        durable.host_resident()
        if (self.store is None or self.store.slots.device != durable.parts.refs.device
                or self.store.columns != durable.columns
                or self.store.slots.shape[0] != min(self.rows, durable.capacity)
                or any(getattr(self.store, name).dtype != getattr(durable, name).dtype
                       or getattr(self.store, name).shape[1:] != getattr(durable, name).shape[1:]
                       for name in durable.columns)):
            self._build(durable)
        store = self.store
        if self._stamp is None or self._stamp != _version(durable):
            # Sleep, a checkpoint or a caller changed LTM between the bricks.
            saved = self._metadata(durable)
            previous = sorted((rank, row) for row, (_, rank, _, _) in saved.items() if rank)
            if previous and len(previous) <= store.slots.size(0) and len(durable) > store.slots.size(0) // 2:
                self._fill([row for _, row in previous], {r for r, v in saved.items() if v[2]})
            else:
                self._fill(self._select(durable, ()))
        self._carry(durable, store)
        self._carry_events(durable, store)
        # A brick may write no more than LTM can take.
        store.capacity = min(store.slots.shape[0], len(store) + durable.capacity - len(durable))
        self._held = tuple(store._occupied_names()[2])
        self._partial = len(store) < len(durable)
        store._partial = self._partial
        store._request_boundaries = store.slots.new_empty(0)
        self.requests = None
        if self._partial:
            if self._buffer is None:
                self._buffer = empty_requests(store.slots)
            self.requests = self._buffer
        store._requests.clear()
        self.priming.clear()
        self._snapshot = None
        self._bind(store)
        self.open = True
        try:
            yield
            store.flush_pending_writes()
            # Validate capacity before compaction or changing the durable binding.
            if len(store) > store.capacity:
                raise OverflowError('LTM0 construction capacity exhausted; forgetting is required')
        except BaseException:
            self._refuse(durable)
            raise
        else:
            self._publish(durable)
        finally:
            self._snapshot = None
            self.open = False

    def _outputs(self):
        store = self.store
        columns = {k: getattr(store, k)[:len(store)] for k in (*store.columns, 'weight', '_slot_sq_norm')}
        columns['issued'] = store.names_issued
        if self.requests is not None:
            columns.update(zip(('cues', 'valid', 'overflow'), self.requests))
            columns['bounds'] = store._request_boundaries
            parts = store.parts
            columns.update(refs_edges=parts.refs, kinds_edges=parts.ref_kinds, marked_edges=parts.transition)
        for i, (_, weights, pulled) in enumerate(self.priming):
            columns['weight'+str(i)] = weights
            columns['pulled'+str(i)] = pulled
        return columns

    @staticmethod
    def _signature(columns):
        # A deferred close can still append a row or change a single column.
        return {k: (x.untyped_storage()._cdata, x.storage_offset(), x.shape, x.stride(), x._version)
                for k, x in columns.items() if not x.is_inference()}

    def stage_break(self, packet):
        """Only accepted packets make their immutable host snapshot available."""
        columns = self._outputs()
        signature = self._signature(columns)

        def accept(values):
            self._snapshot = signature, dict(zip(columns, values))

        if any(x.numel() for x in columns.values()):
            packet.report_tensors(list(columns.values()), accept)

    def _readback(self):
        from BrickBreak import pack, unpack
        columns = self._outputs()
        current = self._signature(columns)
        signature, saved = self._snapshot or ({}, {})
        # Writes deferred beyond validation must supersede earlier snapshots.
        late = {k: x for k, x in columns.items() if k not in current or current[k] != signature.get(k)}
        if late and self.store.slots.device.type != 'cpu':
            slab, layout = pack(late.values())
            saved.update(zip(late, unpack(slab.cpu(), layout)))
        else:
            saved.update(late)
        return saved

    def _close(self, durable):
        store = self.store
        self._carry(store, durable)
        self._bind(durable)
        from MemoryActivity import readdress
        readdress(store, durable)

    @torch.no_grad()
    def _refuse(self, durable):
        """Forget what the brick wrote. LTM has not seen it."""
        store = self.store
        store._pending_writes = None
        store._requests.clear()
        store._writes_deferred = durable.parts._writes_deferred = False
        written = [name for name in store._occupied_names()[2] if durable.index_of_row(name) is None]
        mtm = self._model()._concept_owner().mtm
        for name in written:
            reference = ('ltm', store.address_domain, name)
            mtm.pending.pop(reference, None)
            mtm.forget(reference)
        if written:
            from Memory import OCCURRENCE
            parts, lost = durable.parts, set(written)
            named = {row for row, pair in parts.reference_pairs(parts.indices().tolist()).items()
                     if any(kind == OCCURRENCE and value in lost for kind, value in pair)}
            if named:
                parts.retain([row for row in parts.indices().tolist() if row not in named])
            model = self._model()
            model.stm.proprioception.forget_heads(durable.row_names[:len(durable)], relations=False)
            last = store.__dict__.get('_transitions_last')
            for stream in [s for s in (last or ()) if last[s] in lost]:
                del last[stream]
        # A refused row may have changed what was resident: read LTM again.
        self.requests = None
        self._stamp = None
        mtm.__dict__.pop('_tree_pins', None)
        self._close(durable)
        self.priming.clear()
        pinned = {r for r, v in self._metadata(durable).items() if v[2]}
        self._fill([durable.index_of_row(name) for name in self._held], pinned)

    @torch.no_grad()
    def _publish(self, durable):
        store = self.store
        host = self._readback()
        names = host['row_names'].tolist()
        store._record_names_issued(int(host['issued']))
        if not store.row_names.is_inference():
            by_name = {}
            for seat, name in enumerate(names):
                by_name.setdefault(name, seat)
            store._name_cache = (store.row_names, store.row_names._version, names, by_name)
        gone = set(self._held) - set(names)
        self._close(durable)
        if gone:
            if hasattr(durable, 'ltm_settled'):
                # The resident eviction already charged these births.
                durable.ltm_settled[[durable.index_of_row(name) for name in gone]] = True
            durable.compact_rows([row for row in range(len(durable)) if durable.row_name(row) not in gone])
        seats = [durable.index_of_row(name) for name in names]
        new = [row for row, seat in enumerate(seats) if seat is None]
        first, end = len(durable), len(durable) + len(new)
        if end > durable.capacity:
            raise OverflowError('LTM0 construction capacity exhausted; forgetting is required')
        fill = iter(range(first, end))
        seats = [next(fill) if seat is None else seat for seat in seats]
        if names:
            at = durable.row_names.new_tensor(seats)
            for name in store.columns:
                getattr(durable, name).index_copy_(0, at, host[name])
            if hasattr(store, 'ltm_settled'):
                durable.ltm_choose_witness.remap(store.ltm_choose_witness, at, torch.arange(len(at), device=at.device))
            durable._write_count(end)
            durable._has_trees = store._has_trees
            durable.rebuild_after_publication()
            durable.weight.index_copy_(0, at, host['weight'])
            durable._slot_sq_norm.index_copy_(0, at, host['_slot_sq_norm'])
            durable._slot_sq_norm_stamp = durable._slots_stamp() if store._slot_sq_norm_current() else None
        # Resolve events by name only after new seats have durable addresses.
        # Rejected bricks must never copy trial events onto durable rows.
        self._carry_events(store, durable)
        requests, store._requests = store._requests, []
        metadata = self._metadata(durable) if self._partial or self.priming else {}
        touched = set()
        durable.break_number.add_(1)
        for i, (held, _, _) in enumerate(self.priming):
            weights, pulled = host['weight'+str(i)], host['pulled'+str(i)]
            # Resolve names after compaction. Only accepted bricks publish evidence.
            locations = [durable.index_of_row(name) for name in held]
            valid = [i for i, seat in enumerate(locations) if seat is not None]
            durable.weight[[locations[i] for i in valid]] = weights[valid]
            pulled_seats = [locations[i] for i, selected in enumerate(pulled.tolist()) if selected and locations[i] is not None]
            if pulled_seats and hasattr(durable, 'ltm_settled'):
                from IdentityCredit import settle_birth
                settle_birth(durable, pulled_seats, used=True)
            if pulled_seats:
                durable.episodic_ucs[pulled_seats, 2] = 0.
                touched.update(pulled_seats)
        # All writes and credit precede search. No work escapes the break.
        changed = bool(self.priming)
        self.priming.clear()
        dropped = cue_count = 0
        best = further = ()
        edges = None
        if self.requests is not None:
            from Memory import OCCURRENCE
            edges = host['refs_edges'], ~host['marked_edges'] & (host['kinds_edges'] == OCCURRENCE).all(1)
            cues = host['cues'][host['valid']].flip(0)
            cue_count, dropped = len(cues), int(host['overflow'])
            if cue_count:
                best, further = search_host(durable, cues, host['bounds'], edges)
            self.requests = None
        direct = self._answer(durable, requests) if self._partial else ()
        held = [row for _, row in sorted((v[3], r) for r, v in metadata.items() if v[3])]
        priority = tuple(dict.fromkeys((*held, *best, *direct)))
        wanted = tuple(dict.fromkeys((*priority, *further)))
        previous = set(seats)
        tick = int(durable.break_number)
        recent = {row: tick if row in touched else value[0] for row, value in metadata.items()}
        recent.update(dict.fromkeys(touched, tick))
        # Rank only saved resident rows on device. The host resolves names and
        # relation dependencies, never scores the whole LTM for eviction.
        pins = set()
        if store.slots.size(0) < durable.capacity and len(durable) > store.slots.size(0) // 2:
            activity = store.activity[:len(seats)] + store.weight[:len(seats)]
            times = store.row_names.new_tensor([recent.get(row, 0) for row in seats])
            order = (len(seats) - 1 - activity.flip(0).argsort(descending=True, stable=True))
            order = order[times[order].argsort(descending=True, stable=True)]
            rest = store.row_names.new_tensor(seats)[order]
            selected = self._select(durable, wanted, rest, priority, pins, edges)
        else:
            selected = list(range(len(durable)))
        admitted = set(selected)
        pins.update(admitted.intersection(wanted))
        waiting = [r for r in priority if r not in admitted]
        if self._partial or wanted or touched or len(durable) > len(selected) or metadata:
            ranks = {row: i for i, row in enumerate(selected, 1)}
            queue = {row: i for i, row in enumerate(waiting, 1)}
            info = durable.residence
            info.zero_()
            if len(durable):
                info[:len(durable)] = info.new_tensor([
                    [name, recent.get(i, 0), ranks.get(i, 0), int(i in pins), queue.get(i, 0)]
                    for i, name in enumerate(durable._occupied_names()[2])])
        self.last = dict(written=len(new), removed=len(gone), requests=len(requests) + cue_count,
                         dropped=dropped, gathered=len(pins - previous), held=len(waiting))
        if changed or selected != seats or wanted:
            self._fill(selected, pins)
        else:
            store.pinned.zero_()
            self._stamp = _version(durable)

    @staticmethod
    def _metadata(durable):
        # Join by name so sleep compaction cannot transfer a pin to a stranger.
        live = durable.residence
        return {row: values for name, *values in live[live[:, 0] != 0].tolist()
                if name and (row := durable.index_of_row(name)) is not None}

    # -- residence ------------------------------------------------------------

    @torch.no_grad()
    def _answer(self, durable, requests):
        """The rows of LTM that the brick's queries match, each query's best first."""
        found = []
        for search in requests[-REQUESTS:]:
            found.extend(search(durable))
        return tuple(dict.fromkeys(found))

    def _select(self, durable, wanted, rest=None, priority=(), pins=None, edges=None):
        """The rows to hold: all of LTM if it fits with room for a brick's
        writes; otherwise what MTM refers to, what was asked for, and then the
        most active and newest, each with the ideas it is made of."""
        count, size = len(durable), self.store.slots.shape[0]
        if size >= durable.capacity or count <= size // 2:
            return range(count)
        from Memory import OCCURRENCE
        limit = max(1, size // 2)
        model = self._model()
        mtm = model._concept_owner().mtm
        referred = {value[2] for value in mtm.retained_references(durable.address_domain) if value[0] == 'ltm'}
        for name in ('_transitions_last', '_percept_openings'):
            for held in (durable.__dict__.get(name) or {}).values():
                referred.add(held[-1] if isinstance(held, tuple) else held)
        # A percept opening may have no durable symbol yet. It cannot
        # participate in address ordering or reserve cache capacity.
        referred.discard(None)
        heads = [-head - 2 for head in model.stm.proprioception._heads[
            :model.stm.proprioception._used_ticks, 1:].reshape(-1).tolist() if head < -1]
        first = [durable.index_of_row(name) for name in (*sorted(referred), *heads[-limit // 4:])]
        if rest is None:
            activity = (durable.activity[:count] + durable.weight[:count]).to(self.store.slots.device)
            ranked = torch.argsort(activity.flip(0), descending=True, stable=True)
            rest = (count - 1 - ranked)[:limit]
        parts, members = durable.parts, {}
        if durable._has_trees:
            from RecalledTrees import LEFT, RIGHT
            for i, links in enumerate(durable.tree_links[:count].tolist()):
                if links[0] > 0:
                    members[durable.row_name(i)] = list(links[LEFT:RIGHT+1])
        refs, live = parts.occurrence_masked_rows() if edges is None else edges
        for part, whole in refs.cpu()[live.cpu()].tolist():
            members.setdefault(whole, []).append(part)
        referents = durable._occupied_referents()[2]
        chosen = set()
        # Best answers and their dependencies can use the write reserve.
        # Optional matches and ordinary residents cannot.
        required = set(priority)

        def admit(row):
            if row in chosen:
                return
            group, pending = set(), [row]
            while pending:
                at = pending.pop()
                if at is None or at in chosen or at in group:
                    continue
                group.add(at)
                pending.extend(durable.index_of_row(part) for part in members.get(durable.row_name(at), ()))
                if referents[at][0] == OCCURRENCE:
                    pending.append(durable.index_of_row(referents[at][1]))
            if len(chosen) + len(group) <= (size if row in required else limit):
                chosen.update(group)
                if pins is not None and row in wanted:
                    pins.update(group)
            elif row in required and len(chosen) < size:
                chosen.add(row)
        for row in dict.fromkeys((*priority, *first, *wanted)):
            if row is not None:
                admit(row)
        if len(chosen) < limit:
            # Device selects survivors after readback. Exclude seats already
            # committed to requested rows and live references before slicing.
            available = torch.ones(count, dtype=torch.bool, device=rest.device)
            if chosen:
                available[rest.new_tensor(sorted(chosen))] = False
            survivors = rest[available[rest]]
            if not members and not any(ref[0] == OCCURRENCE for ref in referents):
                chosen.update(survivors[:limit - len(chosen)].tolist())
            else:
                for row in survivors.tolist():
                    admit(row)
                    if len(chosen) >= limit:
                        break
        return sorted(chosen)

    @torch.no_grad()
    def _fill(self, rows, pins=()):
        durable, store = self._model().ltm, self.store
        rows = list(rows)
        at = durable.row_names.new_tensor(rows)
        keys = (*store.columns, 'weight', '_slot_sq_norm')
        source = [getattr(durable, key).index_select(0, at) for key in keys]
        dest = [getattr(store, key)[:len(at)] for key in keys]
        source.append(durable.row_names.new_tensor([r in pins for r in rows], dtype=torch.bool))
        dest.append(store.pinned[:len(at)])
        store.pinned.zero_()
        if len(at) and store.slots.device.type != 'cpu':
            from BrickBreak import pack, unpack, publish
            slab, layout = pack(source)
            publish(dest, unpack(slab.to(store.slots.device), layout))
        else:
            for out, value in zip(dest, source):
                out.copy_(value)
        if hasattr(store, 'ltm_settled'):
            store.ltm_choose_witness.remap(durable.ltm_choose_witness, torch.arange(len(at), device=at.device), at, reset=True)
        store._write_count(len(at))
        store.rebuild_after_publication()
        store._slot_sq_norm_stamp = store._slots_stamp() if durable._slot_sq_norm_current() else None
        self._stamp = _version(durable)

    def _carry_events(self, source, target):
        """Source events are kept by row. Name them by the row of ``target``."""
        rows = source.__dict__.get('_source_event_of_row')
        if rows is None:
            if target is self.store:
                # The trial holds no events of rows the durable store has
                # none for. Nothing stands in their place: an empty map
                # would be committed back as state of the durable store.
                target.__dict__.pop('_source_event_of_row', None)
                target.__dict__.pop('_source_event_map', None)
            return
        moved = {}
        for row, event in rows.items():
            seat = target.index_of_row(source.row_name(row))
            if seat is not None:
                moved[seat] = event
        if target is not self.store:
            # LTM keeps the events of the rows that were not resident.
            for row, event in (target.__dict__.get('_source_event_of_row') or {}).items():
                if self.store.index_of_row(target.row_name(row)) is None:
                    moved.setdefault(row, event)
        events = {}
        for row, event in sorted(moved.items()):
            events.setdefault(event, []).append(row)
        target.__dict__['_source_event_of_row'] = moved
        target.__dict__['_source_event_map'] = events


def request(store, search):
    """Ask the next break to put ``search`` to the whole of LTM. Only a
    resident store that lacks rows of LTM records it."""
    held = store.__dict__.get('_requests')
    if held is not None and getattr(store, '_partial', True) and not torch.compiler.is_compiling():
        # _answer only consults the newest requests. Release obsolete
        # closures (and any captured query tensors) during the walk.
        held.append(search)
        if len(held) > REQUESTS:
            del held[:-REQUESTS]
