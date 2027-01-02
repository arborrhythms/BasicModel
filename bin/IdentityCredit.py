"""Birth witnesses and local edge credit for the temporal identity graph."""
import torch
from util import witness_dtype
from AttentionNetwork import OperatorCritic


class BindTargetCritic(OperatorCritic):
    """One normalized Sigma/Pi row shared across eligible identity hubs."""

    def __init__(self):
        super().__init__((), 14, normalized=True)
        self.cost_sigma.fill_(.5)

    def forward(self, features):
        return super().forward(features.flatten(0, -2))[..., 0].view(features.shape[:-1])

    def prior(self, features, eligible, fresh):
        scores = self(features) * eligible
        total = scores.sum(-1, keepdim=True)
        # Keep a residual even for large menus, without a hard winner.
        scores = scores / (1 + total)
        return scores + fresh * (1 - scores.sum(-1, keepdim=True))

    def distill(self, step, features, target, mask):
        teach(step, self, 0, features.flatten(0, -2).float(), target.flatten(), mask.flatten())


def teach(step, critic, index, features, target, active):
    """Direct signed targets bypass the nonnegative Bellman horizon scaling."""
    with torch.autocast(features.device.type, enabled=False):
        actions = torch.full_like(active, index, dtype=torch.long)
        # A direct identity target trains the bid, never its input.
        empty = features.new_empty(len(critic.names), 0, critic.hidden, dtype=torch.float32)
        extra = dict(submit=step.q) if hasattr(critic, 'control') else {}
        dp, ds, db, _ = critic.corrections(features.float(), actions, target.float(), active,
                                          op_inverse=empty, **extra)
        scale = active.sum().clamp_min(1)
        for param, change in zip((critic.cost_pi, critic.cost_sigma, critic.bias), (dp, ds, db)):
            step.accumulator(param, 'Q')[index].add_(change.sum(0) / scale)
        if critic.normalized:
            step.simplex[critic.cost_sigma] = True


def option_cost(inner, round_cost):
    """Detached option target. Only the caller pays for issuing the instruction."""
    return inner.detach().float() + round_cost


def outcome(error, cost, rebate, alpha=.5):
    if not rebate > cost >= 0:
        raise ValueError('helpful use must have negative cost')
    return torch.where(error < .5, cost - rebate, cost + alpha * error).clamp(-1., 1.)


def stage(owner, step, fn):
    """Stage graph mutations before local proposal validation.

    The packet owns rollback. The scorer still contributes to the single
    local publication even when no host report was requested.
    """
    from BreakPacket import current
    packet = current()
    if packet is not None:
        def snapshot():
            if hasattr(owner, 'ltm_settled'):
                settled = owner.ltm_settled.clone()
                return lambda: owner.ltm_settled.copy_(settled)
            from TemporaryPools import BindSymbolLinks
            if isinstance(owner, BindSymbolLinks):
                # Local proposals only change tensor columns. Keep the
                # rollback copy on device, independent of checkpoint metadata.
                saved = BindSymbolLinks.snapshot(owner)
                return lambda: BindSymbolLinks.restore(owner, saved)
            saved = owner.snapshot()
            return lambda: owner.restore(saved)
        packet.on_rejection(owner, snapshot)
        if step is not None:
            packet.on_rejection(step, lambda: step.clear)
    fn()


class BirthRows(torch.nn.Module):
    """Full-width witnesses for recorded births only. Slot zero means absent.

    Row movement and publication happen at the memory boundary. Reads during
    settlement are ordinary indexed tensor reads, including for missing rows.
    """
    def __init__(self, store, width):
        super().__init__()
        self.register_buffer('slots', store.slots.new_zeros(store.capacity, dtype=torch.long))
        self.register_buffer('values', store.slots.new_zeros((1, width), dtype=witness_dtype()))

    @property
    def shape(self):
        return torch.Size((len(self.slots), self.values.size(1)))

    def index_select(self, dim, rows):
        return self.values.index_select(dim, self.slots.index_select(0, rows))

    def write(self, seats, witnesses):
        if len(seats) != len(witnesses):
            raise ValueError('missing birth witness')
        if seats:
            rows = self.slots.new_tensor(seats)
            self._replace(rows, rows, witnesses.detach().to(self.values), False)

    def remap(self, source, rows, take, *, reset=False):
        # Source and destination may straddle the host/device boundary.
        rows = rows.to(self.slots.device)
        take = take.to(source.slots.device)
        # Gather before recycling slots, including self-compaction.
        if len(source.values) == 1:
            if reset:
                self.slots.zero_()
                self.values = self.values.new_zeros(1, self.values.size(1))
            else:
                self.slots.index_fill_(0, rows, 0)
            return
        slots = source.slots.index_select(0, take)
        live = slots.nonzero().flatten()
        values = source.values.index_select(0, slots[live]).to(self.values.device)
        self._replace(rows, rows[live.to(rows.device)], values, reset)

    def _replace(self, rows, written, values, reset):
        if reset:
            self.slots.zero_()
        else:
            self.slots.index_fill_(0, rows, 0)
        keep = self.slots.nonzero().flatten()
        self.values = torch.cat((self.values[:1], self.index_select(0, keep), values))
        ids = torch.cat((keep, written))
        self.slots.index_copy_(0, ids, torch.arange(1, len(ids)+1, device=ids.device))

    def prepare(self, state, key, settled):
        slots, values = key+'.slots', key+'.values'
        if key in state:
            dense = state.pop(key)
            if dense.shape != self.shape:
                raise ValueError('incompatible birth witness width')
            rows = (~settled).nonzero().flatten()
            state[slots] = torch.zeros_like(settled, dtype=torch.long)
            state[slots][rows] = torch.arange(1, len(rows)+1, device=rows.device)
            state[values] = torch.cat((dense.new_zeros(1, self.shape[1]), dense[rows]))
        if slots not in state and values not in state and bool(settled.all()):
            state[slots] = torch.zeros_like(self.slots)
            state[values] = self.values.new_zeros(1, self.shape[1])
        if slots not in state or values not in state:
            raise ValueError('missing birth witness checkpoint')
        s, v = state[slots], state[values]
        if (s.shape != self.slots.shape or s.dtype != self.slots.dtype or
                v.shape[1:] != self.values.shape[1:] or v.dtype != self.values.dtype or
                not 1 <= len(v) <= len(s)+1 or not bool(torch.isfinite(v).all()) or
                bool(v[0].any()) or bool(((s < 0) | (s >= len(v)) | ((s == 0) & ~settled)).any())):
            raise ValueError('invalid birth witness checkpoint')
        if self.values.shape != v.shape:
            self.values = self.values.new_empty(v.shape)


def configure(store, critic, session):
    if 'store' not in critic.names:
        return
    object.__setattr__(store, '_birth_session', session)
    object.__setattr__(store, '_birth_critic', critic)
    if hasattr(store, 'ltm_settled'):
        return
    store.ltm_choose_witness = BirthRows(store, critic.inputs)
    store.register_buffer('ltm_settled', store.slots.new_ones(store.capacity, dtype=torch.bool))
    store.columns = (*store.columns, 'ltm_settled')


@torch.no_grad()
def settle_birth(store, rows, *, used, cost=None, rebate=None):
    ledger = getattr(getattr(getattr(store, '_birth_session', None), 'model', None), 'valuation', None)
    if ledger is not None and ledger.active:
        return
    if (not hasattr(store, 'ltm_settled') or store._birth_session is None
            or not store._birth_critic.training):
        return
    from Language import round_cost
    from LocalLearning import LocalTrainingStep
    cost = round_cost() if cost is None else cost
    rebate = 2 * cost + 1.e-3 if rebate is None else rebate
    # These are already selected structural names, never a similarity shortlist.
    rows = torch.as_tensor(tuple(dict.fromkeys(rows)), device=store.slots.device, dtype=torch.long)
    if not rows.numel():
        return
    session = store._birth_session
    critic = store._birth_critic
    def settle():
        active = ~store.ltm_settled.index_select(0, rows)
        state = store.ltm_choose_witness.index_select(0, rows)
        target = state.new_full(active.shape, cost - rebate if used else cost, dtype=torch.float32)
        if used and hasattr(store, 'episodic_ucs'):
            outcome_cost = store.episodic_ucs.index_select(0, rows)[:, 2]
            target = torch.where(outcome_cost != 0, cost + .9 * outcome_cost, target)
        step = session if session.active else LocalTrainingStep(session.lr)
        device = critic.bias.device
        teach(step, critic, critic.names.index('store'), state.to(device), target.to(device), active.to(device))
        if step is not session:
            step.publish_offline()
        store.ltm_settled.index_fill_(0, rows, True)
    if session.active:
        stage(store, session, settle)
    else:
        from BreakPacket import current
        packet = current()
        if packet is None:
            settle()
        else:
            packet.report_bit(packet.sound().all(), lambda ok: settle() if ok else None)


def attach_mention(owner, site, choices, features, target, value, where, when, stream):
    """Map the resolver's legal menu to resident identity seats at kept close."""
    from TemporaryPools import _as_vec
    from LocalLearning import local
    pool = owner.mtm
    links = pool.bind_links
    resolver = owner.components.reference_close
    entry = pool.entries[target]
    identity = entry.transient if entry.transient is not None else entry.symbol
    if identity is None:
        return
    ids = links.sigma_occ
    batch = len(ids)
    dev = ids.device
    lane = torch.arange(batch, device=dev) == (stream or 0)
    candidates = []
    for key in choices:
        other = pool.entries.get(pool.token_of(key))
        name = None if other is None else (other.transient if other.transient is not None else other.symbol)
        candidates.append(-1 if name is None else name)
    names = ids.new_tensor(candidates + [-1])
    match = (ids[..., 0, None] == names) & (names != -1)
    phi = torch.nn.functional.pad(features, (0, 0, 0, 1))[match.long().argmax(-1)]
    phi = torch.where(match.any(-1, keepdim=True), phi, 0.)
    def vec(x, width):
        return _as_vec(x, width, device=dev, dtype=links.sigma_intension.dtype).expand(batch, -1)
    links.bind_everywhere(resolver.bind_target, lane, torch.as_tensor(identity, device=dev).expand(batch),
        ids.new_full((batch,), pool.reference_ledger._codes.lookup(site.address)),
        vec(value, links.width), vec(where, links.where_wires),
        torch.as_tensor(when if when is not None else 0, device=dev).reshape(-1)[:1].expand(batch),
        phi, match.any(-1), step=local(resolver))


def open_links(carry, links, superposition=None):
    """Extend the loop's existing slot reservation with bounded link proposals."""
    tail, vectors, orders, written, reserved = carry
    b, k = reserved.shape
    if links.batch_size < b:
        links.resize_streams(b)
    valid = links.sigma_ledger[:b] & ~links.sigma_scheduled_delete[:b]
    seats = (links.sigma_occ[:b, :, 1:] == -1).sum(-1)
    ticks = links.sigma_tick[:b, :, 0].clone()
    if superposition is not None and superposition is not links:
        # Explicit host chains can name a live seat. Unseated and retired
        # chains never enter the menu. Keep the latest prototype per seat.
        sup = superposition
        ids = torch.arange(k, device=tail.device)
        match = sup.chain_active[:b, :, None] & (sup.chain_bind_seat[:b, :, None] == ids)
        last, index = torch.where(match, sup.chain_last_tick[:b, :, None], -1).max(1)
        use = valid & (last > ticks)
        proto = sup.chain_features[:b].gather(1, index[..., None].expand_as(vectors))
        vectors = torch.where(use[..., None], proto.to(vectors), vectors)
        ticks = torch.where(use, last, ticks)
        orders = torch.where(use, sup.chain_order[:b].gather(1, index), orders)
    return (tail, vectors, orders, written, reserved, valid.clone(), seats, tail.new_zeros(b, k, k, dtype=torch.float32),
            tail.new_zeros(b, k, k, 14, dtype=witness_dtype()),
            links.sigma_where[:b, :, 0].to(tail).clone(),
            links.sigma_evidence[:b, :, 0].to(tail).clone(), ticks, torch.zeros_like(ticks))


def mention_lag(ticks, hubs):
    """Count newer live mentions. Absolute chain timestamps are not durations."""
    newer = (ticks[:, None, :] > ticks[:, :, None]) & hubs[:, None, :]
    return newer.long().sum(-1) + 1


@torch.no_grad()
def bind_round(carry, scorer, gate, value, where, truth, order, capacity=None, superposition=None, episode=None):
    """One mention per lane, addressed by its reserved fresh slot.

    Compute native containment, compatibility and continuity in the same
    14 positions as ReferenceClose. Unavailable role/time features are zero.
    No replay of the choice or of the candidate scorer at publication.
    """
    tail, vectors, orders, written, reserved, hubs, seats, edges, phi, places, poles, ticks, episodes = carry
    k = reserved.size(1)
    fresh = gate[:, None] & ~reserved & ((~reserved).long().cumsum(-1) == 1)
    eligible = hubs & (orders == order[:, None]) & (seats > 0) & fresh.any(-1, keepdim=True)
    with torch.autocast(value.device.type, enabled=False):
        x, y = value[:, None].float(), vectors.float()
        intersection = torch.minimum(x, y).sum(-1)
        features = torch.stack((intersection / y.sum(-1).clamp_min(1.e-8),
            intersection / x.sum(-1).clamp_min(1.e-8),
            (tail * truth[:, None]).sum(-1).float(), tail.amax(-1).float()), -1)
        location = torch.minimum(places, where[:, None]).sum(-1)
        tick = ticks.amax(1) + 1
        temporal = (features.new_zeros(len(value), k, 3) if superposition is None else
                    superposition.bind_features(value.float(), y, mention_lag(ticks, hubs), orders == order[:, None]))
        features = torch.cat((features, temporal, location[..., None],
            features.new_zeros(len(value), k, 4), (x-y).square().mean(-1, keepdim=True),
            hubs[..., None].float()), -1)
        weights = scorer.prior(features, eligible, fresh)
        if capacity is not None and capacity < k:
            # The fresh slot is the mention's own address. Retain its
            # residual mass and at most capacity-1 antecedents.
            chosen = weights.masked_fill(fresh, torch.inf).topk(capacity, dim=1).indices
            weights = torch.zeros_like(weights).scatter(1, chosen, weights.gather(1, chosen))
            weights = weights / weights.sum(1, keepdim=True).clamp_min(1.e-12)
            eligible = eligible & (weights > 0)
    def write(old, new):
        return torch.where(fresh.reshape(*fresh.shape, *([1]*(old.ndim-2))), new[:, None].to(old), old)
    tail = torch.maximum(tail, weights[..., None].to(tail) * truth[:, None])
    return (tail, write(vectors, value), write(orders, order), written.clone(), reserved | fresh,
            hubs | fresh, seats - eligible.long(), write(edges, weights),
            write(phi, features), write(places, where), write(poles, truth), write(ticks, tick),
            episodes.clone() if episode is None else write(episodes, episode))


@torch.no_grad()
def publish_links(links, carry, scorer, step):
    """Materialize [new mention, hub] into [hub, member] on a sound close."""
    tail, vectors, orders, _, _, _, _, edges, phi, places, poles, ticks, episodes = carry
    b, k = edges.shape[:2]
    def apply():
        links.sync_from_carry(carry[:5])
        object.__setattr__(links, '_scorer', scorer)
        object.__setattr__(links, '_credit_step', step)
        fresh = edges.diagonal(dim1=1, dim2=2) > 0
        links._clear_mask(fresh)
        links.sigma_active[:b].logical_or_(fresh)
        links.sigma_ledger[:b].logical_or_(fresh)
        links.sigma_kind[:b].masked_fill_(fresh, links.KIND_BIND)
        links.sigma_refcount[:b].masked_fill_(fresh, 1)
        links.sigma_order[:b].copy_(torch.where(fresh, orders, links.sigma_order[:b]))
        ids = links.sigma_occ[:b]
        # Private seat namespace, distinct from ledger codes and empty -1.
        keys = -(2**52) - torch.arange(k, device=ids.device)
        ids[..., 0].copy_(torch.where(fresh, keys, ids[..., 0]))
        empty = ids[..., 1:] == -1
        free = empty.long().cumsum(-1)
        use = (edges.transpose(1, 2) > 0) & ~torch.eye(k, device=ids.device, dtype=torch.bool)
        ordinal = use.long().cumsum(-1)
        assign = (free[..., None] == ordinal[:, :, None]) & empty[..., None] & use[:, :, None]
        source = torch.cat((torch.arange(k, device=ids.device)[None, :, None].expand(b, -1, -1),
                            assign.long().argmax(-1)), -1)
        dest = torch.cat((fresh[..., None], assign.any(-1)), -1)
        lane = torch.arange(b, device=ids.device)[:, None, None]
        hub = torch.arange(k, device=ids.device)[None, :, None]
        # A later query that reads an existing hub can settle only
        # members already present before its attachment.
        from Language import round_cost
        cost = round_cost()
        recalled = edges.masked_fill(torch.eye(k, device=ids.device, dtype=torch.bool), 0.)
        routed = recalled.sum(1)
        errors = ((1. - phi[..., 1].float()).clamp(0., 1.) * recalled).sum(1)
        mass = torch.zeros_like(links.sigma_weight)
        weights = links.sigma_weight[:b].float()
        mass[:b] = routed[..., None] * weights / weights.sum(-1, keepdim=True).clamp_min(1.e-12)
        answer = torch.zeros_like(links.sigma_weight)
        answer[:b] = outcome(errors / routed.clamp_min(1.e-12), cost, 2 * cost + .001)[..., None]
        links.settle_links(answer, mass, step=step)
        prior = links.sigma_activations()[:b]
        def put(buf, value):
            mask = dest if buf.ndim == 3 else dest[..., None]
            buf[:b].copy_(torch.where(mask, value.to(buf), buf[:b]))
        put(links.sigma_occ, keys[source])
        put(links.sigma_tick, ticks[lane, source])
        links.link_pending[:b].copy_(dest & (source != hub))
        put(links.link_episode, episodes[lane, source])
        put(links.sigma_weight, edges[lane, source, hub])
        put(links.sigma_intension, vectors[lane, source])
        put(links.sigma_where, places[lane, source])
        put(links.sigma_evidence, poles[lane, source])
        rejected = edges.masked_fill(torch.eye(k, device=ids.device, dtype=torch.bool), -1).argmax(-1)
        witness = torch.where(source == hub, rejected[lane, source], hub)
        put(links.link_target_features, phi[lane, source, witness])
        put(links.link_is_fresh, source == hub)
        put(links.link_valid, torch.ones_like(dest))
        # Charge only the added edge for a rise in disputed evidence.
        evidence = torch.where(dest[..., None], poles[lane, source], 0.)
        history = torch.cat((prior[:, :, None], evidence), 2).cummax(2).values
        dispute = history.amin(-1)
        spike = (dispute[..., 1:] - dispute[..., :-1]).clamp(0., 1.)
        # The answer and dispute are evidence for the same choice. Defer
        # the pending edges so neither the scorer nor the witness is taught twice.
        links.link_dispute[:b].copy_(torch.where(links.link_pending[:b], spike, 0.))
    stage(links, step, apply)

@torch.no_grad()
def reservation_error(error):
    """Convert nonnegative output loss to a detached fraction of total cost."""
    raw = error.detach().float().clamp_min(0.)
    return raw / (1. + raw)


@torch.no_grad()
def settle_bind(step, critic, witness, active, error, *, cost, rebate, links=None):
    """Settle a packed choice once, using one price for both levels."""
    labels = error.detach().float().clamp(0., 1.)
    routed = links is not None and hasattr(links, '_scorer')
    if routed:
        n = labels.shape[-1]
        labels = labels.reshape(-1, n)
        pending = links.link_pending[:n]
        episode = links.link_episode[:n].clamp(0, len(labels) - 1)
        lane = torch.arange(n, device=labels.device)[:, None, None]
        address = episode * n + lane
        spike = torch.where(pending, links.link_dispute[:n], 0.)
        dispute = labels.new_zeros(labels.numel()).scatter_reduce(
            0, address.flatten(), spike.flatten(), 'amax').view_as(labels)
        labels = torch.maximum(labels, dispute)
    inner = outcome(labels, 0., rebate)
    target = option_cost(inner.flatten(), cost)
    teach(step, critic, critic.names.index('bind'), witness.detach(), target, active)
    if routed:
        mass = (links.sigma_weight[:n] * pending).sum(-1)
        links.route(mass, inner[episode, lane], cost=cost, rebate=rebate,
                    step=step, pending=True, settled=True)
