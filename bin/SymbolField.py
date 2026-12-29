"""The shared predictor read when a composed symbol enters working memory."""

import torch
from Expectation import ActivationPredictor, gain_field, symbol_activations, SymbolRead


def _anticipate_core(owner, source_lanes, values, orders, identities,
                     bank_keys=None, bank_addresses=None, bank_orders=None, sparse=False, command_rows=None):
    """Predict next-step bank activations without mutating host trial state."""
    if bank_keys is None:
        bank_keys = owner._bank_keys
    if bank_addresses is None:
        bank_addresses = owner._bank_addresses
    if bank_orders is None:
        bank_orders = owner._bank_orders
    keys = bank_keys.to(values)[None].expand(len(values), -1, -1)
    occupied = values.ne(0).any(-1)
    if sparse and command_rows is not None:
        # The scheduled word or rule is the only consumer. Keep failed
        # attempts in policy history without searching their STM slots.
        occupied = occupied & command_rows[:, None]
    context = ActivationPredictor.context_by_order(values, occupied, orders, owner._bank_order_count)
    source, known = symbol_activations(keys, values, occupied, source_lanes, with_known=True, sparse=sparse,
        identities=identities, bank_ids=bank_addresses,
        key_orders=bank_orders, value_orders=orders)
    inputs = owner._prediction_inputs((keys, context, source), orders=bank_orders)
    # With the fixed schedule every round evaluates the bank, including
    # idle lanes. The predictor owns no mutable state and its inputs are
    # detached snapshots. Retain those, not one hidden vector per key
    # per round. Captured callers leave rematerialization to the compiler.
    if (torch.is_grad_enabled() and not torch.compiler.is_compiling()
            and keys.shape[0] * keys.shape[1] >= 4096):
        from torch.utils.checkpoint import checkpoint
        logits = checkpoint(owner._inter_predictor, *inputs, use_reentrant=False,
                            preserve_rng_state=False)
    else:
        logits = owner._inter_predictor(*inputs)
    return keys, logits, context, source, known


def _arrive_core(keys, logits, values, orders, identities, rows, lanes,
                 bank_addresses, bank_orders, strength, epsilon, saturation, opening="everything", sparse=False):
    """Score observed arrivals against anticipated logits as pure tensors."""
    present = values.ne(0).any(-1)
    occupied = present & rows[:, None]
    observed = symbol_activations(keys, values, occupied, lanes, sparse=sparse,
        identities=identities, bank_ids=bank_addresses,
        key_orders=bank_orders, value_orders=orders)
    source_lanes = (torch.stack((present.to(values), torch.zeros_like(present).to(values)), -1)
                    if lanes is None else lanes.detach().clone())
    expected = logits.sigmoid()
    attention = rows[:, None]
    if opening == 'nothing':
        attention = torch.zeros_like(attention)
    elif opening == 'percepts':
        attention = attention * observed.amax(-1)
    field = gain_field(observed, expected, strength=strength,
        attention=attention, epsilon=epsilon, saturation=saturation)
    loss = ((observed - expected).square() * attention[..., None]).mean((1, 2))
    reported = expected if opening == 'everything' else field.expected
    return source_lanes, loss, observed, reported, field.excess, field.omission, field.content, field.gain


def _read_core(logits, source, known, addresses, incoming_ids, incoming_lanes, incoming_rows):
    """Use the same identity resolution that supplied anticipation."""
    actual = source.detach().clone()
    if incoming_ids is not None:
        matches = (incoming_ids[:, None] == addresses[None]) & (addresses[None] >= 0)
        matches &= incoming_rows[:, None]
        actual = torch.maximum(actual, matches[..., None].to(actual) * incoming_lanes[:, None].detach())
        known = known | matches
    return logits.detach().sigmoid(), actual, known


def _state_orders(state):
    """The order of each entry: a tree's is derived from its seats and
    operators, and a stack view (:meth:`ParseFrontier.stack_view`) holds it."""
    from Memory import ParseFrontier
    return state[2] if len(state) <= ParseFrontier.REFS else ParseFrontier.orders(state)


class SymbolField:
    """A trial-local activation view; the native identity buffer is immutable.

    Predictions precede a word's composition. The resulting symbols, including
    higher orders, are scored on the same bank and receive scalar activation
    gains. Trial losses are consumed at the sentence boundary exactly once.
    """
    def __init__(self, owner, *, strength, epsilon, saturation, _regions=None, sparse=False):
        self.sparse = sparse
        self.owner = owner
        self.strength, self.epsilon, self.saturation = strength, epsilon, saturation
        self._regions = _regions
        self.losses, self.reports = [], []
        self.loss_turns = []
        self.pending = None
        self.source_lanes = None
        self.known = None
        self.everything()

    def everything(self):
        """Open every candidate for a noun, including identities outside the current bank."""
        self.opening = 'everything'

    def nothing(self):
        """Close every candidate even when an input or a learned prior is present."""
        self.opening = 'nothing'

    def from_percepts(self):
        """Use the stronger observed evidence lane as each candidate's eligibility."""
        self.opening = 'percepts'

    def receipt_columns(self, loss):
        """Shapes of the cost and report produced by one arriving word."""
        if self.owner is None or not self.owner.expectation_enabled or not len(self.owner._bank_keys):
            return [], []
        orders = self.owner._bank_orders
        evidence = loss.new_zeros(len(loss), len(orders), 2)
        report = dict(observed=evidence, expected=evidence, excess=evidence, omission=evidence,
                      orders=orders, content=evidence, gain=evidence[..., 0])
        return [loss], [report]

    def anticipate(self, state, *, language=None, command_rows=None):
        if self.owner is None or not self.owner.expectation_enabled or not len(self.owner._bank_keys):
            self.pending = None
            return
        values, orders = state[0], _state_orders(state)
        if self.opening == 'nothing':
            keys = self.owner._bank_keys.detach().to(values)[None].expand(len(values), -1, -1)
            source = values.new_zeros(*keys.shape[:2], 2)
            logits = torch.full_like(source, torch.finfo(values.dtype).min)
            context = values.new_zeros(len(values), self.owner._bank_order_count, 2 * values.shape[-1])
            self.pending = keys, logits, context, source
            self.known = symbol_activations(keys, values, values.ne(0).any(-1),
                identities=state[4], bank_ids=self.owner._bank_addresses,
                key_orders=self.owner._bank_orders, value_orders=orders, sparse=self.sparse)[..., 0] > 0
            return
        lanes = self.source_lanes
        if lanes is None:
            occupied = values.ne(0).any(-1)
            lanes = torch.stack((occupied.to(values), torch.zeros_like(occupied).to(values)), -1)
        regions = None if torch.compiler.is_compiling() else self._regions
        bk = self.owner._bank_keys.detach()
        ba = self.owner._bank_addresses.detach()
        bo = self.owner._bank_orders.detach()
        if regions:
            for _t in (bk, ba, bo):
                if torch.is_tensor(_t) and _t.ndim >= 1 and _t.shape[0] >= 2:
                    torch._dynamo.maybe_mark_dynamic(_t, 0)
        fn = regions['symbol_field_anticipate'] if regions else _anticipate_core
        keys, logits, context, source, self.known = fn(
            self.owner, lanes, values, orders, state[4], bk, ba, bo, self.sparse, command_rows if self.sparse else None)
        self.pending = keys, logits, context, source

    def arrive(self, state, rows, *, lanes=None):
        if self.pending is None:
            return state
        keys, logits, _, _ = self.pending
        values, orders, identities = state[0], _state_orders(state), state[4]
        regions = None if torch.compiler.is_compiling() else self._regions
        ba = self.owner._bank_addresses.detach()
        bo = self.owner._bank_orders.detach()
        if regions:
            # Both consumers in _arrive_core use detached observations.
            # Do this before Dynamo guards on the producer's grad mode.
            if lanes is not None:
                lanes = lanes.detach()
            for _t, _d in ((keys, 1), (logits, 1), (ba, 0), (bo, 0)):
                if torch.is_tensor(_t) and _t.ndim > _d and _t.shape[_d] >= 2:
                    torch._dynamo.maybe_mark_dynamic(_t, _d)
        fn = regions['symbol_field_arrive'] if regions else _arrive_core
        source_lanes, loss, observed, expected, excess, omission, content, gain = fn(
            keys, logits, values, orders, identities, rows, lanes,
            ba, bo,
            self.strength, self.epsilon, self.saturation, self.opening, self.sparse)
        self.source_lanes = source_lanes
        self.record_costs([loss], rows)
        # Content is read through SymbolRead at the consumer. The STM holds
        # raw identities and original projection coefficients, so repeated
        # reads cannot compound a gain or re-identify dimmed coordinates.
        self.reports.append(dict(observed=observed.detach(), expected=expected.detach(),
                                excess=excess.detach(), omission=omission.detach(),
                                orders=self.owner._bank_orders.detach(),
                                content=content.detach(), gain=gain.detach()))
        return state

    def read(self, *, incoming_ids=None, incoming_lanes=None, incoming_rows=None):
        if self.pending is None:
            return None
        keys, logits, _, source = self.pending
        addresses = self.owner._bank_addresses.detach()
        regions = None if torch.compiler.is_compiling() else self._regions
        if regions:
            for tensor, dim in ((logits, 1), (source, 1), (self.known, 1), (addresses, 0)):
                if tensor.shape[dim] >= 2:
                    torch._dynamo.maybe_mark_dynamic(tensor, dim)
        fn = regions['symbol_field_read'] if regions else _read_core
        expected, actual, known = fn(logits, source, self.known, addresses,
                                     incoming_ids, incoming_lanes, incoming_rows)
        eligibility = None
        if self.opening == 'nothing':
            eligibility = False
            expected = torch.zeros_like(expected)
        elif self.opening == 'percepts':
            eligibility = actual.amax(-1)
            expected = expected * (eligibility > 0)[..., None]
        return SymbolRead(keys, expected, self.strength,
                          self.epsilon, self.saturation, addresses, actual, known, self.owner._bank_orders, eligibility)

    def record_costs(self, costs, rows):
        """Count a turn once when any stream interpreted, including in a padded trace."""
        self.losses.extend(costs)
        self.loss_turns.extend([rows.any()] * len(costs))

    def loss(self):
        if not self.losses:
            return None
        active = torch.stack(self.loss_turns)
        losses = torch.stack(self.losses)
        return torch.where(active[:, None], losses, 0.).sum(0) / active.sum().clamp_min(1)


@torch.no_grad()
def opening_symbol_reading(space, concepts):
    """Read opening concept lanes through the symbols' Pi at their native seats.

    A principal-only table already has the delay's layout. For symbols
    covering other concepts, use the same two-lane product as publication.
    The delay belongs to cognition and stays in concept coordinates.
    """
    from Layers import thing_lanes
    store = space._concept_allocator.layer(0)
    if not store.symbol_table.covered:
        return concepts.detach()
    rows = torch.arange(len(concepts), device=concepts.device)
    view = store.seated_symbols(rows)
    seats = rows.new_tensor([symbol for _, symbol in view._things])
    return torch.zeros_like(concepts).index_copy_(0, seats, thing_lanes(view, concepts))


def opening_transition_loss(predictor, previous, current, present, *, prior=None):
    """Teach the shared predictor successive perceived fields at native symbol addresses.

    The symbol readings are indexed by native seat, while the predictor is indexed by
    bank position. Padding and the first opening after a reset have no pair.
    """
    if predictor is None or not predictor.expectation_enabled or not len(predictor._bank_keys):
        return None
    seats = predictor._bank_addresses
    valid = (seats >= 0) & (seats < len(current))
    index = seats.clamp(0, len(current) - 1)
    def reading(field):
        return (field.detach().index_select(0, index).transpose(0, 1)
                * valid[None, :, None]).clamp(0., 1.)
    before, after = reading(previous), reading(current)
    active = present & before.ne(0).any((1, 2)) & after.ne(0).any((1, 2))
    prior_reading = None if prior is None else reading(prior)
    logits = predictor.sequence_logits(before, previous=prior_reading)
    # Score each pole independently, including conflicting evidence.
    loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, after, reduction='none')
    return (loss * valid[None, :, None]).sum((1, 2)) / (2 * valid.sum().clamp_min(1)), active


def replay_transitions(owner, store, batch_size, *, step=None):
    """Teach next-symbol expectation from explicitly linked retained M0s.

    A retained extension can light several symbols and both lanes of one
    symbol. An addressed symbol also contributes its signed row trust.
    A sampled link also reads its source occurrence's preceding linked
    field, when one survives. Physical slot order has no temporal meaning.
    """
    from Memory import SYMBOL
    if store is None or owner is None or not owner.expectation_enabled or not len(owner._bank_keys):
        return None
    links = sorted(store.parts.transition_rows())
    if not links or batch_size < 1:
        return None
    if len(links) > batch_size:
        links = [links[i] for i in torch.randperm(len(links), device='cpu')[:batch_size].tolist()]
    pairs = []
    predecessors = []
    for left, right in store.parts.reference_pairs(links).values():
        before, after = store.index_of_row(left[1]), store.index_of_row(right[1])
        if before is not None and after is not None:
            prior = [row for origin, _ in store.parts.reference_pairs(store.parts.transitions_into(left)).values()
                     if (row := store.index_of_row(origin[1])) is not None]
            # Several histories can lead to the same occurrence. Sample one per
            # replay, retaining the original sampling weight of the outgoing link.
            if len(prior) > 1:
                prior = [prior[torch.randint(len(prior), (), device='cpu').item()]]
            predecessors.append(prior[0] if prior else -1)
            pairs.append((before, after))
    if not pairs:
        return None
    before, after = store.row_names.new_tensor(pairs).T
    bank = owner._bank_keys
    def reading(rows):
        tag, referent = store.referent[rows].unbind(-1)
        ids = torch.cat((torch.where(tag == SYMBOL, referent, -1)[:, None],
                         store.episodic_concepts[rows]), -1).to(bank.device)
        trust = store.trust[rows, None]
        extension = store.episodic_values[rows].clamp(min=-trust.abs(), max=trust.abs())
        signed = torch.cat((trust, extension), -1).to(bank)
        sorted_ids, permutation = owner._bank_ids.sort()
        col = torch.searchsorted(sorted_ids, ids).clamp_max(len(sorted_ids) - 1)
        known = (ids >= 0) & (sorted_ids[col] == ids)
        lanes = torch.stack((signed.relu(), (-signed).relu()), -1) * known[..., None]
        seat = permutation[col][..., None].expand_as(lanes)
        return bank.new_zeros(len(pairs), len(bank), 2).scatter_reduce(1, seat, lanes, 'amax')

    source, target = reading(before), reading(after)
    prior_rows = before.new_tensor(predecessors)
    previous = reading(prior_rows.clamp_min(0)) * (prior_rows >= 0).to(bank.device)[:, None, None]
    point = store.slots[before].detach().to(bank)
    fallback = point if point.shape[-1] == owner.concept_dim else None
    valid = target.ne(0).any(dim=(1, 2))
    if point.shape[-1] != owner.concept_dim:
        valid = valid & source.ne(0).any(dim=(1, 2))
    if step is None:
        forecast = owner.predict_sequence(source, 1, fallback=fallback, previous=previous)[:, 0]
    else:
        forecast = owner.sequence_logits(source, fallback=fallback, previous=previous,
            credit=(target, step.expectation, valid)).sigmoid()
    error = (forecast - target).square().mean(dim=(1, 2))
    return (error * valid).sum() / valid.sum().clamp_min(1)
