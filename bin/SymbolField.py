"""The shared predictor read when a composed symbol enters working memory."""
from typing import NamedTuple

import torch
from Expectation import ActivationPredictor, gain_field, symbol_activations, SymbolRead


class ProcessFocus(NamedTuple):
    units: torch.Tensor
    bound: torch.Tensor
    subject: torch.Tensor
    verb: torch.Tensor
    root: torch.Tensor
    addressed: torch.Tensor


def _anticipate_core(owner, source_lanes, values, orders, identities,
                     bank_keys=None, bank_addresses=None, bank_orders=None, application=None):
    """Predict next-step bank activations without mutating host trial state."""
    if bank_keys is None:
        bank_keys = owner._bank_keys
    if bank_addresses is None:
        bank_addresses = owner._bank_addresses
    if bank_orders is None:
        bank_orders = owner._bank_orders
    keys = bank_keys.to(values)[None].expand(len(values), -1, -1)
    occupied = values.ne(0).any(-1)
    context = ActivationPredictor.context_by_order(values, occupied, orders, owner._bank_order_count)
    source = symbol_activations(keys, values, occupied, source_lanes,
        identities=identities, bank_ids=bank_addresses,
        key_orders=bank_orders, value_orders=orders)
    bound = None
    forecast_source = source
    if application is not None:
        illumination, bound, subject = application.units, application.bound, application.subject
        batch = torch.arange(len(subject), device=values.device)
        # The observed bank still includes the VP. In the selected
        # participant's order-zero forecast, the verb can act only through
        # its process units, including when the verb itself has a bank key.
        at = (batch, subject)
        noun = symbol_activations(keys, values[at][:, None], occupied[at][:, None],
            source_lanes[at][:, None], identities=identities[at][:, None],
            bank_ids=bank_addresses, key_orders=bank_orders, value_orders=orders[at][:, None])
        forecast_source = torch.where((bound[:, None] & (bank_orders == 0))[..., None], noun, source)
        operand = torch.cat((torch.zeros_like(values[at]), values[at]), -1)
        zero = torch.where(bound[:, None], operand, context[:, 0])
        context = torch.cat((zero[:, None], context[:, 1:]), 1)
    inputs = owner._prediction_inputs((keys, context, forecast_source), orders=bank_orders)
    if application is None:
        logits = owner._inter_predictor(*inputs)
    else:
        logits = owner._inter_predictor(*inputs, bound=bound, illumination=illumination,
                                        addressed=application.addressed)
    return keys, logits, context, source, occupied


def _arrive_core(keys, logits, values, orders, identities, rows, lanes,
                 bank_addresses, bank_orders, strength, epsilon, saturation):
    """Score observed arrivals against anticipated logits as pure tensors."""
    present = values.ne(0).any(-1)
    occupied = present & rows[:, None]
    observed = symbol_activations(keys, values, occupied, lanes,
        identities=identities, bank_ids=bank_addresses,
        key_orders=bank_orders, value_orders=orders)
    source_lanes = (torch.stack((present.to(values), torch.zeros_like(present).to(values)), -1)
                    if lanes is None else lanes.detach().clone())
    expected = logits.sigmoid()
    field = gain_field(observed, expected, strength=strength,
        attention=rows[:, None], epsilon=epsilon, saturation=saturation)
    loss = torch.where(rows, (observed - expected).square().mean((1, 2)), 0.)
    return source_lanes, loss, observed, expected, field.excess, field.omission, field.content, field.gain


def _read_core(keys, logits, source, values, occupied, ids, orders,
               addresses, bank_orders, incoming_ids, incoming_lanes, incoming_rows):
    """Compute factual activation masks and gain inputs as pure tensors."""
    known = symbol_activations(keys, values, occupied,
        identities=ids, bank_ids=addresses,
        key_orders=bank_orders, value_orders=orders)[..., 0] > 0
    actual = source.detach().clone()
    if incoming_ids is not None:
        matches = (incoming_ids[:, None] == addresses[None]) & (addresses[None] >= 0)
        matches &= incoming_rows[:, None]
        actual = torch.maximum(actual, matches[..., None].to(actual) * incoming_lanes[:, None].detach())
        known = known | matches
    return logits.detach().sigmoid(), actual, known


class SymbolField:
    """A trial-local activation view; the native identity buffer is immutable.

    Predictions precede a word's composition. The resulting symbols, including
    higher orders, are scored on the same bank and receive scalar activation
    gains. Trial losses are consumed at the sentence boundary exactly once.
    """
    def __init__(self, owner, *, strength, epsilon, saturation, _regions=None):
        self.owner = owner
        self.strength, self.epsilon, self.saturation = strength, epsilon, saturation
        self._regions = _regions
        self.losses, self.reports = [], []
        self.loss_turns = []
        self.pending = None
        self.source_lanes = None
        self.before = None
        self.process_state = ()

    def receipt_columns(self, loss):
        """Shapes of the cost and report produced by one arriving word."""
        if self.owner is None or not self.owner.expectation_enabled or not len(self.owner._bank_keys):
            return [], []
        orders = self.owner._bank_orders
        evidence = loss.new_zeros(len(loss), len(orders), 2)
        report = dict(observed=evidence, expected=evidence, excess=evidence, omission=evidence,
                      orders=orders, content=evidence, gain=evidence[..., 0])
        return [loss], [report]

    def focus_process(self, state, language, *, previous=(), written=None):
        """Present the VP and retain its illumination and the pending NP address.

        The returned tensors belong to this traversal. A competing trial can
        hold a different illumination over the same intact STM tree.
        """
        from TreeRead import prediction_operands
        if self.owner is None or not self.owner.expectation_enabled or not len(self.owner._bank_keys):
            return None
        operands = prediction_operands(language, state)
        if operands is None:
            return None
        verb, bound, subject, root, addressed = operands
        rows = torch.arange(len(verb), device=verb.device)
        reuse = None
        if previous:
            same_cue = (root >= 0) & (verb == previous.verb) & (root == previous.root)
            binding = bound & ~previous.bound
            reuse = same_cue & (binding | (bound & previous.bound & (subject == previous.subject))
                                | (~bound & ~previous.bound))
            if written is not None:
                reuse = reuse & (~written | binding)
        if reuse is not None and not torch.compiler.is_compiling() and verb.device.type == 'cpu':
            if bool(reuse.all()):
                return ProcessFocus(previous.units, bound, subject, verb, root, addressed)
        cue = state[0][rows, verb].detach()
        store = self.owner._ltm_store
        start = None if store is None else store.when_start
        if start is not None:
            from RowTime import how_far_back, present_stamp
            age = how_far_back(present_stamp(store).to(cue), cue[..., start:start+4])
            from architecture import WHERE_WIRES
            # A marked operator selects a reusable process by its content.
            # Its spelling's position and timestamp belong to the occurrence;
            # an operand still carries its complete spatial and temporal state.
            where = start - WHERE_WIRES
            content = torch.cat((cue[..., :where], torch.zeros_like(cue[..., where:start+4]),
                                 cue[..., start+4:]), -1)
            relative = torch.cat((cue[..., :start], age, cue[..., start+4:]), -1)
            cue = torch.where(addressed[:, None], torch.nn.functional.normalize(content), relative)
        if reuse is not None:
            # A tree rotation may expose a different clause on some streams.
            # Only those streams may supply fresh VP evidence to this round.
            cue = torch.where(reuse[:, None], 0., cue)
        units = self.owner.word_predictor.illuminate(cue)
        if reuse is not None:
            units = torch.where(reuse[:, None], previous.units, units)
        return ProcessFocus(units, bound, subject, verb, root, addressed)

    def anticipate(self, state, *, language=None, application=None):
        if self.owner is None or not self.owner.expectation_enabled or not len(self.owner._bank_keys):
            self.pending = None
            return
        values = state[0]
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
        if language is not None and application is None:
            application = self.focus_process(state, language, previous=self.process_state)
        keys, logits, context, source, occupied = fn(
            self.owner, lanes, values, state[2], state[4], bk, ba, bo, application)
        self.pending = keys, logits, context, source
        self.before = (values.detach().clone(), occupied.detach().clone(),
                       state[4].detach().clone(), state[2].detach().clone())

    def arrive(self, state, rows, *, lanes=None):
        if self.pending is None:
            return state
        keys, logits, _, _ = self.pending
        values, _, orders, _, identities = state[:5]
        regions = None if torch.compiler.is_compiling() else self._regions
        ba = self.owner._bank_addresses.detach()
        bo = self.owner._bank_orders.detach()
        if regions:
            for _t, _d in ((keys, 1), (logits, 1), (ba, 0), (bo, 0)):
                if torch.is_tensor(_t) and _t.ndim > _d and _t.shape[_d] >= 2:
                    torch._dynamo.maybe_mark_dynamic(_t, _d)
        fn = regions['symbol_field_arrive'] if regions else _arrive_core
        source_lanes, loss, observed, expected, excess, omission, content, gain = fn(
            keys, logits, values, orders, identities, rows, lanes,
            ba, bo,
            self.strength, self.epsilon, self.saturation)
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
        values, occupied, ids, orders = self.before
        addresses = self.owner._bank_addresses
        regions = None if torch.compiler.is_compiling() else self._regions
        ba = addresses.detach()
        bo = self.owner._bank_orders.detach()
        if regions:
            for _t, _d in ((keys, 1), (logits, 1), (ba, 0), (bo, 0)):
                if torch.is_tensor(_t) and _t.ndim > _d and _t.shape[_d] >= 2:
                    torch._dynamo.maybe_mark_dynamic(_t, _d)
        fn = regions['symbol_field_read'] if regions else _read_core
        expected, actual, known = fn(
            keys, logits, source, values, occupied, ids, orders,
            ba, bo, incoming_ids, incoming_lanes, incoming_rows)
        return SymbolRead(keys, expected, self.strength,
                          self.epsilon, self.saturation, addresses, actual, known, self.owner._bank_orders)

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


def opening_transition_loss(predictor, previous, current, present):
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
    logits = predictor.sequence_logits(before)
    # Score each pole independently, including conflicting evidence.
    loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, after, reduction='none')
    return (loss * valid[None, :, None]).sum((1, 2)) / (2 * valid.sum().clamp_min(1)), active


def replay_transitions(owner, store, batch_size):
    """Teach next-symbol expectation from explicitly linked retained M0s.

    A retained extension can light several symbols and both lanes of one
    symbol. An addressed symbol also contributes its signed row trust.
    A sampled link also reads its source occurrence's preceding linked
    field, when one survives. Physical slot order has no temporal meaning.
    """
    from Memory import OCCURRENCE, SYMBOL
    if store is None or owner is None or not owner.expectation_enabled or not len(owner._bank_keys):
        return None
    transitions = store.parts.transition_rows()
    links = sorted(transitions)
    if not links or batch_size < 1:
        return None
    if len(links) > batch_size:
        links = [links[i] for i in torch.randperm(len(links), device='cpu')[:batch_size].tolist()]
    pairs = []
    predecessors = []
    for left, right in store.parts.reference_pairs(links).values():
        before, after = store.index_of_row(left[1]), store.index_of_row(right[1])
        if before is not None and after is not None:
            incoming = transitions.intersection(store.parts.rows_referencing(OCCURRENCE, left[1]))
            prior = [row for origin, destination in store.parts.reference_pairs(sorted(incoming)).values()
                     if destination == left and (row := store.index_of_row(origin[1])) is not None]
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
        signed = torch.cat((store.trust[rows, None], store.episodic_values[rows]), -1).to(bank)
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
    forecast = owner.predict_sequence(source, 1,
        fallback=point if point.shape[-1] == owner.concept_dim else None,
        stamp=store.time.index_select(0, before).to(bank.device), previous=previous)[:, 0]
    valid = target.ne(0).any(dim=(1, 2))
    if point.shape[-1] != owner.concept_dim:
        valid = valid & source.ne(0).any(dim=(1, 2))
    error = (forecast - target).square().mean(dim=(1, 2))
    return (error * valid).sum() / valid.sum().clamp_min(1)
