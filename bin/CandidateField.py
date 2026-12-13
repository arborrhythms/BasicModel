"""Order-zero candidate activations over unnamed sensory rows.

The two observations are carried in dense Sigma coordinates, never as
form IDs, output bytes or a newly allocated sparse concept. The inverse
uses the same receptive fields as the read.
"""
import torch
from ConceptEvidence import coincidence, colocate, mux, placement, simultaneous
from torch.nn import functional as F


def read(owner, present=None):
    sigma = owner.order_zero
    count = len(owner.basic_percepts.index)
    current, previous = owner._delay_state('percept')
    values = torch.stack((current[:count], previous[:count]), 2)
    columns = torch.arange(count, device=values.device)
    # Each column has its own initial scale. Represent one unit of
    # evidence by a unit vector, regardless of its percept address.
    weights = sigma.candidate_weight[:, :count]
    scale = weights.norm(dim=0).clamp_min(1e-8)
    if present is not None:
        rows = present.row_tensor
        if rows is None:
            rows = columns.new_tensor([key[1] for key in present.keys])
        now = current.new_zeros(count, *current.shape[1:])
        if present.values.shape[2]:
            now = now.index_copy(0, rows.long(), present.values.amax(2).to(now))
        values = torch.stack((now, current[:count]), 2)
    return sigma.candidate_rows(values / scale[:, None, None, None], columns).permute(1, 2, 0, 3)


def reverse(sigma, drive, count, *, support=None):
    """Tied projection into the native basis, preserving the magnitude of a stroke."""
    weights = F.normalize(sigma.candidate_weight[:, :count], dim=0)
    strength = drive[..., 0] - drive[..., 1]
    # Solve in the same basis used at the opening. A transpose alone
    # counts interference between receptive fields as percept activity.
    from SigmaPi4 import cgls_solve_free
    return cgls_solve_free(lambda x: F.linear(x, weights),
                           lambda y: F.linear(y, weights.T), strength,
                           steps=min(16, weights.shape[0]), x_mask=support).movedim(-1, 0)


def readings(sigma, perception):
    """Dense candidates per reading [candidate, stream, occurrence, lane]."""
    values = perception.values
    rows = perception.row_tensor
    if rows is None:
        rows = torch.tensor([key[1] for key in perception.keys], device=values.device, dtype=torch.long)
    columns = rows.long()
    scale = sigma.candidate_weight.index_select(1, columns.clamp_min(0)).norm(dim=0).clamp_min(1e-8)
    return sigma.candidate_rows(values / scale[:, None, None, None], columns)


def order_fields(owner, values, *, field=None, bands=None):
    """Read anonymous seats without borrowing sparse inventory addresses.

    Each source order has its own fixed local extension. Its candidate
    Sigma rows have one principal each. As for permanent seats, first
    weight the conceptual coordinates by the two activity lanes, then
    read the order's symbol Pi. Only the resulting symbols enter the
    next order. Batch streams are never pooled.
    """
    from Symbols import FieldPi
    store = owner._concept_allocator.layer(0)
    layers = getattr(store, 'field_pi', ())
    lower = owner.order_zero
    levels = [values]
    support = None
    if field is not None:
        from SentenceField import inventory
        if bands is None:
            bands = placement(owner, field, values)
        addresses = inventory(owner, field)
        if addresses.ndim == 1:
            addresses = addresses[:, None].expand(-1, values.shape[1])
        named_codes = owner._field_codes(rows=addresses).transpose(0, 1).to(values)
        named_lanes = field.evidence
        if field.when is not None:
            support = coincidence(field.when)
        if named_lanes.shape[2] != values.shape[2]:
            raise ValueError("candidate readings must align with their timestamps")

    for order, upper in zip(store._order_of_sigma, store.orders):
        if order != lower.candidate_order + 1 or order > len(layers):
            break
        pi = layers[order - 1]
        if not pi.n_candidates or not upper.n_candidates:
            break
        # A signed response contributes to one of the two evidence lanes.
        # The local codebook has no association with names or form IDs.
        signed = levels[-1][..., 0] - levels[-1][..., 1]
        lanes = torch.stack((signed.relu(), (-signed).relu()), -1)
        coordinates = store.sigma_seat_codes(lower).to(lanes)
        if field is not None:
            # Each concept belongs to a single order. Both kinds of seat
            # contribute to the SAME coordinate product before any ascent.
            lo, hi = owner.order_slice(order - 1)
            valid = (addresses >= lo) & (addresses < hi)
            coordinates = torch.cat((coordinates[:, None].expand(-1, values.shape[1], -1),
                                     named_codes), 0)
            lanes = torch.cat((lanes, named_lanes * valid[..., None, None]), 0)
        # Recognize each reading in its own conceptual space first.
        # Only the scalar lanes of identified symbols cross readings.
        pooled = FieldPi.field(coordinates, lanes)
        pooled = mux(pooled, lanes, bands, owner.basic_percepts.width, sensory=order == 1)
        products = FieldPi.product(pooled, pi.candidate_weight)
        if order == 1 and support is not None:
            products = colocate(products, support)
            named_lanes = simultaneous(named_lanes, support)
        raised = upper.candidate_symbols(products, pi)
        levels.append(raised)
        lower = upper
    return tuple(levels)


def compose(owner, values, *, field=None, reading=None):
    """Descend the same Pi routes into the originating candidate seats."""
    store = owner._concept_allocator.layer(0)
    bands = placement(owner, field if reading is None else reading, values)
    levels = order_fields(owner, values, field=field, bands=bands)
    feedback = levels[-1]
    if len(levels) > 1:
        # The last order still contributes a conceptual field. Project
        # its activity through its own coordinates and back to the same
        # seats, without inventing another order or a dummy symbol layer.
        from Symbols import FieldPi
        top = store.orders[len(levels) - 2]
        codes = store.sigma_seat_codes(top).to(feedback).clamp(0, 1)
        signed = feedback[..., 0] - feedback[..., 1]
        lanes = torch.stack((signed.relu(), (-signed).relu()), -1)
        pooled = FieldPi.field(codes, lanes)
        pooled = mux(pooled, lanes, bands, owner.basic_percepts.width)
        response = F.linear(pooled, F.normalize(codes, p=1, dim=1)).movedim(-1, 0)
        gain = top.candidate_gain.to(response).reshape(-1, *([1] * (response.ndim - 1)))
        feedback = feedback * (1 + (response * gain).tanh())
    for at in reversed(range(len(levels) - 1)):
        pi = store.field_pi[at]
        source = owner.order_zero if not at else store.orders[at-1]
        routes = store.sigma_seat_codes(source).to(values) @ pi.candidate_weight.to(values).clamp_min(0).T
        routes = F.normalize(routes, p=1, dim=1)
        upper = store.orders[at]
        symbols = F.linear(feedback.movedim(0, -1), upper.candidate_columns.T.to(feedback)).movedim(-1, 0)
        weighted = symbols * pi.candidate_gain.to(symbols).reshape(-1, *([1] * (symbols.ndim - 1)))
        # Match SparseSigma4's gain law. A broad upper response must
        # not create activity at every lower seat on a silent reading.
        correction = torch.einsum('ij,j...->i...', routes, weighted)
        if at == 0 and field is not None and field.when is not None:
            # Return only corrections from instants inside this reading.
            mask = coincidence(field.when).transpose(1, 2).to(correction)
            # Average signed feedback, including at zero where a newly
            # initialized gain must still receive a gradient.
            correction = torch.einsum('brt,sbtl->sbrl', F.normalize(mask, p=1, dim=2, eps=1.), correction)
        feedback = levels[at] * (1 + correction.tanh())
    return feedback
