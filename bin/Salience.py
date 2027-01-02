"""The salience map: a request over concepts carried down onto every
occurrence of a sentence's percept bank by the ways back of the layers of
the way up (rule 79, §19.121).

The way up is the first Pi (a basic percept's row read from the ``.what`` of
an occurrence, or, a place's row, from its ``.where`` and ``.when``) and
the Sigma of order zero, and above it, at each higher order, the symbols'
Pi, the NotLayer and the kinds' Sigma (:func:`ConceptSpread.structure`).
The way down is the model's way back (:func:`reverse`), the one the
reconstruction takes too (:func:`FieldReverse._reverse_core`):

* the request is over concepts: entry ``r`` is concept row ``r``'s ask, of
  any order;
* above order zero the orders are undone one by one, the top order first
  (:func:`descend_orders`): each row below keeps its own value, plus what the
  order's inverse returns of the difference between each active concept's
  value and what it reads of the rows as they stand: the kinds' Sigma by
  its way back, each column's change given to its lanes, the symbols' Pi by its way back in
  the log domain. A model with no symbols has no symbols' Pi, and the same
  code runs;
* the order-zero Sigma is passed by its way back
  (:meth:`Layers.SelectedSigma.back_rows`) from what each concept of order
  zero is asked, one signed number (its for less against): what each row of the first Pi is asked,
  one signed number for its presence, with no Not (a basic percept has
  nothing against);
* the first Pi's way back: a row's salience at an occurrence is what it is
  asked for times its read of that occurrence, every occurrence the row
  reads: a what's row reads the
  ``.what`` (:func:`BasicPercepts.held_at`), a place's row by the factor the
  way up reads it with (``place_factor``), a where row
  under ``basicFullMatrices`` its places' shares by its weights over the
  where field (:meth:`BasicPercepts.BasicPercepts.where_back`).

What lands on an occurrence is the greatest over the rows, never below zero:
nothing is multiplied across modalities. Nothing here is a parameter of its
own, and nothing is read on the host.

The request carries one more term, read from the field as it stands: each
concept's both, the lesser of its two lanes over the whole field
(:func:`both_of`), asked for. A broad map lights a concept on both lanes; a
map narrowed to one thing lights one.
"""
from dataclasses import dataclass

from RoundTensors import index_range, row_table
import torch

from SigmaPiOperator import DelayedColumns
from HostReads import free


@dataclass(frozen=True)
class SalienceMap:
    events: torch.Tensor                  # [B, occurrences] each occurrence's salience (mean of lanes)
    state: torch.Tensor | None = None     # [B, occurrences, 2] unsigned (for, against) pair
    row_lanes: torch.Tensor | None = None # [R, B, 2] unsigned (for, against) per row
    where_when: torch.Tensor | None = None # [B, WHERE_WIRES + WHEN_WIRES, 2] cognition-inverted event band


def concepts_asked(owner, request, previous=None):
    """Each concept's request with what reaches it from above order zero,
    ``[V, B, 2]``: the request over concepts ``request`` ``[V, B, 2]``
    (entry ``r`` concept row ``r``'s ask, of any order) taken down the
    first stage of :func:`reverse` (:func:`descend_orders`)."""
    return descend_orders(owner, _at_concepts(owner, request), previous=previous)[:, :, 0]


def _at_concepts(owner, request):
    """``request`` ``[V, B, 2]`` at every concept row, one reading, ``[V,
    B, 1, 2]``."""
    V = owner.nVectors
    if len(request) >= V:
        return request[:V, :, None]
    own = request.new_zeros(V, *request.shape[1:])
    own[:min(V, len(request))] = request[:V]
    return own[:, :, None]


def _lower_rows(values, lo, capacity=512):
    """Static chart of lower-order rows. Padding has neither value nor gradient."""
    from Meaning import require_sentence_tensor
    lower = values[:lo]
    active = lower.detach().amax((1, 2, 3)) > 0
    if lo <= capacity:
        ids = index_range(lo, device=values.device)
    else:
        require_sentence_tensor(active.sum() <= capacity, 'FieldPi active row capacity exceeded', OverflowError)
        ids = active.int().topk(capacity, sorted=False).indices.sort().values
        active = active.index_select(0, ids)
        lower = lower.index_select(0, ids)
    return torch.where(active[:, None, None, None], lower, 0.), ids


def inverse_logs(held, delta, valid, log_dtype, tiny=None):
    if tiny is None:
        tiny = 1e-8
    given = (held + delta).to(log_dtype).clamp_min(0.)
    have = held.to(log_dtype) > tiny
    # A missing factor has no log ratio. Route the absolute
    # request and its presence separately (log(1) is zero).
    relative = torch.where(valid & have,
        given.clamp_min(tiny).log() - held.to(log_dtype).clamp_min(tiny).log(), 0.)
    direct = valid & ~have & (given > 0)
    target = torch.where(direct, given.clamp(tiny, 1.).log(), 0.)
    return torch.cat((relative, target, direct.to(log_dtype)), 2)

def updated_lanes(own, routed, log_dtype, tiny=None, ceiling=None):
    """Each factor moved by its share of the log ratio, up to ``ceiling``
    (one without it). A product read near zero has a ratio without bound.
    Its factors rise no further than the greatest product asked for."""
    if tiny is None:
        tiny = 1e-8
    shift, absolute, present = routed.to(log_dtype).chunk(3, 2)
    relative = (own.to(log_dtype).clamp_min(tiny).log() + shift).clamp(-88., 0. if ceiling is None else 12.).exp()
    if ceiling is not None:
        relative = torch.minimum(relative, torch.maximum(ceiling, own).to(relative))
    relative = torch.where(shift == 0, own, relative.to(own))
    direct = torch.where(present != 0, absolute.clamp(-88., 0.).exp(), 0.)
    # A tie keeps the row's own route whole. ``maximum`` halves it,
    # at every order, on each empty row the compiled path visits.
    direct = direct.to(own)
    return torch.where(direct > relative, direct, relative)


def descend_orders(owner, concepts, *, charted=False, previous=None, return_delayed=False, transpose=False, geometry=None, queries=1, learning=None, percept_field=..., compact_learning=False, held=(), original=None):
    """The first stage of :func:`reverse`: the concepts of every order
    ``concepts`` ``[V, B, readings, 2]`` (two lanes each) taken down the
    orders above zero, the top order first, ``[V, B, readings, 2]``. At
    each order the rows below keep their own value, plus what the order's
    inverse returns of the difference between each active concept's value
    and what it reads of those rows as they stand: the Sigma's way back
    (:meth:`Layers.SelectedSigma.back_rows`, the chart undone first where
    ``charted``, each symbol's share the mean of its held symbols'), the change
    of each column's value given to its lanes (for above zero, against
    below), and the symbols' Pi's way back in the log domain
    (:meth:`Layers.SparsePiLDU.back_logs`).
    Where no concept's value differs from its read, every row keeps its
    own value. Every weight it passes keeps its gradient.

    With sentence ``geometry``, input and output are bucketed. Sigma and
    Pi still name physical seats. An unseated source contributes zero.
    When ``return_delayed`` is true, also returns ``delayed_trace``
    ``[V, B, readings, 2]`` holding the inverse contributions targeted at
    delayed concept columns without Python loops or host synchronization."""
    from Layers import EPS_LOG
    store = owner._concept_allocator.layer(0)
    values = torch.where(concepts >= 0, concepts, 0.)
    if not len(values) or not getattr(store, '_thing_columns', False) or not len(store.orders):
        return (values, torch.zeros_like(values)) if return_delayed else values
    if not torch.compiler.is_compiling() and not store.nnz and not any(
            hasattr(layer, 'full_start') for layer in store.orders):
        return (values, torch.zeros_like(values)) if return_delayed else values
    # An independent forecast can switch between GEMV and GEMM when
    # queries are batched. A small change in the residual near a missing
    # Pi factor is amplified by log division. Keep the entire CPU reference
    # descent in one precision, including its gradients and partition sums.
    if (not charted and not held and values.device.type == 'cpu'
            and values.dtype == torch.float32 and torch.is_grad_enabled()
            and not hasattr(store.orders[0], '_graph_matrix')):
        values = values.double()
        if previous is not None:
            previous = previous.double()
    V, B = values.shape[:2]
    if isinstance(queries, bool) or not isinstance(queries, int) or queries < 1 or B % queries != 0:
        raise ValueError('queries must divide the stream batch width')
    B_stream = B // queries
    device = values.device
    N = store.nOutput
    if geometry is None and V != N:
        raise ValueError('the way down reads every concept row of the store')
    has_delayed = True if store.__dict__.get('_delayed_columns') else False
    if previous is not None and queries > 1 and previous.shape[1] == B_stream:
        previous = previous.repeat(1, queries, 1)
    delayed_holder = [previous]
    shared_delay = None

    def _get_delayed():
        if delayed_holder[0] is None and has_delayed:
            delayed = owner.delayed_concepts(index_range(N, device=device), B_stream, device)
            delayed_holder[0] = delayed.repeat(1, queries, 1) if queries > 1 else delayed
        return delayed_holder[0]

    def read_rows(ids, room):
        if geometry is None:
            return values.index_select(0, ids)
        local = geometry.inverse.index_select(0, ids)
        read = values.index_select(0, local.clamp_max(V - 1))
        return torch.where((local < V)[:, None, None, None], read, 0.)

    def columns(ids, delayed):
        if geometry is None:
            return store.column_lanes_of(ids, values, delayed)
        return store._columns_from_rows(ids, values, read_rows, delayed)

    room = store._room
    pi = store.symbol_table.pi
    log_dtype = torch.float32 if values.dtype in (torch.float16, torch.bfloat16) else values.dtype
    # Log-domain floor strictly below low-request Order-0 activations (~3.6e-7)
    # so clamp_min never severs gradients on active Order-0 reads, while
    # remaining safe in fp32 (and using EPS_LOG for upper-order differences).
    # Dynamic Dynamo lifts a Python float at a region boundary to a
    # float64 scalar input. Keep the log floor local to each kernel.
    tiny = None
    compiling = torch.compiler.is_compiling()
    delayed_trace = values.new_zeros(N + 1, *values.shape[1:]) if return_delayed else None
    has_field_pi = hasattr(store, 'field_pi') and hasattr(owner, '_field_pi_columns')
    bands = support = None
    if has_field_pi and not held and (not charted or not store.field_pi[0].activations):
        pf = getattr(owner, '_percept_field', None) if percept_field is ... else percept_field
        expected_span = (B_stream, values.shape[2], 2)
        if (pf is not None and getattr(pf, 'values', None) is not None
                and pf.values.shape[1:3] == (B_stream, values.shape[2])
                and getattr(pf, 'where', None) is not None
                and getattr(pf, 'when', None) is not None
                and pf.where.shape == expected_span
                and pf.when.shape == expected_span):
            from ConceptEvidence import placement, coincidence
            if not store.field_pi[0].activations:
                bands = placement(owner, pf, values)
            support = coincidence(pf.when)
            if queries > 1:
                if bands is not None:
                    native, loc = bands
                    bands = (None if native is None else native.repeat(queries, 1, 1),
                             loc.repeat(queries, 1, 1))
                support = support.repeat(queries, 1, 1)
    if support is not None and store.field_pi[0].activations:
        # An uncharted forecast is indexed by instant. Combine simultaneous
        # requests at the same address once, before the topmost inverse.
        # Never merge independent query streams or observed locations.
        from ConceptEvidence import simultaneous
        values = simultaneous(values, support)
        support = None
    for order, sigma in reversed(list(zip(store._order_of_sigma, store.orders))):
        full = hasattr(sigma, 'full_start')
        if not compiling and not sigma.nnz and not full:
            continue
        layout = sigma._compact_layout(device)
        act_rows = layout['act_out_rows']
        source_range = (getattr(sigma, 'source_range', None)
                        if full and not len(act_rows) and (learning is None or compact_learning) else None)
        if full:
            act_rows = torch.cat((act_rows, sigma.candidate_indices() + sigma.full_start))
            if hasattr(sigma, '_graph_matrix'):
                act_rows = sigma._graph_matrix.op.rows
        if not act_rows.shape[0]:
            continue
        lo = store.order_start(order)
        target_act = read_rows(lo + act_rows, N)
        active_act = sigma.active_targets(target_act)
        if active_act is None:
            continue
        cols = index_range(store.nInput, device=device) if full else layout['act_uniq_owners']
        delayed_cur = (_get_delayed() if (has_delayed and (full or layout['act_has_delayed']))
                       else previous)
        transpose_path = transpose or sigma.uses_lane_routes() or not layout['held_uniq_owners'].shape[0]

        cond_branch = full and compiling and not getattr(sigma, '_inverse_local', False)
        def descend():
            pools = [] if learning is not None else None
            next_values, next_trace = values, delayed_trace
            cached = None
            if (held and source_range is not None and geometry is None and queries == 1
                    and not compiling and not torch.is_grad_enabled() and bands is None):
                # The descent changes the target, never the observation.
                # Use the exact symbol page and sums captured by this ascent.
                cached = held[order - 1]
            if cached is not None:
                lanes_sub = cached.lanes
                if pools is not None:
                    a, b = source_range
                    operands = original[:, a:b].unsqueeze(1).transpose(-1, -2)
                    pools = [None] * (order - 1) + [operands]
            elif full and has_field_pi:
                if geometry is not None:
                    addr = geometry.rows.to(device)[:, None].expand(-1, B)
                    lanes_sub, _ = owner._field_pi_columns(
                        store, values, addr, delayed_cur, target_order=order,
                        bands=bands, support=support, source_range=source_range)
                elif compiling or not free(values):
                    # Bound the code chart to one million elements per stream.
                    # Reserve extra room for wide codes. Narrow codes can
                    # represent a dense lower order within the same budget.
                    width = owner.similarity_codebook.W.shape[-1]
                    capacity = 1 << (max(1, (1 << 20) // width).bit_length() - 1)
                    if width >= 1024:
                        capacity = min(capacity, 256)
                    # A candidate-only bank can consume only the declared
                    # principal interval. Keep its physical column addresses.
                    first, stop = (0, lo) if source_range is None else source_range
                    lower, ids = _lower_rows(values[first:stop], stop - first, capacity)
                    if first:
                        ids = ids + first
                    lanes_sub, _ = owner._field_pi_columns(
                        store, lower, ids[:, None].expand(-1, B), delayed_cur, target_order=order,
                        bands=bands, support=support, pools=pools, source_range=source_range)
                else:
                    nz = (values[:lo].detach().amax(dim=(1, 2, 3)) > 0).nonzero().flatten()
                    if nz.numel():
                        lanes_sub, _ = owner._field_pi_columns(
                            store, values.index_select(0, nz), nz[:, None].expand(-1, B),
                            delayed_cur, target_order=order, bands=bands, support=support, pools=pools, source_range=source_range)
                    else:
                        lanes_sub = store.product_columns(values, read_rows, delayed_cur)
            elif full:
                lanes_sub = store.product_columns(values, read_rows, delayed_cur)
            else:
                lanes_sub = columns(cols, delayed_cur)
            # Each live Pi slot owns one output. Without indexed reads
            # or a delayed return, no other column can receive this VJP.
            products = (pi.slot_output[:pi._slots] if source_range is not None
                        and not compiling and next_trace is None
                        and hasattr(sigma, 'sums_with_routes') else None)
            projected = sigma.back_targets(
                lanes_sub, cols, act_rows, target_act, active_act,
                charted=charted, transpose=transpose_path, log_dtype=log_dtype,
                with_error=learning is not None, products=products,
                **({} if cached is None else dict(held_sums=cached.sums)))
            changed_cols, changed_vals = projected[:2]
            if next_trace is not None and has_delayed:
                d_src = changed_cols - room - 1
                d_mask = (changed_cols > room) & (d_src >= 0) & (d_src < N)
                d_idx = torch.where(d_mask, d_src, N)
                d_vals = torch.where(d_mask.reshape(-1, *([1] * (changed_vals.ndim - 1))),
                                     changed_vals, 0.)
                next_trace = next_trace.index_add(0, d_idx, d_vals.to(next_trace))
            mask = (changed_cols >= 0) & (changed_cols < room)
            mask_cols = mask.reshape(-1, *([1] * (changed_vals.ndim - 1)))
            c_cols = torch.where(mask, changed_cols, store.bias_column())
            c_vals = torch.where(mask_cols, changed_vals, 0.)
            # Reuse `lanes_sub` for columns present in `act_uniq_owners` so `held_sub`
            # shares the exact autograd path with `stand` (avoiding float32 cancellation).
            if cols.shape[0]:
                pos = c_cols if full else torch.searchsorted(cols, c_cols).clamp_max(cols.shape[0] - 1)
                held_sub = lanes_sub.index_select(0, pos)
            else:
                held_sub = columns(c_cols, None)
            if cached is not None and cached.gain is not None:
                # Undo the symbol partition after the Sigma inverse and
                # before absolute Pi requests. Delay and bias are excluded.
                from SigmaPiOperator import ProductState, divider
                gain = cached.gain[:, :, -1:]
                if isinstance(gain, ProductState):
                    # Sigma returns inventory columns in its own order.
                    # Exact zeros identify inactive symbols after the gather.
                    gain = ProductState(gain.gain, gain.bias, mask_cols & (held_sub > 0), gain.divisor)
                    # The inverse is nonlinear. Undo a bounded target, never
                    # exponentiate a signed edit as though it were evidence.
                    target = divider.reverse((held_sub + c_vals).clamp(0., 1.), gain)
                    held_sub = divider.reverse(held_sub, gain)
                    c_vals = target - held_sub
                else:
                    held_sub = divider.reverse(held_sub, gain)
                    c_vals = divider.reverse(c_vals, gain)
            logs_fn = inverse_logs if compiling else getattr(owner, '_compiled_inverse_logs', inverse_logs)
            # Recreate the two clamped log arguments for backward. The
            # inputs keep their original routes and accumulation order.
            if (not compiling and torch.is_grad_enabled() and held_sub.numel() >= (1 << 18)
                    and (held_sub.requires_grad or c_vals.requires_grad)):
                from torch.utils.checkpoint import checkpoint
                logs_sub = checkpoint(inverse_logs, held_sub, c_vals, mask_cols, log_dtype, tiny,
                                      use_reentrant=False, preserve_rng_state=False)
            else:
                logs_sub = logs_fn(held_sub, c_vals, mask_cols, log_dtype, tiny)
            in_rows, moved_sub = pi.back_logs_at(
                torch.where(mask, changed_cols, -1),
                logs_sub,
                transpose=transpose_path,
            )
            logs_sub = logs_sub[:, :, :values.size(2)]
            if in_rows.shape[0]:
                update = updated_lanes if compiling else getattr(owner, '_compiled_updated_lanes', updated_lanes)
                # Hold every share of a request (not charted) to at most one,
                # matching direct and rows_asked_lanes. Reconstruction keeps the exact
                # inverse up to the greatest product asked for: a linear Sigma's
                # values can pass one.
                ceiling = (held_sub + c_vals).detach().amax(0, keepdim=True).clamp_min(1.) if charted else None
                if compiling or geometry is not None:
                    valid = (in_rows >= 0) & (in_rows < room)
                    width = room if geometry is None else V
                    local = (in_rows if geometry is None else
                             geometry.inverse.index_select(0, in_rows.clamp(0, N - 1)))
                    moved_full = values.new_zeros(width + 1, *moved_sub.shape[1:], dtype=log_dtype).index_add(
                        0, torch.where(valid, local, width), moved_sub.to(log_dtype))[:width]
                    own = values[:width]
                    updated = (update(own, moved_full, log_dtype, tiny, ceiling) if charted
                               else updated_lanes(own, moved_full, log_dtype, tiny))
                    next_values = updated if geometry is not None else torch.cat((updated, values[room:]))
                else:
                    own_sub = values.index_select(0, in_rows)
                    upd_sub = (update(own_sub, moved_sub, log_dtype, tiny, ceiling) if charted
                               else updated_lanes(own_sub, moved_sub, log_dtype, tiny))
                    next_values = values.index_put((in_rows,), upd_sub)
            result = (next_values, next_trace) if (return_delayed and has_delayed) else (next_values,)
            if learning is not None:
                if cond_branch:
                    result += (projected[2].detach(), lanes_sub.detach(), logs_sub.detach(), *pools)
                else:
                    result += (projected[2].detach(), lanes_sub.detach(), changed_cols.clone(),
                               logs_sub.detach(), *pools)
            return result

        if cond_branch:
            # Both branches must return one memory layout, whatever layout the request has.
            # Keep constant int64 `changed_cols` outside `torch.cond` so backward's tangent
            # count matches the floating-point outputs returned by the conditional subgraph.
            def changed():
                return tuple(part.contiguous() for part in descend())

            def unchanged():
                kept = (values, delayed_trace) if (return_delayed and has_delayed) else (values,)
                if learning is not None:
                    shape = (len(cols), *values.shape[1:])
                    kept += (torch.zeros_like(target_act), values.new_zeros(shape),
                             values.new_zeros(shape, dtype=log_dtype))
                    if has_field_pi:
                        kept += tuple(values.new_zeros((*values.shape[1:], layer.nInput))
                                      for i, layer in enumerate(store.field_pi) if i < order and layer.nOutput)
                return tuple(part.clone(memory_format=torch.contiguous_format) for part in kept)

            result = torch.cond(active_act.any(), changed, unchanged, ())
        else:
            result = descend()
        if learning is not None:
            # The opening or a matched focused descent supplies detached operands.
            # Keep mutations outside torch.cond and the optimizer outside the graph.
            rest = result[2 if return_delayed and has_delayed else 1:]
            if cond_branch:
                error, inputs, logs, *fields = rest
                changed = sigma.back_columns(device)
            else:
                error, inputs, changed, logs, *fields = rest
            receipt_cols = cols
            if source_range is not None:
                # The candidate Sigma cannot read any other current order.
                # Preserve the column IDs alongside the compact operands.
                a, b = source_range
                receipt_cols = torch.cat((cols[a:b], cols[sigma._bias_column:]))
                # The delay lanes are the same across all orders and
                # readings. Save one bias + delay page per descent.
                if shared_delay is None:
                    shared_delay = inputs[sigma._bias_column:, :, :1].clone()
                inputs = (inputs[a:b].clone(), shared_delay)
            # RF rows use the device-local Oja update, never candidate offsets.
            receipt_rows = act_rows
            if source_range is not None and hasattr(sigma, '_graph_matrix'):
                receipt_rows = act_rows[-sigma.n_candidates:]
                error = error[-sigma.n_candidates:]
            # Only named Pi edges use the original concept values at
            # commit. Do not pin an entire inventory per order per pump.
            saved = values.detach()
            if compact_learning and not compiling and pi._n < len(saved):
                src = pi.entry_input[:pi._n].clamp(0, len(saved)-1)
                saved = (len(saved), saved.index_select(0, src))
            learning.append((owner, order, (receipt_rows, error, receipt_cols, inputs, changed, logs,
                                            saved, fields)))
        values = result[0]
        if return_delayed and has_delayed:
            delayed_trace = result[1]
    if delayed_trace is not None:
        return values.to(concepts), delayed_trace[:N].to(concepts)
    return values.to(concepts)


def rows_asked(sigma, rows, concepts, *, charted=False, known=None, checkpointed=False):
    """What each of ``rows`` (basic percepts) is given, ``[R, ...]``, one
    signed number for its presence, by the order-zero Sigma's way back of
    what each concept of order zero is asked, one number (each for less
    against of ``concepts`` ``[V, ..., 2]``, signed at order zero as at
    every order). A basic percept has presence and nothing against, so there is no Not on
    the way down: a result below zero is a presence asked away from. A row no concept reads is given nothing. The way back is the
    Sigma's own (:meth:`Layers.SelectedSigma.back_rows`); ``charted``, the
    concepts are values the Sigma's chart gave, the signed value's chart
    undone first, as :meth:`Layers.SelectedSigma.reverse` undoes it.
    ``known``: the inputs whose values are given, taken out before the way
    back (:meth:`Layers.SelectedSigma.back_rows`)."""
    if torch.is_tensor(rows):
        if rows.shape[0] == 0:
            return concepts.new_zeros(0, *concepts.shape[1:-1])
    else:
        R = len(rows)
        if not R:
            return concepts.new_zeros(R, *concepts.shape[1:-1])
    n = min(len(concepts), sigma.nOutput)
    if not sigma.negation.scale:
        from Layers import bounded_atanh, EPS_LOG
        sums = concepts.new_zeros(sigma.nOutput, *concepts.shape[1:])
        linear = getattr(sigma, "normalized", False)
        sums[:n] = bounded_atanh(concepts[:n], EPS_LOG) if charted and not linear else concepts[:n]
        asked = sigma.back_presence(sums, rows, known, checkpointed=checkpointed)
        return asked if charted else asked.clamp(-1., 1.)
    every = concepts.new_zeros(sigma.nOutput, *concepts.shape[1:-1])
    if charted and not getattr(sigma, "normalized", False):
        every[:n] = sigma.negation.unchart(concepts[:n], nonlinear=sigma.nonlinear)
    else:
        every[:n] = concepts[:n, ..., 0] - concepts[:n, ..., 1]
    asked = sigma.back_rows(every, rows, known, checkpointed=checkpointed)
    return asked if charted else asked.clamp(-1., 1.)


def rows_asked_lanes(sigma, rows, concepts, *, charted=False, known=None, gate=False):
    """The way down at order zero, also called imagination or
    visualization: what each of ``rows`` (basic percepts) is given on its
    two unsigned lanes ``(for, against)``, ``[R, ..., 2]``, by the Sigma's
    own inverse of what each concept holds on that lane
    (:meth:`Layers.SelectedSigma.back_rows`). ``charted``: the concepts are
    values the Sigma's chart gave, undone first. ``known``: the inputs one
    step back, taken out before the way back. A look's request
    (:func:`salience`) and the loop's ``imagine`` and ``visualize`` take
    this one way down."""
    if torch.is_tensor(rows):
        if rows.shape[0] == 0:
            return concepts.new_zeros(0, *concepts.shape[1:-1], 2)
    else:
        if not len(rows):
            return concepts.new_zeros(0, *concepts.shape[1:-1], 2)
    n = min(len(concepts), sigma.nOutput)
    q = concepts[:n].clamp_min(0.)
    if n < sigma.nOutput:
        q = torch.cat((q, q.new_zeros(sigma.nOutput - n, *q.shape[1:])))
    if charted and sigma.nonlinear:
        from Layers import bounded_atanh, EPS_LOG
        q = bounded_atanh(q, EPS_LOG)
    if not sigma.negation.scale and hasattr(sigma, 'back_rows_lanes'):
        return sigma.back_rows_lanes(q, rows, known, gate=gate).clamp(0., 1.)
    # Each lane goes back by the Sigma's own way back. A basic percept has
    # presence and nothing against, so what is known of the inputs one step
    # back is known on the for lane and is nothing on the other.
    silent = None if known is None else (torch.zeros_like(known[0]), known[1])
    sought, avoided = (sigma.back_rows(q[..., lane], rows, given)
                       for lane, given in enumerate((known, silent)))
    # The Sigma's inverse is square: a concept goes back to its own row,
    # less what the other rows it reads added. Each lane is inverted alone,
    # and a row is as open on a lane as the request on that lane depends on
    # it, whichever way: the sign of a weight is not applied here. The way
    # up applies it, sending the row's presence to the for pile or the
    # against pile of each concept, each capped by the row's lane.
    lanes = torch.stack((sought.abs(), avoided.abs()), -1)
    return lanes.clamp(0., 1.)


def illuminate_motor(stamps, where, mask=None):
    """Illuminate the nearest stamped column of an admitted motor request."""
    # The positive phase encoding gives stamps different norms. A weak
    # copy of a command must still address the same column. Squared
    # distances of unit vectors keep exact matches at zero for write().
    grid = torch.nn.functional.normalize(stamps.float(), dim=-1)
    query = torch.nn.functional.normalize(where.float(), dim=-1)
    distance = (grid - query[:, None]).square().sum(-1)
    if mask is not None:
        distance = distance.masked_fill(~mask, torch.inf)
    return distance.min(1)


def imagine(owner, requests, *, previous=None, present_only=None, charted=True, transpose=False,
            geometry=None, replay=False, learning=None, held=(), original=None):
    """One upper descent for independent queries with a common reading axis.

    Concatenate streams, never occurrences. A motor query may exclude
    delay while a simultaneous percept query uses its own prior field.
    """
    if not requests:
        return ()
    count = len(requests)
    if previous is None:
        previous = (None,) * count
    if present_only is None:
        present_only = (False,) * count
    field = requests[0] if count == 1 else torch.cat(requests, dim=1)
    delay = None
    if getattr(owner, 'percept_delay', False) or any(v is not None for v in previous):
        pieces = []
        for x, prev, now in zip(requests, previous, present_only, strict=True):
            if now and getattr(owner, 'percept_delay', False):
                prev = x.new_zeros(*x.shape[:2], 2)
            pieces.append(prev)
        if any(v is not None for v in pieces):
            if count == 1:
                delay = pieces[0]
            else:
                n, batch = requests[0].shape[:2]
                default = None
                if any(v is None for v in pieces):
                    default = owner.delayed_concepts(index_range(n, device=field.device), batch, field.device)
                    if default is None:
                        default = field.new_zeros(n, batch, 2)
                delay = torch.cat([v if v is not None else default for v in pieces], dim=1)
    if geometry is not None:
        field = geometry.take(field)
    if (learning is None and replay and torch.is_grad_enabled() and not torch.compiler.is_compiling()
            and not free(field) and field.numel() >= (1 << 16)):
        # The packed loop holds the inventory fixed but rotates the active
        # percepts and delay. Replay this round's snapshots, never the next
        # sentence's fields. No learning journal is written by imagine.
        from torch.utils.checkpoint import checkpoint
        from HostReads import checkpoint_context
        percept_field = getattr(owner, '_percept_field', None)
        store = owner._concept_allocator.layer(0)
        if delay is None and store.__dict__.get('_delayed_columns'):
            delay = owner.delayed_concepts(index_range(store.nOutput, device=field.device),
                                           requests[0].shape[1], field.device)
        def project(source, prior):
            return descend_orders(owner, source, charted=charted, previous=prior, queries=count,
                         transpose=transpose, geometry=geometry, percept_field=percept_field)
        down = checkpoint(project, field, delay, use_reentrant=False, preserve_rng_state=False,
                          context_fn=checkpoint_context)
    else:
        down = descend_orders(owner, field, charted=charted, previous=delay, queries=count,
                     transpose=transpose, geometry=geometry, learning=learning,
                     compact_learning=learning is not None and not torch.compiler.is_compiling(),
                     held=held, original=original)
    if geometry is not None:
        down = geometry.expand_rows(down, owner.nVectors)
    return down.chunk(count, dim=1)


def visualize(owner, down, rows, *, present_only=False, signed=False, gate=False):
    """Finish an already descended field at the requested physical rows."""
    known = past(owner, down[..., 0], present_only=present_only)
    if signed:
        return rows_asked(owner.order_zero, rows, down, charted=True, known=known)
    return rows_asked_lanes(owner.order_zero, rows, down, charted=True, known=known, gate=gate)


def reverse_lanes(owner, concepts, rows, *, charted=False, previous=None, present_only=False, gate=False):
    """Two-lane way back from concepts to unsigned ``(sought, avoided)`` per basic percept row."""
    if present_only and getattr(owner, 'percept_delay', False):
        previous = concepts.new_zeros(*concepts.shape[:2], 2)
    concepts = descend_orders(owner, concepts, charted=charted, previous=previous)
    known = past(owner, concepts[..., 0], present_only=present_only) if charted else None
    return rows_asked_lanes(owner.order_zero, rows, concepts, charted=charted, known=known, gate=gate)


def reverse(owner, concepts, rows, *, charted=False, previous=None, present_only=False,
            return_delayed=False, checkpointed=False, learning=None, proprio=None):
    """The model's way back from the concepts to the basic percepts, the one
    that attention's request and the reconstruction both take: the concepts
    of every order ``concepts`` ``[V, B, readings, 2]`` taken down the
    orders above zero (:func:`descend_orders`), then by the order-zero Sigma's way
    back to ``rows`` (:func:`rows_asked`), ``[R, B, readings]``, one signed
    number for each row's presence.
    ``charted``: the concepts are values their Sigmas' charts gave, each
    chart undone; then what the order-zero inputs one step back added on
    the way up (:func:`past`) is taken out before the way back, and they
    are not reconstructed. Every weight it passes keeps its gradient."""
    if present_only and getattr(owner, 'percept_delay', False):
        previous = concepts.new_zeros(*concepts.shape[:2], 2)
    if return_delayed:
        concepts, delayed_trace = descend_orders(owner, concepts, charted=charted, previous=previous, return_delayed=True)
    else:
        concepts, = imagine(owner, (concepts,), charted=charted, previous=(previous,),
                             learning=learning)
    known = past(owner, concepts[..., 0], present_only=present_only) if charted else None
    if proprio is not None:
        # Proprioceptive inputs share candidate rows with the sensory
        # bank. Remove their observed contribution just like the delay.
        ids = owner.proprioceptive_input(0) + torch.arange(proprio.size(1), device=concepts.device)
        own = proprio.to(concepts).T[:, :, None].expand(-1, -1, concepts.size(2))
        known = ((own, ids) if known is None else
                 (torch.cat((known[0], own)), torch.cat((known[1], ids))))
    percepts = rows_asked(owner.order_zero, rows, concepts, charted=charted, known=known,
                          checkpointed=checkpointed)
    if learning is not None:
        field = owner._percept_field
        ids = getattr(field, 'row_tensor', None)
        if ids is None:
            ids = torch.tensor([key[1] for key in field.keys], device=concepts.device)
        n = owner.order_zero.nOutput
        learning.append((owner, 0, (ids.clone(), field.values.detach(), torch.as_tensor(
            rows, device=concepts.device, dtype=torch.long), percepts.detach(),
            concepts[:n].detach())))
    return (percepts, delayed_trace) if return_delayed else percepts


def past(owner, like, *, present_only=False, held=None):
    """The order-zero inputs one step back as the way up read them, each
    basic percept's presence one step back at ``capacity + row``, ``(values
    [capacity, B, ...], inputs [capacity])`` shaped as ``like`` ``[V, B,
    ...]``; ``None`` with no unit delay or nothing kept. ``held``: the rows
    of a pump and what the pump before found of them ``(rows [P], values
    [P, B, 2])``, in place of the last opening's."""
    if present_only and getattr(owner, 'percept_delay', False):
        # These columns contributed zero on the way up. Exclude their
        # weights from the inverse normalization as well.
        capacity = owner.basic_percepts.capacity
        return DelayedColumns(like.new_zeros(()).expand(capacity, *like.shape[1:]),
                              capacity + index_range(capacity, device=like.device))
    if held is not None and getattr(owner, 'percept_delay', False):
        rows, sensed = held
        previous = sensed.new_zeros((owner.basic_percepts.capacity, sensed.shape[1]))
        previous = previous.index_copy(0, rows, sensed[..., 0])
    else:
        state = owner._delay_state('percept') if getattr(owner, 'percept_delay', False) else None
        if state is None:
            return None
        previous = state[1][..., 0]                                     # [capacity, streams]
    B = like.shape[1]
    if previous.shape[1] < B:
        return None
    capacity = previous.shape[0]
    values = previous[:, :B].reshape(capacity, B, *([1] * (like.ndim - 2))).expand(capacity, *like.shape[1:])
    inputs = capacity + index_range(capacity, device=values.device)
    return DelayedColumns(values.to(like), inputs)


def rows_read(basic, bank):
    """Each row's read of every occurrence of the bank, ``[R, B,
    occurrences]``, for alone, as the way up reads it: the percept the row
    keeps matched against the occurrence's ``.what`` by shared size
    (``held_at``), times its factor on the where and the when
    (``place_factor``), a place's row as every other. Under
    ``basicFullMatrices`` a where row goes back by its weights over the
    where field (``where_back``); otherwise a conjunction, read through its
    members' rows, reads nothing here."""
    from BasicPercepts import held_at
    if getattr(bank, 'cortex', None) is not None:
        return bank.cortex[2]
    meta = getattr(bank, 'rows_read_meta', None)
    if meta is not None:
        if bank.read_basis is None:
            part, whole = held_at(bank, bank.table)
            at = basic.place_factor(bank.table, bank.rows)
        else:
            part, whole, _, at = bank.read_basis
        keep_mask, place_t, place_rows, through = meta
        read = part * whole * at
        if not through:
            read = basic.where_back(read, bank.rows, where_meta=getattr(bank, 'where_meta', None))
        return read if keep_mask is None else read * keep_mask[:, None, None].to(read)
    if not bank.rows:
        return bank.table.new_zeros(0, *bank.token.shape)
    if getattr(bank, "image_plan", None) is not None:
        return bank.image_plan.salience
    if bank.read_basis is None:
        part, whole = held_at(bank, bank.table)
        at = basic.place_factor(bank.table, bank.rows)
    else:
        part, whole, _, at = bank.read_basis
    places = getattr(basic, 'place_rows', ())
    through = not getattr(basic, 'full', False)
    read = part * whole * at
    if not through:
        return basic.where_back(read, bank.rows)
    keep = row_table(bank, "keep", [row not in basic.conjunctions for row in bank.rows], at.device, torch.bool)
    return read * keep[:, None, None].to(read)


def both_of(field, V):
    """Each concept's both ``[V, B]`` from the field ``[S, B, readings, 2]``
    as it stands: each concept's two lanes the greatest over the readings
    (:func:`ConceptEvidence.symbols`), the lesser of the two; nothing for a
    concept beyond the field."""
    from ConceptEvidence import symbols
    concepts = symbols(field.detach())
    if len(concepts) >= V:
        return concepts[:V].amin(-1)
    return torch.cat((concepts.amin(-1), concepts.new_zeros(V - len(concepts), concepts.shape[1])))


def asked_rows(owner, rows, request, field=None, previous=None):
    """What each of ``rows`` (basic percepts) is asked, ``[R, B]``, one
    signed number for its presence, by
    ``request`` ``[V, B, 2]`` at the field ``field``: with the field, each
    concept's both (:func:`both_of`) added to what it is asked for, then
    the model's way back (:func:`reverse`). The look's map and its forecast
    both read it."""
    if field is not None:
        both = both_of(field, len(request)).to(request)
        request = request + torch.stack((both, torch.zeros_like(both)), -1)
    return reverse(owner, _at_concepts(owner, request), rows, previous=previous)[:, :, 0]


def dorsal_places(owner, fallback):
    """Resolve the same order-zero place edges for either side of the sulcus.

    A positive edge requests its physical place. Negative edges suppress
    evidence and cannot supply an address. Never scale the phase by weight.
    """
    from architecture import WHERE_WIRES
    sigma = getattr(owner, 'order_zero', None)
    if not getattr(sigma, 'rf_capacity', 0):
        return fallback
    basic = owner.basic_percepts
    start = sigma.rf_start
    count = min(len(fallback) - start, sigma.rf_capacity)
    if count <= 0:
        return fallback
    ids = sigma.rf_indices[:count]
    native = ids.clamp(0, basic.capacity - 1)
    allowed = (ids >= 0) & (ids < basic.capacity) & basic.place_mask[native]
    strength, edge = sigma.rf_weights[:count].masked_fill(~allowed, 0.).max(1)
    source = native.gather(1, edge[:, None]).squeeze(1)
    wires = basic.place_code(source, WHERE_WIRES)
    use = sigma.rf_live[:count] & (strength > 0)
    seats = slice(start, start + count)
    places = fallback.clone()
    places[seats] = torch.where(use[:, None], wires.to(places), fallback[seats])
    return places


def event_codes(owner, places=None):
    """Stage the order-zero receiving bands once, including sensory-only scans."""
    from architecture import WHERE_WIRES, WHEN_WIRES
    cb = getattr(owner, 'similarity_codebook', None)
    geometry = getattr(cb, 'mereology', None)
    if geometry is None or getattr(cb, 'W', None) is None:
        return None
    start = geometry.percept_width
    stop = start + WHERE_WIRES + WHEN_WIRES
    if geometry.percept_event_width < stop:
        return None
    count = owner._order_caps()[0] if hasattr(owner, '_order_caps') else len(cb.W)
    band = cb.W[:count, start:stop].detach()
    if places is None:
        places = dorsal_places(owner, band[:, :WHERE_WIRES])
    return torch.cat((places[:len(band)].to(band), band[:, WHERE_WIRES:]), 1)


def event_band_asked(owner, down, *, intension=None, codes=None):
    """Two-lane ``[.where | .when]`` band ``[B, WHERE_WIRES + WHEN_WIRES, 2]``
    illuminated by inverting the concept ask ``down`` ``[V, B, 2]`` through
    cognition (order-0 form bands + OrderFieldPi event exponents) together with
    the intension's own ``[.where | .when]`` coordinates when provided."""
    from BasicPercepts import WHERE_WIRES, WHEN_WIRES
    cb = getattr(owner, 'similarity_codebook', None)
    mereology = getattr(cb, 'mereology', None) if cb is not None else None
    band_w = WHERE_WIRES + WHEN_WIRES
    if mereology is None or mereology.percept_event_width < mereology.percept_width + band_w:
        return None
    pw = mereology.percept_width
    pew = pw + band_w
    B = down.shape[1]
    band = down.new_zeros((B, band_w, 2))
    # 1. Each place is resolved before the scan, alongside the motor chart.
    if codes is None:
        codes = event_codes(owner)
    if codes is not None:
        v0 = min(len(down), len(codes))
        if v0:
            d0 = down[:v0].clamp_min(0.)
            mass = d0.sum(0, keepdim=True).clamp_min(1.)
            band = band + torch.einsum('vbl,vw->bwl', d0 / mass, codes[:v0].to(down))
    # 2. Order-0 FieldPi exponents read muxed [.where | .when] coordinates.
    alloc = getattr(owner, '_concept_allocator', None)
    store = alloc.layer(0) if alloc is not None and hasattr(alloc, 'layer') else None
    field_pis = getattr(store, 'field_pi', None) if store is not None else None
    if field_pis and len(field_pis) > 0:
        pi0 = field_pis[0]
        if not pi0.activations and hasattr(pi0, 'full_start') and pi0.candidate_weight.shape[1] >= pew:
            lo = pi0.full_start
            hi = min(lo + pi0.n_candidates, down.shape[0])
            if hi > lo:
                w_pi = pi0.candidate_weight[:hi - lo, pw:pew].clamp_min(0.).to(down)
                d_pi = down[lo:hi].clamp_min(0.)
                mass_pi = d_pi.sum(0, keepdim=True).clamp_min(1.)
                band = band + torch.einsum('vbl,vw->bwl', d_pi / mass_pi, w_pi)
    # 3. The two-lane intension itself lives in [.what | .where | .when | .meaning].
    if intension is not None and intension.shape[1] >= pew:
        band = band + intension[:, pw:pew, :].to(band)
    return band


def _asked_concepts_and_rows(owner, rows, request, field=None, previous=None, *, gate=True):
    """Return ``(row_lanes [R, B, 2], down_concepts [V, B, 2])`` without collapsing lanes."""
    geometry = getattr(owner, '_look_geometry', None)
    if geometry is not None and geometry.rows.device == request.device:
        from Layers import bounded_atanh, EPS_LOG
        compact = geometry.take(request)
        if field is not None:
            both = both_of(geometry.take(field.detach()), len(compact)).to(compact)
            compact = compact + both[..., None]
        down = descend_orders(owner, compact[:, :, None], charted=True, previous=previous, geometry=geometry)
        sigma = owner.order_zero
        down_zero = bounded_atanh(down, EPS_LOG) if sigma.nonlinear else down
        zero = geometry.expand_rows(down_zero, sigma.nOutput)
        row_lanes = rows_asked_lanes(sigma, rows, zero, gate=gate, known=past(owner, zero[..., 0]))[:, :, 0, :]
        full_down = geometry.expand_rows(down[:, :, 0, :], owner.nVectors)
        return row_lanes, full_down
    req = request
    if field is not None:
        both = both_of(field, len(req)).to(req)
        req = req + torch.stack((both, both), -1)
    concepts = _at_concepts(owner, req)
    down = descend_orders(owner, concepts, charted=True, previous=previous)
    row_lanes = rows_asked_lanes(owner.order_zero, rows, down, charted=True, gate=gate,
                                 known=past(owner, down[..., 0]))[:, :, 0, :]
    return row_lanes, down[:, :, 0, :]


def asked_rows_lanes(owner, rows, request, field=None, previous=None):
    """Two-lane unsigned ``(for, against)`` openness ``[R, B, 2]`` per basic percept row."""
    return _asked_concepts_and_rows(owner, rows, request, field, previous)[0]


def salience(owner, bank, request, *, field=None, previous=None, intension=None, activity=None, modality=False, projected=None, codes=None):
    """The salience map of ``request`` ``[V, B, 2]`` (and optional conceptual
    ``intension`` ``[B, concept_dim, 2]``) inverted through cognition over every
    occurrence of ``bank``, illuminating ``.what``, ``.where``, ``.when``, and
    both ``.state`` lanes ``(for, against)`` without netting."""
    rows = getattr(bank, 'row_ids', None)
    if rows is None:
        rows = bank.rows
    if projected is None:
        row_lanes, down = _asked_concepts_and_rows(
            owner, rows, request, None if modality else field, previous, gate=not modality)
    else:
        row_lanes, down = projected
    read = rows_read(owner.basic_percepts, bank).to(row_lanes)
    if modality:
        # Address the stamp without scaling it by observation strength.
        row_lanes = row_lanes.clamp(0, 1)
        read = (read > 0).to(row_lanes)
    occ_lanes = (row_lanes[:, :, None, :] * read[..., None]).clamp_min(0.)
    occ_state = (occ_lanes.amax(0) if occ_lanes.shape[0] else
                 row_lanes.new_zeros(read.shape[1], read.shape[2], 2)).clamp(0., 1.)
    band = event_band_asked(owner, down, intension=intension, codes=codes)
    if not modality and band is not None and read.shape[2] > 0:
        from LookNetwork import spatial_match
        for_loc = spatial_match(bank, band[..., 0], activity=activity)
        against_loc = spatial_match(bank, band[..., 1], activity=activity)
        for_gate = 2. * torch.sigmoid(for_loc)
        against_gate = 2. * torch.sigmoid(against_loc)
        gate = torch.stack((for_gate, against_gate), -1)
        # Neutral (band == 0 -> gate == 1) is an exact identity; gate < 1
        # suppresses distractors toward 0 before pooling, and gate > 1 smoothly
        # lifts toward 1 without hard-clamp gradient saturation.
        occ_state = torch.where(
            gate >= 1.,
            occ_state + (1. - occ_state) * (gate - 1.),
            occ_state * gate,
        )
    events = occ_state.mean(-1)
    return SalienceMap(events, state=occ_state, row_lanes=row_lanes, where_when=band)


def basis(owner, bank, forms=None, *, native_rows=None):
    """Stage the tied read-only concept geometry once per brick."""
    if forms is not None:
        # Before a form has a name its native point is already order zero.
        # Give these points a temporary coordinate in the *unused* part
        # of the physical bottom field. Never shadow a keyed graph row or
        # publish a concept, and use the same basis on the return trip.
        store = owner._concept_allocator.layer(0)
        occupied = set(store._tensor_row_keys)
        occupied.update(owner._concept_allocator.brought.values())
        free = (row for row in range(owner.order_zero.nOutput) if row not in occupied)
        basic = getattr(owner, 'basic_percepts', None)
        brought = owner._concept_allocator.brought
        unnamed = (row for row in range(len(forms)) if row not in brought
                   and (basic is None or not basic.dorsal(row)))
        pairs = list(zip(free, unnamed))
        if native_rows is not None:
            native_rows.update((seat, row) for row, seat in brought.items()
                               if seat < owner.order_zero.nOutput and not basic.dorsal(row))
            native_rows.update(pairs)
        if pairs:
            seats, native = torch.tensor(pairs, device=bank.device).T
            bank = bank.index_copy(0, seats, forms[native].to(bank))
    norms = bank.float().square().sum(-1)
    ends = torch.tensor(owner._order_caps(), device=bank.device).cumsum(0)
    orders = (torch.arange(len(bank), device=bank.device)[:, None] >= ends).sum(1)
    return bank, norms, orders


def route(tick):
    """Seat ordered requests in the same physical field as the world prediction."""
    sequence = tick.motor
    s = tick.reader._walk_state
    bank = s.motor_basis
    codes = sequence.codes
    norms, orders = (s.motor_chart.unbind(1) if hasattr(s, 'motor_chart')
                     else (s.motor_norms, s.motor_orders))
    with torch.autocast(bank.device.type, enabled=False):
        unit = torch.nn.functional.normalize(codes.float(), dim=-1)
        scores = (unit @ bank.float().T) * norms.clamp_min(1.e-12).rsqrt()
    req_order = (sequence.orders + 0.5).long()[..., None]
    same_order = req_order == orders
    occupied = norms > 0
    has_same = (same_order & occupied).any(-1, keepdim=True)
    order_match = torch.where(has_same, same_order, orders <= req_order)
    # An exact whole-code witness determines its own order even when
    # the attention head supplied a higher, estimated order.
    exact = scores >= 1. - 1.e-5
    allowed = (order_match | exact) & occupied
    rows = scores.masked_fill(~allowed, -torch.inf).argmax(-1)
    valid = sequence.valid & allowed.gather(2, rows[..., None]).squeeze(-1)
    strength = scores.gather(2, rows[..., None]).squeeze(-1)
    drive = torch.where(valid, strength.clamp(0., 1.), 0.)
    requests = torch.stack((drive, torch.zeros_like(drive)), -1)
    source = tick.source.new_zeros(len(bank), *requests.shape)
    routed = source.scatter(0, rows[None, ..., None].expand_as(requests[None]), requests[None].to(source))
    return routed, rows, valid
