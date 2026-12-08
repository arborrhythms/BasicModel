"""The shared predictor read when a composed symbol enters working memory."""
from typing import NamedTuple

import torch
from Expectation import ActivationPredictor, gain_field, match_symbols, symbol_activations, SymbolRead


class ProcessFocus(NamedTuple):
    units: torch.Tensor
    bound: torch.Tensor
    subject: torch.Tensor
    verb: torch.Tensor
    root: torch.Tensor
    addressed: torch.Tensor


def _bank_operand(tree, owner, root, selected, lanes, operation):
    """Fold an STM subtree directly over a symbol bank without a hierarchy.

    In reverse preorder both children are ready at their parent's slot. Read
    one block of identities at a time to bound the tree-by-bank workspace.
    """
    from FieldLogic import reduce, scoped_truth
    from Memory import STMChunks as Tree
    values, children = tree[Tree.BUFFER], tree[Tree.CHILDREN]
    keys = owner._bank_keys.to(values)[None].expand(len(values), -1, -1)
    index, exact = match_symbols(keys, values, identities=tree[Tree.ROWS],
        bank_ids=owner._bank_addresses, key_orders=owner._bank_orders, value_orders=tree[Tree.ORDERS])
    named = exact & values.ne(0).any(-1)
    ids = owner._bank_ids
    names = ids[index]
    postfix = Tree.prefix(tree).flip(-1)
    batch = torch.arange(len(values), device=values.device)
    results, members = [], []
    for block in ids.split(64):
        seats = named[..., None] & (names[..., None] == block)
        fields = seats[..., None] * lanes[:, :, None]
        missing = torch.zeros_like(named)
        for slot in postfix.unbind(-1):
            at = slot.clamp_min(0)
            left, right = children[batch, at].unbind(-1)
            op = operation[batch, at]
            unary = (left >= 0) & (right < 0) & (op >= 1) & (op <= 3)
            binary = (left >= 0) & (right >= 0) & (op >= 4)
            left, right = left.clamp_min(0), right.clamp_min(0)
            a, b = fields[batch, left], fields[batch, right]
            x, y = seats[batch, left], seats[batch, right]
            ma, mb = missing[batch, left], missing[batch, right]
            join = (op == 4)[:, None]
            pair = torch.stack((a, b), 2)
            present = ~torch.stack((ma, mb), -1)[:, None]
            joined = torch.where(join[..., None], reduce(pair, operation='union', dim=2, mask=present),
                                 reduce(pair, operation='intersection', dim=2, mask=present))
            held = (x & ~ma[:, None]) | (y & ~mb[:, None])
            held &= join | joined.ne(0).any(-1) | (x & y)
            # A geometric restriction needs a hierarchy to supply witnesses.
            # With no owner it has missing evidence at both poles.
            geometric = op >= 6
            joined = torch.where(geometric[:, None, None], 0., joined)
            held = held & ~geometric[:, None]
            value = torch.where(binary[:, None, None], joined,
                torch.where(unary[:, None, None], scoped_truth(a, op[:, None]), fields[batch, at]))
            member = torch.where(binary[:, None], held, torch.where(unary[:, None], x, seats[batch, at]))
            absent = torch.where(binary, geometric | (ma & mb), torch.where(unary, ma, missing[batch, at]))
            fields = fields.index_put((batch, at), value)
            seats = seats.index_put((batch, at), member)
            missing = missing.index_put((batch, at), absent)
        results.append(fields[batch, root])
        members.append(seats[batch, root])
    return selected, torch.cat(results, 1), torch.cat(members, 1)


def _connected_adjacency(space, inv_pos, device):
    """Static-shape spatial adjacency matrix over grounded inventory cells."""
    basic = getattr(space, 'basic_percepts', None)
    registry = getattr(space, 'where_registry', None)
    if basic is None or registry is None or not len(basic.place_rows):
        return None
    cells = [(inv_pos[cid], plus, minus)
             for percept, (plus, minus) in basic.place_rows.items()
             if (basic_row := space._concept_allocator.brought.get(percept)) is not None
             and (cid := space.concept_id_at_row(basic_row)) in inv_pos]
    if not cells:
        return None
    dom_list, plus, minus = zip(*cells)
    dom_idx = torch.tensor(dom_list, dtype=torch.long, device=device)
    plus = torch.stack(plus).to(device)
    minus = torch.stack(minus).to(device)
    grounded = torch.isclose(plus + minus, torch.ones_like(plus)).all(-1)
    addresses = registry.decode(plus)
    place = registry.place(addresses)
    axes = torch.eye(place.shape[-1], device=place.device, dtype=place.dtype)
    neighbors = registry.address(place[:, None] + axes)
    table = registry._box_table(plus.device)
    if not len(table):
        return None
    n_axes = len(registry.axes)
    lo = table[:, 0]
    shape = table[:, 1 + n_axes:]
    hi = lo + shape.prod(-1)
    is_2d = (shape > 1).sum(-1) >= 2
    within = (
        is_2d[None, None, :]
        & (addresses[:, None, None] >= lo[None, None, :])
        & (addresses[:, None, None] < hi[None, None, :])
        & (neighbors[:, :, None] >= lo[None, None, :])
        & (neighbors[:, :, None] < hi[None, None, :])
    ).any(-1)
    directed = ((neighbors[:, :, None] == addresses[None, None, :]) & within[:, :, None]).any(1)
    directed = directed & grounded[:, None] & grounded[None, :]
    adj = directed | directed.T
    return dom_idx, adj


def _space_operand(tree, owner, space, root, selected, lanes, operation, op_names):
    """Full-graph static-shape STM field fold with conceptual hierarchy projection."""
    from ConceptualMatch import match
    from FieldLogic import reduce, scoped_truth
    from FieldProjection import close, inventory
    from Memory import STMChunks as Tree

    inv_rows = inventory(space)
    if not inv_rows:
        return _bank_operand(tree, owner, root, selected, lanes, operation)

    values, children = tree[Tree.BUFFER], tree[Tree.CHILDREN]
    B, N, _ = values.shape
    bank_ids = owner._bank_ids
    K = bank_ids.shape[0]
    dev = bank_ids.device

    inv_names = [int(space.concept_id_at_row(r)) for r in inv_rows]
    inv_orders = [int(space._row_order(r)) for r in inv_rows]
    inv_unique_list = sorted(set(inv_names))
    U = len(inv_unique_list)
    inv_pos = {name: i for i, name in enumerate(inv_unique_list)}
    inv_to_dom = bank_ids.new_tensor([inv_pos[name] for name in inv_names])
    inv_unique = bank_ids.new_tensor(inv_unique_list)
    in_inv_pos = torch.searchsorted(inv_unique, bank_ids.contiguous()).clamp_max(U - 1)
    bank_in_inv = inv_unique.index_select(0, in_inv_pos) == bank_ids
    bank_to_dom = torch.where(bank_in_inv, in_inv_pos, U + torch.arange(K, device=dev))
    D = U + K

    keys = owner._bank_keys.to(values)[None].expand(B, -1, -1)
    index, exact = match_symbols(keys, values, identities=tree[Tree.ROWS],
        bank_ids=owner._bank_addresses, key_orders=owner._bank_orders, value_orders=tree[Tree.ORDERS])
    live = values.ne(0).any(-1)
    named = exact & live
    leaf_dom = bank_to_dom.index_select(0, index.reshape(-1)).reshape(B, N)
    fields = values.new_zeros(B, N, D, 2).scatter(
        2, leaf_dom[..., None, None].expand(-1, -1, 1, 2),
        torch.where(named[..., None], lanes, 0.)[:, :, None, :],
    )
    seats = torch.zeros(B, N, D, dtype=torch.bool, device=values.device).scatter(
        2, leaf_dom[..., None], named[..., None],
    )

    # Un-banked leaf projection at its own order.
    may_project = live & ~exact & (tree[Tree.ROWS] < 0) & (tree[Tree.ORDERS] >= 0)
    inv_codes = space.similarity_codebook.lookup_rows(inv_rows).to(values)
    inv_ord_t = tree[Tree.ORDERS].new_tensor(inv_orders)
    pos_c, _ = match(values[None], inv_codes[:, None, None],
                     codebook=space.similarity_codebook, lane=0)
    neg_c, _ = match(values[None], inv_codes[:, None, None],
                     codebook=space.similarity_codebook, lane=1)
    direct = torch.stack((pos_c, neg_c), -1).permute(1, 2, 0, 3).to(values)
    if hasattr(space, 'basic_percepts'):
        from PerceptCollections import read as read_collections
        collections = read_collections(space, values)
        if collections:
            direct = torch.stack([collections.get(row, direct[:, :, i])
                                  for i, row in enumerate(inv_rows)], 2)
    direct = direct * (tree[Tree.ORDERS][..., None] == inv_ord_t)[..., None]
    ev_proj = torch.maximum(direct * lanes[:, :, None, :1], direct.flip(-1) * lanes[:, :, None, 1:])
    proj_u = values.new_zeros(B, N, U, 2).scatter_reduce(
        2, inv_to_dom[None, None, :, None].expand(B, N, -1, 2), ev_proj, reduce='amax', include_self=False)
    proj_seats = proj_u.ne(0).any(-1) & may_project[..., None]
    fields = torch.cat((
        torch.where(may_project[..., None, None], proj_u, fields[:, :, :U]),
        fields[:, :, U:],
    ), 2)
    seats = torch.cat((
        torch.where(may_project[..., None], proj_seats, seats[:, :, :U]),
        seats[:, :, U:],
    ), 2)

    inv_addr = bank_ids.new_tensor(inv_rows)
    inv_id_t = bank_ids.new_tensor(inv_names)
    layer0 = space._concept_allocator.layer(0)
    native_rows = layer0.concept_rows(inv_id_t)
    native_mask = (native_rows == inv_addr).to(values.device)
    native_u = layer0.concept_rows(inv_unique)
    basic_u = (native_u >= 0) & (native_u < space._order_caps()[0])
    op_set = frozenset(op_names)
    need_down = bool(op_set & {'part', 'overlap', 'complement', 'connected'})
    need_up = bool(op_set & {'whole', 'underlap'})
    bound_store = space._concept_field_store(inv_rows) if need_down else None
    conn_adj = _connected_adjacency(space, inv_pos, values.device) if 'connected' in op_set else None

    def _project_dom(dom_bd2, *, downward):
        seed = dom_bd2.index_select(1, inv_to_dom).transpose(0, 1)[:, :, None, :] * native_mask[:, None, None, None]
        if downward:
            proj = space._reverse_presence(
                seed, torch.ones_like(seed), inv_addr, bound_store=bound_store)[:, :, 0, :].transpose(0, 1)
        else:
            proj = close(space, inv_rows, seed, geometric=True)[:, :, 0, :].transpose(0, 1)
        out_u = dom_bd2.new_zeros(B, U, 2).scatter_reduce(
            1, inv_to_dom[None, :, None].expand(B, -1, 2), proj, reduce='amax', include_self=False)
        return torch.cat((out_u, dom_bd2.new_zeros(B, K, 2)), 1)

    postfix = Tree.prefix(tree).flip(-1)
    batch = torch.arange(B, device=values.device)
    missing = torch.zeros_like(named)
    for slot in postfix.unbind(-1):
        at = slot.clamp_min(0)
        left, right = children[batch, at].unbind(-1)
        op = operation[batch, at]
        unary = (left >= 0) & (right < 0) & (op >= 1) & (op <= 3)
        binary = (left >= 0) & (right >= 0) & (op >= 4)
        left, right = left.clamp_min(0), right.clamp_min(0)
        a, b = fields[batch, left], fields[batch, right]
        x, y = seats[batch, left], seats[batch, right]
        ma, mb = missing[batch, left], missing[batch, right]
        join = (op == 4)[:, None]
        pair = torch.stack((a, b), 2)
        present = ~torch.stack((ma, mb), -1)[:, None]
        joined = torch.where(join[..., None], reduce(pair, operation='union', dim=2, mask=present),
                             reduce(pair, operation='intersection', dim=2, mask=present))
        held = (x & ~ma[:, None]) | (y & ~mb[:, None])
        held = held & (join | joined.ne(0).any(-1) | (x & y))

        geo = op >= 6
        if need_down or need_up:
            b_down = _project_dom(b, downward=True) if need_down else a.new_zeros(B, D, 2)
            a_down = _project_dom(a, downward=True) if (op_set & {'overlap', 'complement', 'connected'}) else b_down
            b_up = _project_dom(b, downward=False) if need_up else a.new_zeros(B, D, 2)
            a_up = _project_dom(a, downward=False) if ('underlap' in op_set) else b_up

            geo_res = a.new_zeros(B, D, 2)
            if 'part' in op_set:
                part_res = torch.where(x[..., None], reduce(torch.stack((a, b_down), 2), operation='intersection', dim=2), 0.)
                geo_res = torch.where((op == 6)[:, None, None], part_res, geo_res)
            if 'whole' in op_set:
                whole_res = torch.where(x[..., None], reduce(torch.stack((a, b_up), 2), operation='intersection', dim=2), 0.)
                geo_res = torch.where((op == 7)[:, None, None], whole_res, geo_res)
            if op_set & {'overlap', 'connected'}:
                overlap_res = reduce(torch.stack((a_down, b_down), 2), operation='intersection', dim=2)
                if 'overlap' in op_set:
                    geo_res = torch.where((op == 8)[:, None, None], overlap_res, geo_res)
                if 'connected' in op_set:
                    conn_res = overlap_res
                    if conn_adj is not None:
                        dom_idx, adj = conn_adj
                        M = dom_idx.shape[0]
                        f = a_down.index_select(1, dom_idx)
                        s = b_down.index_select(1, dom_idx)
                        wit_ij = adj[None, :, :] & f[:, :, None].ne(0).any(-1) & s[:, None, :].ne(0).any(-1)
                        c_ij = reduce(torch.stack((f[:, :, None, :].expand(-1, -1, M, -1),
                                                   s[:, None, :, :].expand(-1, M, -1, -1)), 3),
                                      operation='intersection', dim=3)
                        big = torch.finfo(a.dtype).max
                        cell_has = wit_ij.any(2) | wit_ij.any(1)
                        cell_for = torch.maximum(
                            torch.where(wit_ij, c_ij[..., 0], 0.).amax(2),
                            torch.where(wit_ij, c_ij[..., 0], 0.).amax(1),
                        )
                        cell_agn = torch.minimum(
                            torch.where(wit_ij, c_ij[..., 1], big).amin(2),
                            torch.where(wit_ij, c_ij[..., 1], big).amin(1),
                        )
                        tgt = dom_idx[None, :].expand(B, -1)
                        b_has = torch.zeros(B, D, dtype=torch.bool, device=a.device).scatter_reduce(
                            1, tgt, cell_has, reduce='amax', include_self=False)
                        b_for = a.new_zeros(B, D).scatter_reduce(
                            1, tgt, torch.where(cell_has, cell_for, 0.), reduce='amax', include_self=False)
                        b_agn = a.new_full((B, D), big).scatter_reduce(
                            1, tgt, torch.where(cell_has, cell_agn, big), reduce='amin', include_self=False)
                        boundary = torch.where(b_has[..., None], torch.stack((b_for, b_agn), -1), 0.)
                        conn_joined = reduce(torch.stack((overlap_res, boundary), 2), operation='union', dim=2)
                        conn_res = torch.where(
                            b_has[..., None],
                            torch.where(overlap_res.ne(0).any(-1, keepdim=True), conn_joined, boundary),
                            overlap_res,
                        )
                    geo_res = torch.where((op == 11)[:, None, None], conn_res, geo_res)
            if 'underlap' in op_set:
                underlap_res = reduce(torch.stack((a_up, b_up), 2), operation='intersection', dim=2)
                geo_res = torch.where((op == 9)[:, None, None], underlap_res, geo_res)
            if 'complement' in op_set:
                cx, cy = a_down[:, :U], b_down[:, :U]
                outside = ((cx[..., 0] > cy[..., 0]) & basic_u[None]).any(-1, keepdim=True)[..., None]
                retained = torch.maximum((cy[..., 0] - cx[..., 0]).clamp_min(0), torch.minimum(cy[..., 0], cx[..., 1]))
                residual = torch.stack((retained, torch.maximum(cy[..., 1], torch.minimum(cy[..., 0], cx[..., 0]))), -1)
                comp_u = torch.where(outside | ~basic_u[None, :, None], 0., residual)
                comp_res = torch.cat((comp_u, a.new_zeros(B, K, 2)), 1)
                geo_res = torch.where((op == 10)[:, None, None], comp_res, geo_res)
            miss_geo = ma | mb
            geo_res = torch.where((binary & geo & ~miss_geo)[:, None, None], geo_res, 0.)
            res_val = torch.where(binary[:, None, None], torch.where(geo[:, None, None], geo_res, joined),
                                  torch.where(unary[:, None, None], scoped_truth(a, op[:, None]), fields[batch, at]))
            res_seat = torch.where(binary[:, None], torch.where(geo[:, None], geo_res.ne(0).any(-1), held),
                                   torch.where(unary[:, None], x, seats[batch, at]))
            res_miss = torch.where(binary, torch.where(geo, miss_geo, ma & mb),
                                   torch.where(unary, ma, missing[batch, at]))
        else:
            res_val = torch.where(binary[:, None, None], torch.where(geo[:, None, None], 0., joined),
                                  torch.where(unary[:, None, None], scoped_truth(a, op[:, None]), fields[batch, at]))
            res_seat = torch.where(binary[:, None], held & ~geo[:, None],
                                   torch.where(unary[:, None], x, seats[batch, at]))
            res_miss = torch.where(binary, geo | (ma & mb), torch.where(unary, ma, missing[batch, at]))

        fields = fields.index_put((batch, at), res_val)
        seats = seats.index_put((batch, at), res_seat)
        missing = missing.index_put((batch, at), res_miss)

    safe_root = root.clamp_min(0)
    out_fields = torch.where(selected[:, None, None], fields[batch, safe_root].index_select(1, bank_to_dom), 0.)
    out_seats = seats[batch, safe_root].index_select(1, bank_to_dom) & selected[:, None]
    return selected, out_fields, out_seats


def reduced_operand(owner, tree, language, application, lanes):
    """Evaluate a bound field subtree before the predictor's tensor round."""
    from Extension import ConceptSet, DERIVED_RELATIONS, apply, scope_evidence
    from FieldLogic import TRUTH_ACTION
    from FieldProjection import at_order
    from Memory import STMChunks as Tree
    speech = language.parts_of_speech
    names = [name for name in ('union', 'intersection', 'part', 'whole', *DERIVED_RELATIONS, *TRUTH_ACTION) if name in speech.operations]
    if not names:
        return None
    symbols = speech._operation_symbols[[speech.operations.index(name) for name in names]]
    rows = torch.arange(len(application.subject), device=application.subject.device)
    operators = tree[Tree.OPERATOR]
    root = application.subject
    has_child = tree[Tree.CHILDREN][rows, root, 0] >= 0
    selected = application.bound & has_child & (operators[rows, root] >= 0)
    selected = selected & torch.isin(operators[rows, root], symbols.to(operators.device))
    owner_ref = getattr(owner._ltm_store, '_concept_owner', None)
    space = None if owner_ref is None else owner_ref()
    if not torch.compiler.is_compiling() and not bool(selected.any()):
        return None
    if space is None or torch.compiler.is_compiling():
        codes = {**TRUTH_ACTION, 'union': 4, 'intersection': 5, 'part': 6, 'whole': 7,
                 'overlap': 8, 'underlap': 9, 'complement': 10, 'connected': 11}
        operation = torch.zeros_like(operators)
        for symbol, name in zip(symbols.unbind(), names):
            operation = torch.where((operators == symbol) & (symbol >= 0), codes.get(name, 6), operation)
        if space is None:
            return _bank_operand(tree, owner, root, selected, lanes, operation)
        return _space_operand(tree, owner, space, root, selected, lanes, operation, names)
    lookup = {symbol: name for symbol, name in zip(symbols.tolist(), names) if symbol >= 0}
    ids = owner._bank_ids
    keys = owner._bank_keys.to(tree[Tree.BUFFER])
    fields = keys.new_zeros(len(rows), len(ids), 2)
    seats = torch.zeros_like(fields[..., 0], dtype=torch.bool)
    # Stage the compact integer topology together. Sparse hierarchy walks run
    # on the host, while evidence, matching, and gradients stay on the device.
    selected_rows = selected.nonzero().flatten()
    buffers = tree[Tree.BUFFER].index_select(0, selected_rows)
    addresses = tree[Tree.ROWS].index_select(0, selected_rows)
    orders = tree[Tree.ORDERS].index_select(0, selected_rows)
    index, matched = match_symbols(keys[None].expand(len(buffers), -1, -1), buffers,
        identities=addresses, bank_ids=owner._bank_addresses,
        key_orders=owner._bank_orders, value_orders=orders)
    live = buffers.ne(0).any(-1)
    may_project = live & ~matched & (addresses < 0) & (orders >= 0)
    topology = torch.cat((operators[selected_rows, :, None], tree[Tree.CHILDREN][selected_rows],
                          (live & matched)[..., None], may_project[..., None]), -1).tolist()
    starts = torch.stack((selected_rows, root[selected_rows]), -1).tolist()
    for stream, (row, start) in enumerate(starts):
        # The tree is bounded and acyclic. Read the selected operator first,
        # then return each completed child to the operation that owns it.
        work = [(start, False)]
        operands = []
        while work:
            slot, returning = work.pop()
            operator, left, right, known, project = topology[stream][slot]
            name = lookup.get(operator)
            if name in TRUTH_ACTION and left >= 0 and right < 0:
                if returning:
                    operands.append(scope_evidence(operands.pop(), name))
                else:
                    work.extend(((slot, True), (left, False)))
                continue
            if name is not None and name not in TRUTH_ACTION and left >= 0 and right >= 0:
                if returning:
                    second, first = operands.pop(), operands.pop()
                    held = apply(None, first, operation=name, owner=space)
                    result = apply(held, second, operation=name, owner=space)
                    witnesses = result.values.ne(0).any(-1)
                    if name == 'union':
                        operands.append(result)
                    else:
                        if name == 'intersection':
                            witnesses |= torch.isin(result.ids, first.ids) & torch.isin(result.ids, second.ids)
                        operands.append(ConceptSet(result.ids[witnesses], result.values[witnesses], result.missing))
                else:
                    work.extend(((slot, True), (right, False), (left, False)))
                continue
            poles = lanes[row, slot]
            if known:
                leaf = ConceptSet(ids[index[stream, slot:slot + 1]], poles[None])
            elif space is not None and project:
                field = at_order(space, buffers[stream, slot].reshape(1, 1, -1),
                                 order=orders[stream, slot].reshape(1, 1))
                evidence = field.evidence[:, 0, 0]
                seats_here = evidence.ne(0).any(-1)
                evidence = evidence[seats_here]
                leaf = ConceptSet(field.concept_ids[seats_here], torch.maximum(
                    evidence * poles[0], evidence.flip(-1) * poles[1]))
            else:
                leaf = ConceptSet(ids[:0], poles.new_empty(0, 2))
            operands.append(leaf)
        result = operands.pop()
        fields[row] = result.aligned(ids)
        # A unary can zero both lanes while retaining its operand's seats.
        seats[row] = torch.isin(ids, result.ids)
    return selected, fields, seats


def _anticipate_core(owner, source_lanes, values, orders, identities,
                     bank_keys=None, bank_addresses=None, bank_orders=None, application=None, reduced=None):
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
    participant_seats = None
    forecast_source = source
    if application is not None:
        illumination, bound, subject = application.units, application.bound, application.subject
        batch = torch.arange(len(subject), device=values.device)
        # The observed bank still includes the VP. In the selected
        # participant's order-zero forecast, the verb can act only through
        # its process units, including when the verb itself has a bank key.
        at = (batch, subject)
        index, matched = match_symbols(keys, values[at][:, None], identities=identities[at][:, None],
            bank_ids=bank_addresses, key_orders=bank_orders, value_orders=orders[at][:, None])
        addressed_seat = torch.zeros_like(keys[..., 0], dtype=torch.bool).scatter(
            1, index, matched & occupied[at][:, None])
        noun = addressed_seat[..., None] * source_lanes[at][:, None]
        basic = (bank_orders == 0)[None]
        participant_seats = addressed_seat & basic
        seat_scope = basic
        operand = torch.cat((torch.zeros_like(values[at]), values[at]), -1)
        zero = torch.where(bound[:, None], operand, context[:, 0])
        context = torch.cat((zero[:, None], context[:, 1:]), 1)
        if reduced is not None:
            selected, fields, seats = reduced
            noun = torch.where(selected[:, None, None], fields, noun)
            seat_scope = basic | selected[:, None]
            participant_seats = torch.where(selected[:, None], seats, participant_seats)
            # Make a geometric key per order. The two evidence lanes at
            # every participant seat remain separate in the predictor input.
            orders_here = torch.arange(context.shape[1], device=keys.device)[:, None] == bank_orders
            mass = fields.amax(-1)[:, None] * orders_here
            total = mass.sum(-1, keepdim=True)
            centroid = (mass @ keys) / torch.where(total > 0, total, 1.)
            field_context = torch.cat((torch.zeros_like(centroid), centroid), -1)
            context = torch.where(selected[:, None, None], field_context, context)
            empty = ~seats.any(-1)
            illumination = torch.where((selected & empty)[:, None], 0., illumination)
        forecast_source = torch.where((bound[:, None] & seat_scope)[..., None], noun, source)
    inputs = owner._prediction_inputs((keys, context, forecast_source), orders=bank_orders)
    if application is None:
        logits = owner._inter_predictor(*inputs)
    else:
        logits = owner._inter_predictor(*inputs, bound=bound, illumination=illumination,
                                        addressed=application.addressed, participant_seats=participant_seats)
    return keys, logits, context, source, occupied


def _arrive_core(keys, logits, values, orders, identities, rows, lanes,
                 bank_addresses, bank_orders, strength, epsilon, saturation, opening="everything"):
    """Score observed arrivals against anticipated logits as pure tensors."""
    present = values.ne(0).any(-1)
    occupied = present & rows[:, None]
    observed = symbol_activations(keys, values, occupied, lanes,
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
        self.everything()

    def everything(self):
        """Open every candidate for a noun, including identities outside the current bank."""
        self.opening = 'everything'
        self.process_state = ()

    def nothing(self):
        """Close every candidate even when an input or a learned prior is present."""
        self.opening = 'nothing'
        self.process_state = ()

    def from_percepts(self):
        """Use the stronger observed evidence lane as each candidate's eligibility."""
        self.opening = 'percepts'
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
        if self.opening == 'nothing':
            hidden = self.owner.word_predictor.participant_update.shape[0]
            units = state[0].new_zeros(len(bound), hidden)
            return ProcessFocus(units, bound, subject, verb, root, addressed)
        rows = torch.arange(len(verb), device=verb.device)
        reuse = None
        if previous:
            same_cue = (root >= 0) & (verb == previous.verb) & (root == previous.root)
            binding = bound & ~previous.bound
            reuse = same_cue & (binding | (bound & previous.bound & (subject == previous.subject))
                                | (~bound & ~previous.bound))
            if written is not None:
                from Memory import STMChunks
                # Writes after an open marker belong to its operand or
                # enclosing phrase. Its cue survives those writes.
                continuation = same_cue & addressed & previous.addressed & (root != STMChunks.at(state))
                reuse = (reuse & (~written | binding)) | continuation
        if reuse is not None and not torch.compiler.is_compiling() and verb.device.type == 'cpu':
            if bool(reuse.all()):
                return ProcessFocus(previous.units, bound, subject, verb, root, addressed)
        def cue_value(cue, marked):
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
                cue = torch.where(marked[:, None], torch.nn.functional.normalize(content), relative)
            return cue

        cue = cue_value(state[0][rows, verb].detach(), addressed)
        if reuse is not None:
            # A tree rotation may expose a different clause on some streams.
            # Only those streams may supply fresh VP evidence to this round.
            cue = torch.where(reuse[:, None], 0., cue)
        units = self.owner.word_predictor.illuminate(cue)
        # A pending cue can itself be a completed modifier application.
        # Unfold only that left spine, in modifier-first order. Each stage
        # returns process units that can condition the next cue.
        speech = language.parts_of_speech
        if 'pending' in speech.operations and 'compound' in speech.operations:
            from Memory import STMChunks
            marks = speech._operation_symbols
            pending = marks[speech.operations.index('pending')]
            compound = marks[speech.operations.index('compound')]
            operators, children = state[STMChunks.OPERATOR], state[STMChunks.CHILDREN]
            fresh = addressed if reuse is None else addressed & ~reuse
            nested = fresh & (compound >= 0) & (pending >= 0) & (operators[rows, verb] == compound)
            # Each descent consumes a distinct compound and pending node.
            # Keep the cursor and inherited gate independent for each stream.
            limit = children.shape[1]
            slot = verb
            walking = nested
            inherited = torch.zeros_like(nested)
            arguments = []
            eager_cpu = verb.device.type == 'cpu' and not torch.compiler.is_compiling()
            for _ in range(limit // 2):
                if eager_cpu and not walking.any():
                    break
                left, right = children[rows, slot.clamp(0, limit - 1)].unbind(-1)
                left_valid = (left >= 0) & (left < limit)
                left_slot = left.clamp(0, limit - 1)
                step = (walking & left_valid & (right >= 0) & (right < limit)
                        & (operators[rows, left_slot] == pending))
                arguments.append((right.clamp(0, limit - 1), step))
                slot = torch.where(step, children[rows, left_slot, 0], slot)
                if previous:
                    inherited |= step & (slot >= 0) & (slot < limit) & (previous.root == left) & (previous.verb == slot)
                walking = (step & ~inherited & (slot >= 0) & (slot < limit)
                           & (operators[rows, slot.clamp(0, limit - 1)] == compound))
            if arguments:
                predictor = self.owner.word_predictor
                def present(slots):
                    return cue_value(state[0][rows, slots].detach(), addressed)
                valid = (slot >= 0) & (slot < limit)
                gate = predictor.illuminate(present(slot.clamp(0, limit - 1)))
                if previous:
                    gate = torch.where(inherited[:, None], previous.units, gate)
                for argument, step in reversed(arguments):
                    gate = torch.where(step[:, None], predictor.refine_process(present(argument), gate), gate)
                units = torch.where(nested[:, None], torch.where(valid[:, None], gate, 0.), units)
        if reuse is not None:
            units = torch.where(reuse[:, None], previous.units, units)
        units = torch.where(root[:, None] >= 0, units, 1.)
        return ProcessFocus(units, bound, subject, verb, root, addressed)

    def anticipate(self, state, *, language=None, application=None):
        if self.owner is None or not self.owner.expectation_enabled or not len(self.owner._bank_keys):
            self.pending = None
            return
        values = state[0]
        if self.opening == 'nothing':
            keys = self.owner._bank_keys.detach().to(values)[None].expand(len(values), -1, -1)
            source = values.new_zeros(*keys.shape[:2], 2)
            logits = torch.full_like(source, torch.finfo(values.dtype).min)
            context = values.new_zeros(len(values), self.owner._bank_order_count, 2 * values.shape[-1])
            self.pending = keys, logits, context, source
            self.before = (values.detach().clone(), values.ne(0).any(-1),
                           state[4].detach().clone(), state[2].detach().clone())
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
        if language is not None and application is None:
            application = self.focus_process(state, language, previous=self.process_state)
        reduced = (reduced_operand(self.owner, state, language, application, lanes)
                   if language is not None and application is not None else None)
        if regions and reduced is not None:
            for _t in (reduced[1], reduced[2]):
                if torch.is_tensor(_t) and _t.ndim >= 2 and _t.shape[1] >= 2:
                    torch._dynamo.maybe_mark_dynamic(_t, 1)
        keys, logits, context, source, occupied = fn(
            self.owner, lanes, values, state[2], state[4], bk, ba, bo, application, reduced)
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
            self.strength, self.epsilon, self.saturation, self.opening)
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
            for _t, _d in ((keys, 1), (logits, 1), (source, 1), (ba, 0), (bo, 0)):
                if torch.is_tensor(_t) and _t.ndim > _d and _t.shape[_d] >= 2:
                    torch._dynamo.maybe_mark_dynamic(_t, _d)
        fn = regions['symbol_field_read'] if regions else _read_core
        expected, actual, known = fn(
            keys, logits, source, values, occupied, ids, orders,
            ba, bo, incoming_ids, incoming_lanes, incoming_rows)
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
