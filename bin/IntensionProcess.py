"""First-class intension processing: apply/process and unapply/unprocess on ConceptualSpace.

All operations run strictly on physical concept-row tensors ``[V, B, R, 2]``
(or ``[V, B, 2]`` normalized to ``R = 1``) with no Python host-read loops, no
concept-row-ID lookups outside ``Spaces``/``Layers``/``Symbols``, and
full autograd + ``torch.compile(fullgraph=True)`` support.
"""

from __future__ import annotations

import torch

from Memory import ParseFrontier
import Salience


def _as_field(tensor):
    """Normalize a concept tensor to ``[V, B, R, 2]``."""
    if tensor.ndim == 3:
        tensor = tensor.unsqueeze(2)
    elif tensor.ndim != 4 or tensor.shape[-1] != 2:
        raise ValueError(f"concept field must be [V, B, 2] or [V, B, R, 2], got {tuple(tensor.shape)}")
    return tensor


def _as_previous(previous, like):
    """Normalize a delayed concept state to ``[V, B, 2]`` for column lookup."""
    if previous is None:
        return None
    if previous.ndim == 4:
        previous = previous.squeeze(2) if previous.shape[2] == 1 else previous.amax(2)
    elif previous.ndim != 3 or previous.shape[-1] != 2:
        raise ValueError(f"previous concept state must be [V, B, 2] or [V, B, R, 2], got {tuple(previous.shape)}")
    return previous.to(like)


def present_stm_root(owner, stm, current, *, quantize_unidentified=True, frontier=None):
    """Read the oldest STM entry as a concept-field increment ``[V, B, 1, 2]``.

    When ``quantize_unidentified=False``, unidentified/novel STM entries receive no
    soft-quantization onto existing base concepts (they allocate a temporary concept
    with a pass-through symbol in MTM instead).
    """
    from ConceptualMatch import match
    from FieldProjection import seated_names

    V, B = current.shape[1], current.shape[0]
    rows = torch.arange(V, device=current.device)
    head = ParseFrontier.root(stm)
    root = head.clamp_min(0)
    batch = torch.arange(len(root), device=root.device)
    point = stm[ParseFrontier.BUFFER][batch, root] if frontier is None else frontier.read(stm, root)[0]
    # STM keeps no order: an unseated root's is unknown, and its point is
    # matched among the base concepts.
    order = ParseFrontier.orders(stm)[batch, root].clamp_min(0)
    names, live = seated_names(owner._concept_allocator, V, current)
    occupied = (names[:-1] >= 0) & live
    address = stm[ParseFrontier.ROWS][batch, root]
    identified = (stm[ParseFrontier.NAMED][batch, root] > 0) | (stm[ParseFrontier.CHILDREN][batch, root, 0] < 0)
    located = (rows[:, None] == address) & occupied[:, None] & identified
    activation = stm[ParseFrontier.ACTIVATIONS][batch, root]
    truth = stm[ParseFrontier.TRUTH][batch, root].to(current)
    presence = torch.stack((activation, torch.zeros_like(activation)), -1)
    evidence = torch.where(truth.ne(0).any(-1, keepdim=True), truth, presence)
    named = located[..., None] * evidence
    if not quantize_unidentified:
        return named.unsqueeze(2).to(current)
    # A deposited, unnamed point has no seat from which to derive
    # a grammatical type. A soft read can still compare its native
    # content against the basic inventory. Never assign a syntax order
    # to a missing root, a dangling application or an unresolved rule.
    bare = ((head >= 0) & (address < 0) & (stm[ParseFrontier.NAMED][batch, root] == 0)
            & (stm[ParseFrontier.CHILDREN][batch, root] < 0).all(-1)
            & (stm[ParseFrontier.OPERATOR][batch, root] < 0)
            & (stm[ParseFrontier.RULE][batch, root] < 0))
    order = torch.where(bare, 0, order)
    codes = owner.similarity_codebook.lookup_rows(rows).to(point)
    poles = [match(point[None], codes[:, None], codebook=owner.similarity_codebook, lane=lane)[0] for lane in (0, 1)]
    orders = torch.bucketize(rows, rows.new_tensor(owner._order_caps()).cumsum(0), right=True)
    matched = torch.stack(poles, -1) * ((orders[:, None] == order) & occupied[:, None])[..., None]
    return torch.where(located.any(0)[None, :, None], named, matched).unsqueeze(2).to(current)


def apply(owner, state, operand, *, combine="add"):
    """Accumulate a concept-field operand onto ``state`` (``For``/``Against`` lanes).

    Supports order-independent additive accumulation (``combine='add'``),
    max-pooling (``combine='max'``), or replacement (``combine='replace'``).
    """
    del owner
    inc = _as_field(operand)
    if state is None or combine == "replace":
        return inc
    base = _as_field(state).to(inc)
    if combine == "add":
        return base + inc
    if combine == "max":
        return torch.maximum(base, inc)
    raise ValueError(f"unsupported apply combine mode: {combine!r}")


def process(owner, current, *, previous=None, present_only=False, include_wholes=True, include_parts=True, transpose=False):
    """Run one `.forward()` pass over the cognition graph from ``current``."""
    field = _as_field(current)
    store = owner._concept_allocator.layer(0)
    has_delayed = bool(getattr(store, "_delayed_columns", False))
    if present_only:
        prev = field.new_zeros(field.shape[0], field.shape[1], 2) if has_delayed else None
    else:
        prev = _as_previous(previous, field)
    rows = torch.arange(field.shape[0], device=field.device)
    if include_wholes:
        for order in range(1, len(owner._order_caps())):
            start, end = owner.order_slice(order)
            risen = owner._concept_rung_presence(
                field, start, end, inventory_rows=rows, target_order=order, previous=prev
            )
            field = torch.cat((field[:start], torch.maximum(field[start:end], risen), field[end:]))
    if include_parts:
        field, = Salience.imagine(owner, (field,), previous=(prev,), transpose=transpose)
    return field


def compose_curried(owner, operands, *, include_parts=False, combine="add"):
    """Compose a non-empty sequence ``(x_0, ..., x_{k-1})`` in right-to-left curried order.

    ``compose_curried(owner, (alec, exercise))`` evaluates ``process(apply(alec),
    previous=process(apply(exercise), present_only=True))``, nesting arbitrarily
    across recursive operands.
    """
    if not operands:
        raise ValueError("compose_curried requires at least one operand")
    steps = []
    state = process(
        owner,
        apply(owner, None, operands[-1], combine=combine),
        present_only=True,
        include_wholes=True,
        include_parts=include_parts,
    )
    steps.append(state)
    for idx in range(len(operands) - 2, -1, -1):
        state = process(
            owner,
            apply(owner, None, operands[idx], combine=combine),
            previous=state,
            present_only=False,
            include_wholes=True,
            include_parts=include_parts,
        )
        steps.append(state)
    return state, tuple(steps)


def unprocess(owner, event, *, charted=True, previous=None, present_only=False):
    """Run one `.reverse()` step on the cognition graph.

    Returns ``(present_concepts, delayed_trace)``, where ``delayed_trace``
    captures inverse contributions targeted at delayed concept columns without
    Python host synchronization.
    """
    field = _as_field(event)
    store = owner._concept_allocator.layer(0)
    has_delayed = bool(getattr(store, "_delayed_columns", False))
    if present_only:
        prev = field.new_zeros(field.shape[0], field.shape[1], 2) if has_delayed else None
    else:
        prev = _as_previous(previous, field)
    return Salience.descend_orders(owner, field, charted=charted, previous=prev, return_delayed=True)


def unapply(owner, concepts, percept_rows=None, *, charted=True, present_only=True):
    """Read order-0 concept activity (and optional basic-percept inverse) from ``concepts``."""
    field = _as_field(concepts)
    order0_end = owner.order_slice(0)[1]
    order0 = field[:order0_end]
    if percept_rows is None:
        return order0, None
    known = Salience.past(owner, field[..., 0], present_only=present_only) if charted else None
    percepts = Salience.rows_asked(owner.order_zero, percept_rows, field, charted=charted, known=known)
    return order0, percepts


def decompose_curried(owner, event, *, steps=2, percept_rows=None, charted=True, present_only=True):
    """Run ``steps`` recursive ``unprocess`` + ``unapply`` passes along delayed traces."""
    if steps < 1:
        raise ValueError("decompose_curried requires steps >= 1")
    results = []
    cur = _as_field(event)
    for _ in range(steps):
        present_concepts, delayed_trace = unprocess(
            owner, cur, charted=charted, present_only=present_only
        )
        order0, percepts = unapply(
            owner, present_concepts, percept_rows=percept_rows, charted=charted, present_only=present_only
        )
        results.append((present_concepts, order0, percepts, delayed_trace))
        cur = delayed_trace.clamp_min(0.)
    return tuple(results)


def decompose_pair(owner, event, *, previous=None, charted=True, present_only=True):
    """Decompose a composed field or STM concept vector into two distinct parts via the graph.

    Accepts either a cognition-graph field ``[V, B, 2]`` / ``[V, B, R, 2]`` or a flat
    STM concept vector ``[B, D]``; returns ``(left, right)`` matching ``event``'s rank.
    """
    from ConceptualMatch import match
    from FieldProjection import seated_names

    if event.ndim >= 3 and event.shape[-1] == 2:
        steps = decompose_curried(owner, event, steps=2, charted=charted, present_only=present_only)
        left, right = steps[0][0], steps[1][0]
        return (left.squeeze(2), right.squeeze(2)) if event.ndim == 3 else (left, right)
    if event.ndim != 2:
        raise ValueError(f"decompose_pair expects [B, D] or [V, B, (R,) 2], got {tuple(event.shape)}")
    cb = owner.similarity_codebook
    codes = cb.W.to(event)
    V = codes.shape[0]
    B = event.shape[0]
    poles = torch.stack([match(event[None], codes[:, None], codebook=cb, lane=lane)[0] for lane in (0, 1)], -1)
    dummy = event.new_zeros(B, V, 1, 2)
    rows = torch.arange(V, device=event.device)
    names, live = seated_names(owner._concept_allocator, V, dummy)
    occupied = ((names[:-1] >= 0) & live).unsqueeze(1).unsqueeze(-1)
    field = (poles * occupied).unsqueeze(2)
    steps = decompose_curried(owner, field, steps=2, charted=charted, present_only=present_only)

    def _to_code(step_tuple):
        weights = step_tuple[0][:, :, 0, :]
        signed = (weights[..., 0] - weights[..., 1]).clamp_min(0.)
        total = signed.sum(0, keepdim=True).clamp_min(1e-6)
        return torch.einsum('vb,vd->bd', signed / total, codes.index_select(0, rows))

    return _to_code(steps[0]), _to_code(steps[1])


def dual_replay_loss(
    owner,
    target_event,
    operands,
    *,
    model=None,
    spoken_amounts=None,
    target_text=None,
    wording_weight=0.25,
    include_parts=False,
):
    """Score forward semantic replay error plus continuous spatial-pyramid wording loss."""
    replayed, _ = compose_curried(owner, operands, include_parts=include_parts)
    target = _as_field(target_event).to(replayed)
    semantic = (replayed - target).square().mean()
    if model is not None and spoken_amounts is not None and target_text is not None:
        from SentenceField import answer_charge
        wording = answer_charge(model, spoken_amounts, target_text).mean().to(semantic)
        total = semantic + float(wording_weight) * wording
    else:
        wording = semantic.new_zeros(())
        total = semantic
    return total, semantic, wording, replayed


def graph_intersection(left, right):
    """Bilattice intersection ``(min for, max against)`` over graph node fields."""
    l = _as_field(left)
    r = _as_field(right).to(l)
    return torch.stack((torch.minimum(l[..., 0], r[..., 0]), torch.maximum(l[..., 1], r[..., 1])), dim=-1)


def graph_union(left, right):
    """Bilattice union ``(max for, min against)`` over graph node fields."""
    l = _as_field(left)
    r = _as_field(right).to(l)
    return torch.stack((torch.maximum(l[..., 0], r[..., 0]), torch.minimum(l[..., 1], r[..., 1])), dim=-1)


def graph_overlap(left, right):
    """Return intersected graph field, positive support, and normalized overlap score in ``[0, 1]``."""
    l = _as_field(left)
    r = _as_field(right).to(l)
    inter = graph_intersection(l, r)
    sup_l = (l[..., 0] - l[..., 1]).clamp_min(0.0)
    sup_r = (r[..., 0] - r[..., 1]).clamp_min(0.0)
    support = (inter[..., 0] - inter[..., 1]).clamp_min(0.0)
    denom = torch.maximum(sup_l, sup_r).sum(dim=0).clamp_min(1e-6)
    score = (support.sum(dim=0) / denom).clamp(0.0, 1.0)
    return {"field": inter, "support": support, "score": score}


def extend(owner, current, *, stm=None, quantize_unidentified=True):
    """Illuminate both parts (``.reverse()``) and wholes (``.forward()``) from ``current``.

    Running upward wholes and downward parts independently from the seed prevents
    sideways bleed to sibling concepts through a shared parent. If ``stm`` is given,
    any stream whose live field is all-zero seeds from the STM root first.
    """
    field = _as_field(current)
    if stm is not None:
        current_bv = field[:, :, 0, :].transpose(0, 1)
        seed = present_stm_root(owner, stm, current_bv, quantize_unidentified=quantize_unidentified)
        empty = ~(field.abs().amax(dim=(0, 2, 3), keepdim=True) > 0)
        field = torch.where(empty, seed.to(field).expand_as(field), field)
    up = process(owner, field, present_only=True, include_wholes=True, include_parts=False)
    down = process(owner, field, present_only=True, include_wholes=False, include_parts=True, transpose=True)
    return merge_extension(owner, field, up, down)


def merge_extension(owner, field, up, down):
    """Combine the two directions only at established structural seats."""
    # An unassigned candidate can respond to every seed at random.
    # It is not a structural witness. Preserve explicit seed evidence.
    from FieldProjection import seated_names
    names, live = seated_names(owner._concept_allocator, len(field), field)
    known = (names[:-1] >= 0) & live
    seats = torch.arange(len(field), device=field.device)
    for layer in owner._concept_allocator.layer(0).orders:
        if hasattr(layer, 'full_start'):
            # Full receptive rows are provisional hypotheses. A dense
            # response alone cannot establish a shared structural edge.
            known = known & ((seats < layer.candidate_start) |
                             (seats >= layer.candidate_start + layer.n_candidates))
    return torch.where(known[:, None, None, None], torch.maximum(up, down), field)


def extend_row(owner, row, *, device=None, dtype=None):
    """Seed one-hot concept row(s) ``row`` and return their full graph ``extend()`` field."""
    V = int(owner.nVectors)
    ref = owner.similarity_codebook.W
    dev = ref.device if device is None else torch.device(device)
    dt = ref.dtype if dtype is None else dtype
    if isinstance(row, int):
        idx = torch.tensor([row], dtype=torch.long, device=dev)
    else:
        idx = torch.as_tensor(row, dtype=torch.long, device=dev).reshape(-1)
    B = max(1, int(idx.shape[0]))
    valid = (idx >= 0) & (idx < V)
    one_hot = torch.nn.functional.one_hot(idx.clamp(0, max(0, V - 1)), num_classes=V).T.to(dtype=dt)
    for_lane = torch.where(valid[None, :], one_hot, torch.zeros_like(one_hot))
    seed = torch.stack((for_lane, torch.zeros_like(for_lane)), dim=-1).unsqueeze(2)
    return extend(owner, seed)


def extend_vector(owner, point, *, order=0):
    """Match a concept/idea vector ``[D]`` or ``[B, D]`` at ``order`` and run ``extend()``."""
    from ConceptualMatch import match
    from FieldProjection import seated_names

    pt = point.unsqueeze(0) if point.ndim == 1 else point
    V = int(owner.nVectors)
    B = int(pt.shape[0])
    rows = torch.arange(V, device=pt.device)
    codes = owner.similarity_codebook.lookup_rows(rows).to(pt)
    poles = [match(pt[None], codes[:, None], codebook=owner.similarity_codebook, lane=lane)[0] for lane in (0, 1)]
    dummy = pt.new_zeros(B, V, 2)
    names, live = seated_names(owner._concept_allocator, V, dummy)
    occupied = (names[:-1] >= 0) & live
    orders = torch.bucketize(rows, rows.new_tensor(owner._order_caps()).cumsum(0), right=True)
    req = torch.as_tensor(order, device=pt.device, dtype=orders.dtype)
    if req.ndim == 0:
        order_mask = orders[:, None] == req
    else:
        order_mask = orders[:, None] == req.reshape(1, B)
    matched = (torch.stack(poles, dim=-1) * (order_mask & occupied[:, None])[..., None]).unsqueeze(2)
    # Independent candidate readings are distinct basis components.
    # Pool their evidence by lane with the Euclidean norm, so a shared
    # part accumulates support without coherent linear amplification.
    result = torch.zeros_like(matched)
    for chunk in matched.any((1, 2, 3)).nonzero().flatten().split(32):
        if len(chunk):
            seeds = matched[:, None] * (rows[:, None] == chunk)[..., None, None, None]
            lifted = extend(owner, seeds.flatten(1, 2))
            components = lifted.unflatten(1, (len(chunk), B))
            result = torch.linalg.vector_norm(torch.cat((result[:, None], components), 1), dim=1)
    # One point can match several indistinguishable seats. Its direct
    # activation has a single unit of energy per lane. The lower and
    # higher witnesses above were read conditionally on each identity.
    direct = matched / torch.linalg.vector_norm(matched, dim=0, keepdim=True).clamp_min(1.)
    return torch.where(order_mask[..., None, None], direct, result)


def intend(owner, current):
    """Spreading-activation triangulation over ``current``, selecting the peak concept."""
    field = _as_field(current)
    up = process(owner, field, present_only=True, include_wholes=True, include_parts=False)
    down = process(owner, field, present_only=True, include_wholes=False, include_parts=True, transpose=True)
    return peak(field, up, down)


def peak(field, up, down):
    """Select the triangulated peak on already traversed fields."""
    extended = torch.maximum(up, down)
    up_for_gain = (up[..., 0] - field[..., 0]).clamp_min(0.0)
    down_for_gain = (down[..., 0] - field[..., 0]).clamp_min(0.0)
    up_ag_gain = (up[..., 1] - field[..., 1]).clamp_min(0.0)
    down_ag_gain = (down[..., 1] - field[..., 1]).clamp_min(0.0)
    propagated_net = (up_for_gain + down_for_gain) - (up_ag_gain + down_ag_gain)
    direct_net = field[..., 0] - field[..., 1]
    multi = (direct_net > 1e-4).sum(dim=0, keepdim=True) >= 2
    has_prop = propagated_net.amax(dim=0, keepdim=True) > 1e-4
    score = torch.where(multi & has_prop, propagated_net, torch.maximum(direct_net, propagated_net))
    V = field.shape[0]
    best_idx = score.argmax(dim=0)
    best_val = score.amax(dim=0, keepdim=True)
    mask = torch.nn.functional.one_hot(best_idx, num_classes=V).permute(2, 0, 1).to(dtype=extended.dtype)
    mask = torch.where(best_val > 0, mask, torch.zeros_like(mask))
    return extended * mask.unsqueeze(-1)


def check_mereological_homomorphism(owner, row_a, row_b, *, order=None):
    """Compare graph ``intersection/union(extend(A), extend(B))`` against idea ``extend(conjunction/disjunction(A, B))``."""
    from Language import ConjunctionLayer, DisjunctionLayer

    resolved_order = owner._row_order(int(row_a)) if order is None else int(order)
    ext_a = extend_row(owner, int(row_a))
    ext_b = extend_row(owner, int(row_b))
    graph_inter = graph_intersection(ext_a, ext_b)
    graph_uni = graph_union(ext_a, ext_b)

    vec_a = owner.similarity_codebook.lookup_rows([int(row_a)])
    vec_b = owner.similarity_codebook.lookup_rows([int(row_b)])
    conj = ConjunctionLayer()
    disj = DisjunctionLayer()
    derived = getattr(owner.similarity_codebook, "mereology", None)
    if derived is not None:
        layout = (int(derived.percept_event_width), int(derived.code_width))
        conj.meaning_layout = layout
        disj.meaning_layout = layout
    conj_vec = conj.compose(vec_a, vec_b)
    disj_vec = disj.compose(vec_a, vec_b)
    idea_inter = extend_vector(owner, conj_vec, order=resolved_order).to(graph_inter)
    idea_uni = extend_vector(owner, disj_vec, order=resolved_order).to(graph_uni)

    def _sup(f):
        return (f[:, 0, 0, 0] - f[:, 0, 0, 1]).clamp_min(0.0)

    def _metrics(g, i, limit=None):
        gs = (_sup(g)[:limit] if limit is not None else _sup(g)).detach()
        is_ = (_sup(i)[:limit] if limit is not None else _sup(i)).detach()
        gs_n = gs / gs.norm().clamp_min(1e-6)
        is_n = is_ / is_.norm().clamp_min(1e-6)
        l1 = float((gs_n - is_n).abs().mean().item())
        cos = float(torch.nn.functional.cosine_similarity(gs.unsqueeze(0), is_.unsqueeze(0), dim=-1).item())
        return l1, cos

    o0_end = int(owner.order_slice(0)[1])
    c_l1, c_cos = _metrics(graph_inter, idea_inter)
    d_l1, d_cos = _metrics(graph_uni, idea_uni)
    _, parts_c_cos = _metrics(graph_inter, idea_inter, limit=o0_end)
    _, parts_d_cos = _metrics(graph_uni, idea_uni, limit=o0_end)
    return {
        "conjunction_l1": c_l1,
        "conjunction_cosine": c_cos,
        "disjunction_l1": d_l1,
        "disjunction_cosine": d_cos,
        "parts_conjunction_cosine": parts_c_cos,
        "parts_disjunction_cosine": parts_d_cos,
        "graph_overlap_score": float(graph_overlap(ext_a, ext_b)["score"].detach().reshape(-1)[0].item()),
        "idea_conjunction_support": float(_sup(idea_inter).detach().sum().item()),
        "graph_inter": graph_inter,
        "idea_inter": idea_inter,
        "graph_union": graph_uni,
        "idea_union": idea_uni,
    }


def prepare_compiled(owner, device=None):
    """Pre-warm all sparse sigma layouts and dynamic marks outside ``torch.compile``."""
    store = owner._concept_allocator.layer(0)
    dev = next(owner.parameters()).device if device is None else torch.device(device)
    if getattr(owner, "order_zero", None) is not None:
        owner._mark_sparse_sigma_dynamic(owner.order_zero, dev)
    for sigma in store.orders:
        owner._mark_sparse_sigma_dynamic(sigma, dev)
    if getattr(store, "_thing_columns", False):
        store._active_owner_cols(dev)
        store._symbol_members(dev)
    return owner
