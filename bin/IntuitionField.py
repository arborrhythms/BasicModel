"""Observe the open field; intuit deposits its own map's intuited field and
closes definitions."""
import torch


def observed(owner, field):
    """Place the field's independent lanes at their fixed inventory addresses."""
    from SentenceField import inventory
    rows = inventory(owner, field)
    evidence = field.evidence.amax(2).transpose(0, 1)
    batch = torch.arange(len(evidence), device=rows.device)
    if rows.ndim == 1:
        rows_by_page = rows.expand(len(evidence), -1)
    else:
        rows_by_page = rows.T
    # Each page's last seat absorbs its unpublished rows. Index assignment
    # keeps the original pullback into repeated sources at an occupied seat.
    held = evidence.new_zeros(len(evidence), owner.nVectors + 1, 2)
    held[batch[:, None], torch.where(rows_by_page >= 0, rows_by_page, owner.nVectors)] = evidence
    return held[:, :owner.nVectors], rows


def open_field(model, field, *, bracket=None):
    """Capture the observed field once, before expect reads its basic block."""
    owner = model._concept_owner()
    knowing, rows = observed(owner, field)
    source = getattr(model, "inputSpace", None)
    if (getattr(model, '_sentence_training', False) and torch.is_grad_enabled()
            and not getattr(owner, '_online_learning_frozen', False)
            and (getattr(source, '_scenes', None) is not None
                 or getattr(source, '_scalar_values', None) is not None)):
        associate_opening(model, field)
    model._intuition_bracket = bracket
    with torch.no_grad():
        owner._observed_knowing[:len(knowing)].copy_(knowing.detach())
        if getattr(model, '_sentence_training', False) and not getattr(owner, '_online_learning_frozen', False):
            # Estimate against the OA geometry and weights, before priming,
            # focused attention, sentence-close definitions or optimization.
            from ConceptEvidence import coincidence, simultaneous
            from ConceptPlacement import opening_moves
            evidence = field.evidence.detach()
            if field.when is not None:
                evidence = simultaneous(evidence, coincidence(field.when))
            model._placement_openings.extend(opening_moves(
                owner, evidence, evidence.ne(0).any((0, 2, 3)), rows=rows))
    return field


def intuited(owner, observed):
    """The intuited field ``[B, W0, 2]`` of the observed concepts of order
    zero ``observed`` ``[B, W0, 2]``: intuit's own map (a free Pi, the Not and
    a Sigma), one signed number for each concept held as its two lanes."""
    from Layers import signed_lanes
    if owner.intuit_map is None:
        return torch.zeros_like(observed)
    return signed_lanes(owner.intuit_map(observed.transpose(-1, -2)))


def read(owner, *, row, work):
    """Deposit the intuited field in the open basic field, marked as
    intuition, and propagate; no operand."""
    from SentenceField import knowing, publish
    from FieldProjection import close, inventory
    from Understanding import ConceptualField
    work.require('field')
    model = getattr(owner, '_model', None)
    if model is None:
        return
    if not getattr(owner, '_concept_prediction_open', False):
        return
    width = owner._order_caps()[0]
    prediction = intuited(owner, owner._observed_knowing[row:row + 1, :width].detach())
    model._intuited = dict(model.__dict__.get('_intuited') or {})
    model._intuited[row] = prediction
    field = knowing(model)
    rows = inventory(owner)
    row_cids = [int(owner.concept_id_at_row(r)) for r in rows]
    ids = field.concept_ids.new_tensor(row_cids)
    lookup = {cid: index for index, cid in enumerate(row_cids)}
    evidence = field.evidence.new_zeros(len(rows), *field.evidence.shape[1:])
    # Preserve every existing order and stream; only this stream's basic
    # block receives the new independent evidence.
    for stream in range(evidence.shape[1]):
        current = field.concept_ids if field.concept_ids.ndim == 1 else field.concept_ids[:,stream]
        for index, cid in enumerate(current.tolist()):
            if cid in lookup:
                evidence[lookup[cid],stream] = field.evidence[index,stream]
    locations = field.where[row,:,1] > field.where[row,:,0]
    bracket = getattr(model, '_intuition_bracket', None)
    if bracket is not None:
        locations &= (field.where[row] == bracket[row]).all(-1)
    # Each read of ``evidence`` that is written back is a copy: a view saved
    # for backward and then overwritten would tie the graph to itself, and
    # such a graph is never freed.
    for index, address in enumerate(rows):
        if address < prediction.shape[1]:
            addition = prediction[0,address][None] * locations[:,None]
            evidence[index,row] = torch.maximum(evidence[index,row].clone(), addition)
    # Closure writes only the active stream; another stream's field is held.
    evidence[:,row:row+1] = close(owner, rows, evidence[:,row:row+1].clone())
    publish(model, ConceptualField(ids, evidence, field.where, field.when, field.percepts))


def complete(model, present, registry):
    """intuit's map is taught by the field that thought leaves: what it
    intuited from the observed concepts against the concepts of order zero
    that thought left, detached. The output's cost reaches it through what
    it deposited."""
    owner = model._concept_owner()
    called = model.__dict__.pop('_intuited', None)
    if owner.intuit_map is None or not called:
        return
    from SentenceField import knowing
    left, _ = observed(owner, knowing(model))
    width = owner._order_caps()[0]
    error = present.new_zeros(len(present), dtype=torch.float)
    for row, prediction in called.items():
        if row < len(present):
            target = left[row:row + 1, :width].detach().to(prediction)
            error = error.index_put((torch.tensor([row], device=error.device),),
                                    (prediction - target).square().mean((1, 2)).to(error))
    rows = torch.tensor(sorted(r for r in called if r < len(present)), dtype=torch.long, device=present.device)
    active = torch.zeros_like(present).index_fill(0, rows, True) & present
    registry.error('intuition.field', error, 1., mask=active, category='output')


def maximal_forms(readings, forms):
    """Withhold a fragment only where its longer form is also present."""
    edges = [(part, whole) for part, small in enumerate(forms) if small
             for whole, large in enumerate(forms) if len(small) < len(large) and small in large]
    if not edges:
        return readings
    part, whole = torch.tensor(edges, device=readings.device).T
    shadow = torch.zeros_like(readings).index_add(-1, part, readings.index_select(-1, whole))
    return readings.masked_fill(shadow > 0, 0.)


@torch.no_grad()
def associate_opening(model, field):
    """Collect coincident sensory content before focused attention changes it.

    Location is common to many objects. Keep it as a witness, outside the
    content competing for one Order-0 receptive field.
    """
    from ConceptEvidence import coincidence, simultaneous
    owner = model._concept_owner()
    sigma = getattr(owner, 'order_zero', None)
    perception = getattr(owner, '_percept_field', None)
    if (not getattr(sigma, 'n_candidates', 0) or perception is None
            or field.when is None or not perception.keys):
        return
    basic = owner.basic_percepts
    columns = [key[1] for key in perception.keys]
    device = field.evidence.device
    content = torch.tensor([r not in basic.place_rows and r not in basic.where_seats
                            for r in columns], device=device)
    # The scalar join can append an extent outside the original bank.
    values = perception.values[..., 0].detach().float()
    scalar = getattr(model, '_scalar_present', None)
    if scalar and field.where.shape[1] == values.shape[2] + 1:
        extra = values.new_zeros(len(scalar), values.shape[1], 1)
        for index, (stream, reading) in enumerate(scalar.items()):
            columns.append(reading['percept'])
            extra[index, stream, 0] = 1.
        values = torch.cat((torch.nn.functional.pad(values, (0, 1)),
                            torch.nn.functional.pad(extra, (values.shape[2], 0))))
        content = torch.nn.functional.pad(content, (0, len(scalar)), value=True)
    count = values.shape[2]
    if not count:
        return
    start, end = field.where[:, :count].unbind(-1)
    def inside(name):
        lo, hi = model.where_registry.slices.get(name, (0, 0))
        return (start >= lo) & (end <= hi) & (end > start)

    times = coincidence(field.when[:, :count])
    def response(mask):
        support = times & mask[:, None]
        return simultaneous(values[..., None], support)[..., 0].permute(1, 2, 0) * content

    words, pixels = response(inside('text')), response(inside('scene') | inside('scalar'))
    if scalar:
        # A previously admitted substring can be active in several
        # different names. Keep its own sensory response, but teach
        # the scalar association to the containing form in this extent.
        from FieldReverse import spelling
        active = words.any((0, 1)).nonzero().flatten()
        forms = [spelling(basic, columns[j]) for j in active.tolist()]
        whole = maximal_forms(words.index_select(-1, active), forms)
        words.index_copy_(-1, active, whole)
    valid = words.any(-1) & pixels.any(-1)
    pairs = torch.stack((words[valid], pixels[valid]), 1).unique(dim=0)
    if len(pairs):
        model._paired_openings.append((torch.tensor(columns, device=device), pairs))


@torch.no_grad()
def learn_pairs(owner, openings):
    """Competitive Hebbian update of shared Sigma rows after a successful step.

    Each modality supplies half the unit budget. An already tuned row
    wins for a repeated pair. A row selective for a different pair has
    less cosine support than a free row on unrelated inputs.
    """
    import torch.nn.functional as F
    sigma = owner.order_zero
    weights = sigma.candidate_weight
    against = getattr(sigma, 'candidate_against', None)
    frozen = owner._frozen_rows()
    free = torch.tensor([sigma.candidate_start + i not in frozen
                         for i in range(len(weights))], device=weights.device)
    for columns, pairs in openings:
        inputs = F.normalize(pairs.to(weights), p=1, dim=-1).mean(1)
        patterns = weights.new_zeros(len(inputs), weights.shape[1])
        patterns.scatter_add_(1, columns.expand_as(inputs), inputs)
        aligned = F.normalize(weights, dim=1) @ F.normalize(patterns, dim=1).T
        winners = aligned.masked_fill(~free[:, None], -torch.inf).argmax(0)
        assigned = F.one_hot(winners, len(weights)).T.to(weights) * free[:, None]
        centers = F.normalize(assigned, p=1, dim=1) @ patterns
        rate = assigned.any(1, keepdim=True).to(weights) * .5
        weights.lerp_(centers.to(weights), rate)
        if against is not None:
            against.mul_(1 - rate)
