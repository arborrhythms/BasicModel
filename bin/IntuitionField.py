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
        if (getattr(model, '_sentence_training', False) and not getattr(owner, '_online_learning_frozen', False)
                and not getattr(model, 'activation_placement', False)):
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


def read(owner, *, row, work, operand=None):
    """Predict from a selected premise, or the open observation for field reads."""
    from Meaning import ConceptualMeaning
    from SentenceField import knowing, publish
    from FieldProjection import close, inventory, parts
    from Understanding import ConceptualField
    work.require('field')
    model = getattr(owner, '_model', None)
    if model is None:
        return
    opened = getattr(owner, '_concept_prediction_open', False)
    if operand is None and not opened:
        return
    width = owner._order_caps()[0]
    if operand is None:
        premise = owner._observed_knowing[row:row + 1, :width]
    else:
        points = [operand]
        if isinstance(operand, ConceptualMeaning):
            known = {int(owner.concept_id_at_row(r)) for r in inventory(owner)}
            points = [ref[1] if ref and ref[0] == 'sym' and int(ref[1]) in known else value
                      for value, ref, active in zip(operand.roles, operand.role_refs, operand.role_mask)
                      if active]
        if not points:
            return
        premise = torch.stack([observed(owner, parts(owner, point))[0][:, :width]
                               for point in points]).amax(0)
    prediction = intuited(owner, premise.detach())
    if not opened:
        return prediction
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
    return prediction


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
    ids = torch.tensor(columns, device=device)
    if scalar:
        # A scalar and a whole spelling have individual native addresses.
        # Avoid rewriting shared letter inputs during a new association.
        atoms = ids.new_tensor([reading['percept'] for reading in scalar.values()])
        forms = ids.new_tensor([r for group in basic.form_rows.values() for r in group])
        paired = pixels * torch.isin(ids, atoms)
        whole = words * torch.isin(ids, forms)
        both = paired.gt(0).sum(-1).eq(1) & whole.gt(0).sum(-1).eq(1)
        pairs = torch.stack((whole[both], paired[both]), 1).unique(dim=0)
        if len(pairs):
            model._paired_openings.append((ids, pairs, True))
        pixels = pixels * ~torch.isin(ids, atoms)
    valid = words.any(-1) & pixels.any(-1)
    pairs = torch.stack((words[valid], pixels[valid]), 1).unique(dim=0)
    if len(pairs):
        model._paired_openings.append((ids, pairs))


@torch.no_grad()
def learn_pairs(owner, openings):
    """Competitive Hebbian update of shared Sigma rows after a successful step.

    Distributed patterns share a unit budget. Two atomic readings only
    change their own columns. Rank by the weaker cosine so shared
    letters cannot win without object evidence.
    Update between pairs, including within a single batched opening.
    """
    import torch.nn.functional as F
    sigma = owner.order_zero
    weights = sigma.candidate_weight
    against = getattr(sigma, 'candidate_against', None)
    frozen = owner._frozen_rows()
    free = torch.tensor([sigma.candidate_start + i not in frozen
                         for i in range(len(weights))], device=weights.device)
    for opening in openings:
        columns, pairs = opening[:2]
        atomic = len(opening) == 3 and opening[2]
        inputs = F.normalize(pairs.to(weights), p=1, dim=-1)
        patterns = weights.new_zeros(len(inputs), 2, weights.shape[1])
        patterns.scatter_add_(2, columns.expand_as(inputs), inputs)
        for pattern in patterns:
            support = F.normalize(weights, dim=1) @ F.normalize(pattern, dim=1).T
            score = support.amin(1).masked_fill(~free, -torch.inf)
            if atomic:
                # Reserve only two links of a diffuse row. Reuse the seat
                # when both links already agree, otherwise leave previously
                # specialized rows alone.
                scale = 1. / weights.shape[1]
                linked = weights @ pattern.T
                available = (weights.amax(1) < 4 * scale) | (linked.amin(1) >= 4 * scale)
                score = score.masked_fill(~available, -torch.inf)
            winner = score.argmax().reshape(1)
            rate = free.index_select(0, winner)[:, None].to(weights) * .5
            row = weights.index_select(0, winner)
            if atomic:
                rate = rate * available.index_select(0, winner)[:, None]
                # Keep both weights above the diffuse background while
                # preserving the gain of the inverse for unrelated stimuli.
                linked = pattern.sum(0, keepdim=True) > 0
                update = row.lerp(torch.full_like(row, min(.25, 16 * scale)), rate)
                weights.index_copy_(0, winner, torch.where(linked, update, row))
            else:
                weights.index_copy_(0, winner, row.lerp(pattern.mean(0, keepdim=True), rate))
            if not atomic and against is not None:
                against.index_copy_(0, winner, against.index_select(0, winner) * (1 - rate))
            if hasattr(owner, '_concept_allocator'):
                _lift_pair(owner, sigma.candidate_start + winner, frozen, rate)


def _lift_pair(owner, source, frozen, rate):
    """Follow one shared sensory winner up the current-order symbol columns.

    Only the preceding order participates. Each competition reuses an
    established input or specializes a diffuse row. Neither pole changes sign.
    """
    store = owner._concept_allocator.layer(0)
    for pi, sigma in zip(getattr(store, 'field_pi', ()), getattr(store, 'orders', ())):
        if (not hasattr(pi, 'full_start') or not hasattr(sigma, 'source_range')
                or getattr(sigma, 'candidate_against', None) is None or not len(sigma.candidate_weight)):
            break
        index = source - pi.candidate_start
        weights = sigma.candidate_weight
        against = sigma.candidate_against
        lo, hi = sigma.source_range
        mass = weights[:, lo:hi].square().sum(1) + against[:, lo:hi].square().sum(1)
        score = weights.index_select(1, source)[:, 0] / mass.sqrt().clamp_min(torch.finfo(weights.dtype).eps)
        free = torch.tensor([sigma.candidate_start + i not in frozen
                             for i in range(len(weights))], device=weights.device)
        winner = score.masked_fill(~free, -torch.inf).argmax().reshape(1)
        rate = rate * free.index_select(0, winner)[:, None]
        gain = pi.candidate_gain
        old = gain.index_select(0, index)
        gain.index_copy_(0, index, torch.lerp(old, torch.ones_like(old), rate.flatten()))
        for bank in (weights, against):
            row = bank.index_select(0, winner) * (1 - rate)
            if bank is weights:
                row.scatter_add_(1, source[:, None], rate)
            bank.index_copy_(0, winner, row)
        source = sigma.candidate_start + winner
