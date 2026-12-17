"""Recall by an operator tree's extension, and two distinct truth readings."""
from dataclasses import replace
import torch
from Extension import ConceptSet, Context, MEREOLOGICAL, Node, combine


def matches(store, forest, *, start=None, stop=None):
    """Evaluate each operand over the whole row window, then its operators.

    A stored against reading opposes the positive question, and vice versa.
    No row is decoded or visited in the sparse tensor product.
    """
    from EpisodicMemory import matches as product
    from FieldLogic import reduce
    if '_requests' in store.__dict__ and forest:
        from MemoryCache import GATHERED, request
        def search(durable):
            # The same product over every window of LTM, best rows first.
            scores = torch.cat([matches(durable, forest, start=at, stop=min(at + durable.ltm_window, len(durable)))
                .values[:, 0] for at in range(0, len(durable), durable.ltm_window)]) if len(durable) else store.trust[:0]
            best = torch.argsort(scores, descending=True, stable=True)[:GATHERED]
            return best[scores[best] > 0].tolist()
        request(store, search)
    start = max(0,len(store)-store.ltm_window) if start is None else start
    stop = len(store) if stop is None else stop
    concepts, values = store.episodic_concepts[start:stop],store.episodic_values[start:stop]
    indices = torch.arange(start,stop,device=concepts.device)
    owner_ref = store.__dict__.get('_concept_owner')
    owner = None if owner_ref is None else owner_ref()
    def operand(field):
        if not len(field.ids) or field.missing:
            return ConceptSet(indices,values.new_zeros(len(indices),2),field.missing)
        ids = field.ids
        if owner is None:
            orders = torch.where(ids >= 0, 0, -1)
            count = 1
        elif not hasattr(owner._concept_allocator, 'layer'):
            # External stores can supply orders without physical seat blocks.
            orders = ids.new_tensor([owner._concept_allocator.order_of(cid) if cid >= 0 else -1
                                     for cid in ids.tolist()])
            count = len(owner._order_caps())
        else:
            seats = owner._concept_allocator.layer(0).concept_rows(ids)
            caps = owner._order_caps()
            ends = seats.new_tensor(caps).cumsum(0)[:-1]
            orders = torch.where(seats >= 0, torch.bucketize(seats, ends, right=True), -1)
            count = len(caps)
        positive,present = product(concepts,values,ids,field.values,orders,order_count=count)
        negative,_ = product(concepts,-values,ids,field.values,orders,order_count=count)
        poles = reduce(torch.stack((positive,negative),-1),operation='intersection',dim=1,mask=present)
        return ConceptSet(indices,poles)
    def visit(node):
        if node.context.open:
            return ConceptSet(indices,values.new_zeros(len(indices),2),True)
        if node.operator is None or (node.context.name or node.operator.rule_name) in MEREOLOGICAL:
            # Projected concept identities are the recall cue. Episodic row
            # addresses themselves have no position in the concept hierarchy.
            return operand(node.field)
        return node.operator.compose_extend(*(visit(child) for child in node.children),
            context=replace(node.context,rows=True))
    result = tuple(visit(root) for root in forest)
    return (combine(result,'union') if result else ConceptSet(indices,values.new_zeros(len(indices),2)))


def field_forest(field, stream=0):
    ids = field.concept_ids if field.concept_ids.ndim == 1 else field.concept_ids[:,stream]
    values = (field.evidence[:,stream].amax(1) if field.evidence.shape[2]
              else field.evidence.new_zeros(len(ids),2))
    return (Node(ConceptSet(ids,values)),)


def forest(owner, meaning, *, work=None):
    """Unrecorded ideas use the ordinary generate walk, never a stored tree."""
    if meaning.extension:
        return meaning.extension
    model = owner._model
    if model is None or not callable(getattr(model,'generate',None)):
        return ()
    if work is not None and not work.remaining:
        work.require('generate')
    from Generative import walk_bank
    from Output import PreparedGeneration
    root = meaning.roles[None]
    bank = walk_bank(model,root,None)
    prepared = PreparedGeneration((),root,bank,None,torch.is_grad_enabled())
    tick = model.present()
    generated = model.generate(root,structure=None,occupied=meaning.role_mask[None],
        infix_rows=(True,),walk_options={},prepared=prepared,
        references=(tuple(ref if ref is not None and ref[0] == 'sym' else None for ref in meaning.role_refs),),
        when=torch.tensor([[[tick,tick+1]]],device=root.device),work=work)
    if bool(generated.truncated.any()):
        if work is not None and not work.remaining:
            from QueryWork import QueryWorkExhausted
            raise QueryWorkExhausted('shared query work_budget exhausted during generation')
        return ()
    return generated.extension[0]


def signed_occurrences(trust, scores):
    """Apply signed occurrence trust once to both independent match lanes."""
    oriented = torch.where(trust[..., None] < 0, scores.flip(-1), scores)
    lanes = oriented * trust.abs()[..., None]
    return lanes, lanes * oriented.eq(1)


def occurrence_winners(trust, matches, limits, remaining):
    """Select bounded witnesses for [B, occurrences, poles] on the device.

    Buy each distinct winner once in exact-for, exact-against, for, against
    order. Its other lanes remain available even after the budget runs out.
    Cutoff codes are 0 complete, 1 record limit and 2 work exhausted.
    """
    lanes, exact = signed_occurrences(trust, matches)
    scores = torch.cat((exact, lanes), -1)
    # An empty window still has a silent row. No witness can name it.
    if not scores.size(1):
        scores = scores.new_zeros(scores.size(0), 1, 4)
    best = scores.argmax(1)
    offers = scores.gather(1, best[..., None].expand(-1, -1, 4))
    order = torch.arange(4, device=scores.device)
    valid = offers.diagonal(dim1=1, dim2=2) > 0
    duplicate = ((best[:, :, None] == best[:, None, :]) & valid[:, None, :]
                 & (order[:, None] > order[None])).any(-1)
    distinct = valid & ~duplicate
    room = torch.minimum(limits, remaining)
    admitted = distinct & (distinct.long().cumsum(1) <= room[:, None])
    rows = torch.where(admitted, best, -1)
    values = torch.where(admitted[..., None], offers, 0.).amax(1)
    wins = admitted[..., None] & (offers == values[:, None, :]) & (values[:, None, :] > 0)
    missing = scores.size(1)
    winner = torch.where(wins, best[..., None], missing).amin(1)
    cutoff = torch.where(distinct.sum(1) > room, torch.where(limits <= remaining, 1, 2), 0)
    return rows, torch.where(winner == missing, -1, winner), values, cutoff


def existence(store, results):
    """Brightest witnessed row, plus the exact-content part usable as proof."""
    lanes, exact = signed_occurrences(store.trust[results.ids], results.values)
    zero = results.values.new_zeros(2)
    return (lanes.amax(0), exact.amax(0)) if len(results.ids) else (zero, zero)


def orient_relation(meaning, result):
    """Read a relation's proof on the requested positive or negative form.

    A retained relation names the positive claim. Its query's outer unary
    operators still act on that claim, just as they act on entry matches.
    """
    from ThoughtReferences import bindings
    invert, withheld, expressed = False, False, False
    if len(meaning.extension) == 1:
        node = meaning.extension[0]
        while node.operator is not None and len(node.children) == 1:
            operator = getattr(node.operator, 'gl', node.operator)
            effect = getattr(operator, 'polarity_effect', None)
            if effect == 'invert':
                invert, expressed = not invert, True
            elif effect == 'exclude':
                withheld, expressed = True, True
            node = node.children[0]
    if not expressed:
        invert = (not meaning.polarity) != bool(bindings(meaning).get('_operand_negated'))
    if withheld:
        return dict(result,support_true=0.,support_false=0.,path=(),against_path=(),
                    witnesses=(),frames=(),value=())
    if invert:
        return dict(result,support_true=result['support_false'],support_false=result['support_true'],
                    path=result.get('against_path',()),against_path=result.get('path',()))
    return result


def pervasion(owner, meaning, *, work, max_records, max_steps=8):
    """A higher-order relation covers the subject; members are never a census."""
    from Memory import SYMBOL
    from ConceptHierarchy import classes
    from Taxonomy import capture_taxonomy
    subject,prop = meaning.role_refs[0],meaning.role_refs[2]
    if subject is None or prop is None or subject[0] != 'sym' or prop[0] != 'sym':
        return dict(support_true=0.,support_false=0.,path=(),records_scanned=0,incomplete=())
    alloc = owner._concept_allocator
    kinds = classes(owner)
    targets = ((prop[1],) if prop[1] in kinds else tuple(cid for cid in kinds
        if alloc.relate_idx.get(('part-base',cid)) == (SYMBOL,prop[1])))
    if not targets:
        return dict(support_true=0.,support_false=0.,path=(),records_scanned=0,incomplete=())
    view = capture_taxonomy(owner,max_nodes=max_records,max_records=max_records,
                            focus=(subject,*(('sym',cid) for cid in targets)),work=work)
    results = [view.part_of(subject,('sym',cid),max_steps=max_steps,max_expansions=max_records,work=work)
               for cid in targets]
    best = max(results,key=lambda item:item['support_true'])
    against = max(results,key=lambda item:item['support_false'])
    return orient_relation(meaning,dict(best,support_false=against['support_false'],
                                       against_path=against.get('against_path',())))
