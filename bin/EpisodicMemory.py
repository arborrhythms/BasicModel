"""The flat operated extension beside each durable idea."""
from dataclasses import replace
import torch
from Understanding import ConceptualField


@torch.no_grad()
def experience(poles, intrinsic):
    """Freeze bodily observation and signed outcome at the store decision."""
    pleasure, pain = poles.detach().unbind(-1)
    trace = (pain - pleasure + intrinsic.detach()).clamp(-1., 1.)
    return torch.stack((pleasure, pain, trace), -1)


RECALL_UCS_SCALE = 0.5


def recall_cost(trace, row, hit, spent, *, scale=RECALL_UCS_SCALE):
    """One downweighted transfer per memory per lane. Repeated pulls still pay effort."""
    fresh = hit & ~spent.gather(1, row[:, None]).squeeze(1)
    transfer = torch.where(fresh, scale * trace[row], 0.)
    used = spent | (hit[:, None] & (torch.arange(spent.size(1), device=row.device) == row[:, None]))
    return transfer.detach(), used


@torch.no_grad()
def select(field,capacity,present):
    """The strongest field readings, over all orders, in one fixed list."""
    B=field.evidence.shape[1]
    ids=torch.full((B,capacity),-1,device=field.evidence.device,dtype=torch.long)
    values=field.evidence.new_zeros(B,capacity)
    if not capacity or not field.evidence.shape[2] or not len(field.concept_ids):
        return ids,values
    concepts=field.concept_ids[:,None].expand(-1,B) if field.concept_ids.ndim==1 else field.concept_ids
    strongest=field.evidence.amax(2).permute(1,0,2).reshape(B,-1)
    source=concepts.T[:,:,None].expand(-1,-1,2).reshape(B,-1)
    rank=strongest.masked_fill(source<0,-1).argsort(dim=-1,descending=True,stable=True)
    count=min(capacity,rank.shape[1]);rank=rank[:,:count]
    chosen=strongest.gather(1,rank)
    active=(chosen>0)&present[:,None]
    ids[:,:count]=torch.where(active,source.gather(1,rank),-1)
    values[:,:count]=torch.where(active,chosen*torch.where(rank.remainder(2)==0,1,-1),0.)
    return ids,values


def stage(model,sid,present,field):
    store=model.symbolSpace.ltm_store
    if store is None:
        return
    model._sentence_episodes[int(sid)]=select(field,store.episodic_capacity,present)


@torch.no_grad()
def write(store,index,entry):
    if entry is None or not isinstance(index,int) or not store.episodic_capacity:
        return
    for name,value in zip(('episodic_concepts','episodic_values'),entry):
        getattr(store,name)[index].copy_(value.detach())
    count(store,'written',int(bool((entry[0]>=0).any())))


def matches(concepts,values,question_ids,question_values,question_orders, *, order_count=None):
    """One gather over the flat window, independently reduced at each order."""
    ids,permutation=question_ids.sort()
    q,orders=question_values[permutation],question_orders[permutation]
    K = max(1, int(orders.max()) + 1) if order_count is None else order_count
    positions=torch.searchsorted(ids,concepts).clamp_max(max(0,len(ids)-1))
    found_orders=orders[positions]
    valid=(concepts>=0)&(ids[positions]==concepts)&(found_orders>=0)
    lanes=values.lt(0).long();strength=values.abs()
    same=(concepts[:,:,None]==concepts[:,None,:])&(lanes[:,:,None]==lanes[:,None,:])
    slots=torch.arange(concepts.shape[1],device=concepts.device)
    better=(strength[:,None,:]>strength[:,:,None])|((strength[:,None,:]==strength[:,:,None])&(slots[None,:]<slots[:,None]))
    strongest=~(same&better).any(-1)
    product=q[positions].gather(-1,lanes[...,None]).squeeze(-1)*strength*valid*strongest
    numerator=values.new_zeros(len(values),K).scatter_add_(1,found_orders.clamp_min(0),product)
    denominator=q.new_zeros(K).scatter_add_(0,orders.clamp_min(0),q.square().sum(-1)*(orders>=0))
    return (numerator/denominator.clamp_min(torch.finfo(q.dtype).tiny)).clamp(max=1),denominator>0


def relevance(results, present):
    """Intersect result vectors; another result over rows joins this axis."""
    from FieldLogic import reduce
    poles = torch.stack((results, torch.zeros_like(results)), -1)
    return reduce(poles, operation='intersection', dim=1, mask=present)[..., 0]


def stm_address(stm, row):
    """The place of the held query, when available. Its time is no address:
    a temporal cue is matched through the whole intension."""
    from Memory import ParseFrontier
    state = getattr(stm, 'state', None)
    if state is None or not 0 <= row < len(state[0]):
        return {}
    top = int(ParseFrontier.at(state)[row])
    if top < 0:
        return {}
    # ThoughtChunks deposits -1 for a thought without a perceptual place.
    # It must not suppress a content recall with a negative location cue.
    where = state[ParseFrontier.WHERE][row, top]
    return dict(where=where) if bool((where > 0).any()) else {}


def recall(store, cue, *, stream=0, max_records, work=None, references=(), excluded=(),
          where=None):
    """Rank retained episodes by content and place, then read the
    highest-scoring eligible rows under the caller's record budget. No
    band of time is scored: the time an idea holds is part of its content."""
    from ExtendedRecall import field_forest, matches as extend_matches
    if store is None:
        # No store retains an episode: nothing is recalled.
        return dict(value=(),records_scanned=0,incomplete=())
    forest = field_forest(cue,stream) if isinstance(cue,ConceptualField) else cue
    placed = store.when_start is not None and where is not None and bool(torch.as_tensor(where).any())
    if torch.is_tensor(cue) and len(store) and max_records > 0:
        scores, selected_t = store.recall_intension(
            cue, where=where, active_only=False)
        valid_mask = (selected_t >= 0) & (scores > 0)
        indices_list = [int(i) for i, ok in zip(selected_t.tolist(), valid_mask.tolist()) if ok]
        excluded_set = {row for row in excluded if 0 <= row < len(store)}
        # A WFF written as an intension tree may have no episodic entry.
        # Keep the ordinary extension reader authoritative for other rows.
        from itertools import islice
        eligible = (i for i in indices_list if i not in excluded_set
                    and (not store.episodic_capacity or store.operands_of(i)[0] is not None))
        indices_list = list(islice(eligible, max_records))
        score_map = {int(i): float(s) for i, s, ok in zip(selected_t.tolist(), scores.tolist(), valid_mask.tolist()) if ok}
        frames, incomplete = [], []
        for offset in indices_list:
            if work is not None and not work.consume('record'):
                incomplete.append('episode_read_limit')
                break
            from MemoryActivity import accessed
            accessed(store, offset)
            frames.append(dict(store.row(offset), index=offset, match=score_map[offset]))
        return dict(value=tuple(frames), records_scanned=len(frames), incomplete=tuple(incomplete))
    content = (not torch.is_tensor(forest)) and bool(forest) and store.episodic_capacity > 0
    if not len(store) or not (content or placed) or max_records <= 0:
        return dict(value=(),records_scanned=0,incomplete=())
    # The window bounds the sparse product's working set. Every retained
    # row competes before any record is materialized or charged to work.
    scores = store.slots.new_ones(len(store))
    if content:
        for start in range(0, len(store), store.ltm_window):
            stop = min(start + store.ltm_window, len(store))
            scores[start:stop] = extend_matches(store, forest, start=start, stop=stop).values[:, 0]
    if placed:
        scores = scores * store.place_match(where, 1)[0]
    if excluded:
        left = torch.tensor([row for row in excluded if 0 <= row < len(store)],
                            dtype=torch.long,device=scores.device)
        scores = scores.index_fill(0,left,0.) if len(left) else scores
    # Stable ordering starts newest first, then sorts by descending relevance.
    ranked = torch.argsort(scores.flip(0), descending=True, stable=True)
    selected = (len(scores)-1-ranked)[scores.flip(0)[ranked] > 0][:max_records]
    frames, incomplete = [], []
    for offset in selected.tolist():
        if work is not None and not work.consume('record'):
            incomplete.append('episode_read_limit')
            break
        row = offset
        from MemoryActivity import accessed
        accessed(store,row)
        frames.append(dict(store.row(row), index=row, match=float(scores[offset])))
    return dict(value=tuple(frames), records_scanned=len(frames), incomplete=tuple(incomplete))


def count(store, name, amount=1):
    """Passive counts of committed input closes and their episode rows."""
    ref = store.__dict__.get('_concept_owner')
    owner = None if ref is None else ref()
    model = None if owner is None else owner._model
    if model is not None:
        model._episode_counts[name] += amount






@torch.no_grad()
def for_meaning(store,meaning):
    """A kept idea's extension, from its kept tree or the native generate walk."""
    if not store.episodic_capacity:
        return None
    owner=store.owner()
    if owner is None:
        return None
    from ExtendedRecall import forest
    from Extension import joined,ConceptSet,as_field
    roots=forest(owner,meaning)
    if not roots:
        return None
    return tree_entry(store, roots)


def tree_entry(store, roots):
    """Copy an explicit extension into the entry's constructed signed slots."""
    from Extension import joined, ConceptSet, as_field
    empty=ConceptSet(store.episodic_concepts.new_empty(0),store.slots.new_empty(0,2))
    field=as_field((joined(roots,empty),),where=store.slots.new_zeros(1,1,2),when=store.slots.new_zeros(1,1,2))
    ids,values=select(field,store.episodic_capacity,store.slots.new_ones(1,dtype=torch.bool))
    return ids[0],values[0]


def entry_set(store, row):
    """Read a flat entry as concepts with independent for and against lanes."""
    return _flat_set(store.episodic_concepts[row], store.episodic_values[row])


def held_rows(store, stm, row):
    """The rows of ``store`` that a node of STM's tree for stream ``row``
    holds."""
    if stm is None or not hasattr(stm, 'state'):
        return ()
    from Memory import ParseFrontier as chunks
    state = stm.state
    if not 0 <= row < state[0].shape[0]:
        return ()
    refs, read = state[chunks.REFS][row, :, 0], state[chunks.READ][row]
    stacked = chunks.held(state)[row]
    held = []
    for (kind, name), count, on in zip(refs.tolist(), read.tolist(), stacked.tolist()):
        if count > 0 and on and kind == chunks.OCCURRENCE:
            location = store.location(('ltm', store.address_domain, int(name)))
            if isinstance(location, int):
                held.append(location)
    return tuple(dict.fromkeys(held))


def stm_key(store, stm, row, *, work=None):
    """The entry of concepts of the top chunk of STM's stack, as a cue of one
    node, or ``()`` where the stack is empty or the chunk has no entry.

    A chunk that points at a row of ``store`` (a recalled row, or an idea
    kept at a sentence's close) is that row's entry; a chunk of a thought is
    its idea's extension made into an entry as a row's is made."""
    if stm is None or not hasattr(stm, 'state') or not store.episodic_capacity:
        return ()
    from Memory import ParseFrontier as chunks
    from Extension import Node
    state = stm.state
    if not 0 <= row < state[0].shape[0]:
        return ()
    top = int(chunks.at(state)[row])
    if top < 0:
        return ()
    kind, name = state[chunks.REFS][row, top, 0].tolist()
    entry = None
    if kind == chunks.OCCURRENCE:
        location = store.location(('ltm', store.address_domain, int(name)))
        if isinstance(location, int):
            entry = entry_set(store, location)
    else:
        contents = getattr(stm, '_thought_contents', ())
        item = contents[row][top] if row < len(contents) and top < len(contents[row]) else None
        if item is not None and torch.equal(state[chunks.WHEN][row, top],
                                            state[chunks.WHEN].new_tensor(item[0])):
            meaning = item[1].read()
            owner = store.owner()
            from ExtendedRecall import forest
            roots = meaning.extension or (() if owner is None else forest(owner, meaning, work=work))
            if roots:
                ids, values = tree_entry(store, roots)
                entry = _flat_set(ids, values)
    if entry is None or not len(entry.ids) or not bool(entry.values.any()):
        return ()
    return (Node(entry),)


def _flat_set(ids, values):
    from Extension import ConceptSet
    valid = ids >= 0
    unique, inverse = ids[valid].unique(return_inverse=True)
    lanes = torch.stack((values[valid].clamp_min(0), (-values[valid]).clamp_min(0)), -1)
    combined = lanes.new_zeros(len(unique), 2)
    combined.scatter_reduce_(0, inverse[:, None].expand(-1, 2), lanes, reduce='amax')
    return ConceptSet(unique, combined)
