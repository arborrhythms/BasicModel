"""Thought contents are views of the same short-term idea and pair stores."""
from dataclasses import replace
from copy import deepcopy

import torch

from Memory import Ideas, OCCURRENCE, RELATION
from Meaning import ConceptualMeaning


class View:
    def __init__(self, store, root, generation):
        self.store, self.root, self.generation = store, root, generation

    def read(self):
        if self.store.generation != self.generation:
            raise ValueError('thought member reference has expired')
        store = self.store
        def members(ref):
            if ref[0] == OCCURRENCE:
                return [ref]
            left, right = store.parts.references(ref[1])
            return [*members(left), right]
        def meaning(ref):
            head, *contents = members(ref)
            metadata = dict(store.raw_meaning_of(store.index_of_row(head[1])).bindings)
            roles = store.slots.new_zeros(3, store.nDim)
            # Older trial snapshots used a separate header and one row per role.
            if '_roles' not in metadata:
                contents = [head, *contents]
            occupied = metadata.get('_role_indices')
            if occupied is None:
                flags = metadata.get('_role_mask', metadata.get('_roles'))
                occupied = tuple(i for i, live in enumerate(flags) if live)
            raw_mask = tuple(i in occupied for i in range(3))
            for role, member in zip(occupied, contents[:len(occupied)], strict=True):
                roles[role] = store.point_of_row(('ltm', store.address_domain, member[1]))
            children = tuple(meaning(child) for child in contents[len(occupied):])
            def unquote(item):
                if isinstance(item, tuple):
                    if item[:1] == ('thought-child',): return ('constituent', *item[1:])
                    return tuple(unquote(part) for part in item)
                return item
            data = {name:unquote(item) for name,item in metadata['_metadata']}
            from EpisodicMemory import entry_set
            from Extension import Node
            extension = None if store.empty_episodes() else entry_set(store, store.index_of_row(head[1]))
            return ConceptualMeaning(roles, raw_mask, **data, constituents=children,
                extension=() if extension is None or not len(extension.ids) else (Node(extension),))
        return meaning(self.root)

    def __getattr__(self, name):
        return getattr(self.read(), name)

    def detached(self):
        # The store owns detached content; trial snapshots retain its address.
        return self


class StoreRow:
    """One row's thought stores, one for each place of its tree, each made
    when its place first keeps a thought: a pool of many places holds few
    thoughts. Read by place (``row[place]``); iterated, it gives the stores
    made, in the order of their places."""

    def __init__(self, places, make):
        self.places, self._make, self._made, self._bound = int(places), make, {}, None
        self._setup = []

    def __len__(self):
        return self.places

    def __getitem__(self, place):
        return self.ideas_of(place)

    def ideas_of(self, place, *, device=None):
        """Allocate a working store at its first writer's device."""
        place = int(place)
        if not -self.places <= place < self.places:
            raise IndexError('thought store place is outside the tree')
        place %= self.places
        store = self._made.get(place)
        if store is None:
            target = self._device if device is None else device
            if target is None:
                store = self._make()
            else:
                # Both Ideas and its Relations must be born beside the
                # operands. Moving a freshly minted store also invalidates
                # the published zero count and row-name floor.
                with torch.device(target):
                    store = self._make()
            self._made[place] = store
            store._thought_capacity_bound = store.capacity if self._bound is None else self._bound
            for setup in self._setup:
                setup(store)
        return store

    def relations_of(self, place):
        """Canonical working Relations store at tree place ``place``."""
        return self[place].parts

    def live_mask(self):
        """Boolean CPU tensor of shape ``[places]`` marking initialized slots."""
        return torch.tensor([i in self._made for i in range(self.places)], dtype=torch.bool, device='cpu')

    def each(self, setup):
        """Apply ``setup`` to every store of the row, made or not yet."""
        self._setup.append(setup)
        for store in self:
            setup(store)

    _device = None

    def __iter__(self):
        return (self._made[place] for place in sorted(self._made))

    def items(self):
        return tuple((place, self._made[place]) for place in sorted(self._made))

    def to(self, device):
        self._device = device
        for store in self:
            store.to(device)
        return self

    def bind(self, bound):
        """The bound of every store of the row, made or not yet."""
        for store in self:
            if len(store) or bound < store.capacity:
                raise ValueError('thought structure bound must be set before use and cover the initial store')
            store._thought_capacity_bound = bound
        self._bound = bound


def construct(batch, chunks, width, *, episodic_concepts, entries=None):
    # A thought can retain one bounded set of constituent ideas: one store
    # for each of the ``chunks`` places of the tree, each with four seats for
    # each of the vine's ``entries`` (``chunks`` where not given) as its
    # content and pair seats.
    seats = 4 * int(chunks if entries is None else entries)
    def make():
        return Ideas(width, seats, percept_width=0, relation_capacity=seats,
                     episodic_concepts=episodic_concepts, address_domain='stm-v1', working=True)
    return tuple(StoreRow(chunks, make) for _ in range(batch))


def bound_to_sentence(stores, words, operators):
    """One head and at most three roles per possible input meaning.

    Focus chunks bound simultaneous ideas, not the structure inside one idea.
    Keep their small initial buffers; a model may grow them only up to the
    input's already declared leaf and operation bounds.
    """
    bound = 4 * (int(words) + int(operators))
    for row in stores:
        row.bind(bound)


def _resize(store, capacity):
    """Reconstruct transient buffers, keeping their owner and view generation."""
    bound = store._thought_capacity_bound
    if not 0 < capacity <= bound:
        raise OverflowError('thought structure exceeds the declared sentence bound')
    width, device, dtype = store.nDim, store.slots.device, store.slots.dtype
    external = getattr(store, '_external_memory', None)
    generation = store.generation
    parts = store.parts
    Ideas.__init__(store, width, capacity, percept_width=0, relation_capacity=capacity,
                   episodic_concepts=store.episodic_capacity, address_domain='stm-v1', working=True)
    # Deferred activity and trial snapshots address the pair-store object.
    # Reconstruct its buffers without replacing that owner with a new one.
    type(parts).__init__(parts, capacity)
    parts._occurrence_store = store.parts._occurrence_store
    object.__setattr__(store, 'parts', parts)
    store.to(device=device, dtype=dtype)
    store._thought_capacity_bound = bound
    store.generation = generation
    if external is not None:
        store._external_memory = external


def write(store, meaning, *, key, point=False):
    nodes = []
    def visit(value):
        for child in value.constituents: visit(child)
        nodes.append(value)
    visit(meaning)
    if point:
        # A concept-valued reader supplies a single canonical NP1. A
        # sentence kind alone cannot establish this (bind may use NP2).
        from Meaning import require_sentence_tensor
        if len(nodes) != 1:
            raise ValueError('a point cannot include a child tree')
        require_sentence_tensor(meaning.role_mask == meaning.role_mask.new_tensor([True, False, False]),
                                'a concept result must occupy NP1')
        count, slots = 1, iter(((0,),))
    else:
        masks = torch.stack([value.role_mask for value in nodes]).tolist()
        count = sum(map(sum, masks))
        slots = iter(tuple(i for i, live in enumerate(mask) if live) for mask in masks)
    branches = count-1
    if count > store._thought_capacity_bound:
        raise OverflowError('thought structure exceeds the declared sentence bound')
    if count > store.capacity or branches >= store.parts.capacity:
        _resize(store, count)
    store.expire()
    store.to(device=meaning.roles.device, dtype=meaning.roles.dtype)
    def append(point, bindings, entry=None, order=-1):
        value = ConceptualMeaning.from_description(point.detach()).annotated(bindings=bindings)
        # A retained role is already one point. Its references belong to
        # the enclosing tree, so there is no LTM operand to rediscover.
        row = store._append_point(value.roles[0], (0., 0.), store._reference_value(None),
                                  entry, -1., value, order=order)
        return OCCURRENCE, store.row_name(row)
    def retain(value):
        children = [retain(child) for child in value.constituents]
        # Semantic metadata already uses local constituent indices. It owns
        # no tensor or topology; the ordered pairs below own the children.
        data = value.metadata()
        def quote(item):
            if isinstance(item, tuple):
                if item[:1] == ('constituent',): return ('thought-child', *item[1:])
                return tuple(quote(part) for part in item)
            return item
        metadata = {name:quote(item) for name,item in data.items()}
        from EpisodicMemory import tree_entry
        entry = tree_entry(store, value.extension) if value.extension else None
        occupied = next(slots)
        first, *remaining = occupied
        raw_order = getattr(value, 'order', -1)
        item_order = -1 if raw_order is None else int(raw_order)
        root = append(value.roles[first],
            {'_role_indices': occupied, '_metadata': metadata}, entry=entry, order=item_order)
        operands = [append(value.roles[role], {}) for role in remaining]
        for child in (*operands, *children):
            # The pair store was emptied above (store.expire), so the tree's
            # own next handle is free. The free list is not searched: there
            # an episodic concept's number reserves the row of that number.
            root = RELATION, store.parts.add(root, child, symbol=len(store.parts) + 1, truth_plus=1.)
        return root
    return View(store, retain(meaning), store.generation)


def snapshot(stores):
    # Each row's stores by place: a store not yet made holds nothing.
    if torch.compiler.is_compiling():
        return tuple({} for _ in stores)
    return tuple({place: (
        {name:value.clone() for name,value in store.state_dict().items()},
        {name:value.clone() for name,value in store.parts.state_dict().items()},
        {'working': deepcopy(store.working)},
        store.generation) for place, store in row.items() if len(store)} for row in stores)


def restore(stores, saved):
    if torch.compiler.is_compiling():
        return
    for row, snapshots in zip(stores, saved, strict=True):
        for place in sorted(set(snapshots) | {made for made, _ in row.items()}):
            store, state = row[place], snapshots.get(place)
            if state is None:
                if len(store): store.expire()
                continue
            tensors, parts, metadata, generation = state
            capacity = int(tensors['slots'].shape[0])
            if store.capacity != capacity:
                _resize(store, capacity)
            store.restore_runtime_state(tensors)
            store.parts.restore_runtime_state(parts)
            # This is a rollback of already admitted working content, not a
            # durable checkpoint import. An external occurrence may have
            # expired since the thought was written; restoring the thought
            # must neither resurrect it nor require it to be present again.
            for name, value in metadata.items():
                setattr(store, name, deepcopy(value))
            store.rebuild_caches()
            store.generation = generation
