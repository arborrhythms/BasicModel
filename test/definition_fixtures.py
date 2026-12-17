"""Definition owner for isolated conceptual-inventory mechanism fixtures."""
from Memory import Ideas
from architecture import WHERE_WIRES, WHEN_WIRES


def with_definitions(cs):
    from ClauseRow import attach_clause_index
    from types import SimpleNamespace
    from BasicPercepts import BasicPercepts
    from Layers import RadixLayer
    # The store has a part map (rule 43): the parts half is 64 wide, and
    # each byte's part is admitted in order, so that the part of byte ``v``
    # is the store's row ``v`` and a fixture's part ids are its bytes.
    from WordIdentity import WordIdentity
    native = RadixLayer(64, initial_cap=16384)
    native.identity = WordIdentity(native, basic_capacity=16)
    for value in range(256):
        assert native.identity._atom(('part', bytes([value]).decode('utf8', 'surrogateescape'))) == value
    basic = BasicPercepts(native, 64, 0, 16384)
    object.__setattr__(cs, '_fixture_percepts', native)
    cs._fixture_basic_percepts = basic
    object.__setattr__(cs, '_basic_percepts', basic)
    if not hasattr(cs, '_model'):
        object.__setattr__(cs, '_model', SimpleNamespace(environment=SimpleNamespace(
            word_observation_serial=0, grammar_phases=None, training_step_count=0)))
    from clock_fixtures import install
    if not hasattr(cs._model, 'when_time'):
        install(cs._model)
    # This isolated inventory has no perceptual clock, so it uses working
    # occurrences at its original width and capacity (§17.15).
    store = Ideas(cs.nDim, capacity=1024, relation_capacity=8192,
                 percept_width=cs.nDim if cs.nDim >= WHERE_WIRES + WHEN_WIRES else 0, address_domain='stm-v1', working=True)
    object.__setattr__(cs, '_fixture_occurrences', store)
    attach_clause_index(SimpleNamespace(), store, cs)
    return cs


def agreeing_views(owner, *identities, count=3):
    """Supply explicit agreeing content views, without changing row arithmetic."""
    from ConceptTrust import observe
    bank = owner.similarity_codebook
    for identity in identities:
        row = owner._concept_row_of(identity)
        assert row is not None, 'supplied concept needs its own seat'
        content = (bank.trust.content[row] if bool(bank.trust.known[row])
                   else bank.lookup_rows(row)).detach().clone()
        for _ in range(count):
            observe(owner, identity, content)


def projected_content(owner, identity, value):
    """Promoted content: only order zero has form; meaning is placed at its radius."""
    import torch
    bank = owner.similarity_codebook
    trust = bank.trust
    expected = value.clone()
    if trust.tracked:
        row = owner._concept_row_of(identity)
        start = trust.start
        direction = bank.mereology.placement[row]
        expected[start:start+trust.width] = torch.nn.functional.normalize(direction, dim=0) * trust.lengths[row,0]
        if owner._row_order(row) > 0:
            expected[:bank.mereology.percept_event_width] = 0.
    return expected


def witness_object(cs, word, *, point=None):
    """Supply an object with the form's observed parts, then state that the
    word names it: the two read each other.

    Reading an unfamiliar form does not itself testify that it has an object.
    Definition tests supply that testimony explicitly.
    """
    value = cs.interpret.objectless()[word]
    obj = cs.new_concept()
    for parts in value['parts']:
        for part in parts:
            cs.add_part(obj, part)
        cs._csw_concept_row(0, obj)
        cs._populate_concept_weights(
            obj, witness=(parts, value['wholes']), word_reading=True)
    for whole in value['wholes']:
        cs.add_whole(obj, whole)
    agreeing_views(cs, word, obj)
    assert cs.interpret.define(word, obj) and obj in cs.definitions.objects(word)
    if point is not None:
        import torch
        with torch.no_grad():
            cs.similarity_codebook.W[cs._concept_row_of(obj)].copy_(point)
    return obj


def learned_operation(occupations, operation, *occupants, count):
    """Supply kept input occupations through observe_kept's application writer.

    Each argument receives its fixture word(s), without inventing an output
    occupation. Output/head flow is tested by complete kept programs elsewhere.
    """
    if type(count) is not int or count < 1:
        raise ValueError('a learned operation needs a positive kept-use count')
    operands = tuple((int(words),) if isinstance(words, int) else tuple(words)
                     for words in occupants)
    for _ in range(count):
        occupations.observe_use(operation, operands)
        occupations.observe_seat(operation, operands)
        from placement_fixtures import place_types
        place_types(occupations.owner)


def collected(cs, parts=(), wholes=()):
    """Declare a fixture's constituents through the live collection writers."""
    identity = cs.new_concept()
    for part in parts:
        cs.add_part(identity, part)
    for whole in wholes:
        cs.add_whole(identity, whole)
    cs._populate_concept_weights(identity)
    return identity


def class_over(cs, members):
    """A declared fixture class, collected by the production definition store."""
    members = tuple(members)
    identity = cs.new_concept()
    cs._concept_allocator.symbol_types.setdefault(identity, set()).add('class')
    if len(members) == 1:
        cs._concept_allocator.singletons.add(identity)
    for member in members:
        cs.add_part(identity, member)
    cs._populate_concept_weights(identity)
    return identity


def forget_definition(cs, word, obj):
    """Remove the two entries by which a word and its object read each
    other (``ConceptStore.remove_edges``): the word then names it no more."""
    store = cs._concept_allocator.layer(0)
    pairs = []
    for reader, read in ((word, obj), (obj, word)):
        targets = set(store.ladder_rows_of(cs._concept_row_of(read)).values())
        for row in store.ladder_rows_of(cs._concept_row_of(reader)).values():
            pairs += [(row, col) for col in store.stated_columns(row) if store.pass_through_row(col) in targets]
    store.remove_edges(pairs)


def forget_definitions(cs):
    """Every word forgets every object it names."""
    index = cs.definitions
    for word in tuple(index.word_ids):
        for obj in index.objects(word):
            forget_definition(cs, word, obj)


def declared_parent(cs, member, base):
    """Supply a pre-existing class for tests of reading a definition.

    The class is declared by this fixture. Learning from a sentence is
    tested separately in test_sleep_implicit_raising.
    """
    from Memory import SYMBOL
    from FamiliarTier import class_members
    alloc = cs._concept_allocator
    part = alloc.parts.reference(member)
    label = alloc.parts.reference(base)
    if part == label:
        return label[1]
    declared = cs.__dict__.setdefault('_fixture_parents', {})
    if label not in declared:
        order = cs._concept_source_order(part) + 1
        parent = cs.new_concept(order=order)
        declared[label] = declared[SYMBOL, parent] = parent
        alloc.symbol_types.setdefault(parent, set()).add('class')
        alloc.settle(parent)
        cs._csw_concept_row(order, parent)
        if label[0] == SYMBOL:
            from ConceptIndex import _inherit_forms
            _inherit_forms(cs, label[1], parent)
    parent = declared[label]
    alloc.parts.add(part, (SYMBOL, parent), truth_plus=1.)
    cs.cover_members(parent, class_members(cs, parent))
    return parent


def bind_known_identity(owner, key, *, word=None, order=1):
    """Supply a known region for a test of binding or persistence."""
    from test_reference_close import known_concept
    entry = owner.mtm.entries[key]
    if entry.symbol is None:
        content = owner.mtm.value_of(key)
        identity = known_concept(owner, content, order=order)
        owner.mtm.promote(key, identity)
        entry = owner.mtm.entries[key]
    if word is not None:
        owner.interpret.define(word, entry.symbol)
    return entry.symbol


def known_support(cs, support, order=1, literal_key=None):
    """Declare a seated row for readback tests without inferring a class."""
    from FamiliarTier import cover_members, remember_candidate
    cid = cs.new_concept(order=order)
    cs._concept_allocator.settle(cid)
    cover_members(cs, cid, support)
    remember_candidate(cs, cid, support, literal_key)
    return cid
