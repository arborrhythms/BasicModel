"""Read through the model. Observe the live STM chain, its commit and the returned bytes."""
import pytest
from collections import Counter

import torch

from test_item17_one_reconstruction import _grammar_free_text_model
from test_item17_places import nominate
from architecture import POINT_WIRES
from test_cs_sparse_weights import _D  # one percept band: .where and .when



def _supply_source_reading(model, monkeypatch):
    """The looks' tests read each sentence's words in source order: at each
    look the request for the next unread word, the ``enqueue`` of the unit
    it took at the round after it, then ``done``. The loop forces no enqueue
    (572b84e38b) and an untaught chooser need not look at the words."""
    from reading_fixtures import SourceOrder, take_no_rule
    monkeypatch.setattr(model, '_attention_supplied_reading', SourceOrder(), raising=False)
    take_no_rule(model, monkeypatch)
    # The grammar-free path scores the entire fixation bank, including
    # letters. Supply the same word-level order to that menu as to compose.
    import SentenceAttends
    request = SentenceAttends.request_occurrences
    def word_request(model, bank, query, own, eligible, field=None, *, intension=None):
        scores, activity = request(model, bank, query, own, eligible, field, intension=intension)
        whole = (bank.span[:, :, None] == bank.where[:, None]).all(-1).any(-1)
        ranked = -bank.span[..., 0].to(scores)
        return ranked.masked_fill(~(eligible & whole), -torch.inf), activity
    monkeypatch.setattr(SentenceAttends, 'request_occurrences', word_request)


def test_working_tree_bulk_write_preserves_handles_and_duplicate_activity():
    from Memory import Relations, OCCURRENCE, RELATION, SYMBOL
    # Seat 2 is an external relation. Seat 3 becomes an operator symbol
    # while writing. The repeated spelling has distinct occurrence names.
    branch = [((SYMBOL, 3), (OCCURRENCE, 17)),
              ((OCCURRENCE, 18), (RELATION, 0)),
              ((SYMBOL, 7), (RELATION, 1))]
    for pairs in (branch, [*branch, branch[0]]):
        together, reference = Relations(12), Relations(12)
        for parts in (together, reference):
            parts.handle_reserved = lambda seat: seat == 2
        expected = []
        for pair in pairs:
            left, right = [(kind, expected[name] if kind == RELATION else name) for kind, name in pair]
            expected.append(reference.add(left, right, truth_plus=1.))
        assert together.write_tree_pairs(pairs) == expected
        assert expected[:3] == [1, 4, 5]
        for key in (*reference.columns, 'count', 'relation_order'):
            assert torch.equal(getattr(reference, key), getattr(together, key)), key
        assert together.reference_pairs(expected) == reference.reference_pairs(expected)
        assert list(together.leaves((RELATION, expected[2]))) == list(reference.leaves((RELATION, expected[2])))


def test_closed_operand_keeps_its_explicit_identity_and_gradient_through_stm():
    from Meaning import ConceptualMeaning
    from SentenceStrata import IdeaStack
    native, previous = [IdeaStack(4, capacity=8, relation_capacity=4) for _ in range(2)]
    points = torch.randn(3, 4, requires_grad=True)
    copied = points.detach().clone().requires_grad_()
    for store, values in ((native, points), (previous, copied)):
        store.append_words(values[:1], [7])
        for i, identity in enumerate((('sym', 7), None), 1):
            evidence = (.8, .4) if i == 1 else (0., 0.)
            if store is native:
                store.append_closed_idea(values[i], identity=identity, evidence=evidence,
                                         entry=None, surprise=-1., name=None)
            else:
                meaning = ConceptualMeaning.from_description(values[i],
                    bindings={'_identity': identity} if identity is not None else {})
                store.append_meaning(meaning, evidence=evidence)
    for store in (native, previous):
        assert store.row_names[:len(store)].unique().numel() == len(store)
    for row in range(4):
        assert native.raw_meaning_of(row).metadata() == previous.raw_meaning_of(row).metadata()
    assert torch.equal(native.slots, previous.slots)
    native.slots.square().sum().backward()
    previous.slots.square().sum().backward()
    assert torch.equal(points.grad, copied.grad)
    for store in (native, previous):
        store.compact_rows([2, 3])
    for row in range(2):
        assert native.raw_meaning_of(row).metadata() == previous.raw_meaning_of(row).metadata()
    native.expire()
    native.append_words(points[:1], [7])
    assert '_identity' not in dict(native.raw_meaning_of(0).bindings)


def test_batch_word_write_matches_individual_ideas_and_their_gradients():
    from dataclasses import replace
    from Meaning import ConceptualMeaning
    from SentenceStrata import IdeaStack
    stores = [IdeaStack(12, capacity=6, relation_capacity=8) for _ in range(2)]
    for store in stores:
        store.append_idea(torch.zeros(12), referent=('sym', 4))
    points = torch.randn(3, 12, requires_grad=True)
    repeated = points.detach().clone().requires_grad_()
    ids = [None, 7, 7]
    names = stores[0].append_words(points, ids)
    for row, cid in zip(repeated, ids, strict=True):
        refs = (None if cid is None else ('sym', cid), None, None)
        stores[1].append_meaning(replace(ConceptualMeaning.from_description(row), role_refs=refs))
    assert list(names) == [stores[1].row_name(i) for i in (1, 2, 3)]
    for column in stores[0].columns:
        assert torch.equal(getattr(stores[0], column), getattr(stores[1], column))
    for i in (1, 2, 3):
        assert stores[0].raw_meaning_of(i).metadata() == stores[1].raw_meaning_of(i).metadata()
    weights = torch.randn_like(stores[0].slots)
    gradients = torch.autograd.grad(sum((store.slots * weights).sum() for store in stores), (points, repeated))
    assert torch.equal(*gradients)


@pytest.mark.usefixtures('taught_models')
def test_looks_extend_one_head_and_commit_it_once(tmp_path, monkeypatch, eager_reading):
    from Memory import Relations, OCCURRENCE, RELATION
    import ReadingMemory
    import SentenceField

    model = _grammar_free_text_model(tmp_path, monkeypatch, episodic_concepts=4)
    _supply_source_reading(model, monkeypatch)
    try:
        from nomination_fixtures import nominated_forms
        nominated_forms(model, ('This is Felix.', 'What is this?', 'Felix Felix.'))
        durable = model.symbolSpace.ltm_store
        owner = model._concept_owner()
        append, commit = Relations.append_occurrence, ReadingMemory.commit
        reconstruct = SentenceField.reconstruction
        arriving, retained, surfaces = {}, [], []
        times = []

        def appended(parts, head, occurrence, between=None):
            result = append(parts, head, occurrence, between)
            prior = arriving.get(parts, ())
            assert tuple(parts.leaves(result)) == (*prior, (OCCURRENCE, occurrence))
            assert len(parts) == len(prior)
            arriving[parts] = tuple(parts.leaves(result))
            return result

        def committed(stores, heads, target):
            before = len(target), len(target.parts)
            times.append(model.present())
            result = commit(stores, heads, target)
            counts = []
            for store, saved, source in zip(stores, result, heads, strict=True):
                current = tuple(store.parts.leaves(source))
                assert current == arriving.pop(store.parts, ())
                leaves = tuple(target.parts.leaves(saved))
                assert len(leaves) == len(set(leaves)) == len(current)
                names = []
                for local, remote in zip(current, leaves, strict=True):
                    src, dst = store.index_of_row(local[1]), target.index_of_row(remote[1])
                    assert store.referent_of(src) == target.referent_of(dst)
                    torch.testing.assert_close(store.episodic_values[src], target.episodic_values[dst])
                    assert torch.equal(store.episodic_concepts[src], target.episodic_concepts[dst])
                    assert (target.episodic_concepts[dst] >= 0).any()
                    # A look may land on a smaller fixation inside a word:
                    # that leaf is kept with its own content and no name
                    # (attention without interpret).
                    referent = target.referent_of(dst)
                    names.append(None if referent is None else owner.interpret.lexical_form(referent[1]))
                cursor = saved
                while cursor is not None and cursor[0] == RELATION:
                    first, cursor = target.parts.references(cursor[1])
                    assert first[0] == OCCURRENCE
                retained.append((saved, leaves, names))
                counts.append(len(current))
            assert len(target) - before[0] == sum(counts)
            assert len(target.parts) - before[1] == sum(max(0, n - 1) for n in counts)
            return result

        def reconstructed(*args, **kwargs):
            result = reconstruct(*args, **kwargs)
            surfaces.extend(bytes(row).rstrip(b'\0').decode('latin1')
                            for row in result.materialize().reshape(len(args[1].where), -1).tolist())
            return result

        monkeypatch.setattr(Relations, 'append_occurrence', appended)
        monkeypatch.setattr(ReadingMemory, 'commit', committed)
        monkeypatch.setattr(SentenceField, 'reconstruction', reconstructed)
        # The closing mark, learned as the space is, is a delimiter: no leaf.
        for batch, words in ((['This is Felix.', 'Felix'], [('This', 'is', 'Felix'), ('Felix',)]),
                             (['What is this?', 'Felix Felix.'], [('What', 'is', 'this'), ('Felix', 'Felix')]),
                             (['is is is is is is is is', '   '], [('is',) * 8, ()])):
            with torch.no_grad():
                model.runBatch(train=False, optimizer=model.getOptimizer(), batchSize=len(batch),
                    batch_override=(model.inputSpace.prepInput(batch), torch.empty(len(batch), 0)))
            assert surfaces[-len(batch):] == [text.strip() for text in batch]
            from Occurrence import operand_name
            state = model.conceptualSpace.stm.proprioception
            assert durable._temporal_owner() is state
            for stream, ((head, _, names), wanted) in enumerate(zip(retained[-len(batch):], words, strict=True)):
                # The named leaves are words of the sentence, each at most as
                # often as it stands there; unnamed leaves (fixations no word
                # names) are accepted beside them, and a look spent on one is
                # a look not spent on a word.
                named = Counter(name for name in names if name is not None)
                assert named <= Counter(wanted), (named, wanted)
                assert not wanted or names
                address = -1 if head is None else operand_name(head[1]) if head[0] == OCCURRENCE else head[1]
                assert state.root_at(stream, times[-1]) == address
            model.End()
        for saved, leaves, names in retained:
            assert tuple(durable.parts.leaves(saved)) == leaves
            print('durable head', saved, 'look order', names)
    finally:
        model.End()


@pytest.mark.usefixtures('taught_models')
def test_the_stm_head_names_the_operators_and_their_operands(tmp_path, monkeypatch, eager_reading):
    from Memory import OCCURRENCE, RELATION, SYMBOL
    from PartsOfSpeech import operation_name
    from SentenceStrata import Tree
    from test_item17_places import model_for
    from test_item18_expect import read

    from reading_fixtures import take_offered_rules
    model = model_for(tmp_path, monkeypatch, rules='surface')
    take_offered_rules(model, monkeypatch)
    original = Tree.write_edges
    applications = []

    def observed(tree, store, concepts, where, when, language):
        result = original(tree, store, concepts, where, when, language)
        if torch.is_tensor(concepts):
            concepts = [cid if cid > 0 else None for cid in concepts.tolist()]
        head = tree.trace.head

        def read_pair(ref):
            kind, name = ref
            if kind == OCCURRENCE:
                return store.referent_of(store.index_of_row(name))
            if kind == SYMBOL:
                return language.parts_of_speech.seats[name].name
            assert kind == RELATION
            return tuple(read_pair(child) for child in store.parts.references(name))

        # Compare a read from the single head with the operations the model
        # actually took, including their scope and the order of the operands.
        index = tree.trace.index
        expected = {}
        def sequence(values):
            first, *rest = values
            return (first, sequence(rest)) if rest else first
        for at, (kind, local, word) in enumerate(index.steps):
            if kind == 0:
                expected[at] = None if concepts[word] is None else ('sym', concepts[word])
            elif kind in (1, 2):
                rules = language._compose_binary_rules if kind == 1 else language._compose_unary_rules
                name = operation_name(rules[local])
                expected[at] = name, sequence([expected[child] for child in index.operands[at]])
                applications.append(name)
        assert read_pair(head) == sequence([expected[root] for root in index.roots])
        owner = model._concept_owner()
        from ReadingMemory import read_occurrences, reading_operands
        held = list(read_occurrences(owner, store, head))
        assert list(reading_operands(owner, tree)) == held
        assert len(held) == len(concepts)
        assert Counter(cid for _, cid, _ in held) == Counter(concepts)
        for row, cid, address in held:
            if cid is not None:
                assert store.referent_of(row) == ('sym', cid)
                assert owner.concept_id_at_row(address) == cid
        return result

    try:
        nominate(model, ('This is Felix.',))
        monkeypatch.setattr(Tree, 'write_edges', observed)
        with torch.no_grad():
            for text in ('Felix.', 'This is Felix.', 'Felix Felix.'):
                read(model, text)
                model.End()
        assert 'surface' in applications
    finally:
        model.End()


@pytest.mark.usefixtures('taught_models')
def test_identical_words_carry_distinct_locations_between_looks(tmp_path, monkeypatch, eager_reading):
    from test_item18_expect import read
    model = _grammar_free_text_model(tmp_path, monkeypatch)
    _supply_source_reading(model, monkeypatch)
    try:
        from nomination_fixtures import nominated_forms
        nominated_forms(model, ('Felix', 'Felix Felix.'))
        from Proprioception import rows as record_rows
        state = model.conceptualSpace.stm.proprioception
        place = record_rows(int(model._stm_reducer()._menu_rows.shape[0]))['where']
        observed, requested = [], []
        observe, units = state.observe, model.inputSpace.look_network.units

        def selected(spans, index):
            observe(spans, index)
            if index[0] >= 0:
                observed.append(tuple(state.last_where[0].tolist()))

        def requested_at(x, rows=None):
            # The place of the last look reaches ``look`` on proprioception's rows.
            if observed:
                wanted = model.where_registry.span_band(state.last_where[0])
                torch.testing.assert_close(x.proprio[0, place], wanted.to(x.proprio))
                requested.append(tuple(state.last_where[0].tolist()))
            return units(x, rows)

        monkeypatch.setattr(state, 'observe', selected)
        monkeypatch.setattr(model.inputSpace.look_network, 'units', requested_at)
        read(model, 'Felix Felix.')
        start, _ = model.where_registry.slices['text']
        words = {(start, start + 5), (start + 6, start + 11)}
        assert words.issubset(observed)
        assert words.intersection(requested)
    finally:
        model.End()


def test_fixating_a_repeated_letter_keeps_its_own_content_and_extent(tmp_path, monkeypatch, eager_reading):
    import Attention
    import ReadingMemory
    import SentenceAttends
    from test_item18_expect import read
    model = _grammar_free_text_model(tmp_path, monkeypatch)
    try:
        nominate(model, ('Felix', 'Felix Felix.'))
        real_request = SentenceAttends.request_occurrences
        draw = Attention.select_occurrence
        commit = ReadingMemory.commit
        selected, wanted = [], []
        state = model.conceptualSpace.stm.proprioception

        def request_at_letter(model, bank, request, own, eligible, field=None, *, intension=None):
            if len(selected) < 2:
                start = (7, 1)[len(selected)]
                desired = (bank.span == bank.span.new_tensor([start, start + 1])).all(-1)
                assert desired.sum() == 1
                index = desired.int().argmax(-1)
                place = bank.registry.encode('text', bank.span[..., 0])[..., :POINT_WIRES].detach()
                direction = place[0, index] - place.mean(1)
                rows, width = model.inputSpace.look_network.rows, direction.shape[-1]
                tail = request.new_zeros(2 * width, *request.shape[1:])
                tail[:width, :, 0] = direction.T
                query = torch.cat((request[:rows], tail), dim=0)
                scores, activity = real_request(model, bank, query, own, eligible, field, intension=None)
                assert torch.isfinite(scores[0, index])
                selected.append(index)
                wanted.append((bank.table[0, index[0]].clone(), bank.width))
                return scores, activity
            scores, activity = real_request(model, bank, request, own, eligible, field, intension=intension)
            return torch.full_like(scores, -torch.inf), activity

        def choose(probabilities, **kwargs):
            if probabilities.any():
                return draw(probabilities, **kwargs, replay=selected[-1])
            return draw(probabilities, **kwargs)

        def retained(stores, heads, target):
            store, = stores
            leaves = list(store.parts.leaves(heads[0]))
            assert len(leaves) == 2
            from BasicPercepts import what_of, where_of
            for (_, name), (muxed, width) in zip(leaves, wanted, strict=True):
                row = store.index_of_row(name)
                assert store.referent_of(row) is None
                end = store.when_start - 4
                where = where_of(muxed, width)[:, 0]
                point = store._fit(what_of(muxed, width)).clone()
                point[store.when_start - len(where):store.when_start] = where
                torch.testing.assert_close(store.slots[row, :end], point[:end])
                torch.testing.assert_close(store.slots[row, end:end+4], where[-4:])
            assert state.last_where.tolist() == [[1, 2]]
            return commit(stores, heads, target)

        monkeypatch.setattr(SentenceAttends, 'request_occurrences', request_at_letter)
        monkeypatch.setattr(Attention, 'select_occurrence', choose)
        monkeypatch.setattr(ReadingMemory, 'commit', retained)
        read(model, 'Felix Felix.')
        assert len(selected) == 2 and selected[0] != selected[1]
    finally:
        model.End()


def test_reduced_head_copies_only_reachable_payload_and_original_stamp():
    from Memory import LTM0, Ideas, OCCURRENCE, RELATION, SYMBOL
    from ReadingMemory import commit
    source = Ideas(_D, capacity=4, relation_capacity=32, address_domain='stm-v1', working=True)
    source.append_idea(torch.ones(_D))
    row = source.append_idea(torch.arange(float(_D)), referent=('sym', 7), trust=.75)
    name = source.row_name(row)
    root = OCCURRENCE, name
    destination = LTM0(_D, capacity=1, relation_capacity=8)
    kept, = commit([source], [root], destination)
    assert kept == (OCCURRENCE, destination.row_name(0))
    assert len(destination) == 1 and not len(destination.parts)
    assert torch.equal(destination.slots[0], source.slots[row])
    assert destination.referent_of(0) == ('sym', 7)

    # The same occurrence used twice must still have just one physical copy.
    pair = source.parts.add(root, root, truth_plus=.5, truth_minus=.25)
    application = source.parts.add((SYMBOL, 9), (RELATION, pair), truth_plus=1.)
    destination = LTM0(_D, capacity=1, relation_capacity=8)
    kept, = commit([source], [(RELATION, application)], destination)
    assert kept[0] == RELATION and len(destination) == 1 and len(destination.parts) == 2
    operator, operands = destination.parts.references(kept[1])
    assert operator == (SYMBOL, 9)
    copied = OCCURRENCE, destination.row_name(0)
    assert destination.parts.references(operands[1]) == (copied, copied)
    assert destination.parts.truth_minus[operands[1]] == .25
    source.expire()
    assert torch.equal(destination.slots[0], torch.arange(float(_D)))


def test_retained_occurrence_references_survive_stm_expiry_and_restore():
    import weakref
    from Memory import LTM0, Ideas, OCCURRENCE
    from ReadingMemory import commit
    destination = LTM0(_D, capacity=4, relation_capacity=16)
    previous = destination.append_idea(torch.ones(_D), referent=('sym', 12))
    from SentenceStrata import IdeaStack
    source = IdeaStack(_D, capacity=8, relation_capacity=16)
    source.address_domain = destination.address_domain
    source._external_memory = weakref.ref(destination)
    durable_name = destination.row_name(previous)
    first = source.append_idea(torch.arange(float(_D)), name=10, referent=('ltm', source.address_domain, durable_name))
    second = source.append_idea(-torch.arange(float(_D)), referent=source.occurrence_of(first))
    leaf = OCCURRENCE, source.row_name(second)
    root, = commit([source], [leaf], destination)
    assert len(destination) == 3
    assert destination.referent_of(1) == ('ltm', destination.address_domain, durable_name)
    assert destination.referent_of(2) == destination.occurrence_of(1)
    source.expire()
    restored = LTM0(_D, capacity=4, relation_capacity=16)
    restored.load_state_dict(destination.state_dict())
    row = restored.index_of_row(root[1])
    assert torch.equal(restored.slots[row], -torch.arange(float(_D)))
    assert restored.referent_of(row) == restored.occurrence_of(1)


def test_bad_head_in_later_stream_cannot_partly_commit_batch():
    import pytest
    from Memory import LTM0, Ideas, OCCURRENCE
    from ReadingMemory import commit
    source = Ideas(_D, capacity=2, relation_capacity=8, address_domain='stm-v1', working=True)
    row = source.append_idea(torch.ones(_D))
    target = LTM0(_D, capacity=2, relation_capacity=8)
    with pytest.raises(ValueError, match="unavailable"):
        commit([source, source], [(OCCURRENCE, source.row_name(row)), (OCCURRENCE, 999)], target)
    assert len(target) == 0 and int(target.names_issued) == 0


def test_retaining_shared_relation_reuses_last_seat_across_streams():
    from Memory import LTM0, Ideas, RELATION, SYMBOL
    from ReadingMemory import commit
    first = Ideas(_D, capacity=1, relation_capacity=8, address_domain='stm-v1', working=True)
    second = Ideas(_D, capacity=1, relation_capacity=8, address_domain='stm-v1', working=True)
    target = LTM0(_D, capacity=1, relation_capacity=3)
    roots = []
    for source, handle in ((first, 2), (second, 4)):
        child = source.parts.add((SYMBOL, 20), (SYMBOL, 30), symbol=handle, surprise=.75)
        root = source.parts.add((RELATION, child), (SYMBOL, 40), symbol=handle+1)
        roots.append((RELATION, root))
    a, b = commit((first, second), roots, target)
    assert a == b and len(target.parts) == 2
    child, _ = target.parts.references(a[1])
    assert child[0] == RELATION and target.parts.activity[child[1]] >= .75
    assert commit((second,), (roots[1],), target) == (a,)


def test_reserved_relation_handle_overflow_leaves_earlier_stream_untouched():
    import pytest
    from Memory import LTM0, Ideas, OCCURRENCE, RELATION, SYMBOL
    from ReadingMemory import commit
    source = Ideas(_D, capacity=1, relation_capacity=8, address_domain='stm-v1', working=True)
    idea = source.append_idea(torch.ones(_D))
    link = source.parts.add((SYMBOL, 7), (SYMBOL, 8))
    target = LTM0(_D, capacity=2, relation_capacity=3)
    target.parts.add((SYMBOL, 2), (SYMBOL, 4), symbol=1)
    with pytest.raises(OverflowError, match='relation capacity'):
        commit((source, source), ((OCCURRENCE, source.row_name(idea)), (RELATION, link)), target)
    assert len(target) == 0 and len(target.parts) == 1 and int(target.names_issued) == 0


def test_retained_pairs_follow_a_store_supplied_handle_allocator():
    from Memory import LTM0, Ideas, SYMBOL, RELATION
    from ReadingMemory import commit
    source = Ideas(_D, capacity=2, relation_capacity=16, address_domain='stm-v1', working=True)
    target = LTM0(_D, capacity=2, relation_capacity=16)
    child = source.parts.add((SYMBOL, 20), (SYMBOL, 21))
    root = source.parts.add((RELATION, child), (SYMBOL, 42))
    target.parts.allocate = iter((12, 5)).__next__
    saved = commit((source, source), ((RELATION, root), (RELATION, root)), target)
    assert saved == ((RELATION, 5), (RELATION, 5))
    assert target.parts.references(5) == ((RELATION, 12), (SYMBOL, 42))
    assert target.parts.references(12) == ((SYMBOL, 20), (SYMBOL, 21))


def test_completed_idea_uses_the_winning_value_and_the_closing_clock():
    from Memory import Ideas, LTM0
    working = Ideas(_D, capacity=1, address_domain='stm-v1', working=True)
    value = torch.arange(float(_D)) / 12
    source = working.append_idea(value)
    expected, actual = (LTM0(_D, capacity=2) for _ in range(2))
    for store in (expected, actual):
        store._model_present = lambda: 37
    pair = (.75, .25)
    reference = ('sym', 9)
    expected.append_idea(value, evidence=pair, referent=reference, surprise=.4)
    root = actual.consolidate_idea(working, working.row_name(source),
                                   pair, reference, None, .4)
    assert root == 0 and len(expected) == len(actual) == 2
    for column in expected.columns:
        assert torch.equal(getattr(expected, column), getattr(actual, column)), column
    assert torch.equal(working.slots[source], value)


def test_per_stream_roots_survive_restore_and_forget_reused_handles():
    import weakref
    from Memory import LTM0, SYMBOL
    from Proprioception import CarriedState
    from Occurrence import operand_name
    memory = LTM0(_D, capacity=4, percept_width=_D, relation_capacity=8)
    state = CarriedState()
    memory._temporal_owner = weakref.ref(state)
    idea = memory.append_idea(torch.zeros(_D))
    name = operand_name(memory.row_name(idea))
    relation = memory.parts.add((SYMBOL, 4), (SYMBOL, 5))
    state.publish_heads(16, [name, relation])
    state.publish_heads(17, [relation])
    state.publish_heads(14, [relation, name, relation])
    state.publish_heads(16, [-1, relation])
    streams = torch.tensor([0, 1, 0, 1, 2, 2, 3])
    ticks = torch.tensor([16, 16, 17, 17, 14, 16, 20])
    expected = torch.tensor([name, relation, relation, -1, relation, -1, -1])
    torch.testing.assert_close(state.root_at(streams, ticks), expected)
    restored = CarriedState()
    restored.load_state_dict(state.state_dict(), strict=True)
    torch.testing.assert_close(torch.compile(restored.root_at, fullgraph=True, backend='eager')(streams, ticks),
                               expected)
    memory._temporal_owner = weakref.ref(restored)
    memory.parts.retain([])
    assert memory.parts.add((SYMBOL, 5), (SYMBOL, 4)) == relation
    torch.testing.assert_close(restored.root_at(streams, ticks), torch.tensor([name] + [-1] * 6))
    memory.compact_rows([])
    assert restored.root_at(streams, ticks).eq(-1).all()
    state.load_state_dict({}, strict=True)
    assert state.root_at(0, 16) == -1
